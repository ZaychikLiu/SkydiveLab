"""Independent redraws during incremental TPU inference on an isolated page."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter
from playwright.sync_api import sync_playwright
from live import Policy, calibrate, locate, ms, prefix
from live_ui import cases, show
from timed import read
from timed_ui import schedule, telemetry
from burst_score import plan, score, MODES, INTERRUPT, ANCHOR


def advance(policy, ctx, png, stamp, mode, changed, anchor=None):
    features = policy.encode(png)
    if ctx is None or mode == "fresh":
        ctx = policy.start(png, "reuse", features)
        if changed.is_set():
            return ctx, [], None
        tokens, label = policy.finish(ctx, png, "stale")
    else:
        parts, state, token = ctx
        policy.model.span = 241
        scores, state = policy.model.step(
            state, [token] + policy.ids(policy.wrapper(stamp)), [features]
        )
        token = int(scores.argmax())
        ctx = ([policy.text(token)], state, token)
        if changed.is_set():
            return ctx, [], None
        tokens, label = policy.finish(ctx, png, "stale", partial=prefix(parts))
        if mode == "anchor" and label != "STOP" and not changed.is_set():
            vote, stop = policy.finish(anchor, png, "latest", features)
            if stop == "STOP":
                return ctx, vote, stop
        if mode in ("hybrid", "interrupt", "anchor") and label != "STOP":
            if changed.is_set():
                return ctx, [], None
            tokens, label = policy.finish(ctx, png, "restart", features)
    return ctx, tokens, label


def control(page, cdp, pool, policy, bank, frame, mode):
    start = perf_counter()
    ctx = anchor = None
    proposals = []
    samples = []
    stamp = 0
    for _ in range(4):
        changed = Event()
        future = pool.submit(
            advance, policy, ctx, frame[0], stamp, mode, changed, anchor
        )
        while not future.done():
            image = read(page, cdp, "cdp")
            if mode in ("interrupt", "anchor") and image[1] != frame[1]:
                changed.set()
            if not samples or samples[-1][0] != image[1]:
                samples.append([image[1], ms(start, perf_counter())])
        ctx, tokens, label = future.result()
        if anchor is None:
            anchor = ctx
        point = locate(frame[0], bank, label)
        guard = read(page, cdp, "cdp")
        stamp = perf_counter() - start
        proposals.append(
            dict(
                sha=frame[1],
                tokens=tokens,
                label=label,
                seen=ctx[1].seen,
                prefix=ctx[0],
                ms=round(1000 * stamp, 2),
                guard=guard[1],
                interrupted=not tokens,
                discard=guard[1] != frame[1] or not tokens,
            )
        )
        if guard[1] == frame[1] and tokens:
            if point is not None:
                page.mouse.click(*point)
            break
        frame = guard
    return dict(
        samples=samples, proposals=proposals, total_ms=ms(start, perf_counter())
    )


def trial(page, cdp, pool, policy, bank, case, i, mode):
    show(page, case)
    page.mouse.move(1, 1)
    frame = read(page, cdp, "cdp")
    updates = plan(case, i)
    schedule(page, updates)
    result = control(page, cdp, pool, policy, bank, frame, mode)
    info = telemetry(page)
    if info["elapsed_ms"] < updates[-1][-1] + 20:
        page.wait_for_timeout(updates[-1][-1] + 50)
    changes = page.evaluate("window.liveTrial.changes")
    row = dict(
        index=i, mode=mode, updates=updates, changes=changes, **case, **result, **info
    )
    return dict(ok=score(row), **row)


def run(args):
    with sync_playwright() as pw, ThreadPoolExecutor(max_workers=1) as pool:
        browser = pw.chromium.launch(
            headless=True,
            channel=args.channel,
            args=["--disable-lcd-text", "--disable-gpu"],
        )
        page = browser.new_page(
            viewport=dict(width=640, height=384), offline=True, service_workers="block"
        )
        cdp = page.context.new_cdp_session(page)
        bank = calibrate(page)
        if args.fixture:
            for i, c in enumerate(cases(args.seed)):
                show(page, c)
                schedule(page, plan(c, i))
                page.wait_for_function(
                    "window.liveTrial.changes.length===3", timeout=2000
                )
                final = read(page, cdp, "cdp")
                show(page, c, True)
                assert read(page, cdp, "cdp")[1] == final[1]
            print("fixture passed")
            return
        import jax
        from decoder import Decoder
        from mapping import REVISION

        if jax.default_backend() != "tpu":
            raise RuntimeError("expected TPU")
        policy = Policy(args.checkpoint)
        policy.model = Decoder(policy.weights, vision_capacity=1024)
        modes = ANCHOR if args.anchor else INTERRUPT if args.interrupt else MODES
        for i, mode in enumerate(modes):
            trial(page, cdp, pool, policy, bank, cases(4242)[i], i, mode)
        for i, c in enumerate(cases(args.seed)):
            for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
                print(
                    json.dumps(trial(page, cdp, pool, policy, bank, c, i, mode)),
                    flush=True,
                )
        print(
            json.dumps(
                dict(
                    seed=args.seed,
                    modes=modes,
                    revision=REVISION,
                    device=jax.devices()[0].device_kind,
                    jax=jax.__version__,
                    browser=browser.version,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--channel")
    p.add_argument("--seed", type=int, default=8221)
    p.add_argument("--anchor", action="store_true")
    p.add_argument("--interrupt", action="store_true")
    p.add_argument("--fixture", action="store_true")
    run(p.parse_args())
