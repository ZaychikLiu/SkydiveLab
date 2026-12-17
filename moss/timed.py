"""Timer-driven alternate-target trials in the isolated offline browser."""

import argparse
import base64
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from PIL import Image
from playwright.sync_api import sync_playwright
from live_ui import show, cases
from timed_ui import arm, telemetry
from live import calibrate, locate, Policy, ms, PROMPT

MODES = ("playwright", "cdp", "overlap")


def read(page, cdp, mode):
    start = perf_counter()
    if mode == "begin":
        raw = cdp.send(
            "HeadlessExperimental.beginFrame",
            dict(screenshot=dict(format="png", optimizeForSpeed=True)),
        )
        png = base64.b64decode(raw["screenshotData"], validate=True)
    elif mode == "playwright":
        png = page.screenshot()
    else:
        raw = cdp.send(
            "Page.captureScreenshot",
            dict(format="png", fromSurface=True, optimizeForSpeed=True),
        )
        png = base64.b64decode(raw["data"])
    received = perf_counter()
    with Image.open(io.BytesIO(png)) as im:
        if im.size != (640, 384):
            raise ValueError("resized")
        digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
    return png, digest, ms(start, received), ms(received, perf_counter())


def finish(policy, ctx, old, frame):
    if frame[1] == old[1]:
        out, label = policy.finish(ctx, frame[0], "stale")
        return out, label, None
    features = policy.encode(frame[0])
    tokens, vote = policy.finish(ctx, frame[0], "latest", features)
    if vote == "STOP":
        return tokens, vote, tokens
    out, label = policy.finish(ctx, frame[0], "restart", features)
    return out, label, tokens


def trial(page, cdp, policy, pool, bank, case, mode, delay):
    show(page, case)
    page.mouse.move(1, 1)
    clock = perf_counter
    start = clock()
    captures = []

    def grab(stage):
        image = read(page, cdp, mode)
        captures.append(
            dict(
                stage=stage,
                sha=image[1],
                grab_ms=image[2],
                rgb_ms=image[3],
                end_ms=ms(start, clock()),
            )
        )
        return image

    old = grab("initial")
    arm(page, case, delay)

    def begin():
        t = clock()
        state = policy.start(old[0], "reuse")
        return state, ms(t, clock())

    future = pool.submit(begin)
    frame = None
    if mode in ("overlap", "begin"):
        while not future.done():
            frame = grab("during")
            if frame[1] != old[1] or len(captures) >= 9:
                break
    ctx, initial_ms = future.result()
    if frame is None or frame[1] == old[1]:
        frame = grab("after")
    attempts = []
    dispatch_ms = 0
    sent = False
    for _ in range(3):
        t = clock()
        parts, label, veto = finish(policy, ctx, old, frame)
        decided = clock()
        point = locate(frame[0], bank, label)
        located = clock()
        attempts.append(
            dict(
                sha=frame[1],
                tokens=parts,
                label=label,
                probe=veto,
                infer_ms=ms(t, decided),
                locate_ms=ms(decided, located),
            )
        )
        guard = grab("guard")
        if guard[1] != frame[1]:
            frame = guard
            continue
        if point is not None:
            t = clock()
            page.mouse.click(*point)
            dispatch_ms = ms(t, clock())
            sent = True
        break
    t = clock()
    info = telemetry(page)
    end = clock()
    # Read timer outcome only after the decision. Never wait on the test oracle before dispatch.
    if info["changed_ms"] is None:
        page.wait_for_timeout(delay + 50)
        late = telemetry(page)
        info["changed_ms"] = late["changed_ms"]
    return dict(
        **case,
        mode=mode,
        delay=delay,
        initial=ctx[0],
        initial_ms=initial_ms,
        captures=captures,
        attempts=attempts,
        sent=sent,
        dispatch_ms=dispatch_ms,
        audit_ms=ms(t, end),
        total_ms=ms(start, end),
        **info,
    )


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
            for case in cases():
                show(page, case)
                a = read(page, cdp, "playwright")
                b = read(page, cdp, "cdp")
                if a[1] != b[1] or locate(b[0], bank, case["first"]) is None:
                    raise ValueError("capture mismatch")
            print("fixture passed")
            return
        import jax
        from mapping import REVISION

        if jax.default_backend() != "tpu":
            raise RuntimeError("expected TPU")
        policy = Policy(args.checkpoint)
        for kind in ["stable", "switch", "stop"]:
            trial(
                page,
                cdp,
                policy,
                pool,
                bank,
                next(c for c in cases(4242) if c["kind"] == kind),
                "overlap",
                15,
            )
        for i, case in enumerate(cases(args.seed)):
            delay = (15, 45, 85, 115)[i % 4]
            for mode in MODES[i % 3 :] + MODES[: i % 3]:
                r = trial(page, cdp, policy, pool, bank, case, mode, delay)
                print(json.dumps(dict(index=i, **r)), flush=True)
        print(
            json.dumps(
                dict(
                    seed=args.seed,
                    prompt=PROMPT,
                    revision=REVISION,
                    device=jax.devices()[0].device_kind,
                    jax=jax.__version__,
                    browser=browser.version,
                )
            ),
            flush=True,
        )
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--channel")
    p.add_argument("--seed", type=int, default=7307)
    p.add_argument("--fixture", action="store_true")
    run(p.parse_args())
