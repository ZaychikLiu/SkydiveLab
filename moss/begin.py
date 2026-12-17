"""Paired Linux headless-shell test. Requires explicit compositor frame control."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from playwright.sync_api import sync_playwright
from timed import read, trial
from live import Policy, PROMPT, locate, patch
from live_ui import show, cases, LABELS

MODES = ("overlap", "begin")


def open_ui(pw, mode):
    flags = ["--disable-gpu", "--disable-lcd-text"]
    if mode == "begin":
        flags.extend(
            ["--enable-begin-frame-control", "--run-all-compositor-stages-before-draw"]
        )
    browser = pw.chromium.launch(headless=True, args=flags)
    page = browser.new_page(
        viewport=dict(width=640, height=384), offline=True, service_workers="block"
    )
    cdp = page.context.new_cdp_session(page)
    show(page, dict(first="E", before=LABELS))
    image = read(page, cdp, mode)[0]
    bank = {patch(image, i): name for i, name in enumerate(LABELS)}
    if len(bank) != 4:
        raise ValueError("calibration failed")
    return browser, page, cdp, bank


def run(args):
    with sync_playwright() as pw, ThreadPoolExecutor(max_workers=1) as pool:
        uis = {m: open_ui(pw, m) for m in MODES}
        for case in cases(4242)[:4]:
            seen = []
            for mode, (_, page, cdp, bank) in uis.items():
                show(page, case)
                img, digest, *_ = read(page, cdp, mode)
                if locate(img, bank, case["first"]) is None:
                    raise ValueError("unrecognized buttons")
                seen.append(digest)
            if len(set(seen)) != 1:
                raise ValueError("pixel mismatch between browsers")
        if args.fixture:
            print("paired capture passed", flush=True)
            return
        import jax
        from mapping import REVISION

        if jax.default_backend() != "tpu":
            raise RuntimeError("expected TPU")
        policy = Policy(args.checkpoint)

        def step(case, mode, delay):
            _, page, cdp, bank = uis[mode]
            return trial(page, cdp, policy, pool, bank, case, mode, delay)

        for mode in MODES:
            for kind in ("stable", "switch", "stop"):
                step(next(c for c in cases(4242) if c["kind"] == kind), mode, 15)
        for seed in [7307, 1319, 5037]:
            for i, case in enumerate(cases(seed)):
                for mode in MODES[:: 1 if i % 2 == 0 else -1]:
                    result = step(case, mode, (15, 45, 85, 115)[i % 4])
                    print(json.dumps(dict(index=i, **result)), flush=True)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        prompt=PROMPT,
                        revision=REVISION,
                        device=jax.devices()[0].device_kind,
                        jax=jax.__version__,
                        browser=uis["begin"][0].version,
                    )
                ),
                flush=True,
            )
        for browser, *_ in uis.values():
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--fixture", action="store_true")
    run(p.parse_args())
