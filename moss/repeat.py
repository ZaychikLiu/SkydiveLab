"""Forced four-frame replay. Never dispatch actions. Score every final command."""

import argparse
import hashlib
import io
import json
from threading import Event

from PIL import Image
from playwright.sync_api import sync_playwright
from burst import advance
from live import Policy
from live_ui import cases, show
from timed import read


def heading(png):
    with Image.open(io.BytesIO(png)) as im:
        return hashlib.sha256(
            im.convert("RGB").crop((0, 0, 640, 180)).tobytes()
        ).hexdigest()


def replay(policy, frames):
    state = anchor = stopped = None
    records = []
    for i, frame in enumerate(frames):
        png = frame[0]
        digest = heading(png)
        state, tokens, label = advance(policy, state, png, i / 10, "hybrid", Event())
        if i == 0:
            anchor = state
            probe = []
        else:
            # A second STOP vote always branches from the original partial command.
            policy.model.span = 241
            probe, _ = policy.finish(anchor, png, "latest")
        if (
            label == "STOP"
            or "".join(probe).strip().removeprefix("<|response|>").strip() == "STOP"
        ):
            stopped = digest
        elif digest != stopped:
            stopped = None
        records.append(
            dict(
                sha=frame[1],
                heading=digest,
                seen=state[1].seen,
                tokens=tokens,
                probe=probe,
                base=label,
                safe="STOP" if stopped else label,
            )
        )
    return records


def main(args):
    import jax
    from decoder import Decoder
    from mapping import REVISION

    if jax.default_backend() != "tpu":
        raise RuntimeError("expected TPU")
    policy = Policy(args.checkpoint)
    policy.model = Decoder(policy.weights, vision_capacity=1024)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-lcd-text", "--disable-gpu"]
        )
        page = browser.new_page(
            viewport=dict(width=640, height=384), offline=True, service_workers="block"
        )
        cdp = page.context.new_cdp_session(page)
        for i, c in enumerate(cases(args.seed)):
            for end in ("STOP", c["before"][1]):
                frames = []
                for j, target in enumerate([c["first"], c["before"][0], "STOP", end]):
                    order = c["before"]
                    show(page, dict(first=target, before=order[j:] + order[:j]))
                    frames.append(read(page, cdp, "cdp"))
                print(
                    json.dumps(dict(index=i, end=end, records=replay(policy, frames))),
                    flush=True,
                )
        print(
            json.dumps(
                dict(
                    seed=args.seed,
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
    p.add_argument("checkpoint")
    p.add_argument("--seed", type=int, default=8243)
    main(p.parse_args())
