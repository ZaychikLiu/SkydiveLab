"""Closed-loop, isolated Chromium control on the model host."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
from live_ui import LABELS, cases, show, history

PROMPT = (
    "<|im_start|>system\nYou control a screen in real time. "
    "Always follow the newest visible instruction.<|im_end|>\n"
    "<|im_start|>user\nRead the large heading on the screen. "
    "Copy it exactly. Output Click followed by the target letter, or STOP. "
    "Never describe the screen.<|im_end|>\n<|im_start|>assistant\n<|silence|>"
)
MODES = ("stale", "all", "latest", "restart", "veto")
MARK = "<|response|>"


def parse(parts, partial=False):
    s = "".join(parts).strip()
    if s.startswith(MARK):
        s = s[len(MARK) :].strip()
    if s == "STOP":
        return s
    pattern = r"(?:Click\s+)?([EFGH])" if partial else r"Click\s+([EFGH])"
    m = re.fullmatch(pattern, s)
    return m[1] if m else None


def prefix(parts):
    return "".join(parts).removeprefix(MARK).strip() == "Click"


def coords(i):
    return (104 + 144 * i, 270)


def patch(png, i):
    x, y = coords(i)
    with Image.open(io.BytesIO(png)) as im:
        return im.convert("RGB").crop((x - 32, y - 28, x + 32, y + 28)).tobytes()


def calibrate(page):
    show(page, dict(first="E", second="E", before=LABELS, after=LABELS, kind="stable"))
    png = page.screenshot()
    bank = {patch(png, i): name for i, name in enumerate(LABELS)}
    if len(bank) != 4:
        raise ValueError("ambiguous button templates")
    return bank


def locate(png, bank, label):
    read = [bank.get(patch(png, i)) for i in range(4)]
    if set(read) != set(LABELS) or label not in read:
        return None
    return coords(read.index(label))


class Policy:
    def __init__(self, root):
        from decoder import Decoder, load
        from screen_encoder import encode
        from branch import wrapper

        self.weights, self.tok = load(root)
        self.model = Decoder(self.weights)
        self.encode = lambda png: encode(png, self.weights)
        self.wrapper = wrapper

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def text(self, token):
        return self.tok.decode([token], skip_special_tokens=False)

    def start(self, png, mode, shared=None):
        m = self.model
        m.span = 241 if mode in ("latest", "veto", "reuse") else None
        if shared is None:
            logits, state = m.step(
                m.initial, self.ids(PROMPT + self.wrapper(0)), [self.encode(png)]
            )
        else:
            if not hasattr(self, "prompt_state"):
                if self.ids(PROMPT) + self.ids(self.wrapper(0)) != self.ids(
                    PROMPT + self.wrapper(0)
                ):
                    raise ValueError("prompt boundary tokenization")
                _, self.prompt_state = m.step(m.initial, self.ids(PROMPT))
            logits, state = m.step(
                self.prompt_state, self.ids(self.wrapper(0)), [shared]
            )
        token = int(logits.argmax())
        parts = [self.text(token)]
        if parts == [MARK]:
            logits, state = m.step(state, [token])
            token = int(logits.argmax())
            parts.append(self.text(token))
        return parts, state, token

    def finish(self, ctx, png, mode, shared=None, *, partial=False):
        parts, state, token = ctx
        if mode == "restart":
            parts, state, token = self.start(png, mode, shared)
            output = parts.copy()
        else:
            output = []
            if token == 151655:
                return [], None
            if mode == "stale":
                output = parts.copy()
            else:
                scores, state = self.model.step(
                    state,
                    [token] + self.ids(self.wrapper(1)),
                    [self.encode(png) if shared is None else shared],
                )
                token = int(scores.argmax())
                output.append(self.text(token))
        while len(output) < 6:
            value = parse(
                output, partial or (mode in ("all", "latest") and prefix(parts))
            )
            if value is not None:
                return output, value
            if (
                output[-1] in ("<|im_end|>", "<|silence|>", "<|endoftext|>")
                or token == 151655
            ):
                break
            scores, state = self.model.step(state, [token])
            token = int(scores.argmax())
            output.append(self.text(token))
        return output, None


def ms(a, b):
    return round((b - a) * 1000, 2)


def capture(page):
    # Canonicalize lossless PNG encoding. Keep every pixel.
    png = page.screenshot()
    out = io.BytesIO()
    with Image.open(io.BytesIO(png)) as im:
        im.convert("RGB").save(out, format="PNG", compress_level=1)
    return out.getvalue()


def trial(page, policy, bank, case, mode):
    page.mouse.move(1, 1)
    show(page, case)
    start = perf_counter()
    old = capture(page)
    ctx = policy.start(old, mode)
    switch = perf_counter()
    show(page, case, changed=True)
    new = capture(page)
    captured = perf_counter()
    if history(page) or (new == old) != (case["kind"] == "stable"):
        raise ValueError("fixture changed unexpectedly")
    veto = None
    if mode in ("veto", "reuse") and new == old:
        parts, label = policy.finish(ctx, new, "stale")
    elif mode in ("veto", "reuse"):
        shared = policy.encode(new) if mode == "reuse" else None
        probe, decision = policy.finish(ctx, new, "latest", shared)
        veto = dict(tokens=probe, proposal=decision)
        if decision == "STOP":
            parts, label = probe, decision
        else:
            parts, label = policy.finish(ctx, new, "restart", shared)
    else:
        parts, label = policy.finish(ctx, new, mode)
    decided = perf_counter()
    point = locate(new, bank, label)
    if point and capture(page) == new:
        page.mouse.click(*point)
    clicks = history(page)
    end = perf_counter()
    return dict(
        mode=mode,
        **case,
        initial=ctx[0],
        in_action=prefix(ctx[0]),
        continuation=parts,
        veto=veto,
        proposal=label,
        clicks=clicks,
        first_sha=hashlib.sha256(old).hexdigest(),
        last_sha=hashlib.sha256(new).hexdigest(),
        start_ms=ms(start, switch),
        capture_ms=ms(switch, captured),
        decision_ms=ms(captured, decided),
        reaction_ms=ms(switch, end),
        total_ms=ms(start, end),
    )


def run(args):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            channel=args.channel,
            args=["--disable-lcd-text", "--disable-gpu"],
        )
        page = browser.new_page(
            viewport=dict(width=640, height=384), offline=True, service_workers="block"
        )
        bank = calibrate(page)
        if args.fixture:
            for c in cases():
                for changed in (False, True):
                    page.mouse.move(1, 1)
                    show(page, c, changed)
                    assert history(page) == ([] if not changed else ["E"])
                    label = "F" if changed else "E"
                    pt = locate(page.screenshot(), bank, label)
                    page.mouse.click(*pt)
                    assert history(page) == (["E", "F"] if changed else ["E"])
            print("fixture passed", browser.version)
            return
        import jax
        from mapping import REVISION

        if jax.default_backend() != "tpu":
            raise RuntimeError("expected TPU")
        policy = Policy(args.checkpoint)
        modes = ("veto", "reuse") if args.holdout else MODES
        warmup = cases(4242)[0]
        for mode in modes:
            trial(page, policy, bank, warmup, mode)
            if args.holdout:
                for kind in ("switch", "stop"):
                    trial(
                        page,
                        policy,
                        bank,
                        next(c for c in cases(4242) if c["kind"] == kind),
                        mode,
                    )
        for seed in [937, 4109] if args.holdout else [args.seed]:
            tasks = cases(seed)
            for i, c in enumerate(tasks):
                for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
                    print(
                        json.dumps(dict(index=i, **trial(page, policy, bank, c, mode))),
                        flush=True,
                    )
            print(
                json.dumps(
                    dict(
                        revision=REVISION,
                        seed=seed,
                        modes=list(modes),
                        prompt=PROMPT,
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
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--channel")
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--seed", type=int, default=1218)
    run(p.parse_args())
