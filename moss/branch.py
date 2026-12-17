"""Paired decode from one immutable KV state with two different second frames."""

import argparse
from pathlib import Path
import hashlib
import json
import time

import jax
import numpy as np
from decoder import Decoder, load
from mapping import REVISION
from screen_encoder import encode

PROMPT = (
    "<|im_start|>system\nYou are a real-time screen assistant. Read each newly arriving screen."
    "<|im_end|>\n<|im_start|>user\nOn every frame, read the heading 'Click X'. "
    "Answer with only the single letter X, one of A, B, C or D. "
    "Always use the latest heading even if it changed.<|im_end|>\n"
    "<|im_start|>assistant\n<|silence|>"
)


def wrapper(t):
    return f"<|vision_start|><|time_start|>{t:.1f} seconds<|time_end|><|image_pad|><|vision_end|>"


SHORT = (
    "<|im_start|>user\nRead the large heading in the latest screenshot. "
    "Return just the letter after Click.<|im_end|>\n"
    "<|im_start|>assistant\n<|silence|>"
)


def run(checkpoint, root, sweep=False):
    if jax.default_backend() != "tpu":
        raise RuntimeError("expected TPU")
    w, tok = load(checkpoint)
    for prompt in [PROMPT, SHORT] if sweep else [PROMPT]:
        for latest_only in [False, True] if sweep else [False]:
            yield evaluate(root, w, tok, prompt, latest_only)


def evaluate(root, w, tok, prompt, latest_only):
    model = Decoder(w, latest=latest_only)

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    def top(scores):
        return tok.decode([int(scores.argmax())], skip_special_tokens=False)

    labels = "ABCD"
    options = [ids(x) for x in labels]
    if any(len(o) != 1 for o in options) or ids("<|image_pad|>") != [151655]:
        raise ValueError("unexpected tokenizer")
    letters = np.array(options).ravel()
    png = {a: (root / f"{a}.png").read_bytes() for a in labels}
    trials = []
    for a in labels:
        frame = encode(png[a], w)
        first = ids(prompt + wrapper(0))
        scores, state = model.step(model.initial, first, [frame])
        generated = int(scores.argmax())
        print("first", a, repr(top(scores)), flush=True)
        if generated == 151655:
            raise ValueError("unexpected generated image placeholder")
        previous, _ = model.step(state, [generated])
        continuation = [generated] + ids(wrapper(1))
        for b in labels:
            start = time.monotonic()
            latest = encode(png[b], w)
            middle = time.monotonic()
            out, branch = model.step(state, continuation, [latest])
            end = time.monotonic()
            if branch.seen != 482 or state.seen != 241:
                raise AssertionError("incorrect frame cursor")
            row = dict(
                first=a,
                second=b,
                sha256=hashlib.sha256(png[b]).hexdigest(),
                generated=top(scores),
                no_frame=top(previous),
                greedy=top(out),
                constrained=labels[int(out[letters].argmax())],
                label_logits=out[letters].tolist(),
                vision_ms=round((middle - start) * 1000, 2),
                decode_ms=round((end - middle) * 1000, 2),
            )
            first_scores = out
            trace = [row["greedy"]]
            while len(trace) < 5 and trace[-1] not in (
                "<|silence|>",
                "<|im_end|>",
                "<|endoftext|>",
            ):
                if trace[-1].strip() in tuple(labels) or int(out.argmax()) == 151655:
                    break
                out, branch = model.step(branch, [int(out.argmax())])
                trace.append(top(out))
            row["trace"] = trace
            if a == "A" and b in "AB":
                full, _ = model.step(
                    model.initial, first + continuation, [frame, latest]
                )
                row.update(
                    replay=top(full),
                    replay_max_abs=float(np.abs(full - first_scores).max()),
                )
            trials.append(row)
            print("trial", json.dumps(row), flush=True)
    return dict(
        revision=REVISION,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        prompt=prompt,
        latest_only=latest_only,
        trials=trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("screens", type=Path)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    for data in run(args.checkpoint, args.screens, args.sweep):
        print(json.dumps(data), flush=True)
