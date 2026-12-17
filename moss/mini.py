"""Pixel-only MiniWoB++ subset. The policy has no browser handle."""

import argparse
import hashlib
import io
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

TASKS = [
    "click-test",
    "click-test-2",
    "click-button-sequence",
    "click-color",
    "click-button",
]
LABELS = "ABCDEFGH"


def boxes(img):
    dark = np.asarray(img).max(2) < 185
    dark[:50] = False
    result = []
    for y, x in ndimage.find_objects(ndimage.label(dark, np.ones((3, 3)))[0]):
        h, w = y.stop - y.start, x.stop - x.start
        if h < 15 or w < 15:
            continue
        region = dark[y, x]
        if (
            min(
                region[:3].any(0).mean(),
                region[-3:].any(0).mean(),
                region[:, :3].any(1).mean(),
                region[:, -3:].any(1).mean(),
            )
            >= 0.68
        ):
            result.append((x.start, y.start, x.stop, y.stop))
    return result[: len(LABELS)]


def refined(img):
    """Recover adjacent controls from separate light-grey button interiors."""
    rgb = np.asarray(img)
    grey = (rgb.min(2) >= 220) & (rgb.max(2) <= 244) & (np.ptp(rgb, axis=2) == 0)
    grey[:50] = False
    result = []
    for y, x in ndimage.find_objects(ndimage.label(grey)[0]):
        region = grey[y, x]
        if min(region.shape) >= 13 and region.mean() >= 0.55:
            result.append(
                (
                    max(0, x.start - 1),
                    y.start - 1,
                    min(img.width, x.stop + 1),
                    min(img.height, y.stop + 1),
                )
            )
    for box in boxes(img):
        l, t, r, b = box
        if not any(
            l <= (a + c) / 2 < r and t <= (d + e) / 2 < b for a, d, c, e in result
        ):
            result.append(box)
    return sorted(result, key=lambda b: (b[1], b[0]))[: len(LABELS)]


def panel(img, candidates):
    out = Image.new("RGB", (640, 384), "white")
    out.paste(img.resize((288, 378)))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=31)
    for i, box in enumerate(candidates):
        x, y = 292 + i % 2 * 174, i // 2 * 96
        draw.text((x, y + 27), LABELS[i], font=font, fill="black")
        tile = img.crop(box)
        scale = min(136 / tile.width, 88 / tile.height)
        tile = tile.resize((round(tile.width * scale), round(tile.height * scale)))
        out.paste(tile, (x + 31, y + (96 - tile.height) // 2))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def make_model(path):
    import jax
    from branch import wrapper
    from decoder import Decoder, load
    from screen_encoder import encode

    if jax.default_backend() != "tpu":
        raise RuntimeError("expected TPU")
    weights, tok = load(path)
    model = Decoder(weights)

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    letters = np.array([ids(c) for c in LABELS]).reshape(len(LABELS))

    def choose(png, prev):
        prompt = (
            "<|im_start|>user\nFollow the yellow instruction on the left screen. "
            "On the right are enlarged copies of the buttons labeled A through H. "
            f"Previous click: {prev} (X means none). Which button should I click next? "
            "Answer only the option letter.<|im_end|>\n<|im_start|>assistant\n<|silence|>"
        )
        scores, state = model.step(
            model.initial, ids(prompt + wrapper(0)), [encode(png, weights)]
        )
        prefix = []
        for _ in range(3):
            token = int(scores.argmax())
            piece = tok.decode([token], skip_special_tokens=False)
            prefix.append(piece)
            if piece not in ("<|silence|>", "<|response|>", "\n", " "):
                break
            scores, state = model.step(state, [token])
        return np.asarray(scores)[letters], prefix

    return choose


def rotations(img, candidates, previous, choose, rotate):
    views = []
    n = len(candidates)
    for shift in range(n if rotate else 1):
        order = candidates[shift:] + candidates[:shift]
        prev = LABELS[order.index(previous)] if previous in order else "X"
        scores, prefix = choose(panel(img, order), prev)
        local = np.asarray(scores[:n], dtype=float)
        views.append(
            dict(
                prefix=prefix,
                local=local.tolist(),
                aligned=np.roll(local, shift).tolist(),
            )
        )
    return views


def episode(page, root, task, seed, name, choose, improved=False):
    if improved:
        page.mouse.move(300, 250)
    page.goto((root / (task + ".html")).resolve().as_uri())
    page.evaluate(
        """seed=>{Math.seedrandom(seed);core.setDataMode('test');core.startEpisodeReal()}""",
        seed,
    )
    page.wait_for_function("WOB_TASK_READY", timeout=4000)
    rng = random.Random(82134 + seed)
    previous = None
    steps = []
    for _ in range(3):
        if page.evaluate("WOB_DONE_GLOBAL"):
            break
        t = time.monotonic()
        raw = page.screenshot(clip=dict(x=0, y=0, width=160, height=210))
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        candidates = refined(img) if improved else boxes(img)
        row = dict(sha=hashlib.sha256(img.tobytes()).hexdigest(), boxes=candidates)
        steps.append(row)
        if not candidates:
            break
        options = [i for i, b in enumerate(candidates) if b != previous]
        if not options:
            break
        if name in ("model", "rotate"):
            views = rotations(img, candidates, previous, choose, name == "rotate")
            scores = np.mean([v["aligned"] for v in views], axis=0)
            i = max(options, key=lambda j: scores[j])
            row.update(prefix=views[0]["prefix"], logits=scores.tolist(), views=views)
        else:
            i = options[0] if name == "first" else rng.choice(options)
        previous = candidates[i]
        l, u, r, d = previous
        if page.evaluate("WOB_DONE_GLOBAL"):
            break
        page.mouse.click((l + r) // 2, (u + d) // 2)
        row.update(action=LABELS[i], ms=round((time.monotonic() - t) * 1000))
    done, raw, reward = page.evaluate(
        "[WOB_DONE_GLOBAL,WOB_RAW_REWARD_GLOBAL,WOB_REWARD_GLOBAL]"
    )
    return dict(
        task=task,
        seed=seed,
        policy=name,
        steps=steps,
        done=done,
        raw=raw if done else None,
        reward=reward if done else None,
        success=bool(done and raw == 1),
    )


def main():
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--channel")
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    choose = make_model(args.checkpoint) if args.checkpoint else None
    if choose:
        for prev in ("X", "A"):
            choose(panel(Image.new("RGB", (160, 210), "white"), []), prev)
    policies = ["first", "random", "model"] if choose else ["first"]
    if choose and args.rotate:
        policies.append("rotate")
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            channel=args.channel, args=["--disable-lcd-text", "--disable-gpu"]
        )
        page = b.new_page(
            offline=True, service_workers="block", viewport=dict(width=500, height=320)
        )
        print("chromium", b.version, flush=True)
        for task in TASKS:
            for seed in range(args.start, args.start + args.count):
                for name in policies:
                    record = episode(
                        page, args.root, task, seed, name, choose, args.refine
                    )
                    record["browser"] = b.version
                    print(json.dumps(record), flush=True)
                    if not choose and task == "click-test":
                        assert record["success"]
        b.close()


if __name__ == "__main__":
    main()
