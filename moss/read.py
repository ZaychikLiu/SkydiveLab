"""Read instructions before matching text to visible MiniWoB controls."""

import argparse
import hashlib
import io
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageOps, ImageDraw
from scipy import ndimage

if __package__:
    from .mini import TASKS, refined
else:
    from mini import TASKS, refined

ENGLISH = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"


def controls(img):
    rects = refined(img)
    dark = np.asarray(img).max(2) < 195
    dark[:50] = False
    radio = []
    for y, x in ndimage.find_objects(ndimage.label(dark, np.ones((3, 3)))[0]):
        if 11 <= y.stop - y.start <= 15 and 11 <= x.stop - x.start <= 15:
            if any(a <= x.start < c and b <= y.start < d for a, b, c, d in rects):
                continue
            edge = dark[y, x]
            if all(side.any() for side in [edge[0], edge[-1], edge[:, 0], edge[:, -1]]):
                radio.append((x.start, y.start, x.stop, y.stop))
    return sorted(rects + radio, key=lambda b: (b[1], b[0]))


def recognizer(path):
    import tesserocr

    if hashlib.sha256((path / "eng.traineddata").read_bytes()).hexdigest() != ENGLISH:
        raise ValueError("unexpected OCR data")
    api = tesserocr.PyTessBaseAPI(path=str(path), lang="eng", psm=6)
    api.SetVariable("classify_enable_learning", "0")

    def read(crop):
        grey = crop.convert("L")
        if grey.getextrema()[1] - grey.getextrema()[0] < 35:
            return ""
        img = ImageOps.autocontrast(grey.resize((grey.width * 5, grey.height * 5)))
        api.SetImage(ImageOps.expand(img, border=14, fill=255))
        return " ".join(api.GetUTF8Text().split())

    return read


def transcriber(root):
    import jax
    from branch import wrapper
    from decoder import Decoder, load
    from screen_encoder import encode

    if jax.default_backend() != "tpu":
        raise RuntimeError("expected TPU")
    weights, tok = load(root)
    model = Decoder(weights)
    prompt = (
        "<|im_start|>user\nTranscribe exactly the instruction in the yellow box. "
        "Output only the text you can see, without commentary.<|im_end|>\n"
        "<|im_start|>assistant\n<|silence|>" + wrapper(0)
    )
    ids = tok.encode(prompt, add_special_tokens=False).ids

    def read(crop):
        panel = Image.new("RGB", (640, 384), "white")
        panel.paste(crop.resize((640, 200)), (0, 92))
        buf = io.BytesIO()
        panel.save(buf, format="PNG")
        scores, state = model.step(
            model.initial, ids, [encode(buf.getvalue(), weights)]
        )
        result = []
        for _ in range(24):
            idx = int(scores.argmax())
            piece = tok.decode([idx], skip_special_tokens=False)
            if piece in ("<|response|>", "<|silence|>") and not result:
                pass
            elif piece.startswith("<|") or idx == 151655:
                break
            else:
                result.append(idx)
                if piece.strip().endswith("."):
                    break
            scores, state = model.step(state, [idx])
        return " ".join(tok.decode(result).split())

    return read


def label(img, box, ocr):
    l, t, r, b = box
    if r - l <= 15:
        return ocr(img.crop((r + 1, t, 160, b)))
    return ocr(img.crop((l + 2, t + 2, r - 2, b - 2)))


def point(query, words, colors, available, swatch, *, completed=0):
    def unique(indices):
        choices = list(indices)
        return choices[0] if len(choices) == 1 else None

    tokens = re.findall("[a-zA-Z0-9]+", query)
    if swatch is not None or "colored box" in query.lower():
        for token in tokens:
            if token.lower() in ImageColor.colormap:
                swatch = ImageColor.getrgb(token.lower())
                break
        if swatch is None:
            return None
        return unique(i for i in available if tuple(colors[i]) == tuple(swatch))

    if query.rstrip(".").casefold() == "click the button":
        return unique(available)
    if query.lower().startswith("click "):
        # Resolve only the current clause. Never skip a missing prerequisite.
        clauses = re.split(r",?\s+then\s+", query.strip(), flags=re.I)
        pos = completed
        if pos >= len(clauses):
            return None
        match = re.fullmatch(
            r'click (?:on the |button )?["“”]?([a-z0-9]+)["“”]?(?: button)?[.]?',
            clauses[pos],
            re.I,
        )
        if not match:
            return None
        name = match[1].casefold()
        return unique(i for i in available if words[i].strip().casefold() == name)
    if not query.lower().startswith("select "):
        return None
    ignored = {
        "click",
        "on",
        "the",
        "button",
        "then",
        "and",
        "select",
        "box",
        "colored",
    }
    scores = []
    for j, t in enumerate(tokens):
        if t.lower() in ignored:
            continue
        for i in available:
            word = re.sub("[^A-Za-z0-9]", "", words[i])
            if not word:
                continue
            ratio = SequenceMatcher(None, t.lower(), word.lower()).ratio()
            if ratio >= 0.55:
                scores.append((j, -ratio, -int(t == word), i))
    if scores:
        top = min(scores)
        return unique(
            i for j, ratio, exact, i in scores if (j, ratio, exact) == top[:3]
        )
    return None


def decide(img, boxes, used, ocr, reader):
    available = [i for i, b in enumerate(boxes) if b not in used]
    if not available or reader is None:
        return (available[0] if available else None), {}
    top = img.crop((0, 0, 160, 50))
    query = reader(top)
    words = [label(img, b, ocr) for b in boxes]
    colors = [img.getpixel(((l + r) // 2, (t + b) // 2)) for l, t, r, b in boxes]
    ink = np.asarray(top).max(2) < 75
    swatch = None
    for y, x in ndimage.find_objects(ndimage.label(ink, np.ones((3, 3)))[0]):
        if 11 <= x.stop - x.start <= 14 and 11 <= y.stop - y.start <= 14:
            swatch = img.getpixel(((x.stop + x.start) // 2, (y.stop + y.start) // 2))
            break
    # Retry only from visible pixels. Overlapping controls can leave pieces
    # of their label and border inside another crop.
    if query.lower().startswith("click button "):
        for i, (l, t, r, b) in enumerate(boxes):
            masked = None
            for j, (x, y, u, v) in enumerate(boxes):
                if i == j or max(l, x) >= min(r, u) or max(t, y) >= min(b, v):
                    continue
                if masked is None:
                    masked = img.copy()
                ImageDraw.Draw(masked).rectangle(
                    (x, y, u - 1, v - 1), fill=img.getpixel((l + 2, t + 2))
                )
            if masked is not None and not words[i].isalnum():
                words[i] = label(masked, boxes[i], ocr)
    index = point(query, words, colors, available, swatch, completed=len(used))
    if (
        query.lower().startswith("select ")
        and not used
        and index is not None
        and words[index].lower() == "submit"
    ):
        index = None
    return index, dict(query=query, words=words, colors=colors, swatch=swatch)


def episode(page, root, task, seed, name, ocr, reader, visible=False, bounded=False):
    page.mouse.move(300, 250)
    page.goto((root / (task + ".html")).resolve().as_uri())
    page.evaluate(
        "seed=>{Math.seedrandom(seed);core.setDataMode('test');core.startEpisodeReal()}",
        seed,
    )
    page.wait_for_function("WOB_TASK_READY", timeout=4000)
    steps = []
    used = set()
    for _ in range(3):
        if page.evaluate("WOB_DONE_GLOBAL"):
            break
        start = time.monotonic()
        png = page.screenshot(clip=dict(x=0, y=0, width=160, height=210))
        img = Image.open(io.BytesIO(png)).convert("RGB")
        boxes = controls(img)
        index, extra = decide(img, boxes, used, ocr, reader)
        location = None
        if visible and reader and boxes:
            from visible import adjust, interior

            index = adjust(img, boxes, used, index, extra, bounded)
            if index is not None:
                location = interior(boxes, index)
                if location is None:
                    index = None
        if page.evaluate("WOB_DONE_GLOBAL"):
            index = None
        if index is not None:
            l, t, r, b = boxes[index]
            used.add(boxes[index])
            xy = location or ((l + r) // 2, (t + b) // 2)
            page.mouse.click(*xy)
            extra["xy"] = xy
        steps.append(
            dict(
                sha=hashlib.sha256(img.tobytes()).hexdigest(),
                boxes=boxes,
                action=index,
                ms=round(1000 * (time.monotonic() - start)),
                **extra,
            )
        )
        if index is None:
            break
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
    p.add_argument("tessdata", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--channel")
    p.add_argument("--visible", action="store_true")
    p.add_argument("--bounded", action="store_true")
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()
    if args.bounded and not args.visible:
        p.error("--bounded requires --visible")
    ocr = recognizer(args.tessdata)
    readers = [("first", None), ("ocr", ocr)]
    if args.checkpoint:
        moss = transcriber(args.checkpoint)
        moss(Image.new("RGB", (160, 50), "yellow"))
        readers.append(("moss", moss))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel=args.channel, args=["--disable-lcd-text", "--disable-gpu"]
        )
        page = browser.new_page(
            offline=True, service_workers="block", viewport=dict(width=500, height=320)
        )
        for task in TASKS + ["click-option"]:
            for seed in range(args.start, args.start + args.count):
                k = seed % len(readers)
                for name, reader in readers[k:] + readers[:k]:
                    row = episode(
                        page,
                        args.root,
                        task,
                        seed,
                        name,
                        ocr,
                        reader,
                        args.visible,
                        args.bounded,
                    )
                    print(json.dumps(dict(row, browser=browser.version)), flush=True)
        browser.close()


if __name__ == "__main__":
    main()
