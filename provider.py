"""OpenCode Go chat adapter. Only send generated or explicitly approved images."""

import argparse
import base64
import io
import json
import os
import random
import sys
import time
import uuid

SESSION = str(uuid.uuid4())
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageDraw, ImageFont

MODELS = [
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "kimi-k3.1-pro",
    "mimo-v2.6-pro",
    "qwen3.8-max",
    "minimax-m3.1-flash",
    "glm-5.3",
]


def ask(model, prompt, images=(), limit=512, quick=False):
    url = "https://opencode.ai/zen/go/v1/chat/completions"
    content = [dict(type="text", text=prompt)]
    for png in images:
        content.append(
            dict(type="image_url", image_url={"url": "data:image/png;base64," + png})
        )
    req = dict(
        model=model,
        messages=[dict(role="user", content=content if images else prompt)],
        max_tokens=limit,
        stream=False,
    )
    if quick:
        req.update(thinking={"type": "disabled"})
    start = time.monotonic()
    headers = {
        "User-Agent": "SkydiveLab-UI-Test-Agent/0.1",
        "x-opencode-session": SESSION,
        "Authorization": "Bearer " + os.environ["OPENCODE_GO_API_KEY"],
    }
    try:
        r = requests.post(
            url, headers=headers, json=req, timeout=(8, 40), allow_redirects=False
        )
        info = dict(status=r.status_code, ms=round(1000 * (time.monotonic() - start)))
        if r.status_code != 200:
            return "", info
        body = r.json()
        choice = body["choices"][0]
        usage = body.get("usage", {})
        info.update(
            model_returned=body.get("model"),
            finish=choice.get("finish_reason"),
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
        )
        return (choice["message"].get("content") or "").strip(), info
    except (requests.RequestException, ValueError, KeyError, IndexError) as e:
        return "", dict(
            status=type(e).__name__, ms=round(1000 * (time.monotonic() - start))
        )


def panel(seed, font):
    rng = random.Random(seed)
    im = Image.new("RGB", (512, 256), "#132331")
    d = ImageDraw.Draw(im)
    words = rng.sample(
        ["Lime", "Otter", "Pine", "Aqua", "Mint", "Birch", "Blue", "Lake"], 6
    )
    index = rng.randrange(6)
    for k, word in enumerate(words):
        x, y = 16 + k % 3 * 164, 26 + k // 3 * 108
        d.rounded_rectangle(
            (x, y, x + 148, y + 90), 10, fill="#13774b" if k == index else "#384c68"
        )
        d.text((x + 74, y + 45), word, font=font, anchor="mm", fill="white")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), words[index]


def evaluate(pair):
    model, seed = pair
    font = ImageFont.truetype(args.font, 30)
    pic, answer = panel(seed, font)
    pics = [pic]
    prompt = "For this Chromium UI regression test, return only the exact word on the green button in the last image."
    if args.frames == 2:
        pics.insert(0, panel(seed + 7919, font)[0])
    if model == "glm-5.3" or args.text:
        pics = []
        prompt = f"Visible controls: gray Save, green {answer}, gray Edit. Return only the word on the green button."
    content, info = ask(model, prompt, pics, quick=args.quick)
    return dict(
        model=model,
        seed=seed,
        images=len(pics),
        answer=answer,
        correct=content.casefold() == answer.casefold(),
        **info,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=MODELS)
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--font", default="/System/Library/Fonts/Supplemental/Arial.ttf")
    p.add_argument("--seed", type=int, default=1218)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--frames", type=int, default=1, choices=[1, 2])
    p.add_argument("--text", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.worker:
        for line in sys.stdin:
            r = json.loads(line)
            label, info = ask(
                args.worker,
                r["goal"]
                + " Reply only with the exact visible label to click, or NONE.",
                [r["png"]],
                quick=args.quick,
            )
            print(
                json.dumps(
                    dict(label=label if label and label != "NONE" else None, **info)
                ),
                flush=True,
            )
    else:
        with ThreadPoolExecutor(2) as pool:
            for result in pool.map(
                evaluate,
                [
                    (m, s)
                    for s in range(args.seed, args.seed + args.n)
                    for m in args.models
                ],
            ):
                print(json.dumps(result), flush=True)
