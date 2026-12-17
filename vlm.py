"""Offline SmolVLM worker. Usage: python vlm.py /local/model [--bench]

Reads JSONL {goal, png (base64), seq}. Returns {label} proposals only.
The caller must verify each proposal by unique OCR match before acting.
--bench uses six synthetic Chromium renders and writes a report to stdout.
"""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    VECLIB_MAXIMUM_THREADS="2",
)


def load(path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    processor.image_processor.size = {"longest_edge": 512}
    processor.image_processor.do_image_splitting = False
    model = (
        AutoModelForImageTextToText.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    print(f"SmolVLM device={device} dtype={dtype}", file=sys.stderr, flush=True)

    @torch.inference_mode()
    def predict(image, goal, options):
        text = (
            f"{goal} Which button should I click? "
            "Answer with only the exact visible button label, or NONE if missing."
        )
        if options:
            text = (
                f"{goal} Which button should I click? "
                f"Choose one of: {', '.join(options)}, NONE. "
                "Reply with the button label only."
            )
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text}],
            }
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="pt").to(
            device, dtype
        )
        tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
        reply = processor.decode(
            tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        label = reply.strip().rstrip(".").strip("\"' ")
        if label.lower() in {"none", "null"} or not re.fullmatch(
            r"[a-zA-Z][a-zA-Z -]{0,39}", label
        ):
            return None
        if options:
            matches = [s for s in options if s.casefold() == label.casefold()]
            return matches[0] if len(matches) == 1 else None
        return label

    return predict


def serve(predict, ocr=None):
    from PIL import Image

    for line in sys.stdin:
        label = None
        try:
            request = json.loads(line)
            goal = request["goal"]
            if not isinstance(goal, str) or not goal.strip() or len(goal) > 512:
                raise ValueError("Invalid goal")
            png = base64.b64decode(request["png"], validate=True)
            with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
                if image.width * image.height > 4096 * 4096:
                    raise ValueError("Image too large")
                options = []
                if ocr:
                    ocr.stdin.write(request["png"] + "\n")
                    ocr.stdin.flush()
                    hits = json.loads(ocr.stdout.readline())
                    options = [
                        h["text"]
                        for h in hits
                        if re.fullmatch(r"[a-zA-Z][a-zA-Z -]{0,39}", h["text"])
                    ]
                    if not 1 <= len(options) <= 32:
                        raise ValueError("No reliable OCR candidates")
                label = predict(image.convert("RGB"), goal, options)
        except Exception as exc:
            # Keep private inputs and model output out of diagnostics.
            print(f"Request failed ({type(exc).__name__})", file=sys.stderr, flush=True)
        print(json.dumps({"label": label}), flush=True)


async def benchmark(path, ocr_path):
    from bench import HTML
    from runtime import Worker, clock, isolated

    # The expected labels never enter the worker's input.
    cases = [
        (0, True, "I want to read my incoming mail.", "Inbox"),
        (1, True, "I want to view my photos.", "Gallery"),
        (2, True, "I want to continue an unfinished email.", "Drafts"),
        (3, False, "Select the green button.", "News"),
        (5, False, "Select the green button.", "Notes"),
        (4, True, "Open the button labeled Calendar.", None),
    ]
    rows = []

    async def trial(page, stream):
        await page.set_content(HTML)
        extra = ["--ocr", ocr_path] if ocr_path else []
        worker = await Worker().open(sys.executable, "-B", __file__, str(path), *extra)
        try:
            for i, ocr, goal, expected in cases:
                await page.evaluate("reset", [i, ocr])
                frame = await stream.grab()
                start = clock()
                label = (await worker.ask(frame, goal))["label"]
                elapsed = round(1000 * (clock() - start))
                ok = (
                    label == expected
                    if not label
                    else label.casefold() == (expected or "").casefold()
                )
                rows.append(
                    dict(
                        reset=[i, ocr],
                        goal=goal,
                        expected=expected,
                        label=label,
                        ok=ok,
                        worker_ms=elapsed,
                    )
                )
        finally:
            await worker.close()

    await isolated(trial)
    print(
        json.dumps(
            dict(
                fixture="bench.HTML 640x384",
                first_request_includes_startup=True,
                ocr_candidates=bool(ocr_path),
                correct=sum(r["ok"] for r in rows),
                total=len(rows),
                rows=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument(
        "--ocr", help="Optional vision.swift executable for candidate labels"
    )
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error("A local SmolVLM model directory is required")
    if args.bench:
        import asyncio

        asyncio.run(benchmark(args.model_dir, args.ocr))
    elif args.ocr:
        predict = load(args.model_dir)
        with subprocess.Popen(
            [args.ocr], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as ocr:
            serve(predict, ocr)
    else:
        serve(load(args.model_dir))
