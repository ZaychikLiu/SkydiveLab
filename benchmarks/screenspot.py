"""Standalone ScreenSpot-v2 single-click baseline. See README.md for protocol.

python3 -B benchmarks/screenspot.py --cache /tmp/skydive-siglip --per-group 8
Keep tpu_model.py in the parent directory or alongside this script.
"""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, __version__ as pillow_version

DATASET = "OS-Copilot/ScreenSpot-v2"
REVISION = "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"
ARCHIVE = "screenspotv2_image.zip"
SHA = {
    "screenspot_desktop_v2.json": "96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4",
    "screenspot_mobile_v2.json": "fdd1595b64179e31407eed5929fa12e80adc6ba2ee372a3802d36da379ea1825",
    "screenspot_web_v2.json": "3e89e245d69f56a8e8f430917dc02f95b6fc36f8c8f2836c2cafe4dad10e823d",
    ARCHIVE: "750555b8b06e3898634c610cd904600feb7ec7ca530e625a00c1416a73d829ee",
}
DOMAINS = {"desktop": 334, "mobile": 501, "web": 437}
GRID = 16
TEXT_BATCH = 8


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verified(root, name):
    path = root / name
    digest = hashlib.sha256()
    if not path.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            partial = Path(tmp.name)
            try:
                with urllib.request.urlopen(url, timeout=180) as src:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        tmp.write(chunk)
                        digest.update(chunk)
                if digest.hexdigest() != SHA[name]:
                    raise ValueError(f"Invalid download for {name}")
                tmp.close()
                partial.replace(path)
                return path
            finally:
                partial.unlink(missing_ok=True)
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA[name]:
        raise ValueError(f"Invalid SHA-256 for {path}")
    return path


def select(root, per_group, seed):
    groups = defaultdict(list)
    for domain, size in DOMAINS.items():
        rows = json.loads(verified(root, f"screenspot_{domain}_v2.json").read_bytes())
        if len(rows) != size:
            raise ValueError(f"Incomplete annotations for {domain}")
        for idx, row in enumerate(rows):
            kind = row["data_type"]
            if kind not in {"icon", "text"} or min(row["bbox"][2:]) <= 0:
                raise ValueError(f"Bad annotation {domain}:{idx}")
            groups[f"{domain}/{kind}"].append(dict(
                uid=f"{domain}:{idx}", group=f"{domain}/{kind}", **row))
    if per_group < 0 or per_group > min(map(len, groups.values())):
        raise ValueError("Use 0 for all cases or 1..140 per group")
    chosen = []
    for group in sorted(groups):
        ordered = sorted(groups[group], key=lambda row: sha256(f"{seed}/{row['uid']}".encode()))
        chosen.extend(ordered[:per_group or None])
    return chosen


def pixels(z, filename):
    # Some .png entries in the verified archive are actually JPEGs.
    with Image.open(io.BytesIO(z.read("screenspotv2_image/" + filename))) as im:
        return im.convert("RGB")


def centers(size):
    w, h = size
    return [((2 * i + 1) * w // (2 * GRID), (2 * j + 1) * h // (2 * GRID))
            for j in range(GRID) for i in range(GRID)]


def crops(image):
    w, h = image.size
    side = min(w, h, round(1.6 * max(w, h) / GRID))
    batch = np.empty((GRID ** 2, 224, 224, 3), dtype=np.uint8)
    for i, (x, y) in enumerate(centers(image.size)):
        left = max(0, min(x - side // 2, w - side))
        top = max(0, min(y - side // 2, h - side))
        rect = (left, top, left + side, top + side)
        batch[i] = image.resize((224, 224), Image.Resampling.BICUBIC, box=rect)
    return batch


def predictor(cache):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from tokenizers import Tokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import tpu_model as siglip

    devices = jax.local_devices(backend="tpu")[:4]
    if len(devices) not in (1, 2, 4):
        raise RuntimeError("Expected 1, 2, or 4 local TPU devices")
    jax.config.update("jax_default_matmul_precision", "highest")
    tokenizer = Tokenizer.from_file(siglip.fetch(cache, "tokenizer.json"))
    tokenizer.enable_padding(length=64, pad_id=1, pad_token="</s>")
    tokenizer.enable_truncation(max_length=64)
    mesh = Mesh(np.asarray(devices), ("chips",))
    replicated = NamedSharding(mesh, PartitionSpec())
    sharded = NamedSharding(mesh, PartitionSpec("chips", None, None, None))
    weights = jax.device_put(siglip.parameters(siglip.fetch(cache, "model.safetensors")), replicated)
    run = jax.jit(siglip.logits, out_shardings=replicated)

    def predict(image, instructions):
        # No bounding boxes, file IDs, DOM, element types or other labels here.
        batch = jax.device_put(crops(image), sharded)
        answers = []
        for offset in range(0, len(instructions), TEXT_BATCH - 1):
            prompts = [s.strip().lower() for s in instructions[offset:offset + TEXT_BATCH - 1]]
            prompts += ["a user interface element"] * (TEXT_BATCH - len(prompts))
            ids = np.asarray([e.ids for e in tokenizer.encode_batch(prompts)], dtype=np.int32)
            scores = np.asarray(run(weights, batch, jax.device_put(ids, replicated)))
            if scores.shape != (TEXT_BATCH, GRID ** 2) or not np.isfinite(scores).all():
                raise ValueError("Invalid model scores")
            count = min(TEXT_BATCH - 1, len(instructions) - offset)
            answers.extend((int(row.argmax()), int(scores[-1].argmax())) for row in scores[:count])
        return answers

    metadata = dict(model=siglip.MODEL, model_revision=siglip.REV, backend=devices[0].platform,
                    device=devices[0].device_kind, devices=len(devices), jax=jax.__version__)
    return predict, metadata


def score(row, size, indices):
    x, y, w, h = row["bbox"]  # Original screenshot pixels, xywh.
    points = centers(size)
    inside = lambda p: x <= p[0] <= x + w and y <= p[1] <= y + h
    mask = [inside(p) for p in points]
    model, generic = indices
    return dict(id=row["uid"], group=row["group"], xy=points[model],
                hit=mask[model], generic_hit=mask[generic], grid_covered=any(mask),
                center_hit=inside((size[0] // 2, size[1] // 2)),
                random_grid_expected=sum(mask) / len(mask))


def summarize(rows):
    n = len(rows)
    return dict(n=n, accuracy=sum(r["hit"] for r in rows) / n,
                **{k: sum(r[k] for r in rows) for k in (
                    "hit", "generic_hit", "center_hit", "grid_covered", "random_grid_expected")})


def evaluate(z, selected, predict):
    by_image = defaultdict(list)
    for row in selected:
        by_image[row["img_filename"]].append(row)
    results = []
    for filename, rows in by_image.items():
        image = pixels(z, filename)
        indices = predict(image, [r["instruction"] for r in rows])
        if len(indices) != len(rows):
            raise ValueError("Lost model outputs")
        results.extend(score(row, image.size, pair) for row, pair in zip(rows, indices))
    if len(results) != len(selected) or len({r["id"] for r in results}) != len(selected):
        raise ValueError("Incomplete evaluation")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/skydive-siglip"))
    parser.add_argument("--per-group", type=int, default=8, help="Rows per stratum, 0 for all 1272")
    parser.add_argument("--seed", type=int, default=1218)
    parser.add_argument("--data-only", action="store_true", help="Decode images without inference")
    args = parser.parse_args()
    root = args.cache / "screenspot-v2"
    root.mkdir(exist_ok=True, parents=True)
    selected = select(root, args.per_group, args.seed)
    names = sorted({r["img_filename"] for r in selected})
    report = dict(dataset=DATASET, dataset_revision=REVISION, seed=args.seed,
                  per_group=args.per_group, full_dataset=not args.per_group,
                  selected=len(selected), unique_images=len(names), pillow=pillow_version)
    with zipfile.ZipFile(verified(root, ARCHIVE)) as z:
        if args.data_only:
            for name in names:
                pixels(z, name)
            print(json.dumps(dict(report, data_only=True)))
            return
        predict, metadata = predictor(args.cache)
        started = time.monotonic()
        rows = evaluate(z, selected, predict)
        report.update(metadata, grid=GRID, elapsed_s=round(time.monotonic() - started, 3),
                      overall=summarize(rows),
                      groups={g: summarize([r for r in rows if r["group"] == g])
                              for g in sorted({r["group"] for r in rows})},
                      rows=rows)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
