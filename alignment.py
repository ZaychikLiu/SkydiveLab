"""Audit Niu's public quadrant task against the underlying frames and raw answers."""

import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
from PIL import Image
from extended import PIN
from probe import savings, distances


def square(i, offset):
    quadrant = ("BR", "TL", "BL", "TR")[i % 4]
    dy, dx = ((0, 32), (32, 0), (32, 32))[i // 4]
    y = 128 * (quadrant[0] == "B") + dy + offset
    x = 128 * (quadrant[1] == "R") + dx + offset
    a = np.full((256, 256, 3), 96, np.uint8)
    b = a.copy()
    b[y : y + 64, x : x + 64] += 36
    return quadrant, [a, b]


def audit(root):
    archive = root / "downloads/astra-reproduce.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PIN:
        raise ValueError("unrecognized archive")
    with zipfile.ZipFile(archive) as z:
        raw = {
            (r["request_sha256"], r["label"]): r
            for r in map(
                json.loads, z.read("astra-reproduce/data/usage.jsonl").splitlines()
            )
            if r.get("status") == 200
        }
    rows = {}
    with (root / "downloads/frame-manifest.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            match = re.fullmatch(
                r"edge_(\d+)_(..)_(aligned|off|shift|shiftoff)(?:_retry)?", r["label"]
            )
            if not match:
                continue
            i, quad, tag = match.groups()
            i = int(i)
            truth, frames = square(i, int(tag.startswith("shift")))
            data = raw[r["request_sha256"], r["label"]]
            q = 0 if tag.endswith("off") else 0.05
            if (
                data["label"] != r["label"]
                or truth != quad
                or data["params"]["compression"] != q
                or data["n"] != 2
                or (i, tag) in rows
            ):
                raise ValueError(r["label"])
            for key, image in zip(("png_1", "png_2"), frames):
                name = Path(r[key]).name
                path = root / "assets/frames" / name
                if hashlib.sha256(path.read_bytes()).hexdigest()[:14] + ".png" != name:
                    raise ValueError(name)
                with Image.open(path) as png:
                    np.testing.assert_array_equal(np.asarray(png.convert("RGB")), image)
            rows[i, tag] = dict(
                i=i,
                truth=truth,
                condition=tag,
                answer=data["answer"],
                tokens=data["usage"]["input_tokens"],
                predicted_saving=savings(frames, q),
                model=data["model"],
                prompt=data["prompt"],
            )
    if len(rows) != 48 or len({(r["model"], r["prompt"]) for r in rows.values()}) != 1:
        raise ValueError("incomplete or mixed protocol")
    summary = {}
    for tag in ("off", "aligned", "shiftoff", "shift"):
        group = [rows[i, tag] for i in range(12)]
        for r in group:
            base = "shiftoff" if tag.startswith("shift") else "off"
            if r["tokens"] + r["predicted_saving"] != rows[r["i"], base]["tokens"]:
                raise ValueError(tag)
            del r["prompt"]
        summary[tag] = dict(
            correct=sum(r["truth"] == r["answer"] for r in group),
            none=sum(r["answer"] == "NONE" for r in group),
            tokens=sorted(set(r["tokens"] for r in group)),
        )
    return dict(archive=PIN, summary=summary, cases=[rows[k] for k in sorted(rows)])


def phase():
    out = []
    for offset in range(32):
        _, frames = square(1, offset)
        d = distances(*frames)
        d[0, 0] = d[-1, -1] = 0
        out.append(int((d > 0.05).sum()))
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            dict(audit(Path(sys.argv[1])), offline_changed_tiles=phase()), indent=2
        )
    )
