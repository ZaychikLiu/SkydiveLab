"""Independent differential replay of Purshow/astra-video-probe PNG fixtures."""

from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import zipfile
from functools import lru_cache

import numpy as np
from PIL import Image


def tiles(rgb):
    h, w, _ = rgb.shape
    pad = np.pad(rgb, [(0, -h % 32), (0, -w % 32), (0, 0)])
    return pad.reshape((h + 31) // 32, 32, -1, 32, 3).swapaxes(1, 2)


def distances(a, b):
    # Population moments per tile/channel, computed in float64.
    x, y = (tiles(im).astype(float) for im in (a, b))
    axes = (2, 3)
    u, v = (im.mean(axes, keepdims=True) for im in (x, y))
    x -= u
    y -= v
    luma = 1 - (u - v) ** 2 / (u * u + v * v + 2.55**2)
    structure = 1 - ((x - y) ** 2).sum(axes) / (
        (x * x + y * y).sum(axes) + 1024 * 7.65**2
    )
    return 1 - (luma[:, :, 0, 0] * structure).mean(-1)


def savings(images, q, fixed=False, corners=True):
    if q <= 0:
        return 0
    i = total = 0
    while i + 1 < len(images):
        a, b = images[i : i + 2]
        gain = 0
        if a.shape == b.shape:
            keep = distances(a, b).ravel() > q
            if corners:
                keep[[0, -1]] = True
            gain = keep.size * 6 // 5 - int(keep.sum()) * 6 // 5
        total += gain
        i += 2 if fixed or gain else 1
    return total


def audit(archive):
    root = "astra-reproduce/retest/"
    with zipfile.ZipFile(archive) as z:

        def read(name):
            return z.read(root + name)

        def table(name):
            return csv.DictReader(io.StringIO(read(name).decode("utf-8-sig")))

        @lru_cache(32)
        def frame(name):
            data = (
                Path(archive).resolve().parents[1]
                / "assets"
                / "frames"
                / Path(name).name
            ).read_bytes()
            if hashlib.sha256(data).hexdigest()[:14] + ".png" != name:
                raise ValueError(name)
            return np.array(Image.open(io.BytesIO(data)).convert("RGB"))

        obs = {
            r["label"]: r
            for r in table("data/observations.csv")
            if r["status"] == "200"
        }
        index = {r["request_sha256"]: r for r in table("meta/manifest.csv")}
        held = {r["label"] + "_on" for r in json.loads(read("meta/heldout.json"))}
        out = []
        missing = []
        for test in table("data/checks.csv"):
            label = test["label"]
            if obs[label]["request_sha256"] not in index:
                missing.append(label)
                continue
            row = index[obs[label]["request_sha256"]]
            if row["request_sha256"] != obs[label]["request_sha256"]:
                raise ValueError(label)
            images = [
                frame(row[k]) for k in (f"png_{i}" for i in range(1, 11)) if row[k]
            ]
            if len(images) != int(obs[label]["n"]):
                raise ValueError(label)
            baseline = int(obs[test["baseline"]]["input_tokens"])
            actual = int(obs[label]["input_tokens"])
            q = float(test["q"])
            errors = {
                key: baseline - actual - savings(images, q, **flags)
                for key, flags in [
                    ("greedy", {}),
                    ("fixed", dict(fixed=True)),
                    ("unprotected", dict(corners=False)),
                ]
            }
            out.append(
                dict(
                    label=label,
                    heldout=label in held,
                    baseline=baseline,
                    actual=actual,
                    **errors,
                )
            )
    return dict(checked=len(out), missing=missing, cases=out)


if __name__ == "__main__":
    report = audit(sys.argv[1])
    print(json.dumps(report, indent=2))
    if any(r["greedy"] for r in report["cases"]) or report["checked"] == 0:
        sys.exit(1)
