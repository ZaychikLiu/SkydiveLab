"""Post-process frozen clicks from SigLIP using only local image gradients."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import zipfile

import numpy as np
from screenspot import ARCHIVE, GRID, pixels, select, verified


def refine(image, point):
    w, h = image.size
    px, py = point
    sx, sy = max(3, w / GRID * 0.46), max(3, h / GRID * 0.46)
    x0, y0 = max(0, int(px - 2 * sx)), max(0, int(py - 2 * sy))
    crop = image.crop(
        (x0, y0, min(w, int(px + 2 * sx + 1)), min(h, int(py + 2 * sy + 1)))
    )
    a = np.asarray(crop.convert("L"), dtype=np.float32)
    dy, dx = np.gradient(a)
    weight = np.clip(np.hypot(dx, dy) - 8, 0, 64)
    y, x = np.indices(a.shape)
    x += x0
    y += y0
    # Disfavor long straight separators. Keep intersections and glyphs.
    weight *= np.minimum(1, 0.45 / (0.01 + (weight > 0).mean(0)[None, :]))
    weight *= np.minimum(1, 0.45 / (0.01 + (weight > 0).mean(1)[:, None]))
    u, v = px, py
    for factor in (1, 0.72, 0.5):
        cost = ((x - u) / sx) ** 2 + ((y - v) / sy) ** 2
        mass = weight * np.exp(-cost / (2 * factor**2))
        if mass.sum() < 64:
            break
        u = float((mass * x).sum() / mass.sum())
        v = float((mass * y).sum() / mass.sum())
    return [round(u), round(v)]


def main(args):
    root = args.cache
    root.mkdir(parents=True, exist_ok=True)
    points = {
        r["id"]: r["xy"] for r in json.loads(args.predictions.read_text())["rows"]
    }
    rows = select(root, 0, 1218)
    assert set(points) == {r["uid"] for r in rows} and len(points) == 1272
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["img_filename"]].append(r)
    scores = defaultdict(lambda: dict(n=0, before=0, after=0, gained=0, lost=0))
    with zipfile.ZipFile(verified(root, ARCHIVE)) as z:
        for filename, subset in by_image.items():
            im = pixels(z, filename)
            for r in subset:
                before = points[r["uid"]]
                after = refine(im, before)
                x, y, w, h = r["bbox"]

                def hit(p):
                    return x <= p[0] <= x + w and y <= p[1] <= y + h

                a, b = hit(before), hit(after)
                for key in ("all", r["group"]):
                    s = scores[key]
                    s["n"] += 1
                    s["before"] += a
                    s["after"] += b
                    s["gained"] += b and not a
                    s["lost"] += a and not b
    print(json.dumps(scores))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--predictions", type=Path, default=Path("results/screenspot-full.json")
    )
    main(p.parse_args())
