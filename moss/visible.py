"""MiniWoB-only: handle overlapping rectangles and compare printed radio labels."""

import numpy as np
from scipy import ndimage, signal


def interior(boxes, i):
    l, t, r, b = boxes[i]
    mask = np.zeros((212, 162), bool)
    mask[t + 1 : b + 1, l + 1 : r + 1] = True
    for j, (a, c, d, e) in enumerate(boxes):
        if i != j:
            mask[c + 1 : e + 1, a + 1 : d + 1] = False
    x, y = (l + r) // 2, (t + b) // 2
    if mask[y + 1, x + 1]:
        return x, y
    dist = ndimage.distance_transform_edt(mask)
    if dist.max() < 2:
        return None
    v, u = np.unravel_index(dist.argmax(), mask.shape)
    return int(u - 1), int(v - 1)


def similarity(img, box):
    # The task renders a radio label in the same font as the instruction.
    _, top, right, bottom = box
    pixels = np.asarray(img.convert("L"), float)
    label = 255 - pixels[top:bottom, right + 1 :]
    yy, xx = np.nonzero(label > 70)
    if len(xx) < 5:
        return 0.0
    ink = label[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    query = 255 - pixels[:50]
    query = np.maximum(query - np.median(query), 0)
    dot = signal.correlate2d(query, ink, mode="valid")
    norm = signal.correlate2d(query**2, np.ones_like(ink), mode="valid")
    return float((dot / np.sqrt(1 + norm * np.sum(ink**2))).max())


def adjust(img, boxes, used, index, info):
    radio = [i for i, (l, t, r, b) in enumerate(boxes) if r - l <= 15]
    if radio:
        if used:
            # Submit only when a selected radio is visibly filled.
            selected = any(
                max(img.getpixel(((x + u) // 2, (y + v) // 2)))
                - min(img.getpixel(((x + u) // 2, (y + v) // 2)))
                > 60
                for x, y, u, v in used
                if u - x <= 15
            )
            submit = [
                i
                for i, w in enumerate(info["words"])
                if i not in radio and w.lower() == "submit"
            ]
            return submit[0] if selected and len(submit) == 1 else None
        scores = {i: similarity(img, boxes[i]) for i in radio}
        ranked = sorted(scores, key=scores.get, reverse=True)
        info["glyph_scores"] = [round(scores[i], 4) for i in radio]
        if (
            len(ranked) > 1
            and scores[ranked[0]] > 0.92
            and scores[ranked[0]] - scores[ranked[1]] > 0.025
        ):
            return ranked[0]
        return index if index in radio else None
    if len(boxes) == 2 and not used:
        (a, b, c, d), (e, f, g, h) = boxes
        if max(a, e) < min(c, g) and max(b, f) < min(d, h):
            # Closed-world heuristic: one exact readable distractor and a partially hidden option.
            words = info["words"]
            clean = [
                i
                for i, w in enumerate(words)
                if w.isalpha() and w.isupper() and len(w) >= 3
            ]
            if (
                len(clean) == 1
                and info["query"]
                and words[clean[0]] not in info["query"].split(",")[0]
            ):
                info["elimination"] = True
                return 1 - clean[0]
    return index
