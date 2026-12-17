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


def similarity(img, box, bounded=False):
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
    if bounded:
        # Limit similarity to the complete second word in the first line.
        rows = np.flatnonzero((query > 45).any(1))
        if not len(rows):
            return 0.0
        first = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)[0]
        line = query[first[0] : first[-1] + 1]
        cols = np.flatnonzero((line > 45).any(0))
        terms = np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1)
        if len(terms) < 3:
            return 0.0
        term = line[:, terms[1][0] : terms[1][-1] + 1]
        if abs(term.shape[1] - ink.shape[1]) > 2:
            return 0.0
        query = np.pad(term, ((5, 5), (3, 3)))
        if query.shape[0] < ink.shape[0]:
            return 0.0
    dot = signal.correlate2d(query, ink, mode="valid")
    norm = signal.correlate2d(query**2, np.ones_like(ink), mode="valid")
    return float((dot / np.sqrt(1 + norm * np.sum(ink**2))).max())


def adjust(img, boxes, used, index, info, bounded=False):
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
        # An unrelated short label can correlate strongly with part of the
        # instruction. Never replace a unique full transcription with it.
        import re

        query = re.fullmatch(r"Select (\S+) and click Submit[.]?", info["query"], re.I)
        if not query:
            return None
        name = query[1].casefold()
        exact = [i for i in radio if info["words"][i].casefold() == name]
        if exact:
            return exact[0] if len(exact) == 1 else None
        scores = {i: similarity(img, boxes[i], bounded) for i in radio}
        ranked = sorted(scores, key=scores.get, reverse=True)
        info["glyph_scores"] = [round(scores[i], 4) for i in radio]
        if (
            len(ranked) > 1
            and scores[ranked[0]] > (0.82 if bounded else 0.92)
            and scores[ranked[0]] - scores[ranked[1]] > (0.06 if bounded else 0.025)
        ):
            return ranked[0] if ranked[0] == index else None
        return None
    return index
