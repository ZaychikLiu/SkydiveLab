#!/usr/bin/env python3
"""Portable English OCR worker. Set TESSDATA_PREFIX to a directory with eng.traineddata."""

import base64
import io
import json
import os
import sys
import numpy as np
from PIL import Image, ImageFilter


def prepare(image):
    from scipy import ndimage

    grey = image.convert("L")
    ink = np.asarray(grey, dtype=np.int16)
    light = np.asarray(grey.filter(ImageFilter.BoxBlur(22))) > 142
    contrast = np.where(light, 255 - ink, ink)
    strength = np.clip((contrast - 80) * 2, 0, 255).astype("uint8")
    labels, _ = ndimage.label(strength > 0, np.ones((3, 3)))
    for i, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        if x.stop - x.start >= 70 and y.stop - y.start >= 30:
            component = labels[y, x] == i
            if component.mean() < 0.25:
                strength[y, x][component] = 0
    return Image.fromarray(255 - strength)


def lines(api, image):
    from tesserocr import RIL, iterate_level

    image = prepare(image)
    canvas = image.convert("RGB").resize((2 * image.width, 2 * image.height))
    api.SetImage(canvas)
    api.Recognize()
    result = []
    cursor = api.GetIterator()
    if not cursor:
        return result
    level = RIL.TEXTLINE
    for row in iterate_level(cursor, level):
        if row.Empty(level):
            continue
        text = row.GetUTF8Text(level).strip()
        if text:
            l, t, r, b = row.BoundingBox(level)
            result.append(
                dict(
                    text=text,
                    x=l / canvas.width,
                    y=t / canvas.height,
                    w=(r - l) / canvas.width,
                    h=(b - t) / canvas.height,
                )
            )
    return result


def main():
    from tesserocr import PSM, PyTessBaseAPI

    with PyTessBaseAPI(
        path=os.environ.get("TESSDATA_PREFIX", "tessdata"),
        lang="eng",
        psm=PSM.SPARSE_TEXT,
    ) as api:
        api.SetVariable("classify_enable_learning", "0")
        for line in sys.stdin.buffer:
            try:
                with Image.open(
                    io.BytesIO(base64.b64decode(line.strip(), validate=True))
                ) as image:
                    result = lines(api, image)
            except (ValueError, RuntimeError, OSError):
                print("OCR failed on one frame", file=sys.stderr)
                result = []
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
