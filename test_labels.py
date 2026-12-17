from copy import deepcopy
from pathlib import Path
import unittest
import json

from label_score import check
from moss.read import point
from moss.visible import adjust
from PIL import Image


class Guard(unittest.TestCase):
    def test_named_target(self):
        for query in ["Click button ONE.", "Click button ONE, then click button TWO."]:
            self.assertIsNone(point(query, ["TWO"], [None], [0], None))
            self.assertIsNone(point(query, ["One", "ONE"], [None, None], [0, 1], None))
        self.assertIsNone(point("Click Archive.", ["Archives"], [None], [0], None))
        self.assertEqual(
            point("Click the button.", ["Click Me!"], [None], [0], None), 0
        )
        self.assertEqual(
            point(
                "Click button ONE, then click button TWO.",
                ["TWO"],
                [None],
                [0],
                None,
                completed=1,
            ),
            0,
        )

    def test_exact_label(self):
        info = dict(
            query="Select a2SPGK and click Submit.", words=["bi", "a2SPGK", "Submit"]
        )
        boxes = [(10, 60, 23, 73), (10, 80, 23, 93), (4, 100, 85, 130)]
        img = Image.new("RGB", (160, 210), "white")
        self.assertEqual(adjust(img, boxes, set(), 1, info), 1)
        info["words"][0] = "a2SPGK"
        self.assertIsNone(adjust(img, boxes, set(), 1, info))

    def test_audit(self):
        path = Path(__file__).parent / "results/labels-portable.jsonl"
        rows = [
            r
            for r in map(json.loads, path.read_text().splitlines())
            if r["seed"] == 413
        ]
        check(rows, 413, 1)
        for key, value in [("correct", False), ("target", "Wrong"), ("actions", [])]:
            altered = deepcopy(rows)
            next(x for x in altered if x["mode"] == "unique")[key] = value
            with self.assertRaises(ValueError):
                check(altered, 413, 1)
