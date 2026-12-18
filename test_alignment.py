import unittest
from pathlib import Path
import json
from alignment import phase, square, savings


class AlignmentTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(phase(), [0, 7] + [8] * 29 + [7])

    def test_pairs(self):
        data = json.loads(
            (Path(__file__).parent / "results/alignment.json").read_text()
        )
        cases = data["cases"]
        self.assertEqual(len({(r["i"], r["condition"]) for r in cases}), 48)
        for r in cases:
            tag = r["condition"]
            truth, images = square(r["i"], int(tag.startswith("shift")))
            self.assertEqual(truth, r["truth"])
            self.assertEqual(
                savings(images, 0 if tag.endswith("off") else 0.05), 695 - r["tokens"]
            )
        for tag, row in data["summary"].items():
            self.assertEqual(
                row["correct"],
                sum(r["truth"] == r["answer"] for r in cases if r["condition"] == tag),
            )
