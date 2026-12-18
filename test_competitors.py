import unittest
from pathlib import Path
import json
import numpy as np
from competitors import predict, Comparison


class ComparisonTests(unittest.TestCase):
    def test_scroll_no_wrap(self):
        a = np.random.default_rng(9).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        for axis, key in enumerate(("vertical", "horizontal")):
            for shift in (-32, 32):
                p = predict([a, np.roll(a, shift, axis)], 0.05)
                self.assertEqual(p["same"], 0)
                self.assertEqual(p[key], 66)
                self.assertEqual(p["cross"], 66)

    def test_pair_retry(self):
        a = np.zeros((96, 96, 3), dtype=np.uint8)
        b = 255 - a
        p = predict([a, b, b], 0.05)
        self.assertEqual(p["fixed_pairs"], 0)
        self.assertEqual(p["same"], 8)

    def test_control(self):
        c = Comparison()
        a = np.zeros((17, 15, 3), dtype=np.uint8)
        for i, (images, t) in enumerate(
            [([a, 255 - a], 0), ([a, 255 - a], 0), ([255 - a, a], 0), ([a, 255 - a], 1)]
        ):
            item = dict(type="video_read_call", compression=i, start_seconds=t)
            c.record(i, dict(input=[item]), images)
            self.assertEqual(item["compression"], i)
        self.assertEqual(c.inputs[0], c.inputs[1])
        self.assertNotEqual(c.inputs[0], c.inputs[2])
        self.assertNotEqual(c.inputs[0], c.inputs[3])

    def test_report(self):
        results = Path(__file__).parent / "results"
        rows = json.loads((results / "competitors.json").read_text())["cases"]
        original = json.loads((results / "extended.json").read_text())["cases"]
        self.assertEqual(
            [(r["label"], r["observed"], r["predictions"]["same"]) for r in rows],
            [(r["label"], r["observed"], r["observed"]) for r in original],
        )
        strict = [r for r in rows if r["matched_except_compression"]]
        self.assertEqual(len(strict), 142)
        self.assertEqual(len({r["sequence"] for r in strict}), 65)
        self.assertEqual(
            sum(r["predictions"]["vertical"] != r["observed"] for r in strict), 13
        )
