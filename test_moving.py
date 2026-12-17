import json
import unittest
from pathlib import Path

from moss.moving_score import check


class Audit(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "results/mini-moving.jsonl"
        self.rows = [
            r
            for r in map(json.loads, path.read_text().splitlines())
            if r["seed"] == 300
        ]
        self.moved = next(r for r in self.rows if r["guard"] and r["move"])

    def test_moving(self):
        self.assertEqual(check(self.rows, 300, 1)["move=True,guard=True"]["n"], 3)

    def test_premature(self):
        self.moved["audit"]["events"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "before change"):
            check(self.rows, 300, 1)

    def test_stale(self):
        self.moved["trace"][0]["clicked"] = True
        with self.assertRaisesRegex(ValueError, "stale"):
            check(self.rows, 300, 1)

    def test_false_click(self):
        self.moved["audit"]["events"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "browser mismatch"):
            check(self.rows, 300, 1)
