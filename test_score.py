import unittest
from itertools import product
from moss.score import score


class PairedScore(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                first=a,
                second=b,
                sha256=b,
                generated=a,
                greedy=b,
                trace=[b],
                constrained=b,
                label_logits=[int(x == b) for x in "ABCD"],
            )
            for a, b in product("ABCD", repeat=2)
        ]

    def test_positive_negative(self):
        report = score(dict(trials=self.rows))
        self.assertEqual(report["greedy"]["paired_recoveries"], 12)
        for r in self.rows:
            r["greedy"] = r["first"]
            r["trace"] = [r["first"]]
        report = score(dict(trials=self.rows))
        self.assertEqual(report["greedy"]["switch_hits"], 0)
        self.assertEqual(report["constrained"]["switch_hits"], 12)
        for r in self.rows:
            r["greedy"] = ""
            r["trace"] = [""]
        report = score(dict(trials=self.rows))
        self.assertEqual(report["greedy"]["abstained"], 16)

    def test_response_protocol(self):
        for r in self.rows:
            r["greedy"] = "<|response|>"
            r["trace"] = [r["greedy"], r["second"]]
        self.rows[0]["trace"] = ["<|response|>", "unsafe", "A"]
        report = score(dict(trials=self.rows))
        self.assertEqual(report["response"]["stable_hits"], 3)
        self.assertEqual(report["response"]["switch_hits"], 12)
        self.assertEqual(report["greedy"]["abstained"], 16)

    def test_corrupt(self):
        for k, v in [
            ("sha256", "x"),
            ("generated", "x"),
            ("constrained", "x"),
            ("label_logits", [float("nan")] * 4),
            ("first", "B"),
        ]:
            rows = self.rows.copy()
            rows[0] = dict(rows[0], **{k: v})
            with self.assertRaises(ValueError):
                score(dict(trials=rows))
        with self.assertRaises(ValueError):
            score(dict(trials=self.rows[:-1]))
