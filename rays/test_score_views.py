"""Ensure record-level inconsistencies cannot pass the comparison gate."""

from pathlib import Path
import unittest
import json
from score_views import audit


class TestPaired(unittest.TestCase):
    def load(self):
        return json.loads((Path(__file__).parent / "pinpair.json").read_text())

    def test_order_and_coverage(self):
        rows = self.load()
        self.assertEqual(len(audit(rows, False)), 6)
        for bad in [rows[1:], rows[::-1], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                audit(bad, False)
        with self.assertRaises(ValueError):
            audit(rows, True)

    def test_tampering(self):
        for k, v in (
            ("failed_pixels", 0),
            ("hits", 100),
            ("multiple", 0),
            ("allowed_failed_pixels", 830),
            ("tested", 10),
            ("ok", False),
            ("direction_max_error", float("nan")),
        ):
            rows = self.load()
            rows[0]["stages"][0]["conditions"]["right"]["oracle"][k] = v
            with self.assertRaises(ValueError):
                audit(rows, False)
        for k, v in (
            ("median_s", 0),
            ("repeat_ok", False),
            ("timed_s", [0.0, 1.0, 2.0]),
            ("sha256", ""),
        ):
            rows = self.load()
            rows[0]["stages"][0]["conditions"]["right"][k] = v
            with self.assertRaises(ValueError):
                audit(rows, False)

    def test_layout_preserves_all_outputs(self):
        def digests(name):
            rows = json.loads((Path(__file__).parent / name).read_text())
            return {
                (r["trial"], k): v["sha256"]
                for r in rows
                for k, v in r["stages"][0]["conditions"].items()
            }

        first = digests("edgepair.json")
        self.assertEqual(len(first), 12)
        self.assertEqual(first, digests("tilepair.json"))
        self.assertEqual(first, digests("mix4k.json"))

    def test_scaled_threshold(self):
        from score_views import RUNS
        from cutoff import cutoff
        from ray_sweep import Case

        before, after = [
            audit(
                json.loads((Path(__file__).parent / (name + ".json")).read_text()),
                *RUNS[name],
            )
            for name in ("pin8k", "rel8k")
        ]
        excluded = cutoff(Case("8k", 7680, 4320, 4096, 1), (0.639, -0.417))
        self.assertEqual(list(excluded), [1214])
        self.assertEqual(excluded[1214]["count"], 3073)
        self.assertEqual(before["high"][1]["miss"] - after["high"][1]["miss"], 3073)

    def test_focus_records(self):
        from score_views import RUNS

        rows = json.loads((Path(__file__).parent / "focus8k.json").read_text())
        result = audit(rows, *RUNS["focus8k"])
        self.assertEqual(
            [result[k][1]["errors"] for k in ("high", "low", "edge")], [0, 0, 20]
        )
        self.assertEqual(result["low"][0]["residual"], 6311)
        self.assertFalse(rows[1]["ok"])
        rows[0]["camera_sha256"] = rows[1]["camera_sha256"]
        with self.assertRaises(ValueError):
            audit(rows, *RUNS["focus8k"])
