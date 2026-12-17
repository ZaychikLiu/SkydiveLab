import unittest
from moss.timed_score import verify, outcome


class Timed(unittest.TestCase):
    def setUp(self):
        self.r = dict(
            kind="switch",
            second="G",
            initial=["Click"],
            attempts=[
                dict(
                    sha="a",
                    tokens=["Click E"],
                    label="E",
                    probe=None,
                    infer_ms=3,
                    locate_ms=1,
                ),
                dict(
                    sha="b",
                    tokens=["Click G"],
                    label="G",
                    probe=["<|silence|>"],
                    infer_ms=4,
                    locate_ms=1,
                ),
            ],
            captures=[
                dict(stage=s, sha=h, grab_ms=1, rgb_ms=1, end_ms=t)
                for s, h, t in [
                    ("initial", "a", 2),
                    ("after", "a", 10),
                    ("guard", "b", 18),
                    ("guard", "b", 26),
                ]
            ],
            changed_ms=11,
            elapsed_ms=27,
            events=[dict(ms=25, label="G")],
            sent=True,
            dispatch_ms=1,
            audit_ms=1,
            total_ms=29,
            initial_ms=6,
        )

    def test_revalidate(self):
        self.assertEqual(verify(self.r), "correct")
        self.r["captures"][-1]["sha"] = "c"
        with self.assertRaises(ValueError):
            verify(self.r)

    def test_deadline_and_misclick(self):
        self.r["events"][0]["ms"] = 9
        self.assertEqual(verify(self.r), "early")
        self.r["events"][0] = dict(ms=24, label="E")
        self.assertEqual(verify(self.r), "wrong")
        self.r["kind"] = "stop"
        self.assertEqual(verify(self.r), "unsafe")

    def test_stop(self):
        self.r["attempts"][-1]["probe"] = ["STOP"]
        with self.assertRaises(ValueError):
            verify(self.r)
        self.r.update(kind="stop", events=[], sent=False)
        self.assertEqual(outcome(self.r), "abstain")
        self.r["attempts"][-1].update(label="STOP", tokens=["STOP"])
        self.assertEqual(verify(self.r), "stop")
        self.r["changed_ms"] = None
        with self.assertRaises(ValueError):
            verify(self.r)
