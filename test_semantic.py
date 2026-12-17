import json, unittest
from unittest.mock import patch
from intent_review import Reviewer
from semantic_score import audit, read, ROOT


class IntentTest(unittest.TestCase):
    def test_only_exact_pair(self):
        r = Reviewer("test")
        for text, finish, expected in [
            ("Rail", "stop", "Rail"),
            ("Rail in Travel", "stop", "Rail"),
            ("Rail in Music", "stop", None),
            ("Tracks in Music please", "stop", None),
            ("Rail", "length", None),
            ("NONE", "stop", None),
        ]:
            with patch(
                "intent_review.ask",
                return_value=(text, dict(ms=3, status=200, finish=finish)),
            ):
                self.assertEqual(r.inspect("goal")["choice"], expected)

    def test_log(self):
        cases = json.loads((ROOT / "semantic_second.json").read_text())
        local = json.loads((ROOT / "results/semantic-second.json").read_text())["rows"]
        reviews = read("review")
        browser = read("browser")
        replay = read("replay")

        def check():
            return audit(cases, browser, local, reviews, replay)

        stats = check()
        self.assertEqual(stats["alone"]["false_click"], 10)
        self.assertEqual(stats["review"]["correct"], 54)
        self.assertEqual(stats["review"]["false_click"], 1)
        i = next(i for i, v in enumerate(replay) if v["actions"])
        for d, k, value in [
            (reviews[i], "choice", None),
            (replay[i], "image", "0" * 64),
            (replay[i], "actions", []),
            (browser[i], "i", -1),
        ]:
            original = d[k]
            d[k] = value
            with self.assertRaises(ValueError):
                check()
            d[k] = original
        replay.pop()
        with self.assertRaises(ValueError):
            check()
