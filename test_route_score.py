import unittest
from itertools import product

from route_score import score


def trials():
    entries = {
        "stable": (["Travel", "Flights"], "Viewing Flights"),
        "stop": (["Travel"], "Travel"),
        "wrong": (["Travel"], "Restricted"),
        "replace": (["Travel", "Back", "Books", "History"], "Viewing History"),
    }
    for mode, policy in product(entries, ("step", "plan")):
        actions, final = entries[mode]
        n = len(actions) if policy == "step" else 1 + (mode == "replace")
        yield {
            "seed": 521,
            "model": "test",
            "policy": policy,
            "mode": mode,
            "actions": actions.copy(),
            "final": final,
            "correct": True,
            "events": ["sent"] * len(actions)
            + (["verified"] if len(actions) > 1 else []),
            "intervened": mode != "stable",
            "ms": n * 100,
            "requests": [
                {
                    "seq": i + 1,
                    "first_ms": 0,
                    "elapsed_ms": 90,
                    "state": "complete",
                    "status": 200,
                }
                for i in range(n)
            ],
        }


class RouteScore(unittest.TestCase):
    def reject(self, rows):
        with self.assertRaises(ValueError):
            score(rows, "test", 521, 1)

    def test_matched(self):
        result = score(reversed(list(trials())), "test", 521, 1)
        self.assertEqual(result["policies"]["step"]["replace"]["requests"], 4)
        paired = result["paired_plan_minus_step"]
        self.assertEqual(paired["stable"]["median_ms"], -100)
        self.assertEqual(
            paired["replace"]["pairs"], [{"seed": 521, "ms": -200, "requests": -2}]
        )

    def test_failed_trial_still_counted(self):
        rows = list(trials())
        rows[1].update(correct=False, events=["timeout"], ms=9000)
        rows[1]["requests"][0]["state"] = "cancelled"
        result = score(rows, "test", 521, 1)
        self.assertEqual(
            result["policies"]["plan"]["stable"],
            {"wins": 0, "median_ms": 9000, "requests": 1, "failed_seeds": [521]},
        )
        self.assertIsNone(result["paired_plan_minus_step"]["stable"]["median_ms"])

    def test_cross_run(self):
        for key, value in [("surface", "appkit"), ("tokens", 512)]:
            rows = list(trials())
            rows[1][key] = value
            self.reject(rows)

    def test_coverage(self):
        rows = list(trials())
        self.reject(rows[:-1])
        self.reject(rows + rows[:1])
        for field, bad in (
            ("model", "other"),
            ("seed", 521.0),
            ("policy", "replay"),
            ("ms", -1),
            ("correct", 1),
            ("events", ["verified", "sent"]),
        ):
            rows = list(trials())
            rows[0][field] = bad
            self.reject(rows)

    def test_no_false_credit(self):
        for index, key, value in (
            (2, "intervened", False),
            (4, "final", "Travel"),
            (5, "actions", ["Travel", "Flights"]),
            (7, "events", []),
        ):
            rows = list(trials())
            rows[index][key] = value
            self.reject(rows)

    def test_impossible_timings_and_relabeling(self):
        rows = list(trials())
        rows[0]["ms"] = 10
        self.reject(rows)
        rows = list(trials())
        rows[0]["policy"], rows[1]["policy"] = "plan", "step"
        self.reject(rows)

    def test_trace(self):
        for key, value in (
            ("state", "cancelled"),
            ("status", 403),
            ("first_ms", None),
            ("first_ms", 91),
            ("seq", 1),
            ("elapsed_ms", True),
        ):
            rows = list(trials())
            rows[-1]["requests"][-1][key] = value
            self.reject(rows)
        rows = list(trials())
        rows[1]["requests"].clear()
        self.reject(rows)
