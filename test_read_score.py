import unittest
from copy import deepcopy
from itertools import product

from moss.read_score import POLICIES, TASKS, check, latency


def step(action):
    return {
        "sha": "f" * 64,
        "boxes": [[0, 0, 1, 1], [10, 12, 160, 210]],
        "action": action,
        "ms": 999 if action is None else 12,
    }


def fixtures():
    for task, policy in product(TASKS, POLICIES):
        steps = [step(0)]
        if task in ("click-option", "click-button-sequence"):
            steps.append(step(1 if policy == "first" else 0))
        yield {
            "browser": "v1",
            "seed": 200,
            "policy": policy,
            "task": task,
            "steps": steps,
            "done": True,
            "raw": 1,
            "reward": 0.85,
            "success": True,
        }


class ReadScore(unittest.TestCase):
    def setUp(self):
        self.rows = list(fixtures())

    def reject(self, rows):
        with self.assertRaises(ValueError):
            check(rows, 200, 1)

    def test_complete_and_repeated_clicks(self):
        report = check(self.rows, 200, 1)
        self.assertEqual(report["successes"]["click-option"]["ocr"], 1)
        self.assertEqual(
            report["pooled"], {"actions": 24, "median_ms": 12, "p95_ms": 12}
        )
        self.assertEqual(latency(range(1, 21))["p95_ms"], 19)

    def test_pairing_and_coverage(self):
        self.reject(self.rows[:-1])
        self.reject(self.rows + self.rows[:1])
        for changes in ({"sha": "b" * 64}, {"boxes": [[1, 2, 3, 4]]}):
            rows = deepcopy(self.rows)
            rows[1]["steps"][0].update(changes)
            self.reject(rows)

    def test_bad_step(self):
        for changes in (
            {"ms": -1},
            {"ms": float("nan")},
            {"sha": "A" * 64},
            {"action": True},
            {"action": 2},
            {"action": -1},
            {"boxes": [[0, 1, 161, 210]]},
            {"action": 1},
        ):
            rows = deepcopy(self.rows)
            rows[0]["steps"][0].update(changes)
            self.reject(rows)

    def test_rewards(self):
        for changes in (
            {"done": False},
            {"raw": True},
            {"reward": None},
            {"success": False},
            {"raw": -1, "reward": -1},
            {"browser": "v2"},
        ):
            rows = deepcopy(self.rows)
            rows[1].update(changes)
            self.reject(rows)

    def test_steps(self):
        for i in (6, 15):
            rows = deepcopy(self.rows)
            rows[i]["steps"].pop()
            self.reject(rows)
        self.rows[7]["steps"].append(step(1))
        self.reject(self.rows)

    def test_abstentions(self):
        row = self.rows[0]
        row.update(
            steps=[step(0), step(1), step(None)],
            done=False,
            raw=None,
            reward=None,
            success=False,
        )
        report = check(self.rows, 200, 1)
        self.assertEqual(report["latency"]["first"]["actions"], 9)
        self.assertEqual(report["successes"]["click-test"]["first"], 0)
        row["steps"][-1]["action"] = 0
        self.reject(self.rows)
