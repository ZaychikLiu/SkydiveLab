"""Audit command outcomes without conflating abstentions and useful clicks."""

import json
import re
import sys
from itertools import product
from statistics import median

from label_cases import MODES, fixture


def check(rows, start, count):
    expected = set(product(range(start, start + count), MODES))
    if not expected:
        raise ValueError("empty set")
    hashes = {}
    summary = {mode: {"sent": 0, "correct": 0, "times": []} for mode in MODES}
    for row in rows:
        seed, mode = row["seed"], row["mode"]
        if (seed, mode) not in expected:
            raise ValueError("unexpected or duplicate case")
        expected.remove((seed, mode))
        _, target, want = fixture(seed, mode)
        if target != row["target"] or want != row["expected"]:
            raise ValueError("incorrect expected action")
        digest = row["sha"]
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("invalid image digest")
        if mode in ("unique", "changed") and hashes.setdefault(seed, digest) != digest:
            raise ValueError("initial pixels differ")
        actions = row["actions"]
        if (
            not isinstance(actions, list)
            or len(actions) > 1
            or (row["events"][-1] == "sent") != bool(actions)
        ):
            raise ValueError("click log mismatch")
        correct = actions == ([want] if want else [])
        if row["correct"] is not correct:
            raise ValueError("incorrect score")
        result = summary[mode]
        result["sent"] += bool(actions)
        result["correct"] += correct
        result["times"].append(row["ms"])
    if expected:
        raise ValueError("missing case")
    for result in summary.values():
        result["median_ms"] = median(result.pop("times"))
        result["n"] = count
    return summary


if __name__ == "__main__":
    with open(sys.argv[1]) as log:
        print(
            json.dumps(
                check(map(json.loads, log), int(sys.argv[2]), int(sys.argv[3])),
                indent=2,
            )
        )
