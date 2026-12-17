"""Verify that layout interventions preceded real clicks and rows are paired."""

import json
import math
import sys
from collections import defaultdict
from itertools import product
from statistics import median


def check(rows, start, count):
    tasks = ["click-test-2", "click-button-sequence", "click-color"]
    expected = set(
        product(tasks, range(start, start + count), [False, True], [False, True])
    )
    if not expected:
        raise ValueError("empty range")
    observations = {}
    totals = defaultdict(list)
    versions = set()
    for row in rows:
        task, seed, move, guard = key = tuple(
            row[k] for k in ("task", "seed", "move", "guard")
        )
        if key not in expected or type(move) != bool or type(guard) != bool:
            raise ValueError("unexpected or duplicate row")
        expected.remove(key)
        versions.add(row["browser"])
        trace = row["trace"]
        initial = trace[0]["before"]
        if observations.setdefault((task, seed), initial) != initial:
            raise ValueError("start mismatch")
        if move != (initial != trace[0]["after"]):
            raise ValueError("intervention not captured")
        sent = []
        for step in trace:
            changed = len({step[k] for k in ("before", "during", "after")}) > 1
            if step["step"] != len(sent) or len(sent) >= 3:
                raise ValueError("invalid step index")
            if step["clicked"]:
                if changed and guard:
                    raise ValueError("stale dispatch")
                l, t, r, b = step["box"]
                if not (0 <= l < r <= 160 and 0 <= t < b <= 210):
                    raise ValueError("outside")
                sent.append([(l + r) // 2, (t + b) // 2])
        audit = row["audit"]
        events = audit["events"]
        if [e[1:] for e in events] != sent:
            raise ValueError("browser mismatch")
        update = audit["update"]
        if not (
            math.isfinite(update)
            and update >= 0
            and all(math.isfinite(e[0]) and e[0] >= update for e in events)
            and row["ordered"] is True
        ):
            raise ValueError("click before change")
        if row["done"] is not (row["raw"] is not None) or row["raw"] not in (
            -1,
            1,
            None,
        ):
            raise ValueError("reward mismatch")
        if row["success"] is not (row["raw"] == 1) or (
            row["success"] and len(sent) < (2 if task == "click-button-sequence" else 1)
        ):
            raise ValueError("invalid success")
        totals[move, guard].append(row)
    if expected or len(versions) != 1:
        raise ValueError("incomplete or mixed runs")
    return {
        f"move={move},guard={guard}": dict(
            n=len(rs),
            success=sum(x["success"] for x in rs),
            median_ms=median(x["ms"] for x in rs),
            by_task={t: sum(x["success"] for x in rs if x["task"] == t) for t in tasks},
        )
        for (move, guard), rs in totals.items()
    }


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(
            json.dumps(
                check(map(json.loads, f), int(sys.argv[2]), int(sys.argv[3])), indent=2
            )
        )
