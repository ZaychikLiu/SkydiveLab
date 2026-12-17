"""Check completeness, terminal rewards and action traces before aggregation."""

import argparse
import json
import math
import random
from pathlib import Path
from collections import Counter
from itertools import product

if __package__:
    from .mini import TASKS, LABELS
else:
    from mini import TASKS, LABELS


def check(rows, start, count, rotate=False):
    if count < 1:
        raise ValueError("empty range")
    policies = ("first", "random", "model")
    if rotate:
        policies += ("rotate",)
    expected = set(product(TASKS, range(start, start + count), policies))
    totals = {task: Counter() for task in TASKS}
    frames = {}
    for row in rows:
        task, seed, name = row["task"], row["seed"], row["policy"]
        key = task, seed, name
        if key not in expected:
            raise ValueError("duplicate or unexpected episode")
        expected.remove(key)
        steps = row["steps"]
        if not 1 <= len(steps) <= 3:
            raise ValueError("invalid step count")
        frame = steps[0]["sha"], steps[0]["boxes"]
        if frames.setdefault((task, seed), frame) != frame:
            raise ValueError("different initial observation")
        raw = row["raw"]
        if (
            row["done"] is not (raw is not None)
            or row["success"] is not (raw == 1)
            or raw not in (-1, 1, None)
        ):
            raise ValueError("inconsistent reward")
        rng = random.Random(82134 + seed)
        prev = None
        for i, step in enumerate(steps):
            if "action" not in step:
                if i + 1 != len(steps) or row["success"]:
                    raise ValueError("missing action")
                break
            boxes = step["boxes"]
            choices = [j for j, b in enumerate(boxes) if b != prev]
            index = LABELS.index(step["action"])
            if index not in choices:
                raise ValueError("invalid click")
            if name in {"model", "rotate"}:
                logits = step["logits"]
                if not all(map(math.isfinite, logits)):
                    raise ValueError("invalid logits")
                if rotate:
                    views = step["views"]
                    n = len(boxes)
                    if len(views) != (n if name == "rotate" else 1):
                        raise ValueError("missing view")
                    for shift, v in enumerate(views):
                        local = v["local"]
                        if (
                            len(local) != n
                            or local[-shift:] + local[:-shift] != v["aligned"]
                        ):
                            raise ValueError("incorrect alignment")
                    if any(
                        abs(sum(v["aligned"][j] for v in views) / len(views) - x) > 1e-6
                        for j, x in enumerate(logits)
                    ):
                        raise ValueError("incorrect mean")
                if len(logits) != len(boxes) or logits[index] != max(
                    logits[j] for j in choices
                ):
                    raise ValueError("incorrect model action")
            elif index != (choices[0] if name == "first" else rng.choice(choices)):
                raise ValueError("incorrect control")
            prev = boxes[index]
        if row["success"] and task == "click-button-sequence" and len(steps) != 2:
            raise ValueError("impossible sequence")
        totals[task][name] += int(row["success"])
    if expected:
        raise ValueError("missing episode")
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("start", type=int)
    p.add_argument("count", type=int)
    p.add_argument("--rotate", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            check(
                [
                    json.loads(line)
                    for line in args.log.read_text().splitlines()
                    if line.startswith("{")
                ],
                args.start,
                args.count,
                args.rotate,
            ),
            indent=2,
        )
    )
