"""Audit paired MiniWoB JSONL without loading the browser or model stack."""

import argparse
import json
import math
import re
from itertools import product
from statistics import median

# Fixed evaluation manifest. Importing mini.py would require NumPy, PIL and SciPy.
TASKS = (
    "click-test",
    "click-test-2",
    "click-button-sequence",
    "click-color",
    "click-button",
    "click-option",
)
POLICIES = ("first", "ocr", "moss")


def number(v):
    return type(v) is int or (type(v) is float and math.isfinite(v))


def latency(samples):
    """Pool all dispatched actions, excluding abstentions. Nearest-rank P95."""
    values = sorted(samples)
    return {
        "actions": len(values),
        "median_ms": median(values) if values else None,
        "p95_ms": values[math.ceil(0.95 * len(values)) - 1] if values else None,
    }


def trace(steps, policy, visible=False):
    if not isinstance(steps, list) or not 1 <= len(steps) <= 3:
        raise ValueError("invalid step count")
    clicked, times = set(), []
    for step in steps:
        boxes, action, ms = step["boxes"], step["action"], step["ms"]
        if not re.fullmatch("[a-f0-9]{64}", step["sha"]):
            raise ValueError("invalid frame hash")
        if not number(ms) or ms < 0 or not isinstance(boxes, list):
            raise ValueError("invalid timing or boxes")
        for box in boxes:
            if not (
                isinstance(box, list)
                and len(box) == 4
                and all(type(v) is int for v in box)
                and 0 <= box[0] < box[2] <= 160
                and 0 <= box[1] < box[3] <= 210
            ):
                raise ValueError("out-of-bounds box")
        if action is not None and (
            type(action) is not int or not 0 <= action < len(boxes)
        ):
            raise ValueError("invalid action")
        if policy == "first":
            first = next(
                (i for i, b in enumerate(boxes) if tuple(b) not in clicked), None
            )
            if action != first:
                raise ValueError("invalid first control")
        if action is not None:
            if visible:
                x, y = step["xy"]
                if type(x) != int or type(y) != int:
                    raise ValueError("nonintegral coordinate")
                matched = [
                    i
                    for i, (l, t, r, b) in enumerate(boxes)
                    if l <= x < r and t <= y < b
                ]
                if policy == "first":
                    l, t, r, b = boxes[action]
                    if (x, y) != ((l + r) // 2, (t + b) // 2):
                        raise ValueError("control missed center")
                elif matched != [action]:
                    raise ValueError("ambiguous coordinate")
            clicked.add(tuple(boxes[action]))
            times.append(ms)
    return times


def check(rows, start, count, visible=False, *, policies=POLICIES):
    if count < 1:
        raise ValueError("empty range")
    pending = set(product(TASKS, range(start, start + count), policies))
    totals = {t: dict.fromkeys(policies, 0) for t in TASKS}
    samples = {p: [] for p in policies}
    paired = {}
    browser = None
    for line, row in enumerate(rows, 1):
        try:
            task, seed, policy = key = row["task"], row["seed"], row["policy"]
            if type(seed) is not int or key not in pending:
                raise ValueError("duplicate or unexpected episode")
            pending.remove(key)
            if not isinstance(row["browser"], str) or not row["browser"].strip():
                raise ValueError("missing browser")
            browser = browser or row["browser"]
            if row["browser"] != browser:
                raise ValueError("mixed browsers")
            steps = row["steps"]
            times = trace(steps, policy, visible)
            frame = steps[0]["sha"], steps[0]["boxes"]
            if paired.setdefault((task, seed), frame) != frame:
                raise ValueError("different initial observations")
            done, raw, reward = row["done"], row["raw"], row["reward"]
            if done is True:
                if not (
                    number(raw)
                    and raw in (-1, 1)
                    and number(reward)
                    and (0 <= reward <= 1 if raw == 1 else reward == -1)
                ):
                    raise ValueError("invalid terminal reward")
            elif done is not False or raw is not None or reward is not None:
                raise ValueError("invalid unfinished episode")
            if row["success"] is not (done and raw == 1):
                raise ValueError("incorrect success")
            if row["success"]:
                if (
                    not times
                    or steps[-1]["action"] is None
                    or (task == "click-button-sequence" and len(steps) != 2)
                    or (
                        task in ("click-button-sequence", "click-option")
                        and len(times) < 2
                    )
                ):
                    raise ValueError("impossible success")
                totals[task][policy] += 1
            samples[policy].extend(times)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"record {line}: {exc}") from exc
    if pending:
        raise ValueError(f"missing {len(pending)} episodes")
    return {
        "browser": browser,
        "start": start,
        "count": count,
        "successes": totals,
        "latency": {p: latency(v) for p, v in samples.items()},
        "pooled": latency(t for v in samples.values() for t in v),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--visible", action="store_true")
    args = parser.parse_args()
    with open(args.log, encoding="utf-8") as f:
        print(
            json.dumps(
                check(map(json.loads, f), args.start, args.count, args.visible),
                indent=2,
            )
        )
