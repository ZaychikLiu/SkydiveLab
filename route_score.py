"""Reconstruct route goals and compare matched step and plan trials."""

import argparse
import json
import random
from itertools import product
from statistics import median

MENU = {
    "Travel": ["Hotel", "Flights", "Rail"],
    "Music": ["Albums", "Tracks", "Artists"],
    "Books": ["Fiction", "History", "Poetry"],
}
MODES = ("stable", "stop", "replace", "wrong")
POLICIES = ("step", "plan")


def target(seed, mode):
    rng = random.Random(seed)
    a, b = rng.sample(list(MENU), 2)
    x, y = rng.choice(MENU[a]), rng.choice(MENU[b])
    return {
        "stable": ([a, x], "Viewing " + x),
        "replace": ([a, "Back", b, y], "Viewing " + y),
        "stop": ([a], a),
        "wrong": ([a], "Restricted"),
    }[mode]


def completed(requests):
    if not isinstance(requests, list):
        raise TypeError("expected a list of requests")
    previous = valid = 0
    for q in requests:
        seq, first, elapsed = q["seq"], q["first_ms"], q["elapsed_ms"]
        status, state = q.get("status"), q["state"]
        if not (
            type(seq) is int
            and seq > previous
            and type(elapsed) is int
            and elapsed >= 0
            and (first is None or type(first) is int and 0 <= first <= elapsed)
            and (status is None or type(status) is int and 100 <= status <= 599)
            and isinstance(state, str)
            and state
            and state != "pending"
        ):
            raise ValueError("invalid request trace")
        previous = seq
        valid += state == "complete" and status == 200 and first is not None
    return valid


def verify(row, seed, mode):
    path, final = target(seed, mode)
    if not (
        all(
            isinstance(row[k], list) and all(isinstance(v, str) for v in row[k])
            for k in ("actions", "events")
        )
        and isinstance(row["final"], str)
        and type(row["intervened"]) is bool
        and type(row["ms"]) is int
        and row["ms"] >= 0
    ):
        raise ValueError("malformed trial")
    valid = completed(row["requests"])
    good = (
        row["actions"] == path
        and row["final"] == final
        and row["intervened"] == (mode != "stable")
        and (mode in ("wrong", "stop") or row["events"][-1:] == ["verified"])
    )
    if good is not row["correct"]:
        raise ValueError("inconsistent success flag")
    expected = len(path) if row["policy"] == "step" else 1 + (mode == "replace")
    if good and (
        valid != expected
        or len(row["requests"]) != expected
        or row["events"].count("sent") != len(path)
    ):
        raise ValueError("unexpected request or action count")
    if sum(q["elapsed_ms"] for q in row["requests"]) > row["ms"] + len(row["requests"]):
        raise ValueError("requests exceed sequential trial time")
    return good


def score(rows, model, start, count):
    if type(start) is not int or type(count) is not int or count <= 0 or not model:
        raise ValueError("invalid schedule")
    seeds = range(start, start + count)
    pending = set(product(seeds, MODES, POLICIES))
    results = {}
    configs = set()
    for line, row in enumerate(rows, 1):
        try:
            seed, mode, _policy = key = row["seed"], row["mode"], row["policy"]
            if type(seed) is not int or row["model"] != model or key not in pending:
                raise ValueError("unexpected or duplicate trial")
            config = (row.get("surface", "chrome"), row.get("tokens", 128))
            if (
                config[0] not in ("chrome", "appkit")
                or type(config[1]) != int
                or config[1] not in (128, 512)
            ):
                raise ValueError("unknown surface or token limit")
            configs.add(config)
            if len(configs) > 1:
                raise ValueError("mixed surface or token limits")
            pending.remove(key)
            results[key] = verify(row, seed, mode), row["ms"], len(row["requests"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"record {line}: {exc}") from exc
    if pending:
        raise ValueError(f"missing {len(pending)} trials")

    summary = {p: {} for p in POLICIES}
    for p, mode in product(POLICIES, MODES):
        values = [results[s, mode, p] for s in seeds]
        summary[p][mode] = {
            "wins": sum(ok for ok, _, _ in values),
            "median_ms": median(ms for _, ms, _ in values),
            "requests": sum(n for _, _, n in values),
            "failed_seeds": [s for s, v in zip(seeds, values) if not v[0]],
        }
    paired = {}
    for mode in ("stable", "replace"):
        deltas = []
        for s in seeds:
            step, plan = (results[s, mode, p] for p in POLICIES)
            if step[0] and plan[0]:
                deltas.append(
                    {"seed": s, "ms": plan[1] - step[1], "requests": plan[2] - step[2]}
                )
        paired[mode] = {
            "pairs": deltas,
            "median_ms": median(d["ms"] for d in deltas) if deltas else None,
        }
    return {"policies": summary, "paired_plan_minus_step": paired}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("model")
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    with open(args.file, encoding="utf-8") as source:
        print(
            json.dumps(
                score(map(json.loads, source), args.model, args.start, args.count),
                indent=2,
            )
        )
