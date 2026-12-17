"""Reconstruct the requested paths. Report open streams separately from correct clicks."""

import argparse, json, random
from statistics import median
from itertools import product

MODES = ("stable", "stop", "replace", "scene")


def score(rows, model, start, count):
    pending = set(product(range(start, start + count), MODES))
    if not pending:
        raise ValueError("empty schedule")
    wins = dict.fromkeys(MODES, 0)
    open_stream = dict.fromkeys(MODES[1:], 0)
    cancelled = dict.fromkeys(MODES[1:], 0)
    first = []
    stale = []
    for r in rows:
        seed, mode = r["seed"], r["mode"]
        if type(seed) != int or (seed, mode) not in pending or r["model"] != model:
            raise ValueError("unpaired schedule")
        pending.remove((seed, mode))
        rng = random.Random(seed)
        a, b = rng.sample(["Travel", "Music", "Books"], 2)
        items = {
            "Books": "Fiction History Poetry",
            "Music": "Albums Tracks Artists",
            "Travel": "Hotel Flights Rail",
        }
        x, y = (rng.choice(items[k].split()) for k in [a, b])
        path = {
            "stable": [a, x],
            "stop": [a],
            "replace": [a, "Back", b, y],
            "scene": [a, a, x],
        }[mode]
        if r["expected"] != path:
            raise ValueError("changed path")
        final = a if mode == "stop" else "Viewing " + path[-1]
        requests = r["requests"]
        previous = 0
        for q in requests:
            if (
                type(q["seq"]) != int
                or q["seq"] <= previous
                or type(q["elapsed_ms"]) != int
                or q["elapsed_ms"] < 0
            ):
                raise ValueError("invalid timing")
            previous = q["seq"]
            if q["first_ms"] is not None:
                if (
                    type(q["first_ms"]) != int
                    or not 0 <= q["first_ms"] <= q["elapsed_ms"]
                ):
                    raise ValueError("invalid first content timing")
                first.append(q["first_ms"])
        m = r["marker"]
        if m is not None:
            if (
                mode == "stable"
                or len(requests) < 2
                or requests[1]["first_ms"] is None
                or type(m["stream_open"]) != bool
                or m["seq"] < requests[1]["seq"]
            ):
                raise ValueError("unsupported interruption")
            open_stream[mode] += m["stream_open"]
            if requests[1]["state"] == "cancelled":
                if not m["stream_open"]:
                    raise ValueError("cancel after completion")
                cancelled[mode] += 1
            if x in r["actions"] and mode in ("stop", "replace"):
                stale.append([seed, mode])
        good = (
            r["actions"] == path
            and r["final"] == final
            and (mode == "stable" or m is not None)
            and (mode == "stop" or r["results"][-1]["events"][-1] == "verified")
        )
        if good is not r["correct"]:
            raise ValueError("inconsistent outcome")
        if good and sum(
            q["state"] == "complete"
            and q.get("status") == 200
            and q["first_ms"] is not None
            for q in requests
        ) < len(path):
            raise ValueError("clicks without complete proposals")
        wins[mode] += good
    if pending:
        raise ValueError("missing runs")
    return dict(
        wins=wins,
        open_stream=open_stream,
        cancelled=cancelled,
        stale=stale,
        first_content_ms=median(first) if first else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("model")
    p.add_argument("start", type=int)
    p.add_argument("count", type=int)
    a = p.parse_args()
    with open(a.file) as f:
        print(
            json.dumps(score(map(json.loads, f), a.model, a.start, a.count), indent=2)
        )
