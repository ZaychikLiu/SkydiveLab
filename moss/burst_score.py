"""Reconstruct paired trials, decode commands and check browser outcomes."""

from collections import Counter
import json
from math import ceil, isfinite
from pathlib import Path
import statistics
import sys

if __package__:
    from .live_ui import cases
    from .live_score import verify_command
else:
    from live_ui import cases
    from live_score import verify_command

ANCHOR = ("interrupt", "anchor")
INTERRUPT = ("fresh", "hybrid", "interrupt")
MODES = ("fresh", "stream", "hybrid")


def plan(case, i):
    before = case["before"]
    first, second = case["first"], case["second"]
    other = [x for x in before if x not in (first, second)]
    delays = (15, 55, 100) if i % 2 == 0 else (30, 105, 185)
    return list(
        zip(
            [other[0], "STOP" if i % 4 < 2 else other[1], second],
            [before[1:] + before[:1], before[::-1], case["after"]],
            delays,
        )
    )


def score(row):
    changes, events = row["changes"], row["events"]
    last = row["proposals"][-1]
    if (
        len(changes) != len(row["updates"])
        or last["discard"]
        or last["label"] != row["second"]
    ):
        return False
    if row["second"] == "STOP":
        return not events and row["elapsed_ms"] >= changes[-1]
    return (
        len(events) == 1
        and events[0]["ms"] >= changes[-1]
        and events[0]["label"] == row["second"]
    )


def verify(row):
    steps = row["proposals"]
    changes = row["changes"]
    if (
        len(changes) != 3
        or changes != sorted(changes)
        or not all(isfinite(t) and t >= 0 for t in changes)
    ):
        raise ValueError("incomplete transitions")
    if not 1 <= len(steps) <= 4 or not 0 <= row["total_ms"] <= row["elapsed_ms"] + 0.1:
        raise ValueError("invalid trial")
    if not isfinite(row["elapsed_ms"]):
        raise ValueError("clock")
    prev = 0
    for i, s in enumerate(steps):
        if s["seen"] != 241 * (1 if row["mode"] == "fresh" else i + 1):
            raise ValueError("KV length")
        partial = (
            i > 0
            and row["mode"] == "stream"
            and "".join(steps[i - 1]["prefix"]).removeprefix("<|response|>").strip()
            == "Click"
        )
        if verify_command(s["tokens"], partial) != s["label"]:
            raise ValueError("command mismatch")
        if not prev <= s["ms"] <= row["total_ms"]:
            raise ValueError("proposal clock")
        if "guard" in s:
            if s["interrupted"] != (not s["tokens"]) or (
                s["interrupted"] and row["mode"] not in ANCHOR
            ):
                raise ValueError("invalid interrupt")
            if s["discard"] != (s["guard"] != s["sha"] or s["interrupted"]):
                raise ValueError("invalid guard")
            if i and steps[i - 1]["guard"] != s["sha"]:
                raise ValueError("input mismatch")
        if i and (
            not steps[i - 1]["discard"]
            or (steps[i - 1]["sha"] == s["sha"] and not steps[i - 1].get("interrupted"))
        ):
            raise ValueError("invalid retry")
        prev = s["ms"]
    expected = not steps[-1]["discard"] and steps[-1]["label"] in tuple("EFGH")
    if len(row["events"]) != int(expected) or any(
        not 0 <= e["ms"] <= row["elapsed_ms"] for e in row["events"]
    ):
        raise ValueError("click trace")
    if row["ok"] is not score(row):
        raise ValueError("outcome mismatch")


def audit(rows, seed, modes=MODES):
    if tuple(modes) not in (MODES, INTERRUPT, ANCHOR):
        raise ValueError("unknown block")
    tasks = cases(seed)
    if Counter((r["index"], r["mode"]) for r in rows) != Counter(
        (i, m) for i in range(len(tasks)) for m in modes
    ):
        raise ValueError("incomplete paired block")
    for r in rows:
        i = r["index"]
        if any(r[k] != v for k, v in tasks[i].items()) or r["updates"] != [
            list(x) for x in plan(tasks[i], i)
        ]:
            raise ValueError("schedule mismatch")
        if tuple(modes) != MODES and any("guard" not in s for s in r["proposals"]):
            raise ValueError("missing guard")
        verify(r)
    for m in modes:
        group = [r for r in rows if r["mode"] == m]
        times = sorted(r["total_ms"] for r in group)
        print(
            m,
            dict(
                correct=sum(r["ok"] for r in group),
                stops=sum(r["ok"] and r["kind"] == "stop" for r in group),
                wrong_clicks=sum(bool(r["events"]) and not r["ok"] for r in group),
                early=sum(
                    bool(r["events"]) and r["events"][0]["ms"] < r["changes"][-1]
                    for r in group
                ),
                depth=dict(Counter(len(r["proposals"]) for r in group)),
                median=statistics.median(times),
                p95=times[ceil(0.95 * len(times)) - 1],
            ),
        )


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    audit(rows[:-1], rows[-1]["seed"], rows[-1].get("modes", MODES))
