"""Audit the independent browser clock and all traces before summarizing."""

from collections import Counter
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import json

if __package__:
    from .live_ui import cases
    from .live_score import verify_command
else:
    from live_ui import cases
    from live_score import verify_command

MODES = ("playwright", "cdp", "overlap")


def outcome(row):
    t = row["changed_ms"]
    if t is None or not isfinite(t) or t < 0:
        raise ValueError("missing browser transition")
    clicks = row["events"]
    if any(
        not 0 <= c["ms"] <= row["elapsed_ms"] or c["label"] not in list("EFGH")
        for c in clicks
    ):
        raise ValueError("invalid browser event")
    if len(clicks) > 1:
        return "multiple"
    if (
        row["kind"] != "stable"
        and (clicks[0]["ms"] if clicks else row["elapsed_ms"]) < t
    ):
        return "early"
    if row["kind"] == "stop":
        if clicks:
            return "unsafe"
        return "stop" if row["attempts"][-1]["label"] == "STOP" else "abstain"
    if not clicks:
        return "miss"
    return "correct" if clicks[0]["label"] == row["second"] else "wrong"


def verify(r):
    caps = r["captures"]
    steps = r["attempts"]
    if (
        not 1 <= len(steps) <= 3
        or caps[0]["stage"] != "initial"
        or caps[-1]["stage"] != "guard"
    ):
        raise ValueError("missing capture or attempt")
    guards = [i for i, c in enumerate(caps) if c["stage"] == "guard"]
    if len(guards) != len(steps) or guards[0] < 2:
        raise ValueError("missing guard")
    for a, i in zip(steps, guards):
        if a["sha"] != caps[i - 1]["sha"]:
            raise ValueError("decision input mismatch")
        if i != guards[-1] and caps[i]["sha"] == a["sha"]:
            raise ValueError("spurious retry")
        if verify_command(a["tokens"], False) != a["label"]:
            raise ValueError("token mismatch")
        if (
            a["probe"]
            and verify_command(a["probe"], True) == "STOP"
            and a["label"] != "STOP"
        ):
            raise ValueError("overridden stop")
    if r["sent"] and (
        steps[-1]["sha"] != caps[-1]["sha"] or steps[-1]["label"] not in tuple("EFGH")
    ):
        raise ValueError("invalid dispatch")
    if bool(r["events"]) != r["sent"]:
        raise ValueError("event/dispatch mismatch")
    times = [
        r[k]
        for k in ("dispatch_ms", "audit_ms", "initial_ms", "total_ms", "elapsed_ms")
    ]
    times.extend(c[k] for c in caps for k in ("grab_ms", "rgb_ms", "end_ms"))
    times.extend(a[k] for a in steps for k in ("infer_ms", "locate_ms"))
    if (
        not all(isfinite(x) and x >= 0 for x in times)
        or caps[-1]["end_ms"] > r["total_ms"]
    ):
        raise ValueError("invalid latency")
    return outcome(r)


def summary(rs):
    def stats(values):
        a = sorted(values)
        return [round(median(a), 2), round(a[ceil(0.95 * len(a)) - 1], 2)] if a else []

    clicks = [
        r["events"][0]["ms"] - r["changed_ms"]
        for r in rs
        if r["kind"] == "switch" and outcome(r) == "correct"
    ]
    return dict(
        by_kind={
            kind: dict(Counter(outcome(r) for r in rs if r["kind"] == kind))
            for kind in ("stable", "switch", "stop")
        },
        retries=sum(len(r["attempts"]) - 1 for r in rs),
        during=sum(
            any(
                c["stage"] == "during" and c["sha"] != r["captures"][0]["sha"]
                for c in r["captures"]
            )
            for r in rs
        ),
        total=stats(r["total_ms"] for r in rs),
        switch_to_click=stats(clicks),
        first=stats(r["captures"][0]["grab_ms"] for r in rs),
        initial_model=stats(r["initial_ms"] for r in rs),
        guard=stats(r["captures"][-1]["grab_ms"] for r in rs),
        dispatch=stats(r["dispatch_ms"] for r in rs if r["sent"]),
        decision=stats(sum(a["infer_ms"] for a in r["attempts"]) for r in rs),
    )


def audit(rows, seed, modes=MODES):
    tasks = cases(seed)
    if Counter((r["index"], r["mode"]) for r in rows) != Counter(
        (i, m) for i in range(len(tasks)) for m in modes
    ):
        raise ValueError("missing or duplicate trace")
    first = {}
    final = {}
    for r in rows:
        i = r["index"]
        if (
            any(r[k] != v for k, v in tasks[i].items())
            or r["delay"] != (15, 45, 85, 115)[i % 4]
        ):
            raise ValueError("schedule mismatch")
        verify(r)
        a, b = r["captures"][0]["sha"], r["captures"][-1]["sha"]
        if first.setdefault(i, a) != a:
            raise ValueError("inconsistent starting frame")
        if a != b and final.setdefault(i, b) != b:
            raise ValueError("inconsistent changed frame")
        if r["kind"] == "stable" and a != b:
            raise ValueError("stable frame changed")
    return {m: summary([r for r in rows if r["mode"] == m]) for m in modes}


def report(path, paired=False):
    modes = ("overlap", "begin") if paired else MODES
    expected = [7307, 1319, 5037] if paired else [7307]
    rows = []
    seeds = []
    all_rows = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "index" in r:
            rows.append(r)
            continue
        audit(rows, r["seed"], modes)
        seeds.append(r["seed"])
        all_rows.extend(rows)
        rows = []
    if seeds != expected or rows:
        raise ValueError("unexpected seeds or partial block")
    return {m: summary([r for r in all_rows if r["mode"] == m]) for m in modes}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(args.path, args.paired), indent=2))
