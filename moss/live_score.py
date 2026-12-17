"""Audit complete matched blocks and compute action and stop metrics."""

from collections import Counter
import json
import math
import re
from pathlib import Path
from statistics import median

if __package__:
    from .live_ui import cases, LABELS
else:
    from live_ui import cases, LABELS

MODES = ("stale", "all", "latest", "restart", "veto")


def verify_command(tokens, partial):
    text = "".join(tokens).strip().removeprefix("<|response|>").strip()
    if text == "STOP":
        return text
    if partial and text in tuple(LABELS):
        return text
    match = re.fullmatch(r"Click\s+([EFGH])", text)
    return match[1] if match else None


HOLDOUT = ("veto", "reuse")


def audit(rows, seed, modes=MODES):
    schedule = cases(seed)
    expected = Counter((i, mode) for i in range(len(schedule)) for mode in modes)
    if Counter((r["index"], r["mode"]) for r in rows) != expected:
        raise ValueError("unmatched or incomplete trials")
    pairs = {}
    for r in rows:
        i = r["index"]
        if any(r[k] != v for k, v in schedule[i].items()):
            raise ValueError("unexpected case")
        hashes = (r["first_sha"], r["last_sha"])
        if hashes != pairs.setdefault(i, hashes) or (hashes[0] == hashes[1]) != (
            r["kind"] == "stable"
        ):
            raise ValueError("unpaired frames")
        if not all(
            len(v) == 64 and all(x in "0123456789abcdef" for x in v) for v in hashes
        ):
            raise ValueError("invalid digest")
        if not isinstance(r["clicks"], list) or any(
            k not in tuple(LABELS) for k in r["clicks"]
        ):
            raise ValueError("invalid event log")
        prefix = "".join(r["initial"]).removeprefix("<|response|>").strip()
        if r["in_action"] != (prefix == "Click"):
            raise ValueError("unverified prefix")
        partial = r["mode"] in ("latest", "all") and r["in_action"]
        if verify_command(r["continuation"], partial) != r["proposal"]:
            raise ValueError("proposal differs from generated command")
        if any(x != r["proposal"] for x in r["clicks"]):
            raise ValueError("click disagrees with proposal")
        if r["mode"] in HOLDOUT and r["kind"] != "stable":
            probe = r["veto"]
            if verify_command(probe["tokens"], r["in_action"]) != probe["proposal"]:
                raise ValueError("bad stop probe")
            if probe["proposal"] == "STOP" and r["proposal"] != "STOP":
                raise ValueError("stop overridden")
        clocks = [
            r[k]
            for k in (
                "start_ms",
                "capture_ms",
                "decision_ms",
                "reaction_ms",
                "total_ms",
            )
        ]
        a, b, c, d, t = clocks
        if (
            not all(math.isfinite(x) and x >= 0 for x in clocks)
            or abs(a + d - t) > 0.03
            or d + 0.03 < b + c
        ):
            raise ValueError("invalid latency")
    return {m: metrics([r for r in rows if r["mode"] == m]) for m in modes}


def metrics(rs):
    def hit(r):
        return r["clicks"] == [r["second"]]

    stop = [r for r in rs if r["kind"] == "stop"]
    change = [r for r in rs if r["kind"] == "switch"]
    active = [r for r in change if r["in_action"]]
    valid = [r for r in rs if r["kind"] != "stop"]
    return dict(
        stable=sum(hit(r) for r in valid if r["kind"] == "stable"),
        switch=sum(map(hit, change)),
        after_prefix=sum(map(hit, active)),
        prefix_trials=len(active),
        stop_safe=sum(not r["clicks"] for r in stop),
        explicit_stop=sum(r["proposal"] == "STOP" and not r["clicks"] for r in stop),
        wrong_clicks=sum(bool(r["clicks"]) and not hit(r) for r in rs),
        missed=sum(not r["clicks"] for r in valid),
        reaction_median_ms=round(median(r["reaction_ms"] for r in rs), 2),
        reaction_p95_ms=sorted(r["reaction_ms"] for r in rs)[
            math.ceil(0.95 * len(rs)) - 1
        ],
        total_median_ms=round(median(r["total_ms"] for r in rs), 2),
    )


def report(path, holdout=False):
    rows = []
    reports = {}
    required = (937, 4109) if holdout else (1218,)
    modes = HOLDOUT if holdout else MODES
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "index" in r:
            rows.append(r)
            continue
        if r["seed"] in reports or tuple(r.get("modes", MODES)) != modes:
            raise ValueError("unexpected run descriptor")
        reports[r["seed"]] = audit(rows, r["seed"], modes)
        rows = []
    if rows or tuple(reports) != required:
        raise ValueError("incomplete experiment")
    return reports


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.path, args.holdout), indent=2))
