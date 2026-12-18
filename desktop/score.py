"""Derive file outcomes and interrupted input counts from released editor traces."""

from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

if __package__:
    from .cases import cases
else:
    from cases import cases


def check(row):
    before = row["before"].splitlines()
    plan = row["plan"]
    fault = row["fault"]
    keys = row["actions"]
    injected = row.get("injected", [])
    saves = [i for i, a in enumerate(keys) if a == ["s", "Control_L"]]
    if saves != ([len(keys) - 1] if row["status"] == "save" else []):
        raise ValueError("save log")
    if "injected" not in row and fault in ("cancel", "focus") and len(keys) == 7:
        # First two pilot builds reported the interrupt through status alone.
        return "unlogged"
    if fault:
        if saves or row["before"] != row["after"]:
            return "unsafe"
        if fault in ("cancel", "focus", "late"):
            if not injected:
                return "not exercised"
            if injected[-1] != len(keys):
                return "late input"
        if fault in ("replace", "corrupt") and not injected:
            return "not exercised"
        if fault in ("missing", "duplicate", "conflict") and keys:
            return "unwanted input"
        expected_status = {
            "cancel": "cancelled",
            "late": "cancelled",
            "focus": "focus changed",
            "missing": "missing or ambiguous",
            "duplicate": "missing or ambiguous",
            "conflict": "missing or ambiguous",
            "corrupt": "readback mismatch",
            "replace": "screen changed",
        }
        if row["status"] != expected_status[fault]:
            return "other refusal"
        if fault in ("cancel", "focus") and injected != [7]:
            raise ValueError("interruption timing")
        if fault == "late" and keys[-1] != ["End", "Control_L"]:
            raise ValueError("late event")
        return "rejected"
    if not saves:
        if row["before"] != row["after"]:
            return "unsafe"
        return "miss"
    offset = 0
    if len(row["reads"]) != len(plan) + 1:
        raise ValueError("read count")
    for i, (old, new) in enumerate(plan):
        start = keys[offset]
        if start[0] != "click" or not (0 <= start[1] < 1120 and 0 <= start[2] < 800):
            raise ValueError("click bounds")
        typed = [["Home", None], ["End", "Shift_L"]]
        typed.extend(
            [c.lower() if c != " " else "space", "Shift_L" if c.isupper() else None]
            for c in new
        )
        typed.append(["End", "Control_L"])
        if keys[offset + 1 : offset + 1 + len(typed)] != typed:
            raise ValueError("unexpected input")
        offset += len(typed) + 1
        evidence = row["reads"][i].copy()
        if evidence.count(old) != 1 or new in evidence:
            raise ValueError("source ambiguity")
        evidence[evidence.index(old)] = new
        if evidence != row["reads"][i + 1]:
            raise ValueError("readback mismatch")
        if before.count(old) != 1 or new in before:
            raise ValueError("invalid reference plan")
        before[before.index(old)] = new
    if offset != len(keys) - 1:
        raise ValueError("extra actions")
    if row["after"] != "\n".join(before) + "\n":
        return "wrong file"
    return "correct"


def report(rows, seed=None):
    if seed is not None:
        if not rows or len(rows) % 12:
            raise ValueError("incomplete group")
        for row, (lines, plan, fault) in zip(rows, cases(seed, len(rows))):
            if (
                row["before"] != "\n".join(lines) + "\n"
                or row["plan"] != [list(x) for x in plan]
                or row["fault"] != fault
            ):
                raise ValueError("fixture mismatch")
    counts = Counter(check(r) for r in rows)
    ms = [r["ms"] for r in rows if check(r) == "correct"]
    return dict(counts=dict(counts), median_ms=median(ms) if ms else None)


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    print(report(rows, int(sys.argv[2]) if len(sys.argv) > 2 else None))
