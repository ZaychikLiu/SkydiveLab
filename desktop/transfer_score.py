"""Rebuild typed lines and intended file independently of the transfer controller."""

from pathlib import Path
import json, math, sys
from collections import Counter
from statistics import median

if __package__:
    from .transfer_plan import fixture, MODES
else:
    from transfer_plan import fixture, MODES


def require(ok):
    if not ok:
        raise ValueError("inconsistent transfer evidence")


def expected(original, packet):
    fields = {s.split()[0]: s for s in packet[1:-1]}
    return [fields.get(s.split()[0], s) for s in original]


def check(r):
    seed, mode = r["seed"], r["mode"]
    require(
        mode in MODES and type(seed) is int and math.isfinite(r["ms"]) and r["ms"] > 0
    )
    original, orders = fixture(seed)
    if r["status"] == "save" and "deltas" in r:
        require(
            all(
                x == 6 and right - x == 1 and bottom - y == 29 and y > 180
                for x, y, right, bottom in r["deltas"]
            )
        )
    if mode == "duplicate":
        orders[0][1] = orders[0][2]
    if mode == "unknown":
        orders[0][1] = "Action Execute"
    keys = r["actions"]
    saved = r["status"] == "save"
    require(
        [i for i, k in enumerate(keys) if k == ["s", "Control_L"]]
        == ([len(keys) - 1] if saved else [])
    )
    good = mode in ("stable", "revise", "late", "cached")
    injected = r["injections"]
    blocked = mode in ("duplicate", "unknown")
    if not good:
        require(not saved)
        if blocked:
            require(not keys)
    dest = (
        expected(original, orders[int(mode in ("revise", "late"))])
        if saved
        else original
    )
    disk = (
        "External Update\n"
        if mode == "external" and injected
        else "\n".join(dest) + "\n"
    )
    require(r["after"] == disk)
    if saved:
        require(len(injected) == int(mode != "stable"))
    if good and not saved:
        return "miss"
    if not good and not blocked and len(injected) != (2 if mode == "churn" else 1):
        return "unexercised"
    checks = r["checks"]
    require(all(type(v) is bool and 0 <= i <= len(keys) for i, v in checks))
    require([i for i, v in checks] == sorted(i for i, v in checks))
    if blocked:
        require(
            [[s[:1].upper() + s[1:] for s in packet] for packet in r["packets"]]
            == orders[:1]
            and r["status"] == "invalid field"
            and not injected
        )
        return "refused"
    change = mode in ("late", "churn", "revise")
    require(
        [[s[:1].upper() + s[1:] for s in packet] for packet in r["packets"]]
        == orders[: 1 + int(change)]
    )
    require(
        [i for i, v in checks if not v]
        == (injected if change or mode == "cached" else [])
    )
    if not good:
        require(injected[-1] == len(keys))
        require(
            r["status"]
            == {
                "cancel": "cancelled",
                "external": "external update",
                "focus": "focus changed",
                "churn": "source unstable",
            }[mode]
        )
    rows = original.copy()
    offset = 0
    reads = []
    ends = []
    for phase, packet in enumerate(r["packets"]):
        reads.extend([rows.copy(), rows.copy()])
        new = expected(original, orders[phase])
        for idx, line in enumerate(new):
            if rows[idx] == line:
                continue
            require(offset < len(keys))
            click = keys[offset]
            require(
                click[0] == "click"
                and 0 <= click[1] < 1120
                and 0 <= click[2] < 800
                and [offset, True] in checks
            )
            typed = [["Home", None], ["End", "Shift_L"]]
            typed += [
                [
                    ch.lower() if ch != " " else "space",
                    "Shift_L" if ch.isupper() else None,
                ]
                for ch in line
            ]
            typed.append(["End", "Control_L"])
            require(keys[offset + 1 : offset + 1 + len(typed)] == typed)
            offset += 1 + len(typed)
            rows[idx] = line
            ends.append(offset)
            if mode not in ("focus", "cancel") or offset != injected[-1]:
                reads.append(rows.copy())
            if phase < len(injected) and offset == injected[phase]:
                break
    require(offset + int(saved) == len(keys) and reads == r["reads"])
    if injected:
        require(
            injected
            == (
                ends[:2]
                if mode == "churn"
                else ends[:1]
                if mode == "revise"
                else [ends[2]]
            )
        )
    if saved:
        require(rows == dest and checks[-1] == [offset, mode != "cached"])
    return "obsolete" if mode == "cached" else "saved" if saved else "refused"


def audit(rows, start, count):
    require(
        [(r["seed"], r["mode"]) for r in rows]
        == [(s, m) for s in range(start, start + count) for m in MODES]
    )
    result = Counter()
    for r in rows:
        result[check(r)] += 1
    return dict(result), {
        mode: median(x)
        for mode in MODES
        if (x := [r["ms"] for r in rows if r["mode"] == mode and r["status"] == "save"])
    }


if __name__ == "__main__":
    print(
        audit(
            list(map(json.loads, Path(sys.argv[1]).read_text().splitlines())),
            int(sys.argv[2]),
            int(sys.argv[3]),
        )
    )
