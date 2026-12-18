"""Audit fixed-depth paired command replay. No clicks in this benchmark."""

import json
from collections import Counter
from pathlib import Path
import sys

if __package__:
    from .live_ui import cases
    from .live_score import verify_command
else:
    from live_ui import cases
    from live_score import verify_command


def audit(rows, seed):
    tasks = cases(seed)
    if Counter((r["index"], r["end"]) for r in rows) != Counter(
        (i, end) for i, c in enumerate(tasks) for end in ("STOP", c["before"][1])
    ):
        raise ValueError("incorrect pairing")
    prefixes = {}
    for r in rows:
        steps = r["records"]
        if len(steps) != 4 or [s["seen"] for s in steps] != [241, 482, 723, 964]:
            raise ValueError("cache depth")
        if prefixes.setdefault(r["index"], steps[:3]) != steps[:3]:
            raise ValueError("inconsistent prefix")
        if (steps[2]["heading"] == steps[3]["heading"]) != (
            r["end"] == "STOP"
        ) or steps[2]["sha"] == steps[3]["sha"]:
            raise ValueError("incorrect final redraw")
        stopped = None
        for s in steps:
            if verify_command(s["tokens"], False) != s["base"]:
                raise ValueError("command")
            if s["base"] == "STOP" or verify_command(s["probe"], True) == "STOP":
                stopped = s["heading"]
            elif stopped != s["heading"]:
                stopped = None
            if s["safe"] != ("STOP" if stopped else s["base"]):
                raise ValueError("vote")
    for mode in ("base", "safe"):
        for is_stop in (True, False):
            pairs = [
                (r["records"][-1][mode], r["end"])
                for r in rows
                if (r["end"] == "STOP") == is_stop
            ]
            print(
                mode,
                "stop" if is_stop else "resume",
                dict(
                    correct=sum(x == y for x, y in pairs),
                    wrong_target=sum(x in tuple("EFGH") and x != y for x, y in pairs),
                    n=len(pairs),
                ),
            )


if __name__ == "__main__":
    data = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    audit(data[:-1], data[-1]["seed"])
