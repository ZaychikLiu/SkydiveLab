"""Score every pair, including abstentions, against its own stale-frame control."""

from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import sys

LABELS = "ABCD"


def action(row, mode):
    if mode == "response":
        trace = row["trace"]
        if not trace or trace[0] != row["greedy"]:
            raise ValueError("invalid continuation")
        if trace[0] == "<|response|>" and len(trace) == 2:
            return trace[1].strip()
        return trace[0].strip() if len(trace) == 1 else ""
    return row[mode].strip()


def score(data):
    rows = data["trials"]
    pairs = list(product(LABELS, repeat=2))
    if Counter((r["first"], r["second"]) for r in rows) != Counter(pairs):
        raise ValueError("incomplete or duplicated trial")
    stable = {r["first"]: r for r in rows if r["first"] == r["second"]}
    if len({r["sha256"] for r in stable.values()}) != len(LABELS):
        raise ValueError("identical screens")
    metrics = {}
    for r in rows:
        if (
            r["sha256"] != stable[r["second"]]["sha256"]
            or r["generated"] != stable[r["first"]]["generated"]
        ):
            raise ValueError("unmatched branch")
        values = r["label_logits"]
        if (
            len(values) != 4
            or not all(map(math.isfinite, values))
            or r["constrained"] != LABELS[values.index(max(values))]
        ):
            raise ValueError("invalid label ranking")
    for key in ("greedy", "constrained", "response"):
        counts = Counter(
            stable_hits=0, switch_hits=0, stale_hits=0, abstained=0, paired_recoveries=0
        )
        for r in rows:
            a, b = r["first"], r["second"]
            choice = action(r, key)
            old = action(stable[a], key)
            counts["abstained"] += choice not in tuple(LABELS)
            if a == b:
                counts["stable_hits"] += choice == a
            else:
                counts["switch_hits"] += choice == b
                counts["stale_hits"] += old == b
                counts["paired_recoveries"] += old == a and choice == b
        metrics[key] = dict(counts)
    return metrics


if __name__ == "__main__":
    print(json.dumps(score(json.loads(Path(sys.argv[1]).read_text())), indent=2))
