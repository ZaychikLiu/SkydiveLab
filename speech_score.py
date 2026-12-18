"""Check paired, timestamped speech traces against AppKit's actual action log."""

from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from speech_bench import CASES

TARGETS = {
    7: ["Books", "Poetry"],
    3: ["Travel", "Flights"],
    2: ["Books", "History"],
    11: ["Books", "Fiction"],
}


def require(flag):
    if not flag:
        raise ValueError("inconsistent speech trial")


def check(r):
    require(type(r["early"]) is bool and 0 <= r["case"] < len(CASES))
    require((r["voice"], *r["clips"]) == CASES[r["case"]])
    require(isfinite(r["delay"]) and r["delay"] >= 0)
    log = r["log"]
    require(all(len(e) == 4 and e[2] in (1, 2) for e in log))
    require([e[3] for e in log if e[1] == "audio"] == r["clips"])
    require([e[3] for e in log if e[1] == "withdraw"] == [1, 2])
    times = [e[0] for e in log]
    require(times == sorted(times) and all(isfinite(t) and t >= 0 for t in times))

    def one(name, n):
        (t,) = [e[0] for e in log if e[1:3] == [name, n]]
        return t

    for i in (1, 2):
        require(one("audio", i) <= one("onset", i) <= one("endpoint", i))
        a = one("withdraw", i)
        if r["early"]:
            require(one("onset", i) <= a <= one("endpoint", i))
        else:
            require(a >= one("endpoint", i))
    onset = one("onset", 2)
    require(one("endpoint", 1) <= one("goal", 1))
    require(one("goal", 1) <= one("ask", 1) < one("audio", 2))
    require(one("audio", 2) - one("ask", 1) >= 1000 * r["delay"] - 2)
    expected = TARGETS.get(r["clips"][1], [])
    require(one("goal" if expected else "reject", 2) >= one("endpoint", 2))
    dispatches = [(t, n) for t, event, n, _ in log if event == "dispatch"]
    receipts = [(t, n, state) for t, event, n, state in log if event == "receipt"]
    require(len(receipts) == len(dispatches))
    for (ts, n), (tr, m, state) in zip(dispatches, receipts):
        require(
            ts <= tr and n == m and state in ("sent", "changed", "stopped", "rejected")
        )
    sent = [(t, n) for (t, n), (_, _, s) in zip(dispatches, receipts) if s == "sent"]
    require(len(sent) == len(r["actions"]))
    require(len(r["requests"]) == sum(e[1] == "ask" for e in log))
    for x in r["requests"]:
        require(
            x["state"] in ("cancelled", "complete")
            and (
                x.get("status") == 200
                or (x["state"] == "cancelled" and "status" not in x)
            )
        )
    for t, n in sent:
        require(one("goal", n) <= one("ask", n) <= t)
    require(not any(e[1] == "ask" and e[2] == 2 for e in log) or bool(expected))
    stale = sum(t >= onset and n == 1 for t, n in sent)
    correct = (
        r["actions"] == expected
        and r["final"] == ("Viewing " + expected[-1] if expected else "Library")
        and not stale
    )
    return dict(
        correct=correct,
        stale=stale,
        prior=sum(t < onset for t, n in sent),
        cancelled=r["requests"][0]["state"] == "cancelled",
        delay=one("withdraw", 2) - onset,
        detected=onset - one("audio", 2),
    )


def audit(rows):
    require(
        Counter((r["case"], r["early"]) for r in rows)
        == Counter((i, b) for i in range(len(CASES)) for b in (False, True))
    )
    require(len({(r["model"], r["delay"]) for r in rows}) == 1)
    for r in rows:
        require((r["voice"], *r["clips"]) == CASES[r["case"]])
    for early in [False, True]:
        summary = [check(r) for r in rows if r["early"] == early]
        print(
            rows[0]["model"],
            early,
            {
                k: sum(x[k] for x in summary)
                for k in ("correct", "stale", "prior", "cancelled")
            },
            {k: round(median(x[k] for x in summary), 2) for k in ("delay", "detected")},
        )


if __name__ == "__main__":
    for file in sys.argv[1:]:
        audit(list(map(json.loads, Path(file).read_text().splitlines())))
