"""Strict scoring for mid-route interruption and completed-item redirection."""

from collections import Counter
import json
import math
from pathlib import Path
import sys
from redirect_speech import CASES

PATHS = {
    0: ["Music", "Albums"],
    1: ["Travel", "Rail"],
    2: ["Books", "History"],
    3: ["Travel", "Flights"],
    7: ["Books", "Poetry"],
    9: ["Travel", "Hotel"],
    11: ["Books", "Fiction"],
}


def require(cond):
    if not cond:
        raise ValueError("inconsistent speech redirection record")


def check(row):
    i = row["case"]
    leaf = i >= 8
    voice, a, b = CASES[i]
    require((voice, a, b) == (row["voice"], *row["clips"]))
    log = row["log"]
    times = [e[0] for e in log]
    require(times == sorted(times) and all(math.isfinite(t) and t >= 0 for t in times))

    def events(name, epoch):
        return [e for e in log if e[1:3] == [name, epoch]]

    def time(name, epoch):
        (event,) = events(name, epoch)
        return event[0]

    for n, clip in enumerate((a, b), 1):
        require(events("audio", n)[0][3] == clip)
        require(
            time("audio", n)
            <= time("onset", n)
            <= time("withdraw", n)
            <= time("endpoint", n)
        )
    require(time("endpoint", 1) <= time("goal", 1) < time("audio", 2))
    u = time("audio", 2)
    v = time("onset", 2)
    if leaf:
        require(time("result", 1) <= u)
    actions = row["actions"]
    dispatched = [e for e in log if e[1] == "dispatch"]
    receipts = [e for e in log if e[1] == "receipt"]
    require(all(e[2] in (1, 2) for e in dispatched + receipts))
    for e in dispatched:
        require(e[0] >= time("goal", e[2]))
    for n in (1, 2):
        for de, re in zip(events("dispatch", n), events("receipt", n)):
            require(de[0] <= re[0])
    complete = (
        len(dispatched) == len(receipts) == len(actions)
        and [e[2] for e in dispatched] == [e[2] for e in receipts]
        and all(e[3] == "sent" for e in receipts)
    )
    if events("receipt", 1):
        require(events("receipt", 1)[0][0] <= u)
    previous = PATHS[a] if leaf else PATHS[a][:1]
    expected = previous + (["Back"] + PATHS[b] if b in PATHS else [])
    title = "Viewing " + expected[-1] if leaf or b in PATHS else expected[-1]
    require(len(row["requests"]) == sum(e[1] == "goal" for e in log))
    require(all(e[2] in (1, 2) and len(e) == 4 for e in log))
    require([e[2] for e in dispatched] == sorted(e[2] for e in dispatched))
    require(time("endpoint", 2) <= time("goal" if events("goal", 2) else "reject", 2))
    answered = all(
        x["state"] == "complete" and x.get("status") == 200 for x in row["requests"]
    )
    prefix = events("result", 1)
    reached = (
        (bool(prefix) and prefix[0][3][-1] == "verified")
        if leaf
        else bool(events("receipt", 1))
    )
    if b in PATHS:
        result = events("result", 2)
        reached = bool(
            reached and result and result[0][3][-1] == "verified" and events("goal", 2)
        )
    else:
        reached = bool(reached and events("reject", 2) and not events("goal", 2))
    return dict(
        passed=bool(
            reached
            and complete
            and answered
            and actions == expected
            and row["final"] == title
            and len(events("dispatch", 1)) == len(previous)
        ),
        old_after_audio=sum(e[0] >= u for e in events("dispatch", 1)),
        old_after_onset=sum(e[0] >= v for e in events("dispatch", 1)),
        incomplete=int(not complete),
        provider_failure=int(not answered),
        endpoint=int(actions[-1:] == expected[-1:] and row["final"] == title),
    )


def audit(rows):
    require(len({(r["host"], r["model"]) for r in rows}) == 1)
    require(
        Counter((r["case"], r["settle"]) for r in rows)
        == Counter(
            (i, s) for i in range(len(CASES)) for s in ([160] if i >= 8 else [0, 160])
        )
    )
    summary = {}
    for r in rows:
        k = "leaf" if r["case"] >= 8 else str(r["settle"])
        summary.setdefault(k, Counter()).update(check(r))
    return {k: dict(v) for k, v in summary.items()}


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(file, audit(list(map(json.loads, Path(file).read_text().splitlines()))))
