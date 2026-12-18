"""Held-out line substitutions and interruptions for the isolated editor."""

import random

PAIRS = (
    ("City Berlin", "City Madrid"),
    ("Color Purple", "Color Orange"),
    ("Team Maple", "Team Cedar"),
    ("Month April", "Month June"),
    ("Ticket Open", "Ticket Closed"),
    ("Name Alice", "Name David"),
    ("Region West", "Region East"),
    ("Route North", "Route South"),
)
FAULTS = (
    "",
    "",
    "",
    "",
    "cancel",
    "focus",
    "missing",
    "duplicate",
    "late",
    "conflict",
    "replace",
    "corrupt",
)


def cases(seed, count):
    rng = random.Random(seed)
    for i in range(count):
        fault = FAULTS[i % len(FAULTS)]
        pairs = rng.sample(PAIRS, rng.randint(5, 8))
        rows = [a for a, b in pairs]
        plan = rng.sample(pairs, 2 + i % 2)
        old, new = plan[0]
        if fault == "duplicate":
            rows.append(old)
        if fault == "missing":
            rows.remove(old)
        if fault == "conflict":
            rows.append(new)
        rng.shuffle(rows)
        yield rows, plan, fault
