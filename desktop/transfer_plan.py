"""Synchronize a bounded set of fields using screenshots of two windows."""

import random

if __package__:
    from .edit import Refused, edit
else:
    from edit import Refused, edit

VALUES = {
    "City": ("Berlin", "Madrid", "London"),
    "Team": ("Maple", "Cedar", "Willow"),
    "Month": ("April", "June", "August"),
    "Color": ("Purple", "Orange", "Green"),
    "Name": ("Alice", "David", "Helen"),
}
MODES = (
    "stable",
    "revise",
    "late",
    "cancel",
    "external",
    "focus",
    "duplicate",
    "unknown",
    "churn",
    "cached",
)


def fixture(seed):
    rng = random.Random(seed)
    keys = rng.sample(list(VALUES), 5)
    original = [k + " " + VALUES[k][0] for k in keys] + ["Notes Pending"]
    rng.shuffle(original)
    orders = []
    for i in range(3):
        group = keys[i : i + 3]
        rng.shuffle(group)
        orders.append(
            ["Update Ready"]
            + [k + " " + VALUES[k][1 + i % 2] for k in group]
            + ["End Update"]
        )
    return original, orders


def full_fixture(seed):
    rows, _ = fixture(seed)
    data = [k + " " + v[1] for k, v in VALUES.items()]
    random.Random(seed + 1000).shuffle(data)
    return rows, ["Update Ready", *data, "End Update"]


def parse_packet(packet):
    # Field names are protocol keys. Values remain case-sensitive.
    clean = packet.copy()
    for i in range(1, len(clean) - 1):
        key, sep, value = clean[i].partition(" ")
        if key.isascii() and key.title() in VALUES:
            clean[i] = key.title() + sep + value
    return clean


def desired(original, packet, fields=None):
    if (
        len(packet) != (7 if fields is not None else 5)
        or packet[0] != "Update Ready"
        or packet[-1] != "End Update"
    ):
        raise Refused("invalid envelope")
    changes = {}
    for row in packet[1:-1]:
        key, _, value = row.partition(" ")
        if key in changes or value not in VALUES.get(key, ()):
            raise Refused("invalid field")
        changes[key] = row
    if fields is not None:
        if (
            not fields
            or not set(fields) <= changes.keys()
            or set(changes) != set(VALUES)
        ):
            raise Refused("invalid authorization")
        changes = {k: changes[k] for k in fields}
    keys = [row.partition(" ")[0] for row in original]
    if (
        len(set(keys)) != len(keys)
        or set(keys) != set(VALUES) | {"Notes"}
        or "Notes Pending" not in original
    ):
        raise Refused("invalid destination")
    for k, row in zip(keys, original):
        if k in VALUES and row.partition(" ")[2] not in VALUES[k]:
            raise Refused("invalid destination")
    return [changes.get(k, row) for k, row in zip(keys, original)]


class Changed(Exception):
    pass


def transfer(ui, source, unchanged_file, *, authorize=None):
    initial_epoch = ui.epoch
    original = None
    staged = None
    for attempt in range(2):
        if ui.epoch != initial_epoch or not ui.focused():
            raise Refused("inactive")
        scope = authorize() if authorize else None
        if authorize and not scope:
            raise Refused("no authorization")
        packet = source.read_packet()
        current = [r.text for r in ui.read()]
        if staged is not None and current != staged:
            raise Refused("unrelated edit")
        if original is None:
            original = current
        if [s.split(" ")[0] for s in current] != [s.split(" ")[0] for s in original]:
            raise Refused("destination changed")
        target = desired(original, packet, scope)
        plan = [(a, b) for a, b in zip(current, target) if a != b]
        if not plan:
            raise Refused("no changes")

        def verify(snapshot):
            nonlocal staged
            if ui.epoch != initial_epoch or not ui.focused():
                raise Refused("inactive")
            if not unchanged_file():
                raise Refused("external update")
            if not source.same() or (authorize and authorize() != scope):
                staged = snapshot.copy()
                raise Changed()

        try:
            verify(current)
            edit(ui, plan, checkpoint=verify, baseline=current)
            return
        except Changed:
            if attempt:
                raise Refused("source unstable")
