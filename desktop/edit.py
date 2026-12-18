"""One cancellable batch of OCR-guided edits in a disposable text editor."""

from dataclasses import dataclass
import re


class Refused(Exception):
    pass


@dataclass(frozen=True)
class Line:
    text: str
    x: int
    y: int


def check_plan(plan):
    if not 1 <= len(plan) <= 6:
        raise Refused("plan length")
    for old, new in plan:
        if old == new or not all(
            re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){1,4}", x) and len(x) <= 40
            for x in (old, new)
        ):
            raise Refused("literal lines only")


def locate(lines, old, new):
    hits = [i for i, row in enumerate(lines) if row.text == old]
    if len(hits) != 1 or any(row.text == new for row in lines):
        raise Refused("missing or ambiguous")
    return hits[0]


def edit(ui, plan, *, checkpoint=None, baseline=None):
    check_plan(plan)
    epoch = ui.epoch

    def guard():
        if ui.epoch != epoch:
            raise Refused("cancelled")
        if not ui.focused():
            raise Refused("focus changed")

    guard()
    lines = ui.read()
    if baseline is not None and [r.text for r in lines] != baseline:
        raise Refused("destination changed")
    for old, new in plan:
        guard()
        i = locate(lines, old, new)
        target = lines[i]
        expected = [r.text for r in lines]
        expected[i] = new
        if checkpoint:
            checkpoint([r.text for r in lines])
        if not ui.unchanged():
            raise Refused("screen changed")
        guard()
        ui.click(target.x, target.y)
        for key, mod in [("Home", None), ("End", "Shift_L")]:
            guard()
            ui.key(key, mod)
        for letter in new:
            guard()
            ui.key(
                "space" if letter == " " else letter.lower(),
                "Shift_L" if letter.isupper() else None,
            )
        guard()
        ui.key("End", "Control_L")
        guard()
        lines = ui.read()
        if [r.text for r in lines] != expected:
            raise Refused("readback mismatch")
    if checkpoint:
        checkpoint([r.text for r in lines])
    if not ui.unchanged():
        raise Refused("screen changed")
    guard()
    ui.key("s", "Control_L")


def capitals(strip, text):
    """Recover likely capitals in monospaced text with a visible x-height contrast."""
    import numpy as np

    if len(text) < 4 or not text[0].isupper() or not text[0].isascii():
        return text
    ink = np.asarray(strip.convert("L")) < 155
    pitch = strip.width / len(text)
    if pitch < 8:
        return text

    def top(i):
        left = round(pitch * (i + 0.04))
        right = round(pitch * (i + 0.96))
        y = np.flatnonzero(ink[:, left:right].any(axis=1))
        return strip.height if not y.size else int(y[0])

    cap = top(0)
    lower = [
        top(i)
        for i, c in enumerate(text)
        if i and text[i - 1] != " " and c in "acemnorsuvwxz"
    ]
    if not lower or strip.height < 11 or np.median(lower) < cap + 2:
        return text
    return "".join(
        c.upper()
        if i
        and text[i - 1] == " "
        and c in "acemnorsuvwxz"
        and abs(top(i) - cap) <= 1
        and top(i) + 2 <= np.median(lower)
        else c
        for i, c in enumerate(text)
    )


def request(data):
    """Validate a one-screen synthetic document before launching the editor."""
    if not isinstance(data, dict) or set(data) != {"lines", "replace"}:
        raise Refused("expected lines and replace")
    lines = data["lines"]
    plan = data["replace"]
    if (
        not isinstance(lines, list)
        or not 1 <= len(lines) <= 10
        or not isinstance(plan, list)
    ):
        raise Refused("invalid request")
    if any(not isinstance(pair, list) or len(pair) != 2 for pair in plan):
        raise Refused("invalid pair")
    if not all(
        isinstance(x, str)
        and re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+){1,4}", x)
        and len(x) <= 40
        for x in lines + [v for pair in plan for v in pair]
    ):
        raise Refused("expected short title case lines")
    check_plan(plan)
    return lines, plan
