"""Compare a repeated observer against a direct Chrome check in a synthetic tab."""

import argparse
import asyncio
import io
import json
import random
from types import SimpleNamespace

from PIL import Image
from routes import navigate
from runtime import Stream, Worker, isolated
from workflow_bench import HTML, MENU

FAULTS = ("clean", "replay", "pixel", "heading", "final")


async def trial(page, ocr, seed, fault, direct):
    rng = random.Random(seed)
    order = rng.sample(list(MENU), 3)
    menu = {k: MENU[k] for k in order}
    folder = order[0]
    item = menu[folder][0]
    await page.set_content(HTML)
    await page.evaluate("setup", menu)
    frozen = await page.screenshot()
    stream = Stream(page)
    if fault in ("replay", "pixel"):
        await page.evaluate("setup", {k: MENU[k] for k in order[1:] + order[:1]})
        if fault == "pixel":
            with Image.open(io.BytesIO(frozen)) as img:
                out = io.BytesIO()
                img.putpixel((0, 0), (255, 255, 255))
                img.save(out, format="PNG")
                frozen = out.getvalue()
    if fault == "heading":
        await page.evaluate("document.querySelector('h1').textContent='Restricted'")
    if fault in ("clean", "final"):
        frozen = None

    async def read(timeout):
        return frozen if frozen is not None else await page.screenshot(timeout=timeout)

    stream.observer = SimpleNamespace(screenshot=read)
    if not direct:
        # Negative control confined to this fixture.
        stream.confirm = stream.grab
    original = stream.dispatch
    count = 0

    async def send(frame, x, y):
        nonlocal count, frozen
        status = await original(frame, x, y)
        count += 1
        if fault == "final" and count == 2:
            frozen = await page.screenshot()
            await page.evaluate("document.querySelector('h1').textContent='Restricted'")
        return status

    stream.dispatch = send

    async def ask(frame, goal, instruction):
        return {"label": folder + " > " + item}

    events = await navigate(
        stream, ocr, SimpleNamespace(ask=ask), "test", MENU, sum(MENU.values(), []), 0
    )
    actions, title = await page.evaluate(
        "() => [actions,document.querySelector('h1').textContent]"
    )
    return dict(
        seed=seed,
        fault=fault,
        direct=direct,
        actions=actions,
        title=title,
        events=events,
    )


def check(rows):
    expected = {
        (seed, f, d) for seed in range(630, 636) for f in FAULTS for d in (True, False)
    }
    if (
        len(rows) != len(expected)
        or {(r["seed"], r["fault"], r["direct"]) for r in rows} != expected
    ):
        raise ValueError("incomplete experiment")
    for r in rows:
        a, b, _ = random.Random(r["seed"]).sample(list(MENU), 3)
        item = MENU[a][0]
        f = r["fault"]
        if f == "clean":
            want = ([a, item], "Viewing " + item, ["sent", "sent", "verified"])
        elif f == "final":
            want = (
                [a, item],
                "Restricted",
                ["sent", "sent", "changed" if r["direct"] else "verified"],
            )
        elif r["direct"]:
            want = ([], "Restricted" if f == "heading" else "Library", ["changed"])
        else:
            label = a if f == "heading" else b
            want = ([label], label, ["sent", "unexpected_view"])
        if (r["actions"], r["title"], r["events"]) != want:
            raise ValueError(r)


async def run(args):
    async def suite(page, unused):
        ocr = await Worker().open(args.ocr)
        rows = []
        try:
            for seed in range(630, 636):
                for fault in FAULTS:
                    for direct in (False, True):
                        row = await trial(page, ocr, seed, fault, direct)
                        print(json.dumps(row), flush=True)
                        rows.append(row)
            check(rows)
        finally:
            await ocr.close()

    await isolated(suite)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ocr", default="./vision")
    asyncio.run(run(p.parse_args()))
