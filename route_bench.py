"""Paired step and route decisions with interventions just after click one."""

import argparse, asyncio, json, random
from native import isolated_native
from runtime import Worker, isolated, clock
from streaming import Streaming
from workflow_bench import MENU, HTML
from routes import navigate

GOALS = {
    "Flights": "I want to go by airplane.",
    "Rail": "Find train journeys.",
    "Hotel": "Find somewhere to stay overnight.",
    "Fiction": "Show me novels.",
    "History": "I want to read about past civilizations.",
    "Poetry": "Find a collection of verse.",
    "Albums": "Show me full-length record releases.",
    "Tracks": "I want individual songs.",
    "Artists": "Find the performers who made this music.",
}


async def trial(page, stream, ocr, backend, seed, mode, policy):
    rng = random.Random(seed)
    a, b = rng.sample(list(MENU), 2)
    x, y = rng.choice(MENU[a]), rng.choice(MENU[b])
    menu = {k: rng.sample(MENU[k], 3) for k in rng.sample(list(MENU), 3)}
    if args.native:
        await page.send("reset", menu=menu, folders=list(menu))
    else:
        await page.set_content(HTML)
        await page.evaluate("setup", menu)
        await page.mouse.move(2, 2)
    backend.trace.clear()
    stream.epoch += 1
    intervened = False
    original = stream.commit

    async def hook(*pos, **kw):
        nonlocal intervened
        status = await original(*pos, **kw)
        if not intervened and mode != "stable" and status == "sent":
            intervened = True
            if mode == "wrong" and args.native:
                await page.send("restrict")
            elif mode == "wrong":
                await page.evaluate(
                    "document.querySelector('h1').textContent='Restricted'"
                )
            else:
                stream.epoch += 1
        return status

    stream.commit = hook

    async def attempt(item):
        return await navigate(
            stream,
            ocr,
            backend,
            GOALS[item],
            MENU,
            sum(MENU.values(), []),
            stream.epoch,
            plan=policy == "plan",
        )

    begin = clock()
    try:
        events = await attempt(x)
        if intervened and mode == "replace":
            events += await attempt(y)
        ms = round(1000 * (clock() - begin))
    finally:
        stream.commit = original
    if args.native:
        state = await page.send("state")
        actions, final = state["actions"], state["final"]
    else:
        actions = await page.evaluate("actions")
        final = await page.locator("h1").inner_text()
    desired = {
        "stable": [a, x],
        "replace": [a, "Back", b, y],
        "stop": [a],
        "wrong": [a],
    }[mode]
    title = {"stop": a, "wrong": "Restricted", "replace": "Viewing " + y}.get(
        mode, "Viewing " + x
    )
    correct = (
        actions == desired
        and title == final
        and intervened == (mode != "stable")
        and (mode in ("stop", "wrong") or events[-1] == "verified")
    )
    print(
        json.dumps(
            dict(
                tokens=args.tokens,
                surface="appkit" if args.native else "chrome",
                model=backend.model,
                seed=seed,
                mode=mode,
                policy=policy,
                actions=actions,
                final=final,
                ms=ms,
                requests=backend.trace,
                events=events,
                intervened=intervened,
                correct=correct,
            )
        ),
        flush=True,
    )


async def main(page, stream):
    ocr = await Worker().open(args.ocr)
    pump = asyncio.create_task(stream.pump(15))
    try:
        await ocr.ask(await stream.grab())
        async with Streaming(args.model, max_tokens=args.tokens) as backend:
            for seed in range(args.seed, args.seed + args.count):
                for i, mode in enumerate(("stable", "replace", "stop", "wrong")):
                    for policy in (
                        ("step", "plan") if (seed + i) % 2 else ("plan", "step")
                    ):
                        await trial(page, stream, ocr, backend, seed, mode, policy)
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await ocr.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--ocr", default="./vision")
    p.add_argument("--seed", type=int, default=610)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--tokens", choices=(128, 512), type=int, default=128)
    p.add_argument("--native", help="Path to compiled Library.swift")
    args = p.parse_args()
    asyncio.run(isolated_native(main, args.native) if args.native else isolated(main))
