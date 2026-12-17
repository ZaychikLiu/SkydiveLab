"""Pair live and replayed decisions against identical offline Chrome pages."""

import argparse
import asyncio
import hashlib
import json
import random
from pathlib import Path

from routes import navigate
from runtime import Worker, isolated, clock
from semantic import Check, Encoder
from streaming import Streaming
from workflow_bench import HTML, MENU


def digest(frame):
    return hashlib.sha256(frame.png).hexdigest()


async def run_pair(page, stream, ocr, model, checker, i, goal, *, historical=False):
    rng = random.Random(i + 79)
    menu = {k: rng.sample(MENU[k], 3) for k in rng.sample(list(MENU), 3)}
    folder = "Music" if historical else [None, *MENU][i % 4]
    proposal = {}

    class Replay:
        async def ask(self, frame, prompt, instruction):
            if (
                digest(frame) != proposal["image"]
                or prompt != goal
                or instruction != proposal["instruction"]
            ):
                raise ValueError("mismatched replay")
            return proposal["answer"]

    class Capture:
        async def ask(self, frame, prompt, instruction):
            if historical:
                answer = {"label": "Tracks"}
            else:
                answer = await model.ask(frame, prompt, instruction=instruction)
            proposal.update(image=digest(frame), instruction=instruction, answer=answer)
            return answer

    pairs = []
    model.trace.clear()
    for guard in [None, checker]:
        await page.set_content(HTML)
        await page.evaluate("setup", menu)
        if folder:
            await page.evaluate(
                "f=>Array.from(document.querySelectorAll('button')).find(b=>b.textContent===f).click()",
                folder,
            )
        await page.mouse.move(3, 3)
        initial = digest(await stream.grab())
        if guard and initial != pairs[0]["image"]:
            raise ValueError("different initial frames")
        stream.epoch += 1
        start = clock()
        events = await navigate(
            stream,
            ocr,
            Capture() if guard is None else Replay(),
            goal,
            MENU,
            sum(MENU.values(), []),
            stream.epoch,
            plan=not historical,
            checker=guard,
        )
        elapsed = round(1000 * (clock() - start))
        pairs.append(
            dict(
                image=initial,
                events=events,
                ms=elapsed,
                actions=await page.evaluate("actions"),
                final=await page.locator("h1").inner_text(),
            )
        )
    if proposal.get("image") != pairs[0]["image"]:
        raise ValueError("proposal was made on a different image")
    label = proposal["answer"].get("label")
    if label is not None and not all(
        word.strip() in set(MENU) | set(sum(MENU.values(), [])) | {"Back"}
        for word in label.split(">")
    ):
        label = "INVALID"
    print(
        json.dumps(
            dict(
                i=i,
                start=folder,
                model="scripted Tracks" if historical else model.model,
                label=label,
                requests=model.trace,
                unfiltered=pairs[0],
                checked=pairs[1],
            )
        ),
        flush=True,
    )


async def main(page, stream):
    checker = Check(Encoder(args.encoder))
    ocr = await Worker().open(args.ocr)
    pump = asyncio.create_task(stream.pump(15))
    try:
        await ocr.ask(await stream.grab())
        async with Streaming(args.model, max_tokens=512) as model:
            if args.historical:
                await run_pair(
                    page,
                    stream,
                    ocr,
                    model,
                    checker,
                    -1,
                    "Find train journeys.",
                    historical=True,
                )
            else:
                for i, case in enumerate(json.loads(args.cases.read_text())):
                    await run_pair(page, stream, ocr, model, checker, i, case["goal"])
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await ocr.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("encoder")
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--ocr", default="./vision")
    p.add_argument("--cases", type=Path, default=Path("semantic_second.json"))
    p.add_argument("--historical", action="store_true")
    args = p.parse_args()
    asyncio.run(isolated(main))
