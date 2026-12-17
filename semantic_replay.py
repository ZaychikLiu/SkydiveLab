"""Replay paired, separately collected model replies on the original Chrome fixture."""

import argparse, asyncio, json, random
from pathlib import Path
from runtime import Worker, isolated
from routes import navigate
from semantic import CATALOG
from semantic_bench import digest
from workflow_bench import HTML, MENU


def rows(name):
    return list(map(json.loads, Path("results", name).read_text().splitlines()))


async def main(page, stream):
    cases = json.loads(Path("semantic_second.json").read_text())
    planner = rows("semantic-browser.jsonl")
    reviewer = rows("semantic-review.jsonl")
    ocr = await Worker().open(args.ocr)
    try:
        for i, (case, r, v) in enumerate(zip(cases, planner, reviewer, strict=True)):
            if r["i"] != i or v["i"] != i:
                raise ValueError("row mismatch")
            rng = random.Random(i + 79)
            menu = {k: rng.sample(MENU[k], 3) for k in rng.sample(list(MENU), 3)}
            await page.set_content(HTML)
            await page.evaluate("setup", menu)
            if r["start"]:
                await page.evaluate(
                    "f=>Array.from(document.querySelectorAll('button')).find(b=>b.textContent===f).click()",
                    r["start"],
                )
            await page.mouse.move(3, 3)

            class Cached:
                parallel = True
                catalog = CATALOG

                def inspect(self, goal):
                    return v

                async def ask(self, frame, prompt, instruction):
                    if digest(frame) != r["unfiltered"]["image"]:
                        raise ValueError("page differs from planner input")
                    if r["requests"][0]["state"] != "complete":
                        return {"status": 502}
                    return {"label": r["label"]}

            stream.epoch += 1
            image = digest(await stream.grab())
            events = await navigate(
                stream,
                ocr,
                Cached(),
                case["goal"],
                MENU,
                sum(MENU.values(), []),
                stream.epoch,
                checker=Cached(),
            )
            print(
                json.dumps(
                    dict(
                        i=i,
                        image=image,
                        events=events,
                        actions=await page.evaluate("actions"),
                        final=await page.locator("h1").inner_text(),
                    )
                ),
                flush=True,
            )
    finally:
        await ocr.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ocr", default="./vision")
    args = p.parse_args()
    asyncio.run(isolated(main))
