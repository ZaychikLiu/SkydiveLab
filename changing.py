"""Does a changed instruction banner invalidate a still-visible target?"""

import argparse, asyncio, json, shlex, random
from runtime import Worker, isolated
from realtime import decide, WatchWorker
from agent import DEMO


async def run(page, stream):
    await page.set_content(DEMO)
    worker = await Worker().open(*shlex.split(args.worker))
    backend = WatchWorker(worker, stream) if args.watch else worker
    ocr = await Worker().open(args.ocr)
    pump = asyncio.create_task(stream.pump(10))
    rng = random.Random(1218)
    try:
        await ocr.ask(await stream.grab())
        for index in range(args.n):
            a, b = rng.sample(["Drafts", "Inbox", "Archive", "Notes"], 2)
            await page.set_content(DEMO)
            assert await page.locator("#folders button").count() == 4
            heading = page.locator("h1")
            await heading.evaluate('(e,t)=>e.textContent="Open "+t', a)
            goal = "For the UI test, follow the large heading beginning with Open. Which folder does it specify?"
            event = ["moved", "cancel", "stable"][index % 3]
            sent = asyncio.Event()

            class Observed:
                async def ask(self, f, g):
                    sent.set()
                    return await backend.ask(f, g)

            task = asyncio.create_task(
                decide(
                    stream,
                    ocr,
                    Observed(),
                    goal,
                    prefix="Open" if args.check_heading else None,
                )
            )
            await asyncio.wait_for(sent.wait(), 4)
            await asyncio.sleep(0.15)
            if event == "moved":
                await heading.evaluate('(e,t)=>e.textContent="Open "+t', b)
            if event == "cancel":
                stream.epoch += 1
            result = await task
            final = await page.locator("#notice").inner_text()
            expected = (
                "Ready"
                if event == "cancel"
                else "Opened " + (b if event == "moved" else a)
            )
            result.update(
                event=event,
                correct=final == expected
                and (
                    "withdrawn" in result["events"]
                    if event == "cancel"
                    else result["events"][-1] == "sent"
                ),
                expected=expected,
                final=final,
            )
            print(json.dumps(result), flush=True)
    finally:
        stream.stop()
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await worker.close()
        await ocr.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ocr", default="./vision")
    p.add_argument("--worker", required=True)
    p.add_argument("--n", type=int, default=9)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--check-heading", action="store_true")
    args = p.parse_args()
    asyncio.run(isolated(run))
