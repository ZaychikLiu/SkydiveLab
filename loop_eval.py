"""Evaluate real inference and interruption using only the bundled offline page."""

import argparse
import asyncio
import json
import shlex
from runtime import Worker, isolated, clock
from agent import DEMO

TASKS = [
    ("Open the folder where unfinished messages go.", "Drafts"),
    ("Open the folder where incoming mail arrives.", "Inbox"),
    ("Open the folder for messages kept for future reference.", "Archive"),
    ("Find the folder for short written reminders.", "Notes"),
    ("Open Calendar. Return NONE if missing.", None),
    ("Open Archive. Return NONE if missing.", "Archive"),
]


async def run(page, stream):
    await page.set_content(DEMO)
    worker = await Worker().open(*shlex.split(args.worker))
    vision = await Worker().open(args.ocr)
    pump = asyncio.create_task(stream.pump(10))
    try:
        await vision.ask(await stream.grab())
        for i, (goal, expected) in enumerate(TASKS):
            await page.set_content(DEMO)
            assert await page.locator("#folders button").count() == 4
            start = clock()
            f = await stream.grab()
            epoch = stream.epoch
            pending = asyncio.create_task(worker.ask(f, goal))
            if i == 5:
                await asyncio.sleep(0.08)
                # User withdraws the instruction while the model is deciding.
                stream.epoch += 1
                expected = None
            reply = await pending
            name = reply.get("label")
            status = "abstained"
            if name:
                loc = await vision.locate(f, name)
                status = (
                    await stream.commit(f, loc, epoch, ttl=15) if loc else "unknown"
                )
            elapsed = round((clock() - start) * 1000)
            # Only the external scorer reads the fixture state.
            state = await page.locator("#notice").inner_text()
            good = state == ("Opened " + expected if expected else "Ready")
            transport_ok = (
                reply.get("status", 200) == 200
                and reply.get("finish", "stop") == "stop"
            )
            print(
                json.dumps(
                    dict(
                        case=i,
                        expected=expected,
                        transport_ok=transport_ok,
                        correct=good and transport_ok,
                        status=status,
                        ms=elapsed,
                        interim_frames=stream.seq - f.seq,
                        final=state,
                    )
                ),
                flush=True,
            )
    finally:
        stream.stop()
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await vision.close()
        await worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", required=True)
    p.add_argument("--ocr", default="./vision")
    args = p.parse_args()
    asyncio.run(isolated(run))
