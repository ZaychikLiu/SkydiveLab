"""Compare onset and transcript interruption on real, isolated AppKit controls."""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from native import isolated_native
from realtime import interactive
from routes import navigate
from runtime import clock
from speech import Voice, Whisper, paced, BYTES
from streaming import Streaming
from workflow_bench import MENU

CASES = [
    ("Samantha", 0, 4),
    ("Daniel", 1, 7),
    ("Samantha", 2, 3),
    ("Daniel", 7, 8),
    ("Samantha", 3, 5),
    ("Daniel", 9, 2),
    ("Samantha", 1, 11),
    ("Daniel", 2, 6),
]


async def run(args):
    decoder = Whisper()
    async with Streaming(args.model, max_tokens=512) as model:
        for i, (voice, a, b) in enumerate(CASES[: args.count]):
            for early in [False, True] if i % 2 == 0 else [True, False]:
                model.trace.clear()

                async def trial(page, stream):
                    await page.send("reset", menu=MENU, folders=list(MENU))
                    began = asyncio.Event()
                    log = []
                    start = clock()

                    def record(event, n, value):
                        log.append(
                            [round((clock() - start) * 1000, 2), event, n, value]
                        )

                    class Timed:
                        async def ask(self, *a, **kw):
                            record("ask", stream.epoch, None)
                            began.set()
                            return await model.ask(*a, **kw)

                    async def planner(ocr, goal, epoch):
                        result = await navigate(
                            stream,
                            ocr,
                            Timed(),
                            goal,
                            MENU,
                            sum(MENU.values(), []),
                            epoch,
                        )
                        record("result", epoch, result)
                        return dict(events=result)

                    async def source(commands):
                        async def audio():
                            for idx, item in enumerate((a, b)):
                                pcm = (args.folder / f"{voice}{item}.pcm").read_bytes()
                                if idx:
                                    await asyncio.wait_for(began.wait(), 8)
                                    await asyncio.sleep(args.delay)
                                record("audio", idx + 1, item)
                                async for block in paced(pcm + bytes(BYTES * 22)):
                                    yield block

                        await Voice(commands, decoder, record, early=early).run(audio())

                    old = stream.dispatch

                    async def dispatch(frame, x, y):
                        version = stream.epoch
                        record("dispatch", version, None)
                        result = await old(frame, x, y)
                        record("receipt", version, result)
                        return result

                    stream.dispatch = dispatch
                    config = SimpleNamespace(
                        ocr=args.ocr, worker=None, native=True, route=True, watch=False
                    )
                    await interactive(
                        page, stream, planner=planner, config=config, source=source
                    )
                    state = await page.send("state")
                    print(
                        json.dumps(
                            dict(
                                case=i,
                                early=early,
                                voice=voice,
                                clips=[a, b],
                                delay=args.delay,
                                model=args.model,
                                log=log,
                                requests=model.trace,
                                **state,
                            )
                        ),
                        flush=True,
                    )

                await isolated_native(trial, args.native)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ocr", required=True)
    p.add_argument("--native", required=True)
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--delay", type=float, default=0.55)
    asyncio.run(run(p.parse_args()))
