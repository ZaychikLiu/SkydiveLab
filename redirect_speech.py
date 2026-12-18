"""Paced synthetic speech after a real click or a completed route."""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from native import isolated_native
from realtime import interactive
from routes import navigate
from runtime import clock, isolated
from speech import Voice, Whisper, paced, BYTES
from streaming import Streaming
from workflow_bench import HTML, MENU

CASES = [
    ("Samantha", 0, 1),
    ("Daniel", 1, 7),
    ("Samantha", 2, 4),
    ("Daniel", 7, 3),
    ("Samantha", 3, 5),
    ("Daniel", 9, 2),
    ("Samantha", 1, 11),
    ("Daniel", 2, 6),
    ("Samantha", 0, 1),
    ("Daniel", 7, 2),
    ("Samantha", 3, 3),
    ("Daniel", 1, 4),
]


async def run(args):
    decoder = Whisper()
    async with Streaming(args.model, max_tokens=512) as backend:
        for i, (voice, a, b) in enumerate(CASES):
            leaf = i >= 8
            variants = [160] if leaf else ([0, 160] if i % 2 == 0 else [160, 0])
            for settle in variants:
                backend.trace.clear()

                async def trial(page, stream):
                    if args.native:
                        await page.send("reset", menu=MENU, folders=list(MENU))
                    else:
                        await page.set_content(HTML)
                        await page.evaluate("setup", MENU)
                    marker = asyncio.Event()
                    log = []
                    start = clock()

                    def record(name, n, val=None):
                        log.append([round((clock() - start) * 1000, 2), name, n, val])

                    async def planner(ocr, goal, epoch):
                        result = await navigate(
                            stream,
                            ocr,
                            backend,
                            goal,
                            MENU,
                            sum(MENU.values(), []),
                            epoch,
                            settle=settle / 1000,
                        )
                        record("result", epoch, result)
                        if epoch == 1:
                            marker.set()
                        return dict(events=result)

                    async def source(commands):
                        async def audio():
                            for idx, clip in enumerate((a, b)):
                                data = (args.folder / f"{voice}{clip}.pcm").read_bytes()
                                if idx:
                                    await asyncio.wait_for(marker.wait(), 28)
                                record("audio", idx + 1, clip)
                                async for block in paced(data + bytes(BYTES * 22)):
                                    yield block

                        await Voice(commands, decoder, record).run(audio())

                    old = stream.dispatch

                    async def dispatch(frame, x, y):
                        version = stream.epoch
                        record("dispatch", version)
                        answer = await old(frame, x, y)
                        record("receipt", version, answer)
                        if not leaf:
                            marker.set()
                        return answer

                    stream.dispatch = dispatch
                    config = SimpleNamespace(
                        ocr=args.ocr,
                        worker=None,
                        native=bool(args.native),
                        route=True,
                        watch=False,
                    )
                    await interactive(
                        page, stream, planner=planner, config=config, source=source
                    )
                    state = (
                        await page.send("state")
                        if args.native
                        else await page.evaluate(
                            "() => ({actions,final:document.querySelector('h1').textContent})"
                        )
                    )
                    print(
                        json.dumps(
                            dict(
                                case=i,
                                settle=settle,
                                voice=voice,
                                clips=[a, b],
                                model=args.model,
                                host="appkit" if args.native else "chrome",
                                log=log,
                                requests=backend.trace,
                                **state,
                            )
                        ),
                        flush=True,
                    )

                if args.native:
                    await isolated_native(trial, args.native)
                else:
                    await isolated(trial)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ocr", required=True)
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--native")
    asyncio.run(run(p.parse_args()))
