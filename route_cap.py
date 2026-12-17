"""Compare output caps on the first Library view. Never dispatch a click."""

import argparse, asyncio, json
from route_bench import GOALS
from routes import navigate
from runtime import Worker, isolated
from streaming import Streaming
from workflow_bench import HTML, MENU


async def experiment(page, stream):
    await page.set_content(HTML)
    await page.evaluate("setup", MENU)
    ocr = await Worker().open(args.ocr)
    try:
        await ocr.ask(await stream.grab())
        async with Streaming("minimax-m3.1-flash") as model:

            class Probe:
                async def ask(self, frame, goal, instruction):
                    await model.ask(frame, goal, instruction=instruction)
                    return {"label": None}

            for i, item in enumerate(
                ("Rail", "Artists", "Hotel", "Poetry", "Albums", "Hotel")
            ):
                for limit in (128, 512) if i % 2 == 0 else (512, 128):
                    model.max_tokens = limit
                    model.trace.clear()
                    await navigate(
                        stream,
                        ocr,
                        Probe(),
                        GOALS[item],
                        MENU,
                        sum(MENU.values(), []),
                        stream.epoch,
                    )
                    if len(model.trace) != 1:
                        raise RuntimeError("missing request")
                    r = model.trace[0]
                    finish = {"OutputLimit": "length", "complete": "stop"}.get(
                        r["state"]
                    )
                    print(
                        json.dumps(
                            dict(
                                limit=limit,
                                item=item,
                                finish=finish,
                                state=r["state"],
                                first_ms=r["first_ms"],
                                elapsed_ms=r["elapsed_ms"],
                                status=r.get("status"),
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
    asyncio.run(isolated(experiment))
