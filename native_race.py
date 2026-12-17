"""Change the AppKit title after the Python guard but before native hit testing."""

import asyncio, argparse, json
from native import isolated_native
from workflow_bench import MENU
from runtime import Worker


async def run(page, stream):
    ocr = await Worker().open(args.ocr)
    try:
        dispatch = stream.dispatch

        async def delayed(frame, x, y):
            if change:
                await page.send("restrict")
            return await dispatch(frame, x, y)

        stream.dispatch = delayed
        for change in (False, True):
            await page.send("reset", menu=MENU, folders=list(MENU))
            f = await stream.grab()
            pt = await ocr.locate(f, "Travel")
            result = await stream.commit(f, pt, stream.epoch, whole=True)
            state = await page.send("state")
            print(json.dumps(dict(change=change, result=result, **state)), flush=True)
            expected = (
                ("changed", [], "Restricted")
                if change
                else ("sent", ["Travel"], "Travel")
            )
            if (result, state["actions"], state["final"]) != expected:
                raise RuntimeError("incorrect dispatch")
    finally:
        await ocr.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--native", required=True)
    p.add_argument("--ocr", default="./vision")
    args = p.parse_args()
    asyncio.run(isolated_native(run, args.native))
