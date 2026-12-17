"""Drive the real interactive reader through a pipe held open after a burst."""

import argparse
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import agent
import realtime
from runtime import isolated


async def run(page, stream):
    agent.DEMO += """<script>window.trusted=[];
    document.addEventListener('click',e=>{if(e.isTrusted)trusted.push(e.target.textContent)},true)</script>"""
    realtime.args = SimpleNamespace(ocr=args.ocr, worker=None, watch=False, prefix=None)
    reader, writer = os.pipe()
    original = sys.stdin
    try:
        with os.fdopen(reader, "r") as pipe:
            sys.stdin = pipe
            task = asyncio.create_task(realtime.interactive(page, stream))
            await page.wait_for_selector("#folders button")
            await asyncio.sleep(0.3)
            for burst, expected in [
                (b"click Drafts\nstop\n", []),
                (b"click Inbox\nclick Archive\n", ["Archive"]),
                (b"click Notes\n", ["Notes"]),
            ]:
                await page.evaluate("trusted=[]")
                os.write(writer, burst)
                await asyncio.sleep(1)
                actual = await page.evaluate("trusted")
                print(
                    json.dumps(
                        dict(
                            burst=burst.decode().splitlines(),
                            expected=expected,
                            actual=actual,
                            correct=actual == expected,
                        )
                    ),
                    flush=True,
                )
            os.write(writer, b"quit\n")
            await asyncio.wait_for(task, 5)
    finally:
        sys.stdin = original
        os.close(writer)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ocr", default="./vision")
    args = p.parse_args()
    asyncio.run(isolated(run))
