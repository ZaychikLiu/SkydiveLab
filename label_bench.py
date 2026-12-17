"""Test real literal commands against externally supplied labels in offline Chromium."""

import argparse
import asyncio
import hashlib
import json

from label_cases import fixture, MODES
from realtime import decide
from runtime import Worker, isolated


async def run(page, stream):
    worker = await Worker().open(args.ocr)
    try:
        await worker.ask(await stream.grab())
        for seed in range(args.start, args.start + args.count):
            for mode in MODES:
                html, target, expected = fixture(seed, mode)
                await page.mouse.move(1, 1)
                await page.set_content(html)
                await page.evaluate("document.fonts.ready")
                initial = await stream.grab()

                class Capture:
                    replaced = False

                    async def locate(self, frame, name):
                        if mode == "changed":
                            await page.evaluate("replaceTarget()")
                            self.replaced = True
                        return await worker.locate(frame, name)

                recorder = Capture()
                result = await decide(stream, recorder, None, "click " + target)
                final = await stream.grab()
                actions = await page.evaluate("actions")
                if mode == "changed" and (
                    not recorder.replaced or initial.png == final.png
                ):
                    raise ValueError("did not exercise replacement")
                if (result["events"][-1] == "sent") != (len(actions) == 1):
                    raise ValueError("unmatched event")
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            mode=mode,
                            target=target,
                            expected=expected,
                            sha=hashlib.sha256(initial.png).hexdigest(),
                            actions=actions,
                            correct=actions == ([expected] if expected else []),
                            **result,
                        )
                    ),
                    flush=True,
                )
    finally:
        await worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=401)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--channel", default="chrome")
    p.add_argument("--ocr", default="./text_worker.py")
    args = p.parse_args()
    asyncio.run(isolated(run, channel=args.channel))
