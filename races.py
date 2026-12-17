"""Offline Chromium test for cancelled commands and transient record changes."""

import argparse
import asyncio
import json

from agent import DEMO
from realtime import decide
from runtime import Worker, isolated


async def run(page, stream):
    ocr = await Worker().open(args.ocr)
    try:
        for trial in range(args.n):
            for mode in ("cancel", "replace", "stable"):
                await page.set_content(DEMO)
                await page.mouse.move(5, 5)
                await page.evaluate("""() => {
                  window.record = 1
                  window.actions = []
                  document.addEventListener('click', e => {
                    if (e.target.tagName === 'BUTTON')
                      actions.push([record, e.target.textContent])
                  }, true)
                }""")

                class DelayedOCR:
                    async def locate(self, frame, name):
                        if mode == "replace" and not getattr(self, "swapped", False):
                            self.swapped = True
                            heading = page.locator("h1")
                            await heading.evaluate('e => e.textContent="Loading"')
                            transition = await stream.grab()
                            await heading.evaluate(
                                'e => {window.record=2; e.textContent="Project folders"}'
                            )
                            restored = await stream.grab()
                            if transition.png == frame.png or restored.png != frame.png:
                                raise RuntimeError(
                                    "Fixture failed to restore the original pixels"
                                )
                        return await ocr.locate(frame, name)

                task = asyncio.create_task(
                    decide(stream, DelayedOCR(), None, "click Archive")
                )
                if mode == "cancel":
                    stream.epoch += 1
                result = await task
                actions = await page.evaluate("() => window.actions")
                expected = [[1, "Archive"]] if mode == "stable" else []
                result.update(
                    trial=trial, mode=mode, actions=actions, correct=actions == expected
                )
                print(json.dumps(result), flush=True)
    finally:
        await ocr.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr", default="./vision")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(isolated(run))
