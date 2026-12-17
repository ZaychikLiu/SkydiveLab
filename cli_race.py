"""Exercise the batch command entry point on an offline Chromium page."""

import argparse
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import agent
from runtime import Worker, isolated


async def trial(page, stream, binary, replace):
    class Delayed(Worker):
        async def locate(self, frame, label):
            if replace and not getattr(self, "changed", False):
                self.changed = True
                await page.evaluate(
                    "document.querySelector('h1').textContent='Loading'"
                )
                transient = await stream.grab()
                await page.evaluate(
                    "recordId=2;document.querySelector('h1').textContent='Project folders'"
                )
                recovered = await stream.grab()
                if transient.png == frame.png or recovered.png != frame.png:
                    raise RuntimeError("failed to sample a reversible image change")
            return await super().locate(frame, label)

    html = (
        agent.DEMO
        + """<script>
    window.actions=[];window.recordId=1;
    document.addEventListener('click',e=>actions.push([recordId,e.target.textContent]),true)
    </script>"""
    )
    cfg = SimpleNamespace(
        ocr=binary,
        html=None,
        fps=12,
        model=None,
        command=["click on Archive"],
        audio=None,
        expect=None,
        show=False,
    )
    rejected = False
    with (
        patch.object(agent, "Worker", Delayed),
        patch.object(agent, "args", cfg, create=True),
        patch.object(agent, "DEMO", html),
    ):
        try:
            await agent.run(page, stream)
        except RuntimeError as e:
            if str(e) != "No unique stable target":
                raise
            rejected = True
    actions = await page.evaluate("actions")
    passed = rejected == replace and actions == ([] if replace else [[1, "Archive"]])
    print(
        json.dumps(
            dict(replace=replace, rejected=rejected, actions=actions, passed=passed)
        ),
        flush=True,
    )
    return passed


async def main(binary):
    results = []
    for replace in [False, True]:

        async def run(page, stream):
            results.append(await trial(page, stream, binary, replace))

        await isolated(run)
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr", default="./vision")
    asyncio.run(main(parser.parse_args().ocr))
