"""Interactive version of the bounded directory navigation test."""

import argparse
import asyncio
from types import SimpleNamespace
from realtime import interactive
from runtime import isolated
from streaming import Streaming
from workflow import run_goal
from workflow_bench import MENU, HTML


async def run(page, stream):
    await page.set_content(HTML)
    await page.evaluate("setup", MENU)
    items = set(sum(MENU.values(), []))
    allowed = items | set(MENU) | {"Back"}
    async with Streaming(args.model) as backend:

        async def planner(ocr, line, epoch):
            item, _, goal = line.partition("|")
            item, goal = item.strip(), goal.strip()
            if item not in items or not goal or goal.lower().startswith("click "):
                return {"events": ["invalid_input"]}
            backend.trace.clear()
            return await run_goal(
                stream,
                ocr,
                backend,
                goal,
                "Viewing " + item,
                allowed,
                epoch,
                repeatable=MENU,
            )

        cfg = SimpleNamespace(ocr=args.ocr, worker=None, watch=False, prefix=None)
        await interactive(page, stream, planner=planner, config=cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--ocr", default="./vision")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    asyncio.run(isolated(run, not args.headless))
