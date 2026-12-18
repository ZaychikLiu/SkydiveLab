"""Interactive version of the bounded directory navigation test."""

import argparse
import asyncio
from types import SimpleNamespace
from realtime import interactive
from runtime import isolated, clock
from native import isolated_native
from routes import navigate
from streaming import Streaming
from workflow import run_goal
from workflow_bench import MENU, HTML


async def run(page, stream):
    if args.native:
        await page.send("reset", menu=MENU, folders=list(MENU))
    else:
        await page.set_content(HTML)
        await page.evaluate("setup", MENU)
    checker = None
    if args.semantic:
        from semantic import Check, Encoder

        checker = Check(Encoder(args.semantic))
    elif args.review:
        from intent_review import Reviewer

        checker = Reviewer(args.review, bounded=True)
    items = set(sum(MENU.values(), []))
    allowed = items | set(MENU) | {"Back"}
    async with Streaming(args.model, max_tokens=args.tokens) as backend:

        async def planner(ocr, line, epoch):
            if args.route:
                backend.trace.clear()
                begin = clock()
                events = await navigate(
                    stream,
                    ocr,
                    backend,
                    line,
                    MENU,
                    items,
                    epoch,
                    checker=checker,
                    settle=0.16 if args.speech else 0.0,
                )
                # The screen confirms the model's selected item, not the user's intent.
                if events[-1:] == ["verified"]:
                    events[-1] = "view_matched"
                return dict(
                    events=events,
                    ms=round((clock() - begin) * 1000),
                    requests=len(backend.trace) + int(bool(args.review)),
                )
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

        cfg = SimpleNamespace(
            ocr=args.ocr,
            worker=None,
            watch=False,
            prefix=None,
            route=args.route,
            native=args.native,
        )
        source = None
        if args.speech:
            from speech import listen

            async def source(commands):
                await listen(commands, args.speech)

        await interactive(page, stream, planner=planner, config=cfg, source=source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--speech", help="Paced mono PCM16 16k WAV, or - for a live raw pipe"
    )
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--ocr", default="./vision")
    parser.add_argument(
        "--route",
        action="store_true",
        help="Plan a path from a natural-language request",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--native", help="Path to compiled Library.swift")
    parser.add_argument("--tokens", choices=(128, 512), type=int, default=128)
    parser.add_argument("--semantic", help="Local E5 folder for route agreement")
    parser.add_argument(
        "--review", help="Second OpenCode model to independently check the current goal"
    )
    args = parser.parse_args()
    if args.speech and not args.route:
        parser.error("--speech requires --route")
    if args.review and (not args.route or args.semantic or args.review == args.model):
        parser.error("--review requires --route, a distinct model and no --semantic")
    if args.semantic and not args.route:
        parser.error("--semantic requires --route")
    asyncio.run(
        isolated_native(run, args.native, show=not args.headless)
        if args.native
        else isolated(run, not args.headless)
    )
