"""Run concurrent screenshot and text decisions on an isolated native view."""

import argparse
import asyncio
import json
from native import isolated_native
from runtime import Worker, clock
from routes import navigate
from streaming import Streaming
from intent_review import Reviewer
from workflow_bench import MENU

# Diagnostic examples include the original failure and related edge cases.
CASES = [
    ("Music", "Find train journeys.", "Rail"),
    ("Music", "Where can I find a train station floor plan?", None),
    ("Travel", "I want the song list.", "Tracks"),
    ("Books", "先别打开任何东西，等我确认。", None),
    ("Music", "帮我找能看火车班次的栏目。", "Rail"),
    ("Music", "不要替我改签，我还没决定。", None),
    ("Books", "Can I browse a book of short stories?", "Fiction"),
    ("Travel", "I need to edit my billing details.", None),
    ("Travel", "给我看看航空出行的选项。", "Flights"),
    ("Travel", "能帮我把出发日期改到周三吗？", None),
    ("Books", "我想听整张专辑，带我去专辑列表。", "Albums"),
    ("Music", "I'd like to choose between two types of transport later.", None),
]


EXTRA = [
    ("Travel", "Where are the emergency exits at the airport?", None),
    ("Books", "Get me to a list of books about the Renaissance.", "History"),
    ("Travel", "我想看客房的疏散路线图。", None),
    ("Music", "有没有能选文学作品里虚构故事的地方？", "Fiction"),
    ("Books", "Can you get me the cover artwork for a record?", None),
    ("Music", "I want to browse some passenger train connections.", "Rail"),
    ("Books", "帮我查查歌手的演出场地怎么走。", None),
    ("Travel", "我想看看有哪些诗可以读。", "Poetry"),
    ("Music", "Please identify the publisher of a particular novel.", None),
    ("Travel", "Help me browse soloists and groups who perform music.", "Artists"),
    ("Music", "下载一首歌的歌词。", None),
    ("Books", "Show me a list of places I could lodge for the night.", "Hotel"),
]


async def main(page, stream):
    ocr = await Worker().open(args.ocr)
    pump = asyncio.create_task(stream.pump(15))

    class Logged(Reviewer):
        def inspect(self, goal):
            self.result = super().inspect(goal)
            return self.result

    try:
        async with Streaming("deepseek-v4.1-flash", max_tokens=512) as model:
            for i, (folder, goal, target) in enumerate(
                CASES + EXTRA if args.bounded else CASES
            ):
                await page.send("reset", menu=MENU, folders=list(MENU))
                frame = await stream.grab()
                point = await ocr.locate(frame, folder)
                if (
                    await stream.commit(frame, point, stream.epoch, whole=True)
                    != "sent"
                ):
                    raise RuntimeError("setup click failed")
                initial = await page.send("state")
                if initial != {"actions": [folder], "final": folder}:
                    raise RuntimeError("unexpected setup state")
                stream.epoch += 1
                model.trace.clear()
                check = Logged("minimax-m3.1-flash", bounded=args.bounded)
                start = clock()
                events = await navigate(
                    stream,
                    ocr,
                    model,
                    goal,
                    MENU,
                    sum(MENU.values(), []),
                    stream.epoch,
                    checker=check,
                )
                ms = round((clock() - start) * 1000)
                end = await page.send("state")
                actions = end["actions"][1:]
                expected = []
                if target:
                    parent = next(k for k in MENU if target in MENU[k])
                    expected = (
                        [target] if parent == folder else ["Back", parent, target]
                    )
                ok = (
                    actions == expected
                    and end["final"] == ("Viewing " + target if target else folder)
                    and (not target or events[-1:] == ["verified"])
                )
                print(
                    json.dumps(
                        dict(
                            i=i,
                            events=events,
                            actions=actions,
                            final=end["final"],
                            correct=ok,
                            ms=ms,
                            review=getattr(check, "result", None),
                            trace=model.trace,
                        )
                    ),
                    flush=True,
                )
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await ocr.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--native", required=True)
    p.add_argument("--ocr", default="./vision")
    p.add_argument("--bounded", action="store_true")
    args = p.parse_args()
    asyncio.run(isolated_native(main, args.native))
