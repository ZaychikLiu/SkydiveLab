"""Bounded multi-click goals for trusted local demos. One epoch per user request."""

import asyncio
from runtime import clock
from realtime import decide


async def run_goal(
    stream, ocr, model, goal, terminal, allowed, epoch, limit=5, *, repeatable=()
):
    if goal.lower().startswith("click ") or not terminal.strip():
        raise ValueError("use a goal and a visible completion line")
    events = []
    visited = {}
    start = clock()

    class Step:
        async def ask(self, frame, goal):
            if frame.png != previous:
                self.saw_other = True
            self.before = frame
            self.reason = None
            lines = await ocr.ask(frame)
            if stream.epoch != epoch or stream.stopped.is_set():
                return {"label": None}
            if sum(h["text"].casefold() == terminal.casefold() for h in lines) == 1:
                self.reason = "verified"
                return {"label": None}
            prior = visited.get(frame.png, [])
            if events.count("sent") >= limit or (
                prior
                and (
                    len(prior) > 1
                    or prior[0] not in repeatable
                    or (frame.png == previous and not self.saw_other)
                )
            ):
                self.reason = "limit" if events.count("sent") >= limit else "loop"
                return {"label": None}
            inference = asyncio.create_task(model.ask(frame, goal))
            changed = asyncio.create_task(stream.changed_since(frame))
            try:
                done, _ = await asyncio.wait(
                    [inference, changed], return_when=asyncio.FIRST_COMPLETED
                )
                if changed in done:
                    return {"invalidated": True}
                out = inference.result()
                if out.get("label") and out["label"] not in allowed:
                    self.reason = "outside_scope"
                    return {"label": None}
                self.label = out.get("label")
                if prior and self.label != prior[0]:
                    self.reason = "loop"
                    return {"label": None}
                return out
            finally:
                inference.cancel()
                changed.cancel()
                await asyncio.gather(inference, changed, return_exceptions=True)

    previous = None
    for _ in range(limit + 1):
        step = Step()
        step.saw_other = False
        result = await decide(stream, ocr, step, goal, epoch=epoch)
        events.extend(result["events"])
        if not events or events[-1] != "sent":
            if events and events[-1] == "abstained" and step.reason:
                events[-1] = step.reason
            break
        previous = step.before.png
        visited.setdefault(previous, []).append(step.label)
    return dict(events=events, ms=round(1000 * (clock() - start)))
