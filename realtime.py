"""Live, cancellable visual decisions with strict scene validation."""

import asyncio
import argparse
import json
import shlex
import sys
from runtime import Worker, isolated, clock


class WatchWorker:
    """For stable layouts only. Interrupt a pending subprocess on pixel changes."""

    def __init__(self, worker, stream):
        self.worker = worker
        self.stream = stream

    async def ask(self, frame, goal):
        answer = asyncio.create_task(self.worker.ask(frame, goal))
        changed = asyncio.create_task(self.stream.changed_since(frame))
        try:
            done, _ = await asyncio.wait(
                [answer, changed], return_when=asyncio.FIRST_COMPLETED
            )
            if answer in done:
                return answer.result()
        finally:
            answer.cancel()
            changed.cancel()
            await asyncio.gather(answer, changed, return_exceptions=True)
        await self.worker.close()
        await self.worker.open(*self.worker.command)
        return {"invalidated": True}


def instruction_matches(hits, prefix, name):
    """Use only for user-specified UI contracts with a unique instruction line."""
    prefix = prefix.strip().casefold() + " "
    found = [
        x["text"].strip().casefold()[len(prefix) :].strip()
        for x in hits
        if x["text"].strip().casefold().startswith(prefix)
    ]
    return found == [name.strip().casefold()]


def decide(stream, ocr, worker, goal, retries=2, ttl=12, prefix=None, *, epoch=None):
    """Bind the command before the event loop can schedule a cancellation."""
    return _decide(
        stream,
        ocr,
        worker,
        goal,
        retries,
        ttl,
        prefix,
        stream.epoch if epoch is None else epoch,
        clock(),
    )


async def _decide(stream, ocr, worker, goal, retries, ttl, prefix, epoch, start):
    """Discard an old reply even when its proposed button is still visible."""
    events = []
    # A literal click belongs to this view. Never retry it on another record.
    if goal.lower().startswith("click "):
        retries = 0
    for _ in range(retries + 1):
        if stream.stopped.is_set() or epoch != stream.epoch:
            events.append("withdrawn")
            break
        frame = await stream.grab()
        if epoch != stream.epoch:
            events.append("withdrawn")
            break
        if goal.lower().startswith("click "):
            name = goal[6:].strip()
        else:
            if worker is None:
                raise ValueError("A model worker is required for natural language")
            out = await worker.ask(frame, goal)
            if out.get("invalidated"):
                events.append("interrupted_replan")
                continue
            if out.get("status", 200) != 200 or out.get("finish", "stop") != "stop":
                events.append("provider_error")
                break
            name = out.get("label")
        if stream.epoch != epoch or stream.stopped.is_set():
            events.append("withdrawn")
            break
        if clock() - start > ttl:
            events.append("expired")
            break
        fresh = await stream.grab()
        if fresh.differs(frame):
            events.append("replan" if retries else "changed")
            continue
        if not name:
            events.append("abstained")
            break
        if prefix and not instruction_matches(await ocr.ask(fresh), prefix, name):
            events.append("instruction_conflict")
            continue
        pt = await ocr.locate(fresh, name)
        if not pt:
            events.append("ambiguous_or_missing")
            break
        # Strict mode deliberately rejects unrelated UI animations.
        status = await stream.commit(
            fresh, pt, epoch, whole=True, ttl=min(1.5, ttl - (fresh.started - start))
        )
        events.append(status)
        if status not in ("changed", "resize"):
            break
    return dict(events=events, ms=round((clock() - start) * 1000))


async def interactive(page, stream):
    from agent import DEMO

    await page.set_content(DEMO)
    await page.evaluate("""() => addEventListener('keydown', e=>{
        if (e.key==='Escape') haltAgent()
    },true)""")
    ocr = await Worker().open(args.ocr)
    model = await Worker().open(*shlex.split(args.worker)) if args.worker else None
    pump = asyncio.create_task(stream.pump(12))
    queue = asyncio.Queue(maxsize=1)
    loop = asyncio.get_running_loop()

    interrupt = asyncio.Event()

    def receive():
        line = sys.stdin.readline()
        stream.epoch += 1
        interrupt.set()
        if not line or line.strip().lower() == "quit":
            stream.stop()
            return
        if queue.full():
            queue.get_nowait()
        if line.strip().lower() not in ("stop", ""):
            queue.put_nowait((stream.epoch, line.strip()))

    async def consume():
        nonlocal ocr, model
        while not stream.stopped.is_set():
            epoch, goal = await queue.get()
            interrupt.clear()
            active_worker = (
                WatchWorker(model, stream) if model and args.watch else model
            )
            active = asyncio.create_task(
                decide(
                    stream, ocr, active_worker, goal, prefix=args.prefix, epoch=epoch
                )
            )
            signal = asyncio.create_task(interrupt.wait())
            try:
                done, _ = await asyncio.wait(
                    [active, signal], return_when=asyncio.FIRST_COMPLETED
                )
                if active in done:
                    print(json.dumps(active.result()), flush=True)
                    continue
            finally:
                active.cancel()
                signal.cancel()
                await asyncio.gather(active, signal, return_exceptions=True)
            # Never read a previous command's delayed JSON line as a new reply.
            await ocr.close()
            ocr = await Worker().open(args.ocr)
            if model:
                await model.close()
                model = await Worker().open(*shlex.split(args.worker))
            print('{"events":["interrupted"]}', flush=True)

    loop.add_reader(sys.stdin, receive)
    consumer = asyncio.create_task(consume())
    stopped = asyncio.create_task(stream.stopped.wait())
    print("Ready. Enter click LABEL, stop, quit, or a goal with --worker.", flush=True)
    try:
        done, _ = await asyncio.wait(
            [consumer, stopped, pump], return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            task.result()
    finally:
        loop.remove_reader(sys.stdin)
        stream.stop()
        for t in [consumer, stopped, pump]:
            t.cancel()
        await asyncio.gather(consumer, stopped, pump, return_exceptions=True)
        await ocr.close()
        if model:
            await model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker")
    p.add_argument("--ocr", default="./vision")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--prefix", help="Require one line PREFIX LABEL in the screenshot")
    p.add_argument("--channel", choices=["chrome", "chromium"], default="chrome")
    args = p.parse_args()
    asyncio.run(isolated(interactive, True, args.channel))
