"""Force withdrawal in the gap between a trusted Chrome click and its receipt."""

import asyncio
import json
from runtime import Stream, isolated
from workflow_bench import HTML, MENU


async def run(page, unused):
    for index in range(6):
        for drain in (False, True):
            await page.set_content(HTML)
            await page.evaluate("setup", MENU)
            stream = Stream(page)
            stream.drain_dispatch = drain
            frame = await stream.grab()
            started = asyncio.Event()
            receipts = []
            send = stream.dispatch

            async def delayed(f, x, y):
                answer = await send(f, x, y)
                started.set()
                await asyncio.sleep(0.04)
                receipts.append(answer)
                return answer

            stream.dispatch = delayed
            # Fixed point on Travel, identical in both arms.
            task = asyncio.create_task(stream.commit(frame, (80, 124), 0, whole=True))
            await asyncio.wait_for(started.wait(), 3)
            stream.epoch += 1
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            actions = await page.evaluate("actions")
            if (
                actions != ["Travel"]
                or not task.cancelled()
                or receipts != (["sent"] if drain else [])
            ):
                raise ValueError((actions, receipts))
            print(
                json.dumps(
                    dict(index=index, drain=drain, actions=actions, receipts=receipts)
                ),
                flush=True,
            )


if __name__ == "__main__":
    asyncio.run(isolated(run))
