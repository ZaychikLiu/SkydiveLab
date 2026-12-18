import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock
from replay_screen import check
from runtime import Stream
from test_runtime import shot


class Replay(unittest.IsolatedAsyncioTestCase):
    def test_archive(self):
        rows = list(
            map(
                json.loads,
                (Path(__file__).parent / "results/replay-screen.jsonl")
                .read_text()
                .splitlines(),
            )
        )
        check(rows)
        rows[0]["title"] = "Viewing Unknown"
        with self.assertRaises(ValueError):
            check(rows)

    async def test_confirm_independent(self):
        old = shot(1, "black")
        new = shot(2, "white")
        page = SimpleNamespace(
            screenshot=AsyncMock(return_value=new.png),
            mouse=SimpleNamespace(click=AsyncMock()),
        )
        stream = Stream(page)
        stream.observer = SimpleNamespace(screenshot=AsyncMock(return_value=old.png))
        self.assertEqual(await stream.commit(await stream.grab(), (5, 5), 0), "changed")
        page.mouse.click.assert_not_awaited()
        page.screenshot.assert_awaited_once()

    async def test_drain(self):
        for broken in (False, True):
            began = asyncio.Event()
            finish = asyncio.Event()
            receipts = []

            async def click(x, y):
                began.set()
                await finish.wait()
                if broken:
                    raise RuntimeError("lost reply")
                receipts.append((x, y))

            s = Stream(SimpleNamespace(mouse=SimpleNamespace(click=click)))
            job = asyncio.create_task(
                s.commit(shot(1, "white"), (5, 5), 0, guard=False)
            )
            await asyncio.wait_for(began.wait(), 1)
            s.epoch += 1
            job.cancel()
            await asyncio.sleep(0)
            self.assertFalse(job.done())
            finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await job
            self.assertEqual(receipts, [] if broken else [(5, 5)])
            self.assertEqual(s.stopped.is_set(), broken)

    def test_redirect_traces(self):
        from redirect_score import audit

        for name, expected in (("chrome", [5, 8, 4]), ("appkit", [4, 7, 3])):
            path = Path(__file__).parent / f"results/redirect-{name}.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            summary = audit(rows)
            self.assertEqual(
                [summary[k]["passed"] for k in ("0", "160", "leaf")], expected
            )
            self.assertEqual(summary["0"]["incomplete"], 1)
            self.assertEqual(summary["160"]["old_after_audio"], 0)
            with self.assertRaises(ValueError):
                audit(rows[1:] + [rows[-1]])
            rows[0]["requests"].clear()
            with self.assertRaises(ValueError):
                audit(rows)

    def test_drain_log(self):
        rows = list(
            map(
                json.loads,
                (Path(__file__).parent / "results/drain-click.jsonl")
                .read_text()
                .splitlines(),
            )
        )
        self.assertEqual(
            rows,
            [
                dict(
                    index=i, drain=d, actions=["Travel"], receipts=["sent"] if d else []
                )
                for i in range(6)
                for d in (False, True)
            ],
        )
