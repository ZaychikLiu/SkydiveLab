import json, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from streaming import decode
from workflow_score import score
from workflow import run_goal
from test_runtime import shot
from runtime import Stream


async def lines(*parts):
    for part in parts:
        yield (
            b"data: "
            + (part if isinstance(part, bytes) else json.dumps(part).encode())
            + b"\n"
        )


def chunk(text, finish=None):
    return dict(choices=[dict(delta=dict(content=text), finish_reason=finish)])


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_complete(self):
        seen = Mock()
        self.assertEqual(
            await decode(lines(chunk("Ho"), chunk("tel", "stop"), b"[DONE]"), seen),
            "Hotel",
        )
        seen.assert_called_once()

    async def test_fail_closed(self):
        for body in [
            (chunk("Hotel", "stop"),),
            (chunk("H"), b"[DONE]"),
            (chunk("Ho", "length"), b"[DONE]"),
            (chunk("H", "stop"), chunk("otel"), b"[DONE]"),
            (chunk("H"), dict(error="no"), b"[DONE]"),
        ]:
            with self.assertRaises(ValueError):
                await decode(lines(*body), Mock())

    async def simulate(self, states, proposals, repeatable=(), limit=5):
        clicks = []
        stream = Stream(None)
        frames = [shot(i + 1, c) for i, c in enumerate(states)]

        async def grab():
            return frames[len(clicks)]

        async def commit(*args, **kwargs):
            clicks.append(args[1])
            return "sent"

        stream.grab = grab
        stream.commit = commit
        ocr = SimpleNamespace(
            ask=AsyncMock(return_value=[]), locate=AsyncMock(return_value=(3, 5))
        )
        model = SimpleNamespace(
            ask=AsyncMock(side_effect=[dict(label=s) for s in proposals])
        )
        result = await run_goal(
            stream,
            ocr,
            model,
            "navigate",
            "Done",
            {"Menu", "Back", "Open"},
            0,
            limit,
            repeatable=repeatable,
        )
        return result["events"]

    async def test_no_repeat_without_progress(self):
        self.assertEqual(
            await self.simulate(["white", "white"], ["Menu"], ["Menu"]),
            ["sent", "loop"],
        )

    async def test_bounded_return(self):
        states = ["white", "red", "white", "blue", "white"]
        choices = ["Menu", "Back", "Menu", "Back"]
        self.assertEqual(await self.simulate(states, choices), ["sent", "sent", "loop"])
        self.assertEqual(
            await self.simulate(states, choices, ["Menu"]), ["sent"] * 4 + ["loop"]
        )
        self.assertEqual(
            await self.simulate(states, ["Menu", "Back", "Open"], ["Menu"]),
            ["sent", "sent", "loop"],
        )
        self.assertEqual(
            await self.simulate(states, choices, ["Menu"], 1), ["sent", "limit"]
        )
        self.assertEqual(await self.simulate(states, ["Delete"]), ["outside_scope"])


class Scoring(unittest.TestCase):
    def test_baseline(self):
        rows = list(
            map(
                json.loads,
                (Path(__file__).parent / "results/workflow-baseline.jsonl")
                .read_text()
                .splitlines(),
            )
        )

        def check(data):
            return score(data, "deepseek-v4.1-flash", 511, 1)

        self.assertEqual(check(rows)["wins"]["scene"], 0)
        with self.assertRaises(ValueError):
            check(rows[:-1])
        with self.assertRaises(ValueError):
            check(rows + [rows[0]])
        rows[1]["actions"].append("Hotel")
        with self.assertRaises(ValueError):
            check(rows)
