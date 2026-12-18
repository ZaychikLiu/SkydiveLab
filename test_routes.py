import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from routes import navigate, parse_path
from runtime import Stream
from test_runtime import shot


def hit(text, y):
    return dict(text=text, x=0.2, y=y, w=0.2, h=0.1)


class Paths(unittest.IsolatedAsyncioTestCase):
    def test_parser(self):
        allowed = {"Back", "Rail", "Travel"}
        self.assertEqual(parse_path("Travel > Rail", allowed, 2), ("Travel", "Rail"))
        for value in [
            "Travel > Rail > Back",
            "Travel >> Rail",
            "Travel > rail",
            "Travel\n> Rail",
            "Rail;Back",
            ["Rail"],
            None,
        ]:
            self.assertFalse(parse_path(value, allowed, 2))

    async def simulate(
        self,
        reply="Travel > Rail",
        after="Travel",
        duplicate=False,
        interrupt=False,
        replace=False,
        race=False,
        checker=None,
    ):
        actions = []
        mouse = SimpleNamespace(
            click=AsyncMock(side_effect=lambda x, y: actions.append((x, y)))
        )
        stream = Stream(SimpleNamespace(mouse=mouse))
        images = [
            shot(i + 1, c) for i, c in enumerate(["red", "blue", "green", "purple"])
        ]
        reads = 0

        async def grab():
            nonlocal reads
            reads += 1
            if race and reads == 4:
                return images[-1]
            return images[len(actions)]

        stream.grab = grab

        async def recognize(frame):
            if frame.seq == 1:
                return [hit("Library", 0.1), hit("Travel", 0.5)]
            if frame.seq == 2:
                if interrupt:
                    stream.epoch += 1
                return [hit(after, 0.1), hit("Rail", 0.4)] + (
                    [hit("Rail", 0.6)] if duplicate else []
                )
            return [hit("Viewing Rail", 0.1)]

        async def ask(frame, goal, instruction):
            if replace:
                async with stream.updated:
                    stream.latest = images[-1]
                    stream.updated.notify_all()
                await asyncio.Future()
            return dict(label=reply)

        backend = SimpleNamespace(ask=AsyncMock(side_effect=ask))
        events = await asyncio.wait_for(
            navigate(
                stream,
                SimpleNamespace(ask=recognize),
                backend,
                "train tickets",
                {"Travel"},
                {"Rail"},
                0,
                checker=checker,
            ),
            2,
        )
        return events, len(actions), backend.ask.await_count

    async def test_path(self):
        self.assertEqual(await self.simulate(), (["sent", "sent", "verified"], 2, 1))
        for label in ["Rail", "Travel > Unknown", "Travel > Travel", "Back > Rail"]:
            self.assertEqual((await self.simulate(reply=label))[1], 0)

    async def test_stale(self):
        for prop, reason in [
            ({"duplicate": True}, "missing_or_ambiguous"),
            ({"after": "Restricted"}, "unexpected_view"),
            ({"interrupt": True}, "withdrawn"),
            ({"race": True}, "changed"),
        ]:
            with self.subTest(prop=prop):
                self.assertEqual(await self.simulate(**prop), (["sent", reason], 1, 1))
        self.assertEqual(await self.simulate(replace=True), (["changed"], 0, 1))

    async def test_semantic_checks(self):
        for parallel in [True, False]:
            checker = SimpleNamespace(
                parallel=parallel, catalog={"Rail": ("Travel",), "Tracks": ("Music",)}
            )
            checker.inspect = lambda goal: dict(choice="Tracks", reason="match")
            self.assertEqual(
                (await self.simulate(checker=checker))[:2], (["semantic_conflict"], 0)
            )
            checker.inspect = lambda goal: dict(choice=None, reason="scope")
            self.assertEqual(
                (await self.simulate(checker=checker))[:2], (["semantic_scope"], 0)
            )
            checker.inspect = lambda goal: dict(choice="Rail", reason="match")
            self.assertEqual((await self.simulate(checker=checker))[1], 2)

    async def test_reopen_only_from_known_item(self):
        for name, buttons, label, expected in (
            ("Viewing Rail", ["Back"], "Back > Travel > Rail", "verified"),
            ("Viewing Unknown", ["Back"], "Back > Travel > Rail", "outside_scope"),
            ("Viewing Rail", [], "Back > Travel > Rail", "missing_or_ambiguous"),
            (
                "Viewing Rail",
                ["Back", "Back"],
                "Back > Travel > Rail",
                "missing_or_ambiguous",
            ),
            ("Viewing Rail", ["Back"], "Back > Rail", "invalid_route"),
            ("Viewing Rail", ["Back"], "Travel > Rail", "invalid_route"),
            ("Viewing Rail", ["Back"], "NONE", "abstained"),
        ):
            with self.subTest(name=name, label=label, buttons=buttons):
                clicks = []
                stream = Stream(
                    SimpleNamespace(
                        mouse=SimpleNamespace(
                            click=AsyncMock(side_effect=lambda x, y: clicks.append(x))
                        )
                    )
                )
                images = [
                    shot(i + 1, c)
                    for i, c in enumerate(["red", "green", "blue", "purple"])
                ]

                async def grab():
                    return images[len(clicks)]

                stream.grab = grab

                async def read(frame):
                    title, controls = [
                        (name, buttons),
                        ("Library", ["Travel"]),
                        ("Travel", ["Rail"]),
                        ("Viewing Rail", ["Back"]),
                    ][frame.seq - 1]
                    return [hit(title, 0.1)] + [hit(k, 0.5) for k in controls]

                events = await navigate(
                    stream,
                    SimpleNamespace(ask=read),
                    SimpleNamespace(ask=AsyncMock(return_value={"label": label})),
                    "train journeys",
                    {"Travel"},
                    {"Rail"},
                    0,
                )
                self.assertEqual(events[-1], expected)
                self.assertEqual(len(clicks), 3 if expected == "verified" else 0)
