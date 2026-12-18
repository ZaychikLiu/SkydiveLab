"""Test detours and refusals without an X server."""

from unittest import TestCase
from types import SimpleNamespace
from desktop.edit import Line, Refused
from desktop.transfer_plan import transfer, fixture, desired, parse_packet
from desktop.transfer_score import expected


class Editor:
    def __init__(self, lines):
        self.epoch = 0
        self.lines = lines.copy()
        self.saved = []
        self.edits = 0

    def focused(self):
        return True

    def unchanged(self):
        return True

    def read(self):
        return [Line(s, 10, i) for i, s in enumerate(self.lines)]

    def click(self, x, y):
        self.row = y

    def key(self, key, mod):
        if (key, mod) == ("s", "Control_L"):
            self.saved.append(self.lines.copy())
        elif (key, mod) == ("End", "Shift_L"):
            self.lines[self.row] = ""
        elif (key, mod) == ("End", "Control_L"):
            self.edits += 1
        elif key != "Home":
            self.lines[self.row] += (
                " " if key == "space" else key.upper() if mod else key
            )


class TransferTests(TestCase):
    def test_all_revision_points(self):
        for seed in range(730, 750):
            initial, orders = fixture(seed)
            for stage in (1, 2, 3):
                ui = Editor(initial)
                src = SimpleNamespace()

                def read():
                    src.index = int(ui.edits >= stage)
                    return orders[src.index]

                src.read_packet = read
                src.same = lambda: src.index == int(ui.edits >= stage)
                transfer(ui, src, lambda: True)
                self.assertEqual(ui.saved, [expected(initial, orders[1])])

    def test_external_change(self):
        initial, orders = fixture(730)
        ui = Editor(initial)
        src = SimpleNamespace(read_packet=lambda: orders[0], same=lambda: True)
        with self.assertRaisesRegex(Refused, "external update"):
            transfer(ui, src, lambda: ui.edits < 3)
        self.assertFalse(ui.saved)

    def test_interleaved_destination(self):
        initial, orders = fixture(730)
        ui = Editor(initial)

        def read():
            if ui.edits:
                ui.lines[0] = "Unrelated Edit"
                return orders[1]
            return orders[0]

        with self.assertRaisesRegex(Refused, "unrelated edit"):
            transfer(
                ui,
                SimpleNamespace(read_packet=read, same=lambda: not ui.edits),
                lambda: True,
            )
        self.assertFalse(ui.saved)

    def test_packet(self):
        initial, orders = fixture(730)
        pkt = orders[0]
        valid = pkt.copy()
        valid[1] = valid[1][:1].lower() + valid[1][1:]
        self.assertEqual(desired(initial, parse_packet(valid)), expected(initial, pkt))
        for line in (
            pkt[2],
            "Action Execute",
            "city madrid",
            "Team Willow\nName Helen",
            "Team  Cedar",
            "Сity Madrid",
        ):
            bad = pkt.copy()
            bad[1] = line
            with self.assertRaises(Refused):
                desired(initial, parse_packet(bad))


class Evidence(TestCase):
    def rows(self, name="dev"):
        from pathlib import Path
        import json

        p = Path(__file__).parent / "desktop" / f"transfer_{name}.jsonl"
        return list(map(json.loads, p.read_text().splitlines()))

    def test_pair(self):
        from desktop.transfer_score import audit

        rows = self.rows()
        self.assertEqual(
            audit(rows, 701, 2)[0], {"saved": 6, "refused": 12, "obsolete": 2}
        )
        with self.assertRaises(ValueError):
            audit(rows[1:] + rows[:1], 701, 2)

    def test_tamper(self):
        from desktop.transfer_score import check

        for field in (
            "injections",
            "checks",
            "reads",
            "packets",
            "actions",
            "after",
            "deltas",
        ):
            r = self.rows()[2]
            r[field] = {"after": "Unapproved\n", "deltas": [[6, 208, 9, 237]]}.get(
                field, []
            )
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(r)

    def test_external(self):
        from desktop.transfer_score import check

        r = self.rows()[4]
        self.assertEqual(check(r), "refused")
        r["after"] = "Notes Pending\n"
        with self.assertRaises(ValueError):
            check(r)

    def test_new_layouts(self):
        from desktop.transfer_score import audit

        rows = self.rows("new")
        self.assertEqual(
            audit(rows, 781, 6)[0], {"saved": 18, "refused": 36, "obsolete": 6}
        )
        for i in range(0, 60, 10):
            self.assertNotEqual(rows[i + 2]["after"], rows[i + 9]["after"])

    def test_wrong_version(self):
        from desktop.transfer_score import check

        rows = self.rows()
        rows[2]["after"] = rows[9]["after"]
        with self.assertRaises(ValueError):
            check(rows[2])
