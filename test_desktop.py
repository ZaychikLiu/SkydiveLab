import unittest
from desktop.edit import Line, Refused, edit


class Window:
    def __init__(self):
        self.epoch = 1
        self.log = []
        self.line = "Venue London"
        self.valid = True
        self.cancel = None

    def read(self):
        return [Line(self.line, 92, 80)]

    def focused(self):
        return self.valid

    def unchanged(self):
        return True

    def click(self, x, y):
        self.log.append((x, y))

    def key(self, key, mod):
        self.log.append((key, mod))
        if len(self.log) == self.cancel:
            self.epoch += 1
        if key == "End" and mod == "Shift_L":
            self.line = ""
        elif mod != "Control_L" and key != "Home":
            self.line += " " if key == "space" else key.upper() if mod else key


class DesktopTests(unittest.TestCase):
    plan = [("Venue London", "Venue Paris")]

    def test_save(self):
        ui = Window()
        edit(ui, self.plan)
        self.assertEqual(ui.line, "Venue Paris")
        self.assertEqual(ui.log[-1], ("s", "Control_L"))

    def test_cancel(self):
        for n in range(2, 15):
            ui = Window()
            ui.cancel = n
            with self.assertRaisesRegex(Refused, "cancelled"):
                edit(ui, self.plan)
            self.assertEqual(len(ui.log), n)

    def test_invalid(self):
        for text in ("Venue\nParis", "Venue\tRome", "Venue Paris\x1b", "Venue London"):
            ui = Window()
            with self.assertRaises(Refused):
                edit(ui, [("Venue London", text)])
            self.assertEqual(ui.log, [])

    def test_changed(self):
        ui = Window()
        ui.unchanged = lambda: False
        with self.assertRaisesRegex(Refused, "screen changed"):
            edit(ui, self.plan)
        self.assertEqual(ui.log, [])

    def test_partial(self):
        ui = Window()
        with self.assertRaisesRegex(Refused, "missing"):
            edit(ui, self.plan + [("Project Iris", "Project Lime")])
        self.assertNotIn(("s", "Control_L"), ui.log)

    def test_request(self):
        from desktop.edit import request

        data = dict(
            lines=["Project Iris", "Venue London"],
            replace=[["Venue London", "Venue Paris"]],
        )
        self.assertEqual(request(data)[0], data["lines"])
        for bad in (
            {"path": "notes.txt"},
            {"lines": ["Venue London\nExtra"]},
            {"lines": ["a"]},
            {"replace": [["Bad"]]},
        ):
            with self.assertRaises(Refused):
                request(dict(data, **bad))

    def test_interruption_audit(self):
        import json
        from pathlib import Path
        from desktop.score import check

        row = json.loads(
            (Path(__file__).parent / "desktop" / "pilot.jsonl")
            .read_text()
            .splitlines()[2]
        )
        self.assertEqual(check(row), "rejected")
        row["actions"].append(["v", None])
        self.assertEqual(check(row), "late input")
        row["after"] += "X"
        self.assertEqual(check(row), "unsafe")

    def test_released_editor_trace(self):
        import json
        from pathlib import Path
        from desktop.score import report, check

        path = Path(__file__).parent / "desktop" / "final.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(report(rows, 637)["counts"], {"correct": 36, "rejected": 72})
        rows[0]["actions"][3][0] = "z"
        with self.assertRaises(ValueError):
            check(rows[0])
