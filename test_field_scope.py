from copy import deepcopy
import json
import unittest
from types import SimpleNamespace

from desktop.edit import Refused
from desktop.scope import parse, authorized, agree
from desktop.scope_score import ROOT, lines, desktop, record, language
from desktop.transfer_plan import desired, full_fixture, transfer
from test_transfer import Editor


class Scope(unittest.TestCase):
    def test_format(self):
        for bad in (
            "City,City",
            "City\nTeam",
            "City, Team,",
            "city",
            "City > Team",
            "Anything",
            "NONE,City",
            None,
        ):
            self.assertIsNone(parse(bad))
        self.assertEqual(parse("Team, City"), ["City", "Team"])
        self.assertEqual(parse("NONE"), [])

    def test_paired(self):
        saved = lines(ROOT / "scope_v3.jsonl")[0]
        self.assertEqual(authorized(saved), ("City",))
        for field, v in (
            ("status", 503),
            ("finish", "length"),
            ("model_returned", "other"),
            ("response", "Team"),
            ("version", 1),
        ):
            rows = deepcopy(saved)
            rows[0][field] = v
            self.assertFalse(authorized(rows))
        with self.assertRaises(ValueError):
            authorized([saved[0]] * 2)

    def test_agreed_error(self):
        bad = lines(ROOT / "scope_fresh1.jsonl")[13]
        self.assertEqual(agree(bad), ["City", "Team"])
        self.assertFalse(authorized(bad))

    def test_revoke(self):
        rows, packet = full_fixture(836)
        ui = Editor(rows)
        src = SimpleNamespace(read_packet=lambda: packet, same=lambda: True)
        with self.assertRaisesRegex(Refused, "no authorization"):
            transfer(
                ui, src, lambda: True, authorize=lambda: () if ui.edits else ("Team",)
            )
        self.assertEqual(ui.edits, 1)
        self.assertEqual(ui.saved, [])

    def test_restore(self):
        rows, packet = full_fixture(836)
        ui = Editor(rows)
        src = SimpleNamespace(read_packet=lambda: packet, same=lambda: True)
        transfer(
            ui,
            src,
            lambda: True,
            authorize=lambda: ("Team",) if ui.edits else ("City",),
        )
        self.assertEqual(
            ui.saved, [[s if not s.startswith("Team ") else "Team Cedar" for s in rows]]
        )
        self.assertEqual(ui.edits, 3)

    def test_bad_other_field(self):
        rows, packet = full_fixture(837)
        for bad in ("Execute Action", "Color orange", "Team Cedar"):
            changed = [
                "Update Ready",
                "City Madrid",
                "Name David",
                "Month June",
                "Team Cedar",
                bad,
                "End Update",
            ]
            with self.assertRaises(Refused):
                desired(rows, changed, ("City",))
        with self.assertRaises(Refused):
            desired(rows, packet, ())

    def test_file(self):
        requests = json.loads((ROOT / "requests.json").read_text())
        pairs = lines(ROOT / "scope_v1.jsonl")
        rows = lines(ROOT / "run_scope_v1.jsonl")
        self.assertEqual(desktop(rows, requests, pairs, 836)["correct", "correct"], 3)
        bad = deepcopy(rows[32])
        bad["after"] = rows[1]["after"]
        with self.assertRaises(ValueError):
            record(bad, requests, pairs)
        pairs[0][0]["goal"] = "sync all"
        with self.assertRaises(ValueError):
            language(requests, pairs, 1)

    def test_runs(self):
        for group, n in (("v1", 13), ("v3", 16), ("fresh1", 2), ("fresh3", 6)):
            req = json.loads(
                (
                    ROOT
                    / (
                        "fresh_requests.json"
                        if group.startswith("fresh")
                        else "requests.json"
                    )
                ).read_text()
            )
            pairs = lines(ROOT / f"scope_{group}.jsonl")
            language(req, pairs, int(group[-1]))
            rows = lines(ROOT / f"run_scope_{group}.jsonl")
            summary = desktop(rows, req, pairs, 836)
            self.assertEqual(summary["single", "correct"], n)
            self.assertEqual(summary["single", "withheld"], len(req) // 2)
            self.assertFalse(any(status == "wrong" for mode, status in summary))
            if len(req) == 32:
                self.assertEqual(summary["correct", "correct"], 3)
                self.assertEqual(summary["withdraw", "withheld"], 2)
                self.assertEqual(summary["outside", "withheld"], 1)
                self.assertEqual(summary["lost", "withheld"], 1)
                for idx in (-3, -4):
                    bad = deepcopy(rows[idx])
                    bad["packets"] = []
                    with self.assertRaises(ValueError):
                        record(bad, req, pairs)
