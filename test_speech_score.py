import json
from pathlib import Path
from unittest import TestCase
from speech_score import audit, check


class SpeechAudit(TestCase):
    def setUp(self):
        self.rows = [
            json.loads(x)
            for x in (Path(__file__).parent / "results/speech-minimax.jsonl")
            .read_text()
            .splitlines()
        ]

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            audit(self.rows[1:] + [self.rows[1]])

    def test_invented_action(self):
        row = self.rows[0]
        row["actions"].append("Travel")
        with self.assertRaises(ValueError):
            check(row)

    def test_missing_receipt(self):
        row = next(x for x in self.rows if x["actions"])
        row["log"] = [e for e in row["log"] if e[1] != "receipt"]
        with self.assertRaises(ValueError):
            check(row)

    def test_relabel_epoch(self):
        row = next(x for x in self.rows if x["actions"])
        next(e for e in row["log"] if e[1] == "dispatch")[2] = 3
        with self.assertRaises(ValueError):
            check(row)
