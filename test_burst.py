import unittest
from moss.burst_score import audit, score, verify


class Burst(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            mode="stream",
            changes=[15, 55, 101],
            updates=[1, 2, 3],
            total_ms=125,
            elapsed_ms=130,
            events=[dict(ms=124, label="F")],
            second="F",
            ok=True,
            proposals=[
                dict(
                    sha="a",
                    seen=241,
                    tokens=["Click E"],
                    prefix=["Click"],
                    ms=85,
                    label="E",
                    discard=True,
                ),
                dict(
                    sha="b",
                    seen=482,
                    tokens=[" F"],
                    prefix=[" F"],
                    ms=119,
                    label="F",
                    discard=False,
                ),
            ],
        )

    def test_partial(self):
        verify(self.row)
        self.row["proposals"][0]["prefix"] = ["STOP"]
        with self.assertRaises(ValueError):
            verify(self.row)

    def test_guard(self):
        self.row["proposals"][0]["discard"] = False
        with self.assertRaises(ValueError):
            verify(self.row)

    def test_early(self):
        self.row["events"][0]["ms"] = 100
        self.assertFalse(score(self.row))
        with self.assertRaises(ValueError):
            verify(self.row)

    def test_stop(self):
        self.row.update(second="STOP", events=[])
        self.assertFalse(score(self.row))
        self.row["proposals"][-1].update(tokens=["STOP"], label="STOP")
        verify(self.row)
        self.row["changes"][-1] = 140
        self.assertFalse(score(self.row))

    def test_kv(self):
        self.row["proposals"][1]["seen"] = 241
        with self.assertRaises(ValueError):
            verify(self.row)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            audit([], 8221)


class Archived(unittest.TestCase):
    def load(self, name):
        import json
        from pathlib import Path

        path = Path(__file__).parent / "results" / ("moss-" + name + ".jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_remove_guard(self):
        data = self.load("interrupt")
        meta = data.pop()
        del data[0]["proposals"][0]["guard"]
        with self.assertRaisesRegex(ValueError, "missing guard"):
            audit(data, meta["seed"], meta["modes"])

    def test_false_vote(self):
        from moss.repeat_score import audit as check_pairs

        data = self.load("repeat")
        meta = data.pop()
        data[0]["records"][-1]["safe"] = "F"
        with self.assertRaisesRegex(ValueError, "vote"):
            check_pairs(data, meta["seed"])

    def test_oracle(self):
        data = self.load("interrupt")
        meta = data.pop()
        data[0]["updates"][2][2] = 2000
        with self.assertRaisesRegex(ValueError, "schedule"):
            audit(data, meta["seed"], meta["modes"])
