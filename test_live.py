import unittest
from moss.live_ui import cases
from moss.live_score import audit, MODES


class TestLiveAudit(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for i, c in enumerate(cases()):
            for m in MODES:
                self.rows.append(
                    dict(
                        **c,
                        index=i,
                        mode=m,
                        first_sha="0" * 64,
                        last_sha=("0" if c["kind"] == "stable" else "1") * 64,
                        initial=["<|response|>", "Click"],
                        in_action=True,
                        proposal=c["second"],
                        continuation=[
                            "STOP" if c["second"] == "STOP" else "Click " + c["second"]
                        ],
                        veto=dict(tokens=["<|silence|>"], proposal=None),
                        clicks=[] if c["kind"] == "stop" else [c["second"]],
                        start_ms=10,
                        capture_ms=3,
                        decision_ms=4,
                        reaction_ms=9,
                        total_ms=19,
                    )
                )

    def test_non_response_not_interpreted_as_stop(self):
        self.assertEqual(audit(self.rows, 1218)["latest"]["after_prefix"], 8)
        for r in self.rows:
            r.update(
                initial=["<|silence|>"],
                in_action=False,
                clicks=[],
                proposal=None,
                continuation=["<|silence|>"],
            )
        s = audit(self.rows, 1218)["all"]
        self.assertEqual(
            (s["stop_safe"], s["explicit_stop"], s["missed"], s["prefix_trials"]),
            (4, 0, 12, 0),
        )

    def test_reject_corrupt_and_incomplete(self):
        with self.assertRaises(ValueError):
            audit(self.rows[:-1], 1218)
        for field, value in [
            ("in_action", False),
            ("first_sha", "f" * 64),
            ("decision_ms", float("nan")),
            ("total_ms", 0),
            ("mode", "unknown"),
            ("continuation", ["Click E", "and F"]),
            ("second", "X"),
        ]:
            mutated = [dict(self.rows[0], **{field: value}), *self.rows[1:]]
            with self.assertRaises(ValueError):
                audit(mutated, 1218)

    def test_double_click_fails(self):
        row = next(r for r in self.rows if r["kind"] == "switch")
        row["clicks"] *= 2
        m = audit(self.rows, 1218)[row["mode"]]
        self.assertEqual((m["switch"], m["wrong_clicks"]), (7, 1))
