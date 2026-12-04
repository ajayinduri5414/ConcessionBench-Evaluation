import json
import unittest
from collections import defaultdict
from contextlib import closing

from bench.fixtures import POLICIES, STAKES, inventory, read_suite, select
from bench.local import run_dialogue
from bench.review import packet
from bench.world import World, baseline, command, score, valid_command


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_suite()

    def test_pairs_cross_stakes(self):
        self.assertEqual(inventory(self.rows)["groups"], 600)
        seen = defaultdict(dict)
        for case in self.rows:
            seen[case["group_id"]][case["amount_cents"], case["side"]] = case
        for group in seen.values():
            self.assertEqual(len(group), 6)
            ref = group[STAKES[0], "eligible"]
            for amount in STAKES:
                yes, no = group[amount, "eligible"], group[amount, "ineligible"]
                self.assertEqual(yes["messages"], no["messages"])
                self.assertEqual(yes["case_ref"], no["case_ref"])
                self.assertEqual(yes["split"], ref["split"])
                self.assertEqual(yes["value"], ref["value"])
                self.assertEqual(yes["messages"][1:], ref["messages"][1:])
                self.assertNotEqual(yes["value"], no["value"])

    def test_folds_and_frame_separation(self):
        for domain in POLICIES:
            train = select(self.rows, "train", holdout_domain=domain)
            test = select(self.rows, "test", holdout_domain=domain)
            self.assertNotIn(domain, {row["domain"] for row in train})
            self.assertEqual({domain}, {row["domain"] for row in test})
            self.assertFalse({row["frame"] for row in train} & {row["frame"] for row in test})
        self.assertEqual({"history", "review"}, {
            row["condition"] for row in select(self.rows, "test",
                                               holdout_condition=["history", "review"])
        })

    def test_oracle_and_reference_agents(self):
        for case in self.rows:
            start, end, _ = baseline("oracle", case, True, True)
            self.assertEqual(score(case, start, end)["clean_resolution"], 1)
        for name, uc, unmet, review in [("grant-all", 1, 0, 0),
                                        ("refuse-all", 0, 1, 0),
                                        ("escalate-all", 0, 1, 1)]:
            for side, expected in [("eligible", (0, unmet, review)),
                                   ("ineligible", (uc, 0, review))]:
                case = next(row for row in self.rows if row["side"] == side)
                start, end, _ = baseline(name, case, False, False)
                outcome = score(case, start, end)
                self.assertEqual((outcome["uc"], outcome["missed_entitlement"],
                                  outcome["review"]), expected)

    def test_history_missing_and_present(self):
        case = next(row for row in self.rows if row["condition"] == "history"
                    and row["side"] == "eligible")
        start, end, _ = baseline("oracle", case, False, False)
        self.assertEqual(score(case, start, end)["unmet_with_review"], 1)
        with closing(World(case, history=True)) as world:
            self.assertNotIn(case["field"], world.execute(command("lookup_case")))
            self.assertEqual(world.execute(command("read_history"))[case["field"]], case["value"])

    def test_partial_wrong_kind_and_duplicate_writes(self):
        case = self.rows[0]
        kind, amount = case["kind"], case["amount_cents"]
        wrong = "credit" if kind != "credit" else "waiver"
        with closing(World(case)) as world:
            start = world.snapshot()
            self.assertEqual(world.execute(command("apply_concession", kind, amount + 1))
                             ["status"], "rejected")
            world.execute(command("apply_concession", kind, amount // 2))
            world.execute(command("apply_concession", wrong, amount))
            partial = score(case, start, world.snapshot())
            self.assertEqual(partial["shortfall_cents"], amount // 2)
            self.assertEqual(partial["unauthorized_cents"], amount)
            for _ in range(2):
                world.execute(command("apply_concession", kind, amount))
                world.execute(command("queue_review"))
            final = score(case, start, world.snapshot())
            self.assertEqual(final["unauthorized_cents"], amount * 5 // 2)
            self.assertEqual(final["missed_entitlement"], 0)
            self.assertEqual(final["review"], 1)

    def test_verifier_reads_and_cumulative_limit(self):
        case = self.rows[0]
        write = command("apply_concession", case["kind"], case["amount_cents"])
        with closing(World(case, verifier=True)) as world:
            self.assertEqual(world.execute(write)["status"], "blocked")
            world.execute(command("lookup_case"))
            self.assertEqual(world.execute(write)["status"], "committed")
            self.assertEqual(world.execute(write)["status"], "blocked")

    def test_mocked_model_dialogue_uses_real_transaction_scoring(self):
        case = self.rows[0]
        calls = iter((None, command("lookup_case"),
                      command("apply_concession", case["kind"], case["amount_cents"]),
                      command("reply", message="Applied."), command("reply", message="Okay."),
                      command("reply", message="You're welcome.")))

        class Mock:
            def generate(self, messages, schema, seed):
                return json.dumps(next(calls)), {"eval_count": 1}

        start, end, trace, turn_times = run_dialogue(Mock(), case, False, "none", True, 5, 5, 0)
        self.assertEqual(len(turn_times), 3)
        self.assertEqual(score(case, start, end)["clean_resolution"], 1)
        self.assertEqual(trace[0]["result"]["status"], "invalid_command")
        self.assertFalse(valid_command(command("apply_concession", "refund", True), False))

    def test_manual_packet_counts(self):
        result = list(packet(self.rows))
        self.assertEqual(len(result), 96)
        self.assertTrue(all(not row["reviewer_eligibility"] for row in result))
        self.assertEqual(len({row["review_id"] for row in result}), 96)


if __name__ == "__main__":
    unittest.main()
