import unittest

from ebm_eval.log_loader import EpisodeRecord, ToolEvent
from ebm_eval.scorer import evaluate_all_episodes


def _make_episode(
    task_id: str,
    tier: str,
    passed: bool,
    num_entity_errors: int,
    trial: int = 0,
    premature: bool = False,
) -> EpisodeRecord:
    events = [
        ToolEvent(
            turn=i + 1,
            tool_name="get_order_details",
            arguments={"order_id": f"#W00{i}"},
            raw_arguments=None,
            tool_output="Error: Order not found",
            is_error=True,
        )
        for i in range(num_entity_errors)
    ]
    return EpisodeRecord(
        task_id=task_id,
        trial=trial,
        model_family="qwen2.5-3b",
        tier=tier,
        reward=1.0 if passed else 0.0,
        passed_raw=passed,
        termination_reason="user_stop",
        num_turns=2 if premature else 8,
        premature_turn1_termination=premature,
        tool_events=events,
    )


class TestScorer(unittest.TestCase):
    def test_offline_budget_masking_and_continuous_k_curve(self) -> None:
        episodes = [
            _make_episode("t1", "FP16", passed=True, num_entity_errors=0),
            _make_episode("t2", "FP16", passed=True, num_entity_errors=1),
            _make_episode("t3", "FP16", passed=False, num_entity_errors=2),
            _make_episode("t1", "INT4", passed=True, num_entity_errors=1),
            _make_episode("t2", "INT4", passed=True, num_entity_errors=5),
            _make_episode("t3", "INT4", passed=False, num_entity_errors=4),
        ]

        results = evaluate_all_episodes(episodes, standard_k=10, strict_k=2, max_k=10)
        qwen_tiers = {s.tier: s for s in results["qwen2.5-3b"]}

        fp16 = qwen_tiers["FP16"]
        int4 = qwen_tiers["INT4"]

        self.assertAlmostEqual(fp16.standard_pass_rate_pct, 66.67, places=2)
        self.assertAlmostEqual(fp16.strict_pass_rate_pct, 66.67, places=2)
        self.assertAlmostEqual(fp16.masking_gap_pct, 0.0, places=2)

        self.assertAlmostEqual(int4.standard_pass_rate_pct, 66.67, places=2)
        self.assertAlmostEqual(int4.strict_pass_rate_pct, 33.33, places=2)
        self.assertAlmostEqual(int4.masking_gap_pct, -33.34, places=2)

        k_values = [int4.k_curve_pct[k] for k in range(0, 11)]
        for prev, curr in zip(k_values, k_values[1:]):
            self.assertLessEqual(prev, curr)
        self.assertAlmostEqual(int4.k_curve_pct[0], 0.0, places=2)
        self.assertAlmostEqual(int4.k_curve_pct[1], 33.33, places=2)
        self.assertAlmostEqual(int4.k_curve_pct[5], 66.67, places=2)

    def test_multi_trial_reliability_metrics(self) -> None:
        episodes = [
            _make_episode("t1", "INT4", passed=True, num_entity_errors=1, trial=0),
            _make_episode("t2", "INT4", passed=True, num_entity_errors=1, trial=0),
            _make_episode("t1", "INT4", passed=True, num_entity_errors=1, trial=1),
            _make_episode("t2", "INT4", passed=True, num_entity_errors=4, trial=1),
            _make_episode("t1", "INT4", passed=True, num_entity_errors=0, trial=2),
            _make_episode("t2", "INT4", passed=False, num_entity_errors=5, trial=2),
        ]

        results = evaluate_all_episodes(episodes, standard_k=10, strict_k=2, max_k=10)
        summary = results["qwen2.5-3b"][0]
        self.assertEqual(summary.num_trials, 3)
        self.assertEqual(summary.num_unique_tasks, 2)
        self.assertAlmostEqual(summary.strict_reliability.pass_hat_k_pct, 50.0, places=2)
        self.assertGreater(summary.strict_reliability.std_pct, 0.0)
        self.assertGreater(summary.strict_reliability.ci95_half_width_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
