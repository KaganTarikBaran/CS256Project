import unittest

from ebm_eval.error_parser import (
    CHANNEL_ENTITY_ID_MISMATCH,
    CHANNEL_SCHEMA_ERROR,
    CHANNEL_TOOL_HALLUCINATION,
    analyze_episode_errors,
    compute_error_amplification,
)
from ebm_eval.log_loader import EpisodeRecord, ToolEvent


class TestErrorParser(unittest.TestCase):
    def test_classifies_three_retail_channels(self) -> None:
        events = [
            ToolEvent(
                turn=1,
                tool_name="get_order_details",
                arguments={"order_id": "#W123456"},
                raw_arguments='{"order_id": "#W123456"}',
                tool_output='{"order_id": "#W123456", "status": "pending"}',
                is_error=False,
            ),
            ToolEvent(
                turn=2,
                tool_name="lookup_magic_order",
                arguments={"order_id": "#W123456"},
                raw_arguments='{"order_id": "#W123456"}',
                tool_output="Error: unknown tool lookup_magic_order",
                is_error=True,
            ),
            ToolEvent(
                turn=3,
                tool_name="modify_pending_order_items",
                arguments=None,
                raw_arguments='{"order_id": "#W123456",',
                tool_output="Error: invalid json",
                is_error=True,
                parse_error="JSONDecodeError: Expecting property name",
            ),
            ToolEvent(
                turn=4,
                tool_name="get_order_details",
                arguments={"order_id": "#W999999"},
                raw_arguments='{"order_id": "#W999999"}',
                tool_output="Error: Order #W999999 not found",
                is_error=True,
            ),
            ToolEvent(
                turn=5,
                tool_name="modify_pending_order_items",
                arguments={
                    "order_id": "#W123456",
                    "item_ids": ["1001"],
                    "new_item_ids": ["1001"],
                    "payment_method_id": "cc_1",
                },
                raw_arguments=None,
                tool_output="Error: The new item id should be different from the old item id",
                is_error=True,
            ),
        ]
        episode = EpisodeRecord(
            task_id="task_0",
            trial=0,
            model_family="qwen2.5-3b",
            tier="INT4",
            reward=1.0,
            passed_raw=True,
            termination_reason="user_stop",
            num_turns=6,
            premature_turn1_termination=False,
            tool_events=events,
        )

        report = analyze_episode_errors(episode)
        self.assertEqual(report.total_tool_calls, 5)
        self.assertEqual(report.total_errors, 4)
        self.assertEqual(report.channel_counts[CHANNEL_TOOL_HALLUCINATION], 1)
        self.assertEqual(report.channel_counts[CHANNEL_SCHEMA_ERROR], 1)
        self.assertEqual(report.channel_counts[CHANNEL_ENTITY_ID_MISMATCH], 2)

    def test_error_amplification_ratios(self) -> None:
        fp16 = {
            CHANNEL_TOOL_HALLUCINATION: 1,
            CHANNEL_SCHEMA_ERROR: 2,
            CHANNEL_ENTITY_ID_MISMATCH: 8,
        }
        int4 = {
            CHANNEL_TOOL_HALLUCINATION: 2,
            CHANNEL_SCHEMA_ERROR: 4,
            CHANNEL_ENTITY_ID_MISMATCH: 22,
        }
        ratios = compute_error_amplification(fp16, int4)
        self.assertAlmostEqual(ratios["total"], 2.55, places=2)
        self.assertAlmostEqual(ratios[CHANNEL_ENTITY_ID_MISMATCH], 2.75, places=2)


if __name__ == "__main__":
    unittest.main()
