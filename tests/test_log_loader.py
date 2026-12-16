import json
import tempfile
import unittest
from pathlib import Path

from ebm_eval.log_loader import load_simulation_directory, load_simulation_file


class TestLogLoader(unittest.TestCase):
    def test_loads_tau2_simulations_format_and_turn1_exit(self) -> None:
        payload = {
            "info": {
                "agent_info": {
                    "llm": "ollama/qwen2.5:3b-instruct-q4_K_M",
                }
            },
            "simulations": [
                {
                    "task_id": "0",
                    "trial": 0,
                    "termination_reason": "user_stop",
                    "reward_info": {"reward": 1.0},
                    "messages": [
                        {"role": "user", "content": "Please check my order."},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "get_order_details",
                                        "arguments": '{"order_id": "#W100"}',
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_1",
                            "content": "Error: Order #W100 not found",
                            "error": True,
                        },
                    ],
                },
                {
                    "task_id": "1",
                    "trial": 0,
                    "termination_reason": "user_stop",
                    "reward_info": {"reward": 0.0},
                    "messages": [
                        {"role": "user", "content": "###TRANSFER###"},
                    ],
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            sim_path = Path(tmp) / "qwen2.5-3b" / "INT4" / "simulation.json"
            sim_path.parent.mkdir(parents=True)
            sim_path.write_text(json.dumps(payload), encoding="utf-8")

            episodes = load_simulation_directory(Path(tmp))
            self.assertEqual(len(episodes), 2)
            self.assertEqual(episodes[0].model_family, "qwen2.5-3b")
            self.assertEqual(episodes[0].tier, "INT4")
            self.assertTrue(episodes[0].passed_raw)
            self.assertEqual(len(episodes[0].tool_events), 1)
            self.assertTrue(episodes[0].tool_events[0].is_error)
            self.assertFalse(episodes[0].premature_turn1_termination)
            self.assertTrue(episodes[1].premature_turn1_termination)

    def test_loads_trajectory_results_format(self) -> None:
        payload = {
            "domain": "retail",
            "agent_model": "ollama/llama3.2:3b-instruct-q8_0",
            "results": [
                {
                    "task_id": "5",
                    "trial_index": 0,
                    "reward": 1.0,
                    "messages": [
                        {"role": "user", "content": "Cancel order #W200"},
                        {"role": "assistant", "content": "Done."},
                    ],
                    "trajectory": [
                        {
                            "turn": 1,
                            "agent_action": {
                                "tool_name": "cancel_pending_order",
                                "arguments": {"order_id": "#W200", "reason": "no longer needed"},
                            },
                            "tool_output": {"status": "success"},
                        }
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            sim_path = Path(tmp) / "results.json"
            sim_path.write_text(json.dumps(payload), encoding="utf-8")

            episodes = load_simulation_file(sim_path)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(episodes[0].model_family, "llama3.2-3b")
            self.assertEqual(episodes[0].tier, "INT8")
            self.assertEqual(len(episodes[0].tool_events), 1)
            self.assertFalse(episodes[0].tool_events[0].is_error)


if __name__ == "__main__":
    unittest.main()
