import json
import tempfile
import unittest
from pathlib import Path

from ebm_eval.cli import main


class TestRunnerAndCli(unittest.TestCase):
    def test_sweep_dry_run_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proposed_dir = Path(tmp) / "proposed"
            rc = main(
                [
                    "sweep",
                    "--mode",
                    "proposed",
                    "--models",
                    "qwen2.5-3b",
                    "--output-dir",
                    str(proposed_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads((proposed_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["runs"]), 5)
            self.assertEqual(manifest["user_simulator"], "llama3.1:8b")

            baseline_dir = Path(tmp) / "baseline"
            rc_base = main(
                [
                    "sweep",
                    "--mode",
                    "baseline",
                    "--models",
                    "qwen2.5-3b",
                    "--output-dir",
                    str(baseline_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_base, 0)
            base_manifest = json.loads((baseline_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([r["tier"] for r in base_manifest["runs"]], ["FP16", "INT4"])
            self.assertEqual(base_manifest["user_simulator"], "qwen2.5:3b-instruct-q4_K_M")

            rel_dir = Path(tmp) / "reliability"
            rc_rel = main(
                [
                    "sweep",
                    "--mode",
                    "reliability",
                    "--models",
                    "llama3.2-3b",
                    "--output-dir",
                    str(rel_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_rel, 0)
            rel_manifest = json.loads((rel_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual([r["tier"] for r in rel_manifest["runs"]], ["FP16", "INT8", "INT4"])
            self.assertEqual(rel_manifest["num_trials"], 3)

    def test_analyze_and_plot_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            out_dir = Path(tmp) / "outputs"

            for tier, err_count in (("FP16", 1), ("INT8", 1), ("INT4", 4)):
                sim_path = runs_dir / "qwen2.5-3b" / tier / "simulation.json"
                sim_path.parent.mkdir(parents=True)
                messages = [{"role": "user", "content": "Help with my order"}]
                for i in range(err_count):
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"c_{i}",
                                    "function": {
                                        "name": "get_order_details",
                                        "arguments": '{"order_id": "#W000"}',
                                    },
                                }
                            ],
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": f"c_{i}",
                            "content": "Error: Order #W000 not found",
                            "error": True,
                        }
                    )
                payload = {
                    "simulations": [
                        {
                            "task_id": "0",
                            "trial": 0,
                            "reward_info": {"reward": 1.0},
                            "termination_reason": "user_stop",
                            "messages": messages,
                        }
                    ]
                }
                sim_path.write_text(json.dumps(payload), encoding="utf-8")

            rc = main(
                [
                    "analyze",
                    "--runs-dir",
                    str(runs_dir),
                    "--output-dir",
                    str(out_dir),
                    "--plots",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary_table.csv").is_file())
            self.assertTrue((out_dir / "k_curves.csv").is_file())
            self.assertTrue((out_dir / "report.md").is_file())
            self.assertTrue((out_dir / "figures" / "precision_sweep_qwen2.5-3b.png").is_file())
            self.assertTrue((out_dir / "figures" / "continuous_k_curves.png").is_file())
            self.assertTrue((out_dir / "figures" / "failure_channels.png").is_file())
            self.assertTrue((out_dir / "figures" / "hardware_frontier.png").is_file())


if __name__ == "__main__":
    unittest.main()
