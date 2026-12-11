import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from .config import MODEL_FAMILIES
from .error_parser import (
    ALL_FAILURE_CHANNELS,
    CHANNEL_ENTITY_ID_MISMATCH,
    CHANNEL_SCHEMA_ERROR,
    CHANNEL_TOOL_HALLUCINATION,
)
from .hardware import TierHardwareAlignment, evaluate_hardware_alignment
from .scorer import TierEvaluationSummary


def _display_model_name(model_key: str) -> str:
    family = MODEL_FAMILIES.get(model_key)
    return family.display_name if family is not None else model_key


def build_summary_payload(
    evaluations: Dict[str, List[TierEvaluationSummary]],
    hardware_alignment: Dict[str, List[TierHardwareAlignment]],
) -> Dict[str, Any]:
    return {
        "models": {
            model_key: [asdict(item) for item in summaries]
            for model_key, summaries in evaluations.items()
        },
        "hardware_alignment": {
            device_key: [asdict(entry) for entry in entries]
            for device_key, entries in hardware_alignment.items()
        },
    }


def write_summary_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_summary_csv(
    evaluations: Dict[str, List[TierEvaluationSummary]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_family",
        "tier",
        "num_episodes",
        "num_unique_tasks",
        "num_trials",
        "standard_k",
        "strict_k",
        "standard_pass_rate_pct",
        "strict_pass_rate_pct",
        "masking_gap_pct",
        "total_tool_calls",
        "total_tool_errors",
        "mean_errors_per_episode",
        CHANNEL_TOOL_HALLUCINATION,
        CHANNEL_SCHEMA_ERROR,
        CHANNEL_ENTITY_ID_MISMATCH,
        "total_error_amplification_vs_fp16",
        "entity_id_amplification_vs_fp16",
        "area_under_k_curve",
        "premature_turn1_rate_pct",
        "mean_turns",
        "standard_std_pct",
        "strict_std_pct",
        "strict_ci95_pct",
        "strict_pass_hat_k_pct",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_key, summaries in evaluations.items():
            for item in summaries:
                writer.writerow(
                    {
                        "model_family": model_key,
                        "tier": item.tier,
                        "num_episodes": item.num_episodes,
                        "num_unique_tasks": item.num_unique_tasks,
                        "num_trials": item.num_trials,
                        "standard_k": item.standard_k,
                        "strict_k": item.strict_k,
                        "standard_pass_rate_pct": item.standard_pass_rate_pct,
                        "strict_pass_rate_pct": item.strict_pass_rate_pct,
                        "masking_gap_pct": item.masking_gap_pct,
                        "total_tool_calls": item.total_tool_calls,
                        "total_tool_errors": item.total_tool_errors,
                        "mean_errors_per_episode": item.mean_errors_per_episode,
                        CHANNEL_TOOL_HALLUCINATION: item.channel_counts[CHANNEL_TOOL_HALLUCINATION],
                        CHANNEL_SCHEMA_ERROR: item.channel_counts[CHANNEL_SCHEMA_ERROR],
                        CHANNEL_ENTITY_ID_MISMATCH: item.channel_counts[CHANNEL_ENTITY_ID_MISMATCH],
                        "total_error_amplification_vs_fp16": item.amplification_vs_fp16.get("total"),
                        "entity_id_amplification_vs_fp16": item.amplification_vs_fp16.get(
                            CHANNEL_ENTITY_ID_MISMATCH
                        ),
                        "area_under_k_curve": item.area_under_k_curve,
                        "premature_turn1_rate_pct": item.premature_turn1_rate_pct,
                        "mean_turns": item.mean_turns,
                        "standard_std_pct": item.standard_reliability.std_pct,
                        "strict_std_pct": item.strict_reliability.std_pct,
                        "strict_ci95_pct": item.strict_reliability.ci95_half_width_pct,
                        "strict_pass_hat_k_pct": item.strict_reliability.pass_hat_k_pct,
                    }
                )


def write_k_curves_csv(
    evaluations: Dict[str, List[TierEvaluationSummary]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model_family", "tier", "k", "pass_rate_pct", "std_pct"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_key, summaries in evaluations.items():
            for item in summaries:
                for k in sorted(item.k_curve_pct.keys()):
                    writer.writerow(
                        {
                            "model_family": model_key,
                            "tier": item.tier,
                            "k": k,
                            "pass_rate_pct": item.k_curve_pct[k],
                            "std_pct": item.k_curve_std_pct.get(k, 0.0),
                        }
                    )


def render_markdown_report(
    evaluations: Dict[str, List[TierEvaluationSummary]],
    hardware_alignment: Dict[str, List[TierHardwareAlignment]],
) -> str:
    lines: List[str] = []
    lines.append("# Error Budget Masking Evaluation Report")
    lines.append("")
    lines.append("## Cross-Model Quantitative Summary")
    lines.append("")
    lines.append(
        "| Model | Tier | Tasks | Trials | K=10 Pass (%) | K=2 Pass (%) | Masking Gap (pp) | Tool Errors | Error Amp. vs FP16 |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for model_key, summaries in evaluations.items():
        label = _display_model_name(model_key)
        for item in summaries:
            amp = item.amplification_vs_fp16.get("total")
            amp_str = f"{amp:.2f}x" if amp is not None else "N/A"
            lines.append(
                f"| {label} | {item.tier} | {item.num_unique_tasks} | {item.num_trials} | "
                f"{item.standard_pass_rate_pct:.1f}% | {item.strict_pass_rate_pct:.1f}% | "
                f"{item.masking_gap_pct:+.1f} | {item.total_tool_errors} | {amp_str} |"
            )

    lines.append("")
    lines.append("## Failure Channel Isolation")
    lines.append("")
    lines.append(
        "| Model | Tier | Tool Hallucinations | Schema Errors | Entity ID Mismatches | Entity ID Amp. vs FP16 | Turn-1 Premature Exit (%) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for model_key, summaries in evaluations.items():
        label = _display_model_name(model_key)
        for item in summaries:
            ent_amp = item.amplification_vs_fp16.get(CHANNEL_ENTITY_ID_MISMATCH)
            ent_amp_str = f"{ent_amp:.2f}x" if ent_amp is not None else "N/A"
            lines.append(
                f"| {label} | {item.tier} | {item.channel_counts[CHANNEL_TOOL_HALLUCINATION]} | "
                f"{item.channel_counts[CHANNEL_SCHEMA_ERROR]} | "
                f"{item.channel_counts[CHANNEL_ENTITY_ID_MISMATCH]} | "
                f"{ent_amp_str} | {item.premature_turn1_rate_pct:.1f}% |"
            )

    lines.append("")
    lines.append("## Multi-Trial Reliability Bounds")
    lines.append("")
    lines.append(
        "| Model | Tier | Trials | K=10 Mean +/- SD (%) | K=2 Mean +/- SD (%) | K=2 95% CI (+/-) | K=2 pass^k (%) | AUC (K=0..10) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for model_key, summaries in evaluations.items():
        label = _display_model_name(model_key)
        for item in summaries:
            std_rel = item.standard_reliability
            str_rel = item.strict_reliability
            lines.append(
                f"| {label} | {item.tier} | {item.num_trials} | "
                f"{std_rel.mean_pct:.1f} +/- {std_rel.std_pct:.1f} | "
                f"{str_rel.mean_pct:.1f} +/- {str_rel.std_pct:.1f} | "
                f"{str_rel.ci95_half_width_pct:.1f}% | {str_rel.pass_hat_k_pct:.1f}% | "
                f"{item.area_under_k_curve:.4f} |"
            )

    lines.append("")
    lines.append("## Hardware Alignment (6 GB Mobile RAM Ceiling)")
    lines.append("")
    mobile_entries = hardware_alignment.get("mobile_6gb", [])
    if mobile_entries:
        lines.append(
            "| Tier | Quant Tag | Footprint (GB) | Usable App RAM (GB) | Fits 6 GB Mobile | Headroom (GB) |"
        )
        lines.append("| :--- | :--- | ---: | ---: | :---: | ---: |")
        for entry in mobile_entries:
            fits_text = "Yes" if entry.fits_device else "No"
            lines.append(
                f"| {entry.tier} | `{entry.quant_tag}` | {entry.memory_gb:.2f} | "
                f"{entry.usable_app_ram_gb:.2f} | {fits_text} | {entry.headroom_gb:+.2f} |"
            )

    lines.append("")
    return "\n".join(lines)


def export_all_reports(
    evaluations: Dict[str, List[TierEvaluationSummary]],
    output_dir: Path,
    measured_memory_gb: Dict[str, float] | None = None,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    alignment = evaluate_hardware_alignment(measured_memory_gb=measured_memory_gb)
    payload = build_summary_payload(evaluations, alignment)

    summary_json_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary_table.csv"
    k_curves_csv_path = output_dir / "k_curves.csv"
    report_md_path = output_dir / "report.md"

    write_summary_json(payload, summary_json_path)
    write_summary_csv(evaluations, summary_csv_path)
    write_k_curves_csv(evaluations, k_curves_csv_path)
    report_md_path.write_text(
        render_markdown_report(evaluations, alignment),
        encoding="utf-8",
    )

    return {
        "summary_json": summary_json_path,
        "summary_csv": summary_csv_path,
        "k_curves_csv": k_curves_csv_path,
        "report_md": report_md_path,
    }
