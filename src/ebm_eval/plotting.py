import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import HARDWARE_PROFILES, MODEL_FAMILIES, PRECISION_TIER_MAP
from .error_parser import (
    CHANNEL_ENTITY_ID_MISMATCH,
    CHANNEL_SCHEMA_ERROR,
    CHANNEL_TOOL_HALLUCINATION,
)


NAVY = "#1B365D"
CRIMSON = "#9B1C2E"
SLATE = "#4A607A"
AMBER = "#D97706"
TEAL = "#0F766E"
TIER_COLORS = {
    "FP16": "#1B365D",
    "INT8": "#2563EB",
    "INT4": "#9B1C2E",
    "INT3": "#D97706",
    "INT2": "#6B7280",
}


def _display_model_name(model_key: str) -> str:
    family = MODEL_FAMILIES.get(model_key)
    return family.display_name if family is not None else model_key


def plot_precision_sweep(
    model_key: str,
    tier_records: List[Dict[str, Any]],
    output_path: Path,
) -> Path:
    tiers = [rec["tier"] for rec in tier_records]
    std_vals = [float(rec["standard_pass_rate_pct"]) for rec in tier_records]
    strict_vals = [float(rec["strict_pass_rate_pct"]) for rec in tier_records]

    y = np.arange(len(tiers))
    bar_height = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars_std = ax.barh(
        y - bar_height / 2,
        std_vals,
        height=bar_height,
        label="Standard Success (K = 10)",
        color=NAVY,
    )
    bars_strict = ax.barh(
        y + bar_height / 2,
        strict_vals,
        height=bar_height,
        label="Strict Success (K = 2)",
        color=CRIMSON,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(tiers, fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Task Success Rate (%)", fontsize=11)
    ax.set_title(f"{_display_model_name(model_key)} Precision Sweep (K = 10 vs. K = 2)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for idx, (b_std, b_str) in enumerate(zip(bars_std, bars_strict)):
        ax.text(
            b_std.get_width() + 1.2,
            b_std.get_y() + b_std.get_height() / 2,
            f"{std_vals[idx]:.1f}%",
            va="center",
            fontsize=9.5,
            color=NAVY,
            fontweight="bold",
        )
        gap = strict_vals[idx] - std_vals[idx]
        suffix = f" ({gap:+.1f} pp)" if abs(gap) >= 15.0 else ""
        ax.text(
            b_str.get_width() + 1.2,
            b_str.get_y() + b_str.get_height() / 2,
            f"{strict_vals[idx]:.1f}%{suffix}",
            va="center",
            fontsize=9.5,
            color=CRIMSON,
            fontweight="bold",
        )

    ax.legend(loc="lower right", frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_continuous_k_curves(
    models_data: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
) -> Path:
    model_keys = sorted(models_data.keys())
    n_models = max(1, len(model_keys))
    fig, axes = plt.subplots(1, n_models, figsize=(7.2 * n_models, 4.8), squeeze=False)

    for idx, model_key in enumerate(model_keys):
        ax = axes[0][idx]
        for rec in models_data[model_key]:
            tier = rec["tier"]
            k_curve_raw = rec.get("k_curve_pct", {})
            k_std_raw = rec.get("k_curve_std_pct", {})
            ks = sorted(int(k) for k in k_curve_raw.keys())
            ys = np.array([float(k_curve_raw[str(k)] if str(k) in k_curve_raw else k_curve_raw[k]) for k in ks])
            stds = np.array([float(k_std_raw.get(str(k), k_std_raw.get(k, 0.0))) for k in ks])
            color = TIER_COLORS.get(tier, SLATE)
            ax.plot(ks, ys, marker="o", linewidth=2.0, label=tier, color=color)
            if np.any(stds > 0):
                ax.fill_between(
                    ks,
                    np.clip(ys - stds, 0.0, 100.0),
                    np.clip(ys + stds, 0.0, 100.0),
                    color=color,
                    alpha=0.14,
                )

        ax.axvline(2, color=CRIMSON, linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_title(f"{_display_model_name(model_key)}: Continuous K-Curves", fontsize=12, fontweight="bold")
        ax.set_xlabel("Error Budget (K)", fontsize=10.5)
        ax.set_ylabel("Task Success Rate (%)", fontsize=10.5)
        ax.set_ylim(-3, 105)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_failure_channels(
    models_data: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
) -> Path:
    model_keys = sorted(models_data.keys())
    n_models = max(1, len(model_keys))
    fig, axes = plt.subplots(1, n_models, figsize=(6.8 * n_models, 4.8), squeeze=False)

    for idx, model_key in enumerate(model_keys):
        ax = axes[0][idx]
        recs = models_data[model_key]
        tiers = [rec["tier"] for rec in recs]
        x = np.arange(len(tiers))

        c_halluc = np.array([int(rec["channel_counts"][CHANNEL_TOOL_HALLUCINATION]) for rec in recs])
        c_schema = np.array([int(rec["channel_counts"][CHANNEL_SCHEMA_ERROR]) for rec in recs])
        c_entity = np.array([int(rec["channel_counts"][CHANNEL_ENTITY_ID_MISMATCH]) for rec in recs])

        ax.bar(x, c_entity, label="Entity / DB ID Mismatch", color=CRIMSON)
        ax.bar(x, c_schema, bottom=c_entity, label="Argument Schema Error", color=AMBER)
        ax.bar(x, c_halluc, bottom=c_entity + c_schema, label="Tool Name Hallucination", color=NAVY)

        totals = c_entity + c_schema + c_halluc
        for pos, total in enumerate(totals):
            ax.text(pos, total + max(totals.max() * 0.02, 0.5), str(int(total)), ha="center", fontsize=9.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(tiers, fontsize=10.5)
        ax.set_ylabel("Cumulative Tool Errors", fontsize=10.5)
        ax.set_title(f"{_display_model_name(model_key)}: Failure Channel Isolation", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="upper left")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_hardware_frontier(
    models_data: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
) -> Path:
    mobile_ceiling = HARDWARE_PROFILES["mobile_6gb"].usable_app_ram_gb
    fig, ax = plt.subplots(figsize=(8.6, 5.0))

    markers = ["o", "s", "^", "D"]
    for idx, model_key in enumerate(sorted(models_data.keys())):
        recs = models_data[model_key]
        mems = [
            PRECISION_TIER_MAP[rec["tier"]].estimated_memory_gb
            for rec in recs
            if rec["tier"] in PRECISION_TIER_MAP
        ]
        k10 = [
            float(rec["standard_pass_rate_pct"])
            for rec in recs
            if rec["tier"] in PRECISION_TIER_MAP
        ]
        k2 = [
            float(rec["strict_pass_rate_pct"])
            for rec in recs
            if rec["tier"] in PRECISION_TIER_MAP
        ]
        tiers = [rec["tier"] for rec in recs if rec["tier"] in PRECISION_TIER_MAP]
        marker = markers[idx % len(markers)]
        label = _display_model_name(model_key)

        ax.plot(mems, k10, linestyle="--", marker=marker, color=NAVY if idx == 0 else TEAL, alpha=0.75, label=f"{label} (K=10)")
        ax.plot(mems, k2, linestyle="-", marker=marker, linewidth=2.2, color=CRIMSON if idx == 0 else AMBER, label=f"{label} (K=2)")

        if idx == 0:
            for mem, val, tier in zip(mems, k2, tiers):
                ax.annotate(tier, (mem, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)

    ax.axvline(mobile_ceiling, color="#111827", linestyle=":", linewidth=1.8)
    ax.text(
        mobile_ceiling + 0.08,
        94,
        f"6 GB Mobile Usable App RAM Ceiling ({mobile_ceiling:.1f} GB)",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
    )
    ax.set_xlabel("Model Memory Footprint (GB)", fontsize=11)
    ax.set_ylabel("Task Success Rate (%)", fontsize=11)
    ax.set_title("Precision Memory Footprint vs. Reliability Frontier", fontsize=13, fontweight="bold")
    ax.set_ylim(-3, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def generate_all_plots(summary_json_path: Path, output_dir: Path) -> List[Path]:
    with summary_json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    models_data: Dict[str, List[Dict[str, Any]]] = payload.get("models", {})
    generated: List[Path] = []
    if not models_data:
        return generated

    output_dir.mkdir(parents=True, exist_ok=True)
    for model_key, records in sorted(models_data.items()):
        generated.append(
            plot_precision_sweep(
                model_key,
                records,
                output_dir / f"precision_sweep_{model_key}.png",
            )
        )

    generated.append(
        plot_continuous_k_curves(
            models_data,
            output_dir / "continuous_k_curves.png",
        )
    )
    generated.append(
        plot_failure_channels(
            models_data,
            output_dir / "failure_channels.png",
        )
    )
    generated.append(
        plot_hardware_frontier(
            models_data,
            output_dir / "hardware_frontier.png",
        )
    )
    return generated
