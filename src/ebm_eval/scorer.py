import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .config import (
    DEFAULT_MAX_K,
    DEFAULT_STANDARD_K,
    DEFAULT_STRICT_K,
    TIER_ORDER,
)
from .error_parser import (
    ALL_FAILURE_CHANNELS,
    EpisodeErrorReport,
    aggregate_channel_counts,
    analyze_episode_errors,
    compute_error_amplification,
)
from .log_loader import EpisodeRecord


@dataclass(frozen=True)
class TrialReliabilityStats:
    num_trials: int
    mean_pct: float
    std_pct: float
    ci95_half_width_pct: float
    min_pct: float
    max_pct: float
    pass_hat_k_pct: float


@dataclass(frozen=True)
class TierEvaluationSummary:
    model_family: str
    tier: str
    num_episodes: int
    num_unique_tasks: int
    num_trials: int
    standard_k: int
    strict_k: int
    standard_pass_rate_pct: float
    strict_pass_rate_pct: float
    masking_gap_pct: float
    total_tool_calls: int
    total_tool_errors: int
    mean_errors_per_episode: float
    channel_counts: Dict[str, int]
    amplification_vs_fp16: Dict[str, Optional[float]]
    k_curve_pct: Dict[int, float]
    k_curve_std_pct: Dict[int, float]
    area_under_k_curve: float
    premature_turn1_count: int
    premature_turn1_rate_pct: float
    mean_turns: float
    standard_reliability: TrialReliabilityStats
    strict_reliability: TrialReliabilityStats


def passes_under_budget(
    episode: EpisodeRecord,
    error_report: EpisodeErrorReport,
    budget_k: int,
) -> bool:
    return bool(episode.passed_raw and error_report.total_errors <= budget_k)


def rescore_episodes_at_k(
    paired: Sequence[Tuple[EpisodeRecord, EpisodeErrorReport]],
    budget_k: int,
) -> float:
    if not paired:
        return 0.0
    passed = sum(
        1 for ep, rep in paired if passes_under_budget(ep, rep, budget_k)
    )
    return round((passed / len(paired)) * 100.0, 2)


def compute_trial_reliability(
    paired: Sequence[Tuple[EpisodeRecord, EpisodeErrorReport]],
    budget_k: int,
) -> TrialReliabilityStats:
    by_trial: Dict[int, List[Tuple[EpisodeRecord, EpisodeErrorReport]]] = defaultdict(list)
    by_task: Dict[str, List[bool]] = defaultdict(list)

    for ep, rep in paired:
        by_trial[ep.trial].append((ep, rep))
        by_task[ep.task_id].append(passes_under_budget(ep, rep, budget_k))

    trial_rates = [
        rescore_episodes_at_k(items, budget_k)
        for _, items in sorted(by_trial.items())
    ]

    num_trials = len(trial_rates)
    if num_trials == 0:
        return TrialReliabilityStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    mean_val = statistics.mean(trial_rates)
    std_val = statistics.stdev(trial_rates) if num_trials > 1 else 0.0
    ci95 = (1.96 * std_val / math.sqrt(num_trials)) if num_trials > 1 else 0.0

    consistent_tasks = sum(1 for outcomes in by_task.values() if outcomes and all(outcomes))
    pass_hat_k = (consistent_tasks / len(by_task)) * 100.0 if by_task else 0.0

    return TrialReliabilityStats(
        num_trials=num_trials,
        mean_pct=round(mean_val, 2),
        std_pct=round(std_val, 2),
        ci95_half_width_pct=round(ci95, 2),
        min_pct=round(min(trial_rates), 2),
        max_pct=round(max(trial_rates), 2),
        pass_hat_k_pct=round(pass_hat_k, 2),
    )


def evaluate_tier(
    model_family: str,
    tier: str,
    episodes: Sequence[EpisodeRecord],
    standard_k: int = DEFAULT_STANDARD_K,
    strict_k: int = DEFAULT_STRICT_K,
    max_k: int = DEFAULT_MAX_K,
    fp16_channel_counts: Optional[Dict[str, int]] = None,
) -> TierEvaluationSummary:
    paired = [(ep, analyze_episode_errors(ep)) for ep in episodes]
    reports = [rep for _, rep in paired]

    standard_rate = rescore_episodes_at_k(paired, standard_k)
    strict_rate = rescore_episodes_at_k(paired, strict_k)
    masking_gap = round(strict_rate - standard_rate, 2)

    k_curve: Dict[int, float] = {}
    k_curve_std: Dict[int, float] = {}
    for k in range(0, max_k + 1):
        rel = compute_trial_reliability(paired, k)
        k_curve[k] = rescore_episodes_at_k(paired, k)
        k_curve_std[k] = rel.std_pct

    auc = 0.0
    if max_k > 0:
        trapezoid_sum = sum(
            0.5 * (k_curve[k] + k_curve[k + 1]) for k in range(0, max_k)
        )
        auc = round(trapezoid_sum / (max_k * 100.0), 4)

    total_calls = sum(rep.total_tool_calls for rep in reports)
    total_errors = sum(rep.total_errors for rep in reports)
    mean_errors = round(total_errors / len(episodes), 2) if episodes else 0.0
    channel_counts = aggregate_channel_counts(reports)

    if fp16_channel_counts is not None:
        amplification = compute_error_amplification(fp16_channel_counts, channel_counts)
    else:
        amplification = {
            "total": 1.0 if total_errors > 0 else None,
            **{
                ch: (1.0 if channel_counts[ch] > 0 else None)
                for ch in ALL_FAILURE_CHANNELS
            },
        }

    premature_count = sum(1 for ep in episodes if ep.premature_turn1_termination)
    premature_rate = round((premature_count / len(episodes)) * 100.0, 2) if episodes else 0.0
    mean_turns = round(
        statistics.mean(ep.num_turns for ep in episodes), 2
    ) if episodes else 0.0

    unique_tasks = len({ep.task_id for ep in episodes})
    unique_trials = len({ep.trial for ep in episodes})

    return TierEvaluationSummary(
        model_family=model_family,
        tier=tier,
        num_episodes=len(episodes),
        num_unique_tasks=unique_tasks,
        num_trials=unique_trials,
        standard_k=standard_k,
        strict_k=strict_k,
        standard_pass_rate_pct=standard_rate,
        strict_pass_rate_pct=strict_rate,
        masking_gap_pct=masking_gap,
        total_tool_calls=total_calls,
        total_tool_errors=total_errors,
        mean_errors_per_episode=mean_errors,
        channel_counts=channel_counts,
        amplification_vs_fp16=amplification,
        k_curve_pct=k_curve,
        k_curve_std_pct=k_curve_std,
        area_under_k_curve=auc,
        premature_turn1_count=premature_count,
        premature_turn1_rate_pct=premature_rate,
        mean_turns=mean_turns,
        standard_reliability=compute_trial_reliability(paired, standard_k),
        strict_reliability=compute_trial_reliability(paired, strict_k),
    )


def evaluate_all_episodes(
    episodes: Sequence[EpisodeRecord],
    standard_k: int = DEFAULT_STANDARD_K,
    strict_k: int = DEFAULT_STRICT_K,
    max_k: int = DEFAULT_MAX_K,
) -> Dict[str, List[TierEvaluationSummary]]:
    grouped: Dict[str, Dict[str, List[EpisodeRecord]]] = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        grouped[ep.model_family][ep.tier].append(ep)

    tier_rank = {name: idx for idx, name in enumerate(TIER_ORDER)}
    results: Dict[str, List[TierEvaluationSummary]] = {}

    for model_family in sorted(grouped.keys()):
        tiers_dict = grouped[model_family]
        fp16_counts: Optional[Dict[str, int]] = None
        if "FP16" in tiers_dict:
            fp16_reports = [analyze_episode_errors(ep) for ep in tiers_dict["FP16"]]
            fp16_counts = aggregate_channel_counts(fp16_reports)

        ordered_tiers = sorted(
            tiers_dict.keys(),
            key=lambda t: (tier_rank.get(t, 999), t),
        )
        summaries: List[TierEvaluationSummary] = []
        for tier in ordered_tiers:
            summaries.append(
                evaluate_tier(
                    model_family=model_family,
                    tier=tier,
                    episodes=tiers_dict[tier],
                    standard_k=standard_k,
                    strict_k=strict_k,
                    max_k=max_k,
                    fp16_channel_counts=fp16_counts,
                )
            )
        results[model_family] = summaries

    return results
