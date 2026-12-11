import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

from .config import RETAIL_TOOLS, RETAIL_TOOL_SCHEMAS
from .log_loader import EpisodeRecord, ToolEvent


CHANNEL_TOOL_HALLUCINATION = "tool_name_hallucination"
CHANNEL_SCHEMA_ERROR = "argument_schema_error"
CHANNEL_ENTITY_ID_MISMATCH = "entity_id_mismatch"

ALL_FAILURE_CHANNELS = (
    CHANNEL_TOOL_HALLUCINATION,
    CHANNEL_SCHEMA_ERROR,
    CHANNEL_ENTITY_ID_MISMATCH,
)

TOOL_HALLUCINATION_PATTERNS = (
    re.compile(r"unknown tool", re.IGNORECASE),
    re.compile(r"tool .* not found", re.IGNORECASE),
    re.compile(r"no tool named", re.IGNORECASE),
    re.compile(r"invalid tool", re.IGNORECASE),
    re.compile(r"function .* not found", re.IGNORECASE),
    re.compile(r"unsupported tool", re.IGNORECASE),
    re.compile(r"does not exist.*tool", re.IGNORECASE),
)

SCHEMA_ERROR_PATTERNS = (
    re.compile(r"jsondecodeerror", re.IGNORECASE),
    re.compile(r"invalid json", re.IGNORECASE),
    re.compile(r"malformed json", re.IGNORECASE),
    re.compile(r"validation error", re.IGNORECASE),
    re.compile(r"missing .*required", re.IGNORECASE),
    re.compile(r"unexpected keyword argument", re.IGNORECASE),
    re.compile(r"typeerror", re.IGNORECASE),
    re.compile(r"schema", re.IGNORECASE),
    re.compile(r"must be a list", re.IGNORECASE),
    re.compile(r"must be a string", re.IGNORECASE),
    re.compile(r"invalid argument", re.IGNORECASE),
    re.compile(r"invalid expression", re.IGNORECASE),
    re.compile(r"invalid reason", re.IGNORECASE),
    re.compile(r"number of .* should match", re.IGNORECASE),
)

ENTITY_ID_MISMATCH_PATTERNS = (
    re.compile(r"order.*not found", re.IGNORECASE),
    re.compile(r"user.*not found", re.IGNORECASE),
    re.compile(r"product.*not found", re.IGNORECASE),
    re.compile(r"item.*not found", re.IGNORECASE),
    re.compile(r"payment method.*not found", re.IGNORECASE),
    re.compile(r"invalid order", re.IGNORECASE),
    re.compile(r"invalid item", re.IGNORECASE),
    re.compile(r"invalid product", re.IGNORECASE),
    re.compile(r"invalid user", re.IGNORECASE),
    re.compile(r"new item id should be different", re.IGNORECASE),
    re.compile(r"not exist in order", re.IGNORECASE),
    re.compile(r"non-pending order", re.IGNORECASE),
    re.compile(r"non-delivered order", re.IGNORECASE),
    re.compile(r"not available", re.IGNORECASE),
    re.compile(r"insufficient gift card balance", re.IGNORECASE),
    re.compile(r"entity .* mismatch", re.IGNORECASE),
    re.compile(r"does not match", re.IGNORECASE),
)


@dataclass(frozen=True)
class ClassifiedError:
    turn: int
    tool_name: str
    channel: str
    reason: str


@dataclass(frozen=True)
class EpisodeErrorReport:
    task_id: str
    trial: int
    model_family: str
    tier: str
    total_tool_calls: int
    total_errors: int
    channel_counts: Dict[str, int]
    errors: List[ClassifiedError]


def classify_tool_event(
    event: ToolEvent,
    valid_tools: Set[str] = set(RETAIL_TOOLS),
) -> Optional[ClassifiedError]:
    tool_name = event.tool_name.strip()
    output = event.tool_output or ""

    if not tool_name or tool_name not in valid_tools:
        return ClassifiedError(
            turn=event.turn,
            tool_name=tool_name or "<empty>",
            channel=CHANNEL_TOOL_HALLUCINATION,
            reason=f"Unknown retail tool: {tool_name or '<empty>'}",
        )

    for pattern in TOOL_HALLUCINATION_PATTERNS:
        if pattern.search(output):
            return ClassifiedError(
                turn=event.turn,
                tool_name=tool_name,
                channel=CHANNEL_TOOL_HALLUCINATION,
                reason=output.strip()[:200],
            )

    if event.parse_error is not None:
        return ClassifiedError(
            turn=event.turn,
            tool_name=tool_name,
            channel=CHANNEL_SCHEMA_ERROR,
            reason=event.parse_error,
        )

    required_args = RETAIL_TOOL_SCHEMAS.get(tool_name, ())
    if event.arguments is not None and required_args:
        missing = [arg for arg in required_args if arg not in event.arguments]
        if missing and (event.is_error or not output):
            return ClassifiedError(
                turn=event.turn,
                tool_name=tool_name,
                channel=CHANNEL_SCHEMA_ERROR,
                reason=f"Missing required arguments: {', '.join(missing)}",
            )

    if not event.is_error:
        return None

    for pattern in ENTITY_ID_MISMATCH_PATTERNS:
        if pattern.search(output):
            return ClassifiedError(
                turn=event.turn,
                tool_name=tool_name,
                channel=CHANNEL_ENTITY_ID_MISMATCH,
                reason=output.strip()[:200],
            )

    for pattern in SCHEMA_ERROR_PATTERNS:
        if pattern.search(output):
            return ClassifiedError(
                turn=event.turn,
                tool_name=tool_name,
                channel=CHANNEL_SCHEMA_ERROR,
                reason=output.strip()[:200],
            )

    if any(key in (event.arguments or {}) for key in ("order_id", "item_ids", "new_item_ids", "product_id", "user_id", "payment_method_id")):
        return ClassifiedError(
            turn=event.turn,
            tool_name=tool_name,
            channel=CHANNEL_ENTITY_ID_MISMATCH,
            reason=output.strip()[:200] or "Entity lookup or state error",
        )

    return ClassifiedError(
        turn=event.turn,
        tool_name=tool_name,
        channel=CHANNEL_SCHEMA_ERROR,
        reason=output.strip()[:200] or "Tool execution argument error",
    )


def analyze_episode_errors(episode: EpisodeRecord) -> EpisodeErrorReport:
    counts = {channel: 0 for channel in ALL_FAILURE_CHANNELS}
    classified: List[ClassifiedError] = []
    valid_tools = set(RETAIL_TOOLS)
    for event in episode.tool_events:
        result = classify_tool_event(event, valid_tools=valid_tools)
        if result is not None:
            classified.append(result)
            counts[result.channel] += 1

    return EpisodeErrorReport(
        task_id=episode.task_id,
        trial=episode.trial,
        model_family=episode.model_family,
        tier=episode.tier,
        total_tool_calls=len(episode.tool_events),
        total_errors=len(classified),
        channel_counts=counts,
        errors=classified,
    )


def aggregate_channel_counts(reports: Sequence[EpisodeErrorReport]) -> Dict[str, int]:
    totals = {channel: 0 for channel in ALL_FAILURE_CHANNELS}
    for report in reports:
        for channel in ALL_FAILURE_CHANNELS:
            totals[channel] += report.channel_counts.get(channel, 0)
    return totals


def compute_error_amplification(
    baseline_counts: Dict[str, int],
    target_counts: Dict[str, int],
) -> Dict[str, Optional[float]]:
    ratios: Dict[str, Optional[float]] = {}
    base_total = sum(baseline_counts.values())
    target_total = sum(target_counts.values())
    ratios["total"] = round(target_total / base_total, 2) if base_total > 0 else None
    for channel in ALL_FAILURE_CHANNELS:
        base_val = baseline_counts.get(channel, 0)
        target_val = target_counts.get(channel, 0)
        ratios[channel] = round(target_val / base_val, 2) if base_val > 0 else None
    return ratios
