import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import MODEL_FAMILIES, normalize_tier_name


TRANSFER_CONTROL_TOKENS = (
    "###STOP###",
    "###TRANSFER###",
    "###OUT-OF-SCOPE###",
)


@dataclass
class ToolEvent:
    turn: int
    tool_name: str
    arguments: Optional[Dict[str, Any]]
    raw_arguments: Optional[str]
    tool_output: str
    is_error: bool
    parse_error: Optional[str] = None


@dataclass
class EpisodeRecord:
    task_id: str
    trial: int
    model_family: str
    tier: str
    reward: float
    passed_raw: bool
    termination_reason: str
    num_turns: int
    premature_turn1_termination: bool
    tool_events: List[ToolEvent] = field(default_factory=list)
    source_path: str = ""


def _parse_arguments(raw_args: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    if raw_args is None:
        return {}, None, None
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, sort_keys=True), None
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, "", None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, stripped, f"JSONDecodeError: {exc.msg}"
        if not isinstance(parsed, dict):
            return None, stripped, f"Expected JSON object, got {type(parsed).__name__}"
        return parsed, stripped, None
    return None, str(raw_args), f"Unsupported argument type: {type(raw_args).__name__}"


def _extract_reward(raw_episode: Dict[str, Any]) -> Tuple[float, bool]:
    reward_info = raw_episode.get("reward_info")
    if isinstance(reward_info, dict) and "reward" in reward_info:
        reward_val = float(reward_info["reward"])
        return reward_val, reward_val >= 1.0
    if "reward" in raw_episode and raw_episode["reward"] is not None:
        reward_val = float(raw_episode["reward"])
        return reward_val, reward_val >= 1.0
    info = raw_episode.get("info")
    if isinstance(info, dict):
        nested = info.get("reward_info")
        if isinstance(nested, dict):
            if "reward" in nested:
                reward_val = float(nested["reward"])
                return reward_val, reward_val >= 1.0
            if "db_match" in nested:
                matched = bool(nested["db_match"])
                return (1.0 if matched else 0.0), matched
    return 0.0, False


def _detect_output_error(output_text: str, explicit_flag: Optional[bool]) -> bool:
    if explicit_flag is True:
        return True
    lower = output_text.strip().lower()
    if lower.startswith("error:") or lower.startswith("error ") or lower.startswith("invalid "):
        return True
    if "\"status\": \"error\"" in lower or "'status': 'error'" in lower:
        return True
    return False


def _extract_tool_events_from_messages(messages: List[Dict[str, Any]]) -> List[ToolEvent]:
    pending_calls: Dict[str, Tuple[int, str, Optional[Dict[str, Any]], Optional[str], Optional[str]]] = {}
    ordered_pending: List[Tuple[int, str, Optional[Dict[str, Any]], Optional[str], Optional[str]]] = []
    events: List[ToolEvent] = []
    turn_idx = 0

    for msg in messages:
        role = str(msg.get("role", "")).lower()
        if role in ("assistant", "user"):
            turn_idx += 1

        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if not isinstance(call, dict):
                        continue
                    call_id = str(call.get("id", ""))
                    if "function" in call and isinstance(call["function"], dict):
                        tool_name = str(call["function"].get("name", ""))
                        raw_args = call["function"].get("arguments")
                    else:
                        tool_name = str(call.get("name", ""))
                        raw_args = call.get("arguments")
                    parsed_args, raw_str, parse_err = _parse_arguments(raw_args)
                    entry = (turn_idx, tool_name, parsed_args, raw_str, parse_err)
                    if call_id:
                        pending_calls[call_id] = entry
                    else:
                        ordered_pending.append(entry)

        elif role == "tool":
            call_id = str(msg.get("id") or msg.get("tool_call_id") or "")
            entry = None
            if call_id and call_id in pending_calls:
                entry = pending_calls.pop(call_id)
            elif ordered_pending:
                entry = ordered_pending.pop(0)
            content = msg.get("content", "")
            output_str = content if isinstance(content, str) else json.dumps(content)
            explicit_error = msg.get("error")
            if explicit_error is not None:
                explicit_error = bool(explicit_error)
            if entry is not None:
                ev_turn, tool_name, parsed_args, raw_str, parse_err = entry
            else:
                ev_turn = turn_idx
                tool_name = str(msg.get("name", ""))
                parsed_args, raw_str, parse_err = None, None, None
            is_err = _detect_output_error(output_str, explicit_error) or (parse_err is not None)
            events.append(
                ToolEvent(
                    turn=ev_turn,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    raw_arguments=raw_str,
                    tool_output=output_str,
                    is_error=is_err,
                    parse_error=parse_err,
                )
            )

    for entry in list(pending_calls.values()) + ordered_pending:
        ev_turn, tool_name, parsed_args, raw_str, parse_err = entry
        events.append(
            ToolEvent(
                turn=ev_turn,
                tool_name=tool_name,
                arguments=parsed_args,
                raw_arguments=raw_str,
                tool_output="",
                is_error=parse_err is not None,
                parse_error=parse_err,
            )
        )

    return events


def _extract_tool_events_from_trajectory(trajectory: List[Dict[str, Any]]) -> List[ToolEvent]:
    events: List[ToolEvent] = []
    for idx, step in enumerate(trajectory, start=1):
        if not isinstance(step, dict):
            continue
        action = step.get("agent_action")
        if not isinstance(action, dict):
            continue
        tool_name = str(action.get("tool_name") or action.get("name") or "")
        raw_args = action.get("arguments")
        parsed_args, raw_str, parse_err = _parse_arguments(raw_args)
        tool_output_obj = step.get("tool_output", "")
        explicit_error: Optional[bool] = None
        if isinstance(tool_output_obj, dict):
            status = str(tool_output_obj.get("status", "")).lower()
            if status in ("error", "failed", "failure"):
                explicit_error = True
            elif status in ("success", "ok"):
                explicit_error = False
            if "error" in tool_output_obj and isinstance(tool_output_obj["error"], bool):
                explicit_error = tool_output_obj["error"]
            output_str = str(
                tool_output_obj.get("message")
                or tool_output_obj.get("error_message")
                or json.dumps(tool_output_obj)
            )
        else:
            output_str = str(tool_output_obj)
        is_err = _detect_output_error(output_str, explicit_error) or (parse_err is not None)
        turn = int(step.get("turn", idx))
        events.append(
            ToolEvent(
                turn=turn,
                tool_name=tool_name,
                arguments=parsed_args,
                raw_arguments=raw_str,
                tool_output=output_str,
                is_error=is_err,
                parse_error=parse_err,
            )
        )
    return events


def _detect_premature_turn1_termination(
    messages: List[Dict[str, Any]],
    tool_events: List[ToolEvent],
    termination_reason: str,
) -> bool:
    user_messages = [m for m in messages if str(m.get("role", "")).lower() == "user"]
    if not user_messages:
        return False
    first_user_text = str(user_messages[0].get("content", ""))
    has_control_token = any(token in first_user_text for token in TRANSFER_CONTROL_TOKENS)
    if len(user_messages) <= 1 and len(tool_events) == 0:
        if has_control_token or "user_stop" in termination_reason.lower() or "transfer" in termination_reason.lower():
            return True
    if len(user_messages) <= 2 and len(tool_events) == 0 and has_control_token:
        return True
    return False


def _infer_model_and_tier_from_path(path: Path) -> Tuple[str, str]:
    parts = [p for p in path.parts]
    detected_model = ""
    detected_tier = ""
    for part in reversed(parts):
        lower = part.lower()
        if not detected_tier:
            try:
                detected_tier = normalize_tier_name(part)
                continue
            except ValueError:
                pass
        if not detected_model:
            for key in MODEL_FAMILIES:
                if key in lower or key.replace(".", "") in lower:
                    detected_model = key
                    break
    return detected_model, detected_tier


def _infer_model_and_tier_from_llm_name(llm_name: str) -> Tuple[str, str]:
    lower = llm_name.lower()
    model_key = ""
    if "qwen2.5" in lower or "qwen" in lower:
        model_key = "qwen2.5-3b"
    elif "llama3.2" in lower or "llama-3.2" in lower:
        model_key = "llama3.2-3b"

    tier_name = ""
    for token in ("fp16", "q8_0", "q4_k_m", "q3_k_s", "q2_k", "int8", "int4", "int3", "int2"):
        if token in lower:
            tier_name = normalize_tier_name(token)
            break
    return model_key, tier_name


def parse_episode_dict(
    raw_episode: Dict[str, Any],
    default_model: str = "",
    default_tier: str = "",
    source_path: str = "",
) -> EpisodeRecord:
    task_id = str(raw_episode.get("task_id", raw_episode.get("id", "unknown")))
    trial = int(raw_episode.get("trial", raw_episode.get("trial_index", 0)))
    reward, passed_raw = _extract_reward(raw_episode)
    termination_reason = str(raw_episode.get("termination_reason", ""))

    messages = raw_episode.get("messages")
    if not isinstance(messages, list):
        messages = []

    trajectory = raw_episode.get("trajectory")
    if isinstance(trajectory, list) and trajectory:
        tool_events = _extract_tool_events_from_trajectory(trajectory)
    else:
        tool_events = _extract_tool_events_from_messages(messages)

    dialogue_turns = sum(
        1 for m in messages if str(m.get("role", "")).lower() in ("user", "assistant")
    )
    if dialogue_turns == 0 and tool_events:
        dialogue_turns = max(ev.turn for ev in tool_events)

    premature = _detect_premature_turn1_termination(messages, tool_events, termination_reason)

    return EpisodeRecord(
        task_id=task_id,
        trial=trial,
        model_family=default_model or str(raw_episode.get("model_family", "unknown")),
        tier=default_tier or str(raw_episode.get("tier", "unknown")),
        reward=reward,
        passed_raw=passed_raw,
        termination_reason=termination_reason,
        num_turns=dialogue_turns,
        premature_turn1_termination=premature,
        tool_events=tool_events,
        source_path=source_path,
    )


def load_simulation_file(
    path: Path,
    model_family: Optional[str] = None,
    tier: Optional[str] = None,
) -> List[EpisodeRecord]:
    path_model, path_tier = _infer_model_and_tier_from_path(path)
    resolved_model = model_family or path_model
    resolved_tier = normalize_tier_name(tier) if tier else path_tier

    if path.suffix.lower() == ".jsonl":
        episodes: List[EpisodeRecord] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                episodes.append(
                    parse_episode_dict(
                        item,
                        default_model=resolved_model,
                        default_tier=resolved_tier,
                        source_path=str(path),
                    )
                )
        return episodes

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        info = payload.get("info")
        llm_hint = ""
        if isinstance(info, dict):
            agent_info = info.get("agent_info")
            if isinstance(agent_info, dict):
                llm_hint = str(agent_info.get("llm", ""))
        if not llm_hint:
            llm_hint = str(payload.get("agent_model", payload.get("agent_llm", "")))
        hint_model, hint_tier = _infer_model_and_tier_from_llm_name(llm_hint)
        resolved_model = resolved_model or hint_model
        resolved_tier = resolved_tier or hint_tier

        raw_list = payload.get("simulations")
        if not isinstance(raw_list, list):
            raw_list = payload.get("results")
        if isinstance(raw_list, list):
            return [
                parse_episode_dict(
                    item,
                    default_model=resolved_model,
                    default_tier=resolved_tier,
                    source_path=str(path),
                )
                for item in raw_list
                if isinstance(item, dict)
            ]
        return [
            parse_episode_dict(
                payload,
                default_model=resolved_model,
                default_tier=resolved_tier,
                source_path=str(path),
            )
        ]

    if isinstance(payload, list):
        return [
            parse_episode_dict(
                item,
                default_model=resolved_model,
                default_tier=resolved_tier,
                source_path=str(path),
            )
            for item in payload
            if isinstance(item, dict)
        ]

    return []


def load_simulation_directory(root_dir: Path) -> List[EpisodeRecord]:
    episodes: List[EpisodeRecord] = []
    skip_names = {"manifest.json", "summary.json", "hardware.json"}
    candidates = sorted(
        p for p in root_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".json", ".jsonl")
        and p.name.lower() not in skip_names
    )
    for file_path in candidates:
        loaded = load_simulation_file(file_path)
        episodes.extend(loaded)
    return episodes
