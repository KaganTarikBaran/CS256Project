import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import (
    BASELINE_TIERS,
    CORE_RELIABILITY_TIERS,
    DEFAULT_BASELINE_USER_SIMULATOR,
    DEFAULT_DOMAIN,
    DEFAULT_LITELLM_PREFIX,
    DEFAULT_MAX_ERRORS,
    DEFAULT_NUM_TASKS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_PROPOSED_USER_SIMULATOR,
    MODEL_FAMILIES,
    TIER_ORDER,
    normalize_tier_name,
    resolve_litellm_model_id,
    resolve_ollama_model_tag,
)
from .ollama_client import (
    build_litellm_env,
    find_missing_models,
    is_ollama_running,
    list_installed_models,
    pull_model,
)


@dataclass(frozen=True)
class SweepConfig:
    mode: str
    models: Sequence[str]
    tiers: Sequence[str]
    domain: str
    num_tasks: int
    num_trials: int
    max_errors: int
    user_simulator: str
    output_dir: Path
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    litellm_prefix: str = DEFAULT_LITELLM_PREFIX
    tau2_dir: Optional[Path] = None
    tau2_bin: Optional[str] = None
    max_concurrency: int = 1
    seed: int = 42
    pull_missing: bool = False
    skip_existing: bool = False
    dry_run: bool = False


@dataclass(frozen=True)
class RunEntry:
    model_family: str
    tier: str
    ollama_tag: str
    agent_llm: str
    user_llm: str
    command: List[str]
    output_path: str
    status: str
    returncode: Optional[int]
    started_at: str
    finished_at: str


def default_sweep_params_for_mode(mode: str) -> Dict[str, object]:
    normalized = mode.strip().lower()
    if normalized == "baseline":
        return {
            "tiers": list(BASELINE_TIERS),
            "user_simulator": DEFAULT_BASELINE_USER_SIMULATOR,
            "num_trials": 1,
        }
    if normalized == "reliability":
        return {
            "tiers": list(CORE_RELIABILITY_TIERS),
            "user_simulator": DEFAULT_PROPOSED_USER_SIMULATOR,
            "num_trials": 3,
        }
    if normalized == "proposed":
        return {
            "tiers": list(TIER_ORDER),
            "user_simulator": DEFAULT_PROPOSED_USER_SIMULATOR,
            "num_trials": 1,
        }
    raise ValueError(f"Unsupported sweep mode: {mode}")


def build_tau2_command(
    config: SweepConfig,
    agent_llm: str,
    user_llm: str,
    save_name: str,
) -> List[str]:
    if config.tau2_dir is not None:
        base_cmd = ["uv", "run", "tau2", "run"]
    else:
        binary = config.tau2_bin or "tau2"
        base_cmd = [binary, "run"]

    return [
        *base_cmd,
        "--domain",
        config.domain,
        "--agent-llm",
        agent_llm,
        "--user-llm",
        user_llm,
        "--num-tasks",
        str(config.num_tasks),
        "--num-trials",
        str(config.num_trials),
        "--max-errors",
        str(config.max_errors),
        "--max-concurrency",
        str(config.max_concurrency),
        "--seed",
        str(config.seed),
        "--save-to",
        save_name,
    ]


def _locate_tau2_output_file(
    save_name: str,
    tau2_dir: Optional[Path],
    target_dir: Path,
) -> Optional[Path]:
    search_roots: List[Path] = [target_dir]
    if tau2_dir is not None:
        search_roots.append(tau2_dir / "data" / "simulations")
    search_roots.append(Path.cwd() / "data" / "simulations")

    candidates = [
        f"{save_name}.json",
        save_name,
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for candidate in candidates:
            direct = root / candidate
            if direct.is_file():
                return direct
            nested = direct / "results.json"
            if nested.is_file():
                return nested
        matches = sorted(
            root.glob(f"*{save_name}*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            return matches[0]
    return None


def required_ollama_tags(config: SweepConfig) -> List[str]:
    tags: List[str] = []
    for model_key in config.models:
        if model_key not in MODEL_FAMILIES:
            raise ValueError(f"Unknown model family: {model_key}")
        for raw_tier in config.tiers:
            tier_name = normalize_tier_name(raw_tier)
            tag = resolve_ollama_model_tag(model_key, tier_name)
            if tag not in tags:
                tags.append(tag)
    if config.user_simulator not in tags:
        tags.append(config.user_simulator)
    return tags


def run_precision_sweep(config: SweepConfig) -> List[RunEntry]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    tags = required_ollama_tags(config)
    measured_sizes_gb: Dict[str, float] = {}

    if not config.dry_run:
        if not is_ollama_running(config.ollama_base_url):
            raise RuntimeError(
                f"Ollama server is not reachable at {config.ollama_base_url}"
            )
        installed = list_installed_models(config.ollama_base_url)
        missing = find_missing_models(tags, installed)
        if missing:
            if config.pull_missing:
                for tag in missing:
                    pull_model(tag)
                installed = list_installed_models(config.ollama_base_url)
            else:
                raise RuntimeError(
                    f"Missing Ollama models: {', '.join(missing)}. Pull them first or pass --pull-missing."
                )
        for name, info in installed.items():
            measured_sizes_gb[name] = info.size_gb

    env = build_litellm_env(config.ollama_base_url)
    user_llm = resolve_litellm_model_id(config.user_simulator, config.litellm_prefix)
    entries: List[RunEntry] = []

    for model_key in config.models:
        for raw_tier in config.tiers:
            tier_name = normalize_tier_name(raw_tier)
            ollama_tag = resolve_ollama_model_tag(model_key, tier_name)
            agent_llm = resolve_litellm_model_id(ollama_tag, config.litellm_prefix)
            tier_dir = config.output_dir / model_key / tier_name
            tier_dir.mkdir(parents=True, exist_ok=True)
            target_file = tier_dir / "simulation.json"
            save_name = f"ebm_{config.mode}_{model_key}_{tier_name}"
            cmd = build_tau2_command(config, agent_llm, user_llm, save_name)

            started = datetime.now(timezone.utc).isoformat()
            if config.skip_existing and target_file.exists():
                entries.append(
                    RunEntry(
                        model_family=model_key,
                        tier=tier_name,
                        ollama_tag=ollama_tag,
                        agent_llm=agent_llm,
                        user_llm=user_llm,
                        command=cmd,
                        output_path=str(target_file),
                        status="skipped",
                        returncode=0,
                        started_at=started,
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )
                )
                continue

            if config.dry_run:
                entries.append(
                    RunEntry(
                        model_family=model_key,
                        tier=tier_name,
                        ollama_tag=ollama_tag,
                        agent_llm=agent_llm,
                        user_llm=user_llm,
                        command=cmd,
                        output_path=str(target_file),
                        status="dry_run",
                        returncode=None,
                        started_at=started,
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )
                )
                continue

            cwd = str(config.tau2_dir) if config.tau2_dir is not None else None
            proc = subprocess.run(cmd, env=env, cwd=cwd, check=False)
            finished = datetime.now(timezone.utc).isoformat()

            status = "completed" if proc.returncode == 0 else "failed"
            if proc.returncode == 0:
                located = _locate_tau2_output_file(save_name, config.tau2_dir, tier_dir)
                if located is not None and located.resolve() != target_file.resolve():
                    shutil.copy2(located, target_file)

            entries.append(
                RunEntry(
                    model_family=model_key,
                    tier=tier_name,
                    ollama_tag=ollama_tag,
                    agent_llm=agent_llm,
                    user_llm=user_llm,
                    command=cmd,
                    output_path=str(target_file),
                    status=status,
                    returncode=proc.returncode,
                    started_at=started,
                    finished_at=finished,
                )
            )

    manifest = {
        "mode": config.mode,
        "domain": config.domain,
        "num_tasks": config.num_tasks,
        "num_trials": config.num_trials,
        "max_errors": config.max_errors,
        "user_simulator": config.user_simulator,
        "ollama_base_url": config.ollama_base_url,
        "measured_model_sizes_gb": measured_sizes_gb,
        "runs": [asdict(entry) for entry in entries],
    }
    manifest_path = config.output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return entries
