import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .config import DEFAULT_OLLAMA_BASE_URL


@dataclass(frozen=True)
class InstalledModel:
    name: str
    size_bytes: int

    @property
    def size_gb(self) -> float:
        return round(self.size_bytes / (1024 ** 3), 2)


def is_ollama_running(base_url: str = DEFAULT_OLLAMA_BASE_URL, timeout: float = 3.0) -> bool:
    url = f"{base_url.rstrip('/')}/api/tags"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def list_installed_models(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 5.0,
) -> Dict[str, InstalledModel]:
    url = f"{base_url.rstrip('/')}/api/tags"
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    models: Dict[str, InstalledModel] = {}
    for item in payload.get("models", []):
        name = item.get("name", "")
        size = int(item.get("size", 0))
        if name:
            models[name] = InstalledModel(name=name, size_bytes=size)
    return models


def find_missing_models(
    required_tags: Sequence[str],
    installed: Dict[str, InstalledModel],
) -> List[str]:
    missing: List[str] = []
    for tag in required_tags:
        if tag in installed:
            continue
        if f"{tag}:latest" in installed:
            continue
        missing.append(tag)
    return missing


def pull_model(tag: str, ollama_bin: Optional[str] = None) -> subprocess.CompletedProcess:
    binary = ollama_bin or shutil.which("ollama")
    if not binary:
        raise FileNotFoundError("ollama binary not found in PATH")
    return subprocess.run([binary, "pull", tag], check=True)


def build_litellm_env(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    env = dict(os.environ)
    clean_base = base_url.rstrip("/")
    env["OLLAMA_API_BASE"] = clean_base
    env["OPENAI_API_BASE"] = f"{clean_base}/v1"
    env.setdefault("OPENAI_API_KEY", "ollama")
    if extra_env:
        env.update(extra_env)
    return env
