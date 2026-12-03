"""Session settings & read-only environment probe for the local Web Console UI.

Security guarantees:
- UI credentials stay in session memory. Provider profiles persist without keys.
- No packages, models, or binaries are ever downloaded automatically; probes are
  strictly read-only.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional
from urllib.parse import unquote, urlparse
from uuid import uuid4

from antenna_agent.llm.config import LLMConfigError, load_deepseek_config
from antenna_agent.paths import PathSafetyError, normalize_workspace, resolve_under_workspace
from antenna_agent.report_io import write_new_json_file


LLM_PRESETS: dict[str, dict[str, str]] = {
    "gemini_aistudio": {
        "label": "Google Gemini (AI Studio 免费)",
        "provider": "openai_compatible",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "api_key_env": "GEMINI_API_KEY",
    },
    "dashscope": {
        "label": "阿里云百炼 DashScope",
        "provider": "openai_compatible",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "zhipu_bigmodel": {
        "label": "智谱 BigModel（免费 glm-4-flash）",
        "provider": "openai_compatible",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
        "api_key_env": "ZHIPU_API_KEY",
    },
    "nvidia_nim": {
        "label": "NVIDIA NIM（免费开发额度）",
        "provider": "openai_compatible",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "deepseek-ai/deepseek-v3.2",
        "api_key_env": "NVIDIA_API_KEY",
    },
    "deepseek": {
        "label": "DeepSeek 官方",
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "siliconflow": {
        "label": "硅基流动 SiliconFlow",
        "provider": "openai_compatible",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "api_key_env": "SILICONFLOW_API_KEY",
    },
    "modelscope": {
        "label": "魔搭 ModelScope",
        "provider": "openai_compatible",
        "base_url": "https://api-inference.modelscope.cn/v1",
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "api_key_env": "MODELSCOPE_API_KEY",
    },
    "ollama_local": {
        "label": "本机 Ollama（本地离线）",
        "provider": "openai_compatible",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:7b",
        "api_key_env": "OLLAMA_API_KEY",
    },
}


_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def default_saved_key_path() -> Path:
    """Per-user key file. Override with ANTENNA_AGENT_KEY_STORE."""
    override = os.environ.get("ANTENNA_AGENT_KEY_STORE", "").strip()
    if override:
        return Path(override).expanduser()
    local = os.environ.get("LOCALAPPDATA", "").strip() if os.name == "nt" else ""
    root = Path(local) if local else Path.home() / ".local" / "share"
    return root / "AntennaAgent" / "saved_llm_keys.json"


class LocalKeyStoreError(ValueError):
    """Safe to show in the console. Never include inputs or filesystem errors."""


@dataclass
class _LLMProfile:
    llm_provider: str = "openai_compatible"
    llm_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    llm_model: str = "glm-4-flash"
    llm_api_key_env: str = "ZHIPU_API_KEY"
    llm_context_window_tokens: int = 128000
    llm_max_output_tokens: int = 4096
    llm_request_timeout_seconds: int = 60
    provider_label: str = "智谱 BigModel（默认预设）"
    models: tuple[str, ...] = ("glm-4-flash", "glm-4-air", "glm-4-plus")

    def config(self) -> dict[str, Any]:
        return {
            name.removeprefix("llm_"): value
            for name, value in vars(self).items()
            if name.startswith("llm_")
        }

    @classmethod
    def from_file(cls, raw: dict[str, Any]) -> _LLMProfile:
        config = raw["llm"]
        label = raw.get("provider_label", "")
        models = raw.get("models", [])
        if not isinstance(config, dict) or not isinstance(label, str) or not isinstance(models, list):
            raise ValueError("invalid saved provider profile")
        return cls(
            **{f"llm_{name}": config[name] for name in cls().config()},
            provider_label=label,
            models=tuple(model for model in models if isinstance(model, str) and model.strip()),
        )

    def for_file(self) -> dict[str, Any]:
        return {"llm": self.config(), "provider_label": self.provider_label, "models": self.models}


class UISettingsStore:
    """Console settings and a shared, per-user store of provider profiles and keys."""

    def __init__(self, workspace: Path, *, secret_store_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._workspace = normalize_workspace(workspace)
        self._settings = _LLMProfile()
        self._session_keys: dict[str, str] = {}
        self._hfss_non_graphical = True
        path = Path(secret_store_path) if secret_store_path is not None else default_saved_key_path()
        self._secret_store_path = path.expanduser().resolve()
        self._check_secret_store_location(self._workspace)
        self._custom_plugin_paths: dict[str, str] = {}
        self._usage_turns: int = 0
        self._usage_prompt_tokens: int = 0
        self._usage_completion_tokens: int = 0
        self._usage_total_tokens: int = 0
        self._usage_cost_cny: float = 0.0
        self._usage_has_unknown_pricing: bool = False
        try:
            if self._secret_store_path.is_file():
                with self._secret_store_write_lock():
                    _, active, profiles = self._read_secret_store(redact_legacy=True)
            else:
                active = None
            if active is not None:
                self._settings = profiles[active]
        except LocalKeyStoreError:
            # Keep the console available. Saving or clearing from an unreadable file fails.
            pass

    def _check_secret_store_location(self, workspace: Path) -> None:
        if self._secret_store_path.resolve().is_relative_to(workspace):
            raise LocalKeyStoreError("API Key 存储文件必须位于工作区以外。")

    def set_custom_plugin_path(self, plugin: str, target: Path) -> None:
        with self._lock:
            self._custom_plugin_paths[plugin] = str(target)

    def get_custom_plugin_paths(self) -> dict[str, str]:
        with self._lock:
            return dict(self._custom_plugin_paths)

    def record_usage(self, cost_info: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._usage_turns += 1
            self._usage_prompt_tokens += int(cost_info.get("prompt_tokens") or 0)
            self._usage_completion_tokens += int(cost_info.get("completion_tokens") or 0)
            self._usage_total_tokens += int(cost_info.get("total_tokens") or 0)
            if cost_info.get("known") and cost_info.get("cost_cny") is not None:
                self._usage_cost_cny = round(
                    self._usage_cost_cny + float(cost_info["cost_cny"]), 6
                )
            elif int(cost_info.get("total_tokens") or 0) > 0:
                self._usage_has_unknown_pricing = True
            return self.session_usage_dict()

    def reset_usage(self) -> dict[str, Any]:
        with self._lock:
            self._usage_turns = 0
            self._usage_prompt_tokens = 0
            self._usage_completion_tokens = 0
            self._usage_total_tokens = 0
            self._usage_cost_cny = 0.0
            self._usage_has_unknown_pricing = False
            return self.session_usage_dict()

    def session_usage_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "turns": self._usage_turns,
                "prompt_tokens": self._usage_prompt_tokens,
                "completion_tokens": self._usage_completion_tokens,
                "total_tokens": self._usage_total_tokens,
                "estimated_cost_cny": round(self._usage_cost_cny, 6),
                "has_unknown_pricing": self._usage_has_unknown_pricing,
                "currency": "CNY",
            }

    @property
    def workspace(self) -> Path:
        with self._lock:
            return self._workspace

    def set_workspace(self, workspace: Path | str) -> Path:
        ws = normalize_workspace(workspace)
        with self._lock:
            self._check_secret_store_location(ws)
            self._workspace = ws
            return self._workspace

    @property
    def hfss_non_graphical(self) -> bool:
        with self._lock:
            return self._hfss_non_graphical

    def get_runtime_api_key(self) -> Optional[str]:
        """Return the active provider key. Never log the result or send it to clients."""
        with self._lock:
            keys, _, _ = self._read_secret_store()
            return keys.get(self._settings.llm_api_key_env)

    @staticmethod
    def _build_non_secret_llm_config(profile: _LLMProfile) -> dict[str, Any]:
        return {
            "schema_version": 1,
            **profile.config(),
            "thinking": "disabled",
            "stream": False,
            "max_retries": 2,
            "max_model_requests": 8,
            "max_http_attempts": 12,
            "max_tool_calls": 12,
            "token_safety_margin": 4096,
            "token_budget_enabled": True,
            "token_meter": "conservative",
            "allow_unverified_limits": True,
            "context_compaction": True,
            "context_compact_each_turn": False,
            "context_ordinary_ratio": 0.40,
            "context_emergency_ratio": 0.98,
        }

    def prepare_llm_run(self, workspace: Path) -> tuple[str, Optional[str], str]:
        """Capture routing and key together, then write a separate config for each run."""
        with self._lock:
            self._check_secret_store_location(workspace)
            env_name = self._settings.llm_api_key_env
            keys, _, profiles = self._read_secret_store()
            profile = profiles.get(env_name, self._settings)
            payload = self._build_non_secret_llm_config(profile)
            key = keys.get(env_name) or (os.environ.get(env_name, "").strip() or None)
            self._check_workspace_text(workspace, (*keys.values(), key))
            self._validate_profile(profile, (*keys.values(), key))
        rel = f"reports/development/ui_runtime_llm_configs/{uuid4().hex}.json"
        dest = resolve_under_workspace(workspace, rel)
        write_new_json_file(dest, payload)
        return rel, key, profile.llm_model

    def update(
        self,
        *,
        workspace: Optional[str] = None,
        hfss_non_graphical: Optional[bool] = None,
        llm_provider: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_api_key_env: Optional[str] = None,
        llm_context_window_tokens: Optional[int] = None,
        llm_max_output_tokens: Optional[int] = None,
        llm_request_timeout_seconds: Optional[int] = None,
        api_key: Optional[str] = None,
        clear_memory_api_key: bool = False,
        provider_label: Optional[str] = None,
        models: Optional[list[str]] = None,
        pasted_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Apply changes after successful validation and any required disk commit."""
        fields = {
            "llm_provider": llm_provider,
            "llm_base_url": llm_base_url,
            "llm_model": llm_model,
            "llm_api_key_env": llm_api_key_env,
            "llm_context_window_tokens": llm_context_window_tokens,
            "llm_max_output_tokens": llm_max_output_tokens,
            "llm_request_timeout_seconds": llm_request_timeout_seconds,
        }
        changes = {
            name: value.strip() if isinstance(value, str) else value
            for name, value in fields.items()
            if value is not None
        }
        cleaned = (api_key or "").strip()
        with self._lock:
            try:
                new_ws = normalize_workspace(workspace) if workspace else self._workspace
            except (OSError, ValueError, PathSafetyError):
                raise LocalKeyStoreError("工作区路径无效。") from None
            self._check_secret_store_location(new_ws)
            if changes or cleaned or clear_memory_api_key or provider_label is not None or models is not None:
                self._update_profiles(
                    changes,
                    cleaned,
                    clear=clear_memory_api_key,
                    provider_label=provider_label,
                    models=models,
                    pasted_key=pasted_key,
                    workspace=new_ws,
                )
            elif workspace:
                keys, _, _ = self._read_secret_store()
                self._check_workspace_text(new_ws, keys.values())
            self._workspace = new_ws
            if hfss_non_graphical is not None:
                self._hfss_non_graphical = hfss_non_graphical
            return self.public_dict()

    def _update_profiles(
        self,
        changes: dict[str, Any],
        key: str,
        *,
        clear: bool,
        provider_label: Optional[str],
        models: Optional[list[str]],
        pasted_key: Optional[str],
        workspace: Path,
    ) -> None:
        current_env = self._settings.llm_api_key_env
        env_name = changes.get("llm_api_key_env", current_env)
        if not _ENV_NAME_RE.fullmatch(env_name):
            raise LocalKeyStoreError("api_key_env 必须是环境变量名。")
        if clear and (env_name != current_env or key):
            raise LocalKeyStoreError("请单独清除当前服务商的 API Key。")
        try:
            with self._secret_store_write_lock():
                keys, _, profiles = self._read_secret_store()
                prior = profiles.get(env_name)
                if prior is None:
                    prior = self._profile_for_env(env_name, changes)
                candidate = replace(prior, **changes)
                if (candidate.llm_provider, candidate.llm_base_url) != (
                    prior.llm_provider, prior.llm_base_url
                ):
                    candidate = replace(candidate, provider_label="", models=())
                secrets = (*keys.values(), key, pasted_key, os.environ.get(env_name))
                if provider_label is not None:
                    candidate.provider_label = provider_label.strip()
                if models is not None:
                    candidate.models = tuple(
                        model.strip() for model in models
                        if model.strip() and not self._contains_key(model, secrets)
                    )
                self._check_workspace_text(workspace, secrets)
                self._validate_profile(candidate, secrets)
                if clear:
                    keys.pop(env_name, None)
                elif key:
                    for other_env, profile in profiles.items():
                        if other_env != env_name:
                            self._validate_profile(profile, (key,))
                    keys[env_name] = key
                profiles[env_name] = candidate
                self._save_secret_store(candidate, profiles)
                self._session_keys = keys
        except OSError:
            raise LocalKeyStoreError("无法保存本机 API Key 文件，请检查存储路径和权限后重试。") from None
        self._settings = candidate

    def _profile_for_env(self, env_name: str, changes: dict[str, Any]) -> _LLMProfile:
        if env_name == self._settings.llm_api_key_env:
            return self._settings
        if env_name == _LLMProfile.llm_api_key_env:
            return _LLMProfile()
        from antenna_agent.ui.autodetect import provider_defaults_for_env

        preset = next(
            (preset for preset in LLM_PRESETS.values() if preset["api_key_env"] == env_name),
            None,
        ) or provider_defaults_for_env(env_name)
        if preset is not None:
            return _LLMProfile(
                llm_provider=preset["provider"],
                llm_base_url=preset["base_url"],
                llm_model=preset["model"],
                llm_api_key_env=env_name,
                provider_label=preset["label"],
                models=(),
            )
        if not changes.get("llm_base_url"):
            raise LocalKeyStoreError("切换到新的自定义服务商时，请填写 API 地址。")
        return _LLMProfile(
            llm_api_key_env=env_name, llm_provider="openai_compatible",
            provider_label="", models=(),
        )

    def _read_secret_store(
        self, *, redact_legacy: bool = False,
    ) -> tuple[dict[str, str], Optional[str], dict[str, _LLMProfile]]:
        try:
            try:
                raw = json.loads(self._secret_store_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return self._session_keys.copy(), None, {}
            if not isinstance(raw, dict) or raw.get("schema_version") != 1:
                raise ValueError("invalid saved key file")
            keys = raw.get("keys", {})
            if not isinstance(keys, dict) or any(
                not _ENV_NAME_RE.fullmatch(name) or not isinstance(value, str) or not value.strip()
                for name, value in keys.items()
            ):
                raise ValueError("invalid saved key map")
            active = _LLMProfile.from_file(raw)
            profiles = {
                name: _LLMProfile.from_file(profile)
                for name, profile in raw.get("profiles", {}).items()
            }
            profiles[active.llm_api_key_env] = active
            for name, profile in profiles.items():
                if name != profile.llm_api_key_env:
                    raise ValueError("invalid saved provider name")
                self._validate_profile(profile, tuple(keys.values()))
            if redact_legacy and "keys" in raw:
                self._save_secret_store(active, profiles)
            return self._session_keys.copy(), active.llm_api_key_env, profiles
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            raise LocalKeyStoreError("无法读取本机 API Key 文件，原文件已保留。") from None

    @contextmanager
    def _secret_store_write_lock(self) -> Iterator[None]:
        path = self._secret_store_path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o777 if os.name == "nt" else 0o700)
        with path.with_name(path.name + ".lock").open("a+b") as lock:
            # The OS releases the lock when the file closes or the process exits.
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _save_secret_store(
        self, active: _LLMProfile, profiles: dict[str, _LLMProfile]
    ) -> None:
        path = self._secret_store_path
        payload = {
            "schema_version": 1,
            **active.for_file(),
            "profiles": {
                name: profile.for_file()
                for name, profile in profiles.items()
                if name != active.llm_api_key_env
            },
        }
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
            encoding="utf-8", delete=False,
        ) as stream:
            tmp = Path(stream.name)
            try:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                tmp.replace(path)
            finally:
                stream.close()
                tmp.unlink(missing_ok=True)

    @staticmethod
    def _contains_key(value: str, keys: Iterable[Optional[str]]) -> bool:
        return any(key and key in value for key in keys)

    @classmethod
    def _check_workspace_text(cls, workspace: Path, keys: Iterable[Optional[str]]) -> None:
        if cls._contains_key(str(workspace), keys):
            raise LocalKeyStoreError("工作区路径不得包含 API Key。")

    @classmethod
    def _validate_profile(cls, profile: _LLMProfile, keys: tuple[Optional[str], ...]) -> None:
        config = profile.config()
        try:
            if not _ENV_NAME_RE.fullmatch(profile.llm_api_key_env):
                raise ValueError("invalid environment variable name")
            url = urlparse(profile.llm_base_url)
            if url.username is not None or url.password is not None or url.query or url.fragment:
                raise ValueError("credentials and parameters are not allowed in the API URL")
            strings = [
                *(value for value in config.values() if isinstance(value, str)),
                unquote(profile.llm_base_url),
                profile.provider_label,
                *profile.models,
            ]
            if any(cls._contains_key(value, keys) for value in strings):
                raise ValueError("provider settings contain a key")
            load_deepseek_config(overrides={
                **config,
                "token_safety_margin": 4096,
                "allow_unverified_limits": True,
            })
        except (LLMConfigError, TypeError, ValueError):
            raise LocalKeyStoreError("LLM 配置无效，请检查服务商、API 地址、模型、环境变量名和预算。") from None

    def public_dict(self) -> dict[str, Any]:
        """Return safe, secret-free UI settings snapshot."""
        from antenna_agent.ui.autodetect import get_model_pricing_info

        with self._lock:
            s = self._settings
            try:
                keys, _, profiles = self._read_secret_store()
                s = profiles.get(s.llm_api_key_env, s)
            except LocalKeyStoreError:
                keys = {}
            has_mem = s.llm_api_key_env in keys
            has_env = bool(os.environ.get(s.llm_api_key_env, "").strip())
            if has_mem:
                key_source = "memory"
            elif has_env:
                key_source = "env"
            else:
                key_source = "none"
            models = list(s.models)
            if s.llm_model and s.llm_model not in models:
                models.insert(0, s.llm_model)
            return {
                "workspace": str(self._workspace),
                "hfss_non_graphical": self._hfss_non_graphical,
                "hfss_window_mode": "headless" if self._hfss_non_graphical else "graphical",
                "llm_provider": s.llm_provider,
                "llm_provider_label": s.provider_label or s.llm_provider,
                "llm_base_url": s.llm_base_url,
                "llm_model": s.llm_model,
                "llm_available_models": models,
                "llm_pricing": get_model_pricing_info(s.llm_model),
                "llm_api_key_env": s.llm_api_key_env,
                "llm_context_window_tokens": s.llm_context_window_tokens,
                "llm_max_output_tokens": s.llm_max_output_tokens,
                "llm_request_timeout_seconds": s.llm_request_timeout_seconds,
                "api_key_configured": has_mem or has_env,
                "api_key_source": key_source,
                "presets": LLM_PRESETS,
                "session_usage": self.session_usage_dict(),
            }


def _scan_ansys_installations() -> list[str]:
    candidates: list[str] = []
    env_aedt = os.environ.get("ANSYSEM_ROOT242") or os.environ.get("ANSYSEM_ROOT241") or ""
    if env_aedt and Path(env_aedt).exists():
        candidates.append(env_aedt)
    for base_str in (r"C:\Program Files\AnsysEM", r"D:\Program Files\AnsysEM"):
        base = Path(base_str)
        if not base.is_dir():
            continue
        try:
            for child in sorted(base.iterdir()):
                exe = child / "Win64" / "ansysedt.exe"
                if exe.is_file():
                    candidates.append(str(exe))
        except OSError:
            continue
    return candidates


def probe_local_environment(
    workspace: Path,
    *,
    custom_plugin_paths: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Read-only probe of optional plugins, HFSS install, and workspace cases."""
    import sys

    ws = normalize_workspace(workspace)
    repo_root = Path(__file__).resolve().parents[3]
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None
    custom = custom_plugin_paths or {}

    # 1. PyAEDT isolated python
    custom_pyaedt = custom.get("pyaedt")
    pyaedt_candidates = [
        str(Path(custom_pyaedt) / "Scripts" / "python.exe") if custom_pyaedt else "",
        os.environ.get("ANTENNA_AGENT_HFSS_PYTHON") or "",
        str(ws / ".venv" / "Scripts" / "python.exe"),
        str(exe_dir / ".venv" / "Scripts" / "python.exe") if exe_dir else "",
        str(repo_root / ".venv" / "Scripts" / "python.exe"),
    ]
    pyaedt_python = next((p for p in pyaedt_candidates if p and Path(p).is_file()), None)
    ansys_exes = _scan_ansys_installations()

    # 2. Local E5 embedding cache
    cache_candidates = [
        custom.get("embedding_e5") or "",
        os.environ.get("ANTENNA_AGENT_MODEL_CACHE") or "",
        str(exe_dir / "models" / "hf_models") if exe_dir else "",
        str(ws / ".cache" / "hf_models"),
        str(repo_root / ".cache" / "hf_models"),
    ]
    e5_path = None
    for c in cache_candidates:
        if not c:
            continue
        p = Path(c)
        if p.is_dir() and any("multilingual-e5" in x.name for x in p.iterdir()):
            e5_path = str(p)
            break

    # 3. Docling isolated python
    custom_docling = custom.get("docling")
    docling_candidates = [
        str(Path(custom_docling) / "Scripts" / "python.exe") if custom_docling else "",
        os.environ.get("ANTENNA_AGENT_DOCLING_PYTHON") or "",
        r"C:\aa_venvs\parse\Scripts\python.exe",
    ]
    docling_python = next((p for p in docling_candidates if p and Path(p).is_file()), None)

    # 4. Workspace cases & indexed cases
    cases_found: set[str] = set()
    cases_dir = ws / "cases"
    if cases_dir.is_dir():
        try:
            for item in cases_dir.iterdir():
                if item.is_dir():
                    cases_found.add(item.name)
        except OSError:
            pass
    indexed_cases: set[str] = set()
    chunks_dir = ws / "reports" / "development" / "chunks"
    if chunks_dir.is_dir():
        try:
            for item in chunks_dir.iterdir():
                if item.is_dir() and (item / "current.json").is_file():
                    case_name = item.name.split("__", 1)[0]
                    indexed_cases.add(case_name)
                    cases_found.add(case_name)
        except OSError:
            pass

    from antenna_agent.ui.installer import (
        PLUGIN_SPECS,
        activate_optional_rag_runtime,
        has_builtin_vector_runtime,
        resolve_plugin_target,
    )

    activate_optional_rag_runtime(ws)
    vector_runtime_ok = has_builtin_vector_runtime()

    return {
        "plugins": {
            "pyaedt": {
                "installed": bool(pyaedt_python),
                "path": pyaedt_python,
                "target_path": str(resolve_plugin_target(ws, "pyaedt")),
                "estimated_size": PLUGIN_SPECS["pyaedt"]["estimated_size"],
                "ansys_executables": ansys_exes,
                "note": "仅用于连接本机 HFSS 建模与求解；缺失时需用户同意后再按需配置隔离环境。",
            },
            "embedding_e5": {
                "installed": bool(e5_path) and vector_runtime_ok,
                "model_cached": bool(e5_path),
                "vector_runtime_ready": vector_runtime_ok,
                "path": e5_path,
                "target_path": str(resolve_plugin_target(ws, "embedding_e5")),
                "estimated_size": PLUGIN_SPECS["embedding_e5"]["estimated_size"],
                "note": "用于本地离线向量/混合检索（~660 MB）；缺失时可先用 keyword 检索，或经你同意后按需下载。",
            },
            "docling": {
                "installed": bool(docling_python),
                "path": docling_python,
                "target_path": str(resolve_plugin_target(ws, "docling")),
                "estimated_size": PLUGIN_SPECS["docling"]["estimated_size"],
                "note": "用于复杂公式与跨栏表格 PDF 解析；缺失时默认使用内置 pypdf，不自动下载。",
            },
        },
        "cases": sorted(cases_found),
        "indexed_cases": sorted(indexed_cases),
    }


__all__ = ["LLMConfigError", "LLM_PRESETS", "UISettingsStore", "probe_local_environment"]
