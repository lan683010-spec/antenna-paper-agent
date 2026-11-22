"""Smart API key auto-detection, pricing estimation, and native folder picker."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

_ZHIPU_KEY_RE = re.compile(r"^[0-9a-fA-F]{32}\.[A-Za-z0-9]{10,}$")
_EMBEDDED_GEMINI_RE = re.compile(r"(AIza[0-9A-Za-z_-]{30,45})")
_EMBEDDED_NVAPI_RE = re.compile(r"(nvapi-[0-9A-Za-z_-]{20,120})")
_EMBEDDED_SK_RE = re.compile(r"(sk-[0-9A-Za-z_-]{16,160})")


def clean_pasted_api_key(raw: str) -> str:
    """Clean a user-pasted API key string (strips quotes, env assignments, Bearer, or curl wrappers)."""
    text = (raw or "").strip()
    for zw in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        text = text.replace(zw, "")
    text = text.strip().strip("\"'`").strip()
    if text.lower().startswith("bearer "):
        text = text[7:].strip().strip("\"'`").strip()
    if "=" in text and not text.startswith(("AIza", "sk-", "nvapi-", "gsk_", "ms-")):
        lhs, rhs = text.split("=", 1)
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", lhs.strip()):
            text = rhs.strip().strip("\"'`;").strip()
    m_gem = _EMBEDDED_GEMINI_RE.search(text)
    if m_gem:
        return m_gem.group(1)
    m_nv = _EMBEDDED_NVAPI_RE.search(text)
    if m_nv:
        return m_nv.group(1)
    if " " in text or "\n" in text:
        m_sk = _EMBEDDED_SK_RE.search(text)
        if m_sk:
            return m_sk.group(1)
    return text


# Public reference pricing in CNY per 1,000,000 tokens (estimate only; not server billing).
MODEL_PRICING_CNY_PER_M: dict[str, tuple[float, float, bool]] = {
    # model_lower: (input_cny_per_1m, output_cny_per_1m, is_free)
    "glm-4-flash": (0.0, 0.0, True),
    "glm-4-flash-250414": (0.0, 0.0, True),
    "glm-4.5-flash": (0.0, 0.0, True),
    "glm-4.7-flash": (0.0, 0.0, True),
    "gemini-2.5-flash": (0.0, 0.0, True),
    "gemini-2.5-flash-lite": (0.0, 0.0, True),
    "gemini-2.0-flash": (0.0, 0.0, True),
    "gemini-1.5-flash": (0.0, 0.0, True),
    "glm-4-flashx": (0.1, 0.1, False),
    "glm-4-air": (0.5, 0.5, False),
    "glm-4-airx": (10.0, 10.0, False),
    "glm-4-plus": (5.0, 5.0, False),
    "deepseek-chat": (2.0, 8.0, False),
    "deepseek-reasoner": (4.0, 16.0, False),
    "qwen/qwen2.5-7b-instruct": (0.0, 0.0, True),
    "qwen/qwen2-7b-instruct": (0.0, 0.0, True),
    "thudm/glm-4-9b-chat": (0.0, 0.0, True),
    "qwen-turbo": (0.3, 0.6, False),
    "qwen-plus": (0.8, 2.0, False),
    "qwen-max": (2.4, 9.6, False),
    "moonshot-v1-8k": (12.0, 12.0, False),
    "moonshot-v1-32k": (24.0, 24.0, False),
    "gpt-4o-mini": (1.1, 4.4, False),
    "gpt-4o": (18.0, 72.0, False),
}

_PROVIDER_CANDIDATES: dict[str, dict[str, Any]] = {
    "zhipu": {
        "label": "智谱 BigModel",
        "provider": "openai_compatible",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "ZHIPU_API_KEY",
        "default_model": "glm-4-flash",
        "preferred_models": [
            "glm-5.3-flash",
            "glm-4.7-flash",
            "glm-4.5-flash",
            "glm-4-flash-250414",
            "glm-4-flash",
            "glm-4-air",
            "glm-4-plus",
        ],
    },
    "nvidia": {
        "label": "NVIDIA NIM（免费开发额度）",
        "provider": "openai_compatible",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "default_model": "deepseek-ai/deepseek-v3.2",
        "preferred_models": [
            "deepseek-ai/deepseek-v3.2",
            "deepseek-ai/deepseek-r1",
            "qwen/qwen3-235b-a22b",
            "meta/llama-3.3-70b-instruct",
        ],
    },
    "gemini": {
        "label": "Google Gemini (AI Studio)",
        "provider": "openai_compatible",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "default_model": "gemini-flash-lite-latest",
        "preferred_models": [
            "gemini-3.8-flash",
            "gemini-flash-latest",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-flash-lite-latest",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
        ],
    },
    "deepseek": {
        "label": "DeepSeek 官方",
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "preferred_models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "siliconflow": {
        "label": "硅基流动 SiliconFlow",
        "provider": "openai_compatible",
        "base_url": "https://api.siliconflow.cn/v1",
        "api_key_env": "SILICONFLOW_API_KEY",
        "default_model": "Qwen/Qwen2.5-7B-Instruct",
        "preferred_models": [
            "Qwen/Qwen2.5-7B-Instruct",
            "THUDM/glm-4-9b-chat",
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
        ],
    },
    "dashscope": {
        "label": "阿里云百炼 DashScope",
        "provider": "openai_compatible",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "default_model": "qwen-plus",
        "preferred_models": ["qwen-plus", "qwen-turbo", "qwen-max"],
    },
    "moonshot": {
        "label": "月之暗面 Kimi",
        "provider": "openai_compatible",
        "base_url": "https://api.moonshot.cn/v1",
        "api_key_env": "MOONSHOT_API_KEY",
        "default_model": "moonshot-v1-8k",
        "preferred_models": ["moonshot-v1-8k", "moonshot-v1-32k"],
    },
    "openrouter": {
        "label": "OpenRouter",
        "provider": "openai_compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "deepseek/deepseek-chat",
        "preferred_models": ["deepseek/deepseek-chat", "openai/gpt-4o-mini"],
    },
    "groq": {
        "label": "Groq",
        "provider": "openai_compatible",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "preferred_models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    },
    "modelscope": {
        "label": "魔搭 ModelScope",
        "provider": "openai_compatible",
        "base_url": "https://api-inference.modelscope.cn/v1",
        "api_key_env": "MODELSCOPE_API_KEY",
        "default_model": "Qwen/Qwen2.5-72B-Instruct",
        "preferred_models": ["Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen2.5-7B-Instruct"],
    },
    "openai": {
        "label": "OpenAI",
        "provider": "openai_compatible",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "preferred_models": ["gpt-4o-mini", "gpt-4o"],
    },
}


def provider_defaults_for_env(env_name: str) -> Optional[dict[str, Any]]:
    """Return known connection defaults when an older key file lacks a profile."""
    for spec in _PROVIDER_CANDIDATES.values():
        if spec["api_key_env"] == env_name:
            return {
                "provider": spec["provider"],
                "base_url": spec["base_url"],
                "model": spec["default_model"],
                "label": spec["label"],
            }
    return None


def _normalize_model_id(mid: str, *, is_gemini: bool = False) -> str:
    cleaned = mid.strip()
    if is_gemini and cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned


def _default_probe_models(base_url: str, api_key: str, timeout: float = 5.0) -> tuple[bool, list[str]]:
    """Query OpenAI-compatible GET /models endpoint (with Gemini native fallback); never logs api_key."""
    is_gemini = "generativelanguage.googleapis.com" in base_url.lower()
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "antenna-agent-ui/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                data = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(data, list):
                    return True, []
                ids: list[str] = []
                for item in data:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        mid = _normalize_model_id(item["id"], is_gemini=is_gemini)
                        if mid:
                            ids.append(mid)
                return True, ids
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError):
        pass

    # Fallback for Google Gemini: also try native v1beta/models with x-goog-api-key header
    if is_gemini:
        native_url = "https://generativelanguage.googleapis.com/v1beta/models"
        req2 = urllib.request.Request(
            native_url,
            headers={
                "x-goog-api-key": api_key,
                "Accept": "application/json",
                "User-Agent": "antenna-agent-ui/1.0",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req2, timeout=timeout) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                    models = payload.get("models") if isinstance(payload, dict) else None
                    if not isinstance(models, list):
                        return True, []
                    ids = []
                    for item in models:
                        if not isinstance(item, dict):
                            continue
                        methods = item.get("supportedGenerationMethods") or []
                        if methods and "generateContent" not in methods:
                            continue
                        name = str(item.get("name") or "").strip()
                        mid = _normalize_model_id(name, is_gemini=True)
                        if mid.startswith("gemini-"):
                            ids.append(mid)
                    return True, ids
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError):
            pass

    return False, []


def _rank_models(discovered: list[str], preferred: list[str], default_model: str) -> tuple[str, list[str]]:
    # Deduplicate preserving order, placing preferred chat models at top.
    seen: set[str] = set()
    ordered: list[str] = []
    norm_discovered = [
        m[len("models/") :] if m.startswith("models/") else m for m in discovered
    ]
    disc_lower = {m.lower(): m for m in norm_discovered}

    for pref in preferred:
        actual = disc_lower.get(pref.lower())
        if actual and actual not in seen:
            ordered.append(actual)
            seen.add(actual)

    # Filter out obvious non-chat models (embedding/rerank/audio/image/legacy) if we have plenty
    skip_tokens = (
        "embed", "rerank", "whisper", "tts", "dall-e", "flux", "cogview",
        "cogvideo", "bison", "gecko", "aqa", "imagen", "veo", "learnlm",
    )
    for m in norm_discovered:
        if m in seen:
            continue
        low = m.lower()
        if any(tok in low for tok in skip_tokens):
            continue
        ordered.append(m)
        seen.add(m)
        if len(ordered) >= 30:
            break

    if not ordered:
        ordered = list(preferred) or [default_model]
    chosen = ordered[0] if ordered else default_model
    return chosen, ordered


def detect_and_probe_api_key(
    api_key: str,
    *,
    provider_hint: Optional[str] = None,
    probe_fn: Optional[Callable[[str, str], tuple[bool, list[str]]]] = None,
) -> dict[str, Any]:
    """Infer provider, base_url, api_key_env, and available models from an API key."""
    key = clean_pasted_api_key(api_key)
    if not key:
        raise ValueError("请先粘贴 API Key。")
    if key.startswith("sk-ant-"):
        raise ValueError(
            "检测到 Anthropic (Claude) 密钥；当前仅支持 OpenAI 兼容协议（Gemini / 智谱 / DeepSeek / 硅基流动 / 阿里云百炼 / Kimi / OpenAI / Ollama）。"
        )

    probe = probe_fn or _default_probe_models
    hint = (provider_hint or "").strip().lower()
    if hint and hint != "auto" and hint in _PROVIDER_CANDIDATES:
        order = [hint]
        certain_format = True
    elif _ZHIPU_KEY_RE.match(key):
        order = ["zhipu"]
        certain_format = True
    elif key.lower().startswith("nvapi-"):
        order = ["nvidia"]
        certain_format = True
    elif key.lower().startswith("aiza") or key.startswith("AQ."):
        order = ["gemini"]
        certain_format = True
    elif key.startswith("sk-or-v1-"):
        order = ["openrouter"]
        certain_format = True
    elif key.startswith("gsk_"):
        order = ["groq"]
        certain_format = True
    elif key.startswith("ms-"):
        order = ["modelscope"]
        certain_format = True
    elif key.startswith("sk-proj-"):
        order = ["openai"]
        certain_format = True
    elif key.startswith("sk-"):
        order = ["deepseek", "siliconflow", "dashscope", "moonshot", "openai", "gemini"]
        certain_format = False
    else:
        order = ["gemini", "zhipu", "siliconflow", "dashscope", "deepseek", "modelscope", "nvidia"]
        certain_format = False

    # Step 2: Live probe /models on candidate providers
    for cand_key in order:
        spec = _PROVIDER_CANDIDATES[cand_key]
        ok, models = probe(spec["base_url"], key)
        if ok:
            chosen, ranked = _rank_models(models, spec["preferred_models"], spec["default_model"])
            pricing = get_model_pricing_info(chosen)
            return {
                "detected": True,
                "live_verified": True,
                "cleaned_key": key,
                "provider_key": cand_key,
                "provider_label": spec["label"],
                "provider": spec["provider"],
                "base_url": spec["base_url"],
                "api_key_env": spec["api_key_env"],
                "model": chosen,
                "models": ranked,
                "pricing": pricing,
                "note": f"已自动识别为 {spec['label']} 并拉取到 {len(ranked)} 个可用模型。",
            }

    # Step 3: Offline / rate-limited fallback for unambiguous key formats or explicit provider_hint
    if certain_format:
        spec = _PROVIDER_CANDIDATES[order[0]]
        chosen = spec["default_model"]
        return {
            "detected": True,
            "live_verified": False,
            "cleaned_key": key,
            "provider_key": order[0],
            "provider_label": spec["label"],
            "provider": spec["provider"],
            "base_url": spec["base_url"],
            "api_key_env": spec["api_key_env"],
            "model": chosen,
            "models": list(spec["preferred_models"]),
            "pricing": get_model_pricing_info(chosen),
            "note": f"已配置为 {spec['label']}（默认推荐模型 {chosen}，你也可以在下拉框中切换其他模型）。",
        }

    raise ValueError(
        "未能自动识别该 API Key 所属平台。你可以在输入框左侧的「平台类型」下拉框中直接指定平台（如 Google Gemini），然后再点一次「✨ 自动识别」即可！"
    )


def get_model_pricing_info(model: str) -> dict[str, Any]:
    """Return transparent public reference pricing metadata for a model."""
    low = (model or "").strip().lower()
    hit = MODEL_PRICING_CNY_PER_M.get(low)
    if hit is None:
        # Prefix match for dated snapshots like glm-4-flash-xxxx
        for k, v in MODEL_PRICING_CNY_PER_M.items():
            if low.startswith(k):
                hit = v
                break
    if hit is None:
        return {
            "known": False,
            "is_free": False,
            "currency": "CNY",
            "input_per_1m": None,
            "output_per_1m": None,
            "label": "未知单价（仅统计 Token，不编造金额）",
        }
    inp, out, is_free = hit
    if is_free:
        label = "免费模型（¥0 / 百万 tokens）"
    else:
        label = f"参考费率：输入 ¥{inp:g} / 输出 ¥{out:g}（每百万 tokens）"
    return {
        "known": True,
        "is_free": is_free,
        "currency": "CNY",
        "input_per_1m": inp,
        "output_per_1m": out,
        "label": label,
    }


def estimate_usage_cost(model: str, token_usage: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Compute honest estimated cost in CNY from server-returned token_usage."""
    usage = token_usage if isinstance(token_usage, dict) else {}
    prompt_t = int(float(usage.get("prompt_tokens") or 0))
    comp_t = int(float(usage.get("completion_tokens") or 0))
    total_t = int(float(usage.get("total_tokens") or (prompt_t + comp_t)))
    pricing = get_model_pricing_info(model)

    if not pricing["known"]:
        return {
            "known": False,
            "is_free": False,
            "currency": "CNY",
            "cost_cny": None,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "total_tokens": total_t,
            "note": pricing["label"],
        }

    cost = (prompt_t * float(pricing["input_per_1m"]) + comp_t * float(pricing["output_per_1m"])) / 1_000_000.0
    return {
        "known": True,
        "is_free": bool(pricing["is_free"]),
        "currency": "CNY",
        "cost_cny": round(cost, 6),
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": total_t,
        "note": "免费模型" if pricing["is_free"] else "按公开费率估算（以平台账单为准）",
    }


def pick_folder_dialog(
    *,
    title: str = "请选择文件夹",
    initial_dir: Optional[str] = None,
) -> Optional[str]:
    """Open native OS folder picker dialog and return selected path (or None if cancelled)."""
    if os.name != "nt":
        raise RuntimeError("当前仅支持 Windows 原生文件夹选择弹窗，请手动输入路径。")

    safe_title = (title or "请选择文件夹").replace("'", "''")
    init_str = ""
    if initial_dir:
        p = Path(initial_dir)
        if p.exists():
            init_str = str(p if p.is_dir() else p.parent).replace("'", "''")

    ps_script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$owner = New-Object System.Windows.Forms.Form; "
        "$owner.TopMost = $true; "
        "$owner.StartPosition = 'CenterScreen'; "
        "$owner.Opacity = 0; "
        "$owner.ShowInTaskbar = $false; "
        "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$dlg.Description = '{safe_title}'; "
        "$dlg.UseDescriptionForTitle = $true; "
        "$dlg.ShowNewFolderButton = $true; "
        + (f"$dlg.SelectedPath = '{init_str}'; " if init_str else "")
        + "$res = $dlg.ShowDialog($owner); "
        "$owner.Dispose(); "
        "if ($res -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.SelectedPath }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"系统文件夹选择器调用失败：{proc.stderr.strip()}")
    selected = proc.stdout.strip()
    return selected or None


def plan_agentic_budget(question: str) -> dict[str, Any]:
    """Automatically choose sensible model-request and tool-call limits from question complexity."""
    q = (question or "").strip()
    low = q.lower()

    deep_keywords = (
        "公式", "计算", "估算", "验算", "对比", "优化", "复现", "建模", "仿真", "扫频",
        "带宽", "阵列", "微带", "全流程", "详细", "步骤", "误差", "曲线", "表格",
        "formula", "calculate", "estimate", "compare", "optimize", "reproduce",
        "microstrip", "bandwidth", "vswr", "gain", "return loss", "array", "hfss",
    )
    multi_keywords = (
        "以及", "并且", "同时", "分别", "总结", "引用", "evidence", "and", "both",
        "1)", "2)", "1）", "2）", "；", ";",
    )

    deep_hits = sum(1 for kw in deep_keywords if kw in low)
    multi_hits = sum(1 for kw in multi_keywords if kw in low)
    length = len(q)

    if deep_hits >= 2 or (deep_hits >= 1 and (multi_hits >= 2 or length >= 80)) or length >= 140:
        return {
            "mode": "auto",
            "tier": "deep",
            "max_model_requests": 10,
            "max_tool_calls": 16,
            "reason": "检测到多步验算/综合复现问题，自动分配深度预算",
        }
    if deep_hits >= 1 or multi_hits >= 1 or length >= 35:
        return {
            "mode": "auto",
            "tier": "standard",
            "max_model_requests": 6,
            "max_tool_calls": 10,
            "reason": "检测到多维论文参数检索问题，自动分配标准预算",
        }
    return {
        "mode": "auto",
        "tier": "light",
        "max_model_requests": 4,
        "max_tool_calls": 6,
        "reason": "检测到简明问答，自动分配轻量预算以节省费用",
    }


__all__ = [
    "MODEL_PRICING_CNY_PER_M",
    "detect_and_probe_api_key",
    "estimate_usage_cost",
    "get_model_pricing_info",
    "pick_folder_dialog",
    "plan_agentic_budget",
]
