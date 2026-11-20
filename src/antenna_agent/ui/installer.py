"""Opt-in on-demand plugin installer for AntennaAgent UI (strict user consent).

Supported optional plugins:
- ``pyaedt``: Isolated Python 3.12 venv under ``<workspace>/.venv`` with ``pyaedt``
  (connects to local Ansys HFSS via bridge subprocess).
- ``embedding_e5``: Offline ``intfloat/multilingual-e5-small`` weights under
  ``<workspace>/.cache/hf_models``; when running inside Lite EXE without built-in
  ChromaDB/sentence-transformers, also installs an isolated ``<workspace>/.venv-rag``
  runtime and activates it cleanly on ``sys.path``.
- ``docling``: Isolated ASCII-path venv (``C:\\aa_venvs\\parse`` on Windows) with
  ``docling`` for complex formula/table PDFs.

Hard guarantees:
- Never downloads or installs anything unless ``consent=True`` is explicitly passed.
- Never modifies global Python or ``.venv-agent``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from antenna_agent.paths import normalize_workspace

DEFAULT_CHINA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"
DEFAULT_CHINA_HF = "https://hf-mirror.com"
DEFAULT_UV_ZIP_URL = (
    "https://github.com/astral-sh/uv/releases/latest/download/"
    "uv-x86_64-pc-windows-msvc.zip"
)

PLUGIN_SPECS: dict[str, dict[str, Any]] = {
    "pyaedt": {
        "title": "HFSS / PyAEDT 隔离环境",
        "estimated_size": "约 180–260 MB",
        "summary": "在工作区隔离目录创建独立 Python 3.12 环境并安装 pyaedt，仅用于桥接本机 Ansys HFSS，不修改全局 Python。",
    },
    "embedding_e5": {
        "title": "本地离线 E5 向量模型与检索运行时",
        "estimated_size": "约 660 MB（含模型；极简版首次还需约 1.1 GB 向量运行时）",
        "summary": "下载 intfloat/multilingual-e5-small 离线模型到工作区缓存；若当前为极简版，还会按需配置隔离向量运行时以启用 hybrid 混合检索。",
    },
    "docling": {
        "title": "Docling 复杂 PDF 解析环境",
        "estimated_size": "约 1.2 GB",
        "summary": "在纯英文路径（C:\\aa_venvs\\parse）安装隔离 Docling 解析环境，用于复杂公式与跨栏表格 PDF。",
    },
}


def activate_optional_rag_runtime(workspace: Path) -> bool:
    """If ``<workspace>/.venv-rag`` exists, activate its site-packages for Lite EXE."""
    site_dir = workspace / ".venv-rag" / "Lib" / "site-packages"
    if not site_dir.is_dir():
        return False
    site_str = str(site_dir)
    if site_str not in sys.path:
        sys.path.append(site_str)
    torch_lib = site_dir / "torch" / "lib"
    if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(torch_lib))
        except OSError:
            pass
    return True


def has_builtin_vector_runtime() -> bool:
    """Return True if chromadb & sentence_transformers specs are importable (fast, no cold torch import)."""
    import importlib.util

    try:
        return (
            importlib.util.find_spec("chromadb") is not None
            and importlib.util.find_spec("sentence_transformers") is not None
        )
    except Exception:
        return False


def _is_ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def resolve_plugin_target(
    workspace: Path,
    plugin: str,
    custom_target_dir: Optional[str] = None,
) -> Path:
    ws = normalize_workspace(workspace)
    if custom_target_dir and custom_target_dir.strip():
        chosen = Path(custom_target_dir.strip()).expanduser().resolve()
        if plugin == "docling" and not _is_ascii_path(chosen):
            raise ValueError(
                f"Docling 原生解析依赖纯英文路径，不支持含中文目录：{chosen}。请改选纯英文文件夹（如 C:\\aa_venvs\\parse 或 D:\\aa_parse）。"
            )
        return chosen
    if plugin == "pyaedt":
        return ws / ".venv"
    if plugin == "embedding_e5":
        return ws / ".cache" / "hf_models"
    if plugin == "docling":
        # Docling native glyph resources require an ASCII-only directory on Windows.
        if os.name == "nt":
            return Path(r"C:\aa_venvs\parse")
        cand = ws / ".venv-parse"
        return cand if _is_ascii_path(cand) else Path.home() / ".antenna_agent_parse"
    raise ValueError(f"unsupported plugin: {plugin}")


@dataclass
class InstallJob:
    job_id: str
    plugin: str
    status: str = "running"  # running | succeeded | failed
    target_path: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    error: Optional[str] = None
    logs: list[str] = field(default_factory=list)

    def append_log(self, line: str) -> None:
        cleaned = line.rstrip()
        if not cleaned:
            return
        self.logs.append(cleaned)
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "plugin": self.plugin,
            "status": self.status,
            "target_path": self.target_path,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "logs": list(self.logs[-60:]),
        }


class PluginInstallerManager:
    """Manages opt-in background plugin installation jobs."""

    def __init__(
        self,
        *,
        executor: Optional[Callable[[Path, str, bool, InstallJob], None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, InstallJob] = {}
        self._executor = executor or self._default_install

    def list_jobs(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: v.to_dict() for k, v in self._jobs.items()}

    def start_install(
        self,
        *,
        workspace: Path,
        plugin: str,
        consent: bool,
        use_china_mirror: bool = True,
        custom_target_dir: Optional[str] = None,
        on_success: Optional[Callable[[str, Path], None]] = None,
    ) -> dict[str, Any]:
        if not consent:
            raise ValueError("必须先获得用户明确同意（consent=true）后才能下载或安装可选组件。")
        if plugin not in PLUGIN_SPECS:
            raise ValueError(f"未知组件：{plugin}（支持：{', '.join(sorted(PLUGIN_SPECS))}）")
        ws = normalize_workspace(workspace)
        target = resolve_plugin_target(ws, plugin, custom_target_dir=custom_target_dir)

        with self._lock:
            existing = self._jobs.get(plugin)
            if existing and existing.status == "running":
                return existing.to_dict()
            job = InstallJob(
                job_id=f"inst_{plugin}_{int(time.time())}",
                plugin=plugin,
                status="running",
                target_path=str(target),
            )
            job.append_log(f"用户已确认同意，开始安装组件：{PLUGIN_SPECS[plugin]['title']}")
            job.append_log(f"目标隔离路径：{target}")
            self._jobs[plugin] = job

        t = threading.Thread(
            target=self._run_job,
            args=(ws, plugin, bool(use_china_mirror), job, target, on_success),
            daemon=True,
        )
        t.start()
        return job.to_dict()

    def _run_job(
        self,
        workspace: Path,
        plugin: str,
        use_china_mirror: bool,
        job: InstallJob,
        target: Path,
        on_success: Optional[Callable[[str, Path], None]] = None,
    ) -> None:
        try:
            self._executor(workspace, plugin, use_china_mirror, job)
            if on_success is not None:
                try:
                    on_success(plugin, target)
                except Exception:
                    pass
            with self._lock:
                job.status = "succeeded"
                job.finished_at = time.time()
                job.append_log("安装完成！环境状态已自动刷新。")
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                job.append_log(f"[失败] {job.error}")

    @staticmethod
    def _run_cmd(
        cmd: list[str],
        job: InstallJob,
        *,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[Path] = None,
    ) -> None:
        job.append_log("$ " + " ".join(cmd))
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        merged_env.setdefault("PYTHONIOENCODING", "utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=merged_env,
            cwd=str(cwd) if cwd else None,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            job.append_log(line)
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"命令退出码 {code}: {' '.join(cmd[:4])}")

    @classmethod
    def _ensure_uv(cls, workspace: Path, job: InstallJob) -> Path:
        candidates = [
            shutil.which("uv") or "",
            str(Path.home() / ".local" / "bin" / "uv.exe"),
            str(workspace / ".tools" / "uv.exe"),
        ]
        for cand in candidates:
            if cand and Path(cand).is_file():
                job.append_log(f"复用本机 uv 工具：{cand}")
                return Path(cand)

        tools_dir = workspace / ".tools"
        tools_dir.mkdir(parents=True, exist_ok=True)
        zip_path = tools_dir / "uv.zip"
        uv_exe = tools_dir / "uv.exe"
        job.append_log(f"未检测到本机 uv，正在下载独立 uv 工具到 {tools_dir} ...")
        urllib.request.urlretrieve(DEFAULT_UV_ZIP_URL, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in zf.namelist():
                if name.endswith("uv.exe"):
                    with zf.open(name) as src, open(uv_exe, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    break
        zip_path.unlink(missing_ok=True)
        if not uv_exe.is_file():
            raise RuntimeError("uv.exe 解压失败")
        job.append_log(f"uv.exe 准备完成：{uv_exe}")
        return uv_exe

    @classmethod
    def _default_install(
        cls,
        workspace: Path,
        plugin: str,
        use_china_mirror: bool,
        job: InstallJob,
    ) -> None:
        uv_exe = cls._ensure_uv(workspace, job)
        pip_env: dict[str, str] = {"UV_LINK_MODE": "copy"}
        index_args: list[str] = []
        if use_china_mirror:
            index_args = ["--index-url", DEFAULT_CHINA_PYPI]
            pip_env["HF_ENDPOINT"] = DEFAULT_CHINA_HF

        target_override = Path(job.target_path) if job.target_path else None

        if plugin == "pyaedt":
            venv_dir = target_override or resolve_plugin_target(workspace, "pyaedt")
            py_exe = venv_dir / "Scripts" / "python.exe"
            if not py_exe.is_file():
                cls._run_cmd(
                    [str(uv_exe), "venv", "--python", "3.12", str(venv_dir)],
                    job,
                    env=pip_env,
                )
            cls._run_cmd(
                [str(uv_exe), "pip", "install", "--python", str(py_exe), *index_args, "pyaedt"],
                job,
                env=pip_env,
            )
            os.environ["ANTENNA_AGENT_HFSS_PYTHON"] = str(py_exe)
            job.append_log(f"已绑定隔离 PyAEDT 解释器：{py_exe}")
            return

        if plugin == "embedding_e5":
            cache_dir = target_override or resolve_plugin_target(workspace, "embedding_e5")
            cache_dir.mkdir(parents=True, exist_ok=True)

            # Ensure isolated RAG runtime for Lite EXE when chromadb/sentence_transformers absent.
            rag_py: Optional[Path] = None
            if not has_builtin_vector_runtime():
                rag_venv = workspace / ".venv-rag"
                rag_py = rag_venv / "Scripts" / "python.exe"
                if not rag_py.is_file():
                    job.append_log("当前为极简版，正在创建独立向量运行时 .venv-rag ...")
                    cls._run_cmd(
                        [str(uv_exe), "venv", "--python", "3.12", str(rag_venv)],
                        job,
                        env=pip_env,
                    )
                cls._run_cmd(
                    [
                        str(uv_exe),
                        "pip",
                        "install",
                        "--python",
                        str(rag_py),
                        *index_args,
                        "chromadb",
                        "sentence-transformers",
                        "huggingface-hub",
                    ],
                    job,
                    env=pip_env,
                )
                activate_optional_rag_runtime(workspace)
                job.append_log("已激活独立向量运行时（.venv-rag）。")

            # Download intfloat/multilingual-e5-small into workspace cache.
            dl_env = dict(pip_env)
            dl_env["HF_HUB_OFFLINE"] = "0"
            dl_env["TRANSFORMERS_OFFLINE"] = "0"
            dl_env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            dl_code = (
                "from huggingface_hub import snapshot_download; "
                f"p = snapshot_download('intfloat/multilingual-e5-small', cache_dir=r'{cache_dir}'); "
                "print('E5_DOWNLOADED:', p)"
            )
            if rag_py and rag_py.is_file():
                cls._run_cmd([str(rag_py), "-c", dl_code], job, env=dl_env)
            else:
                # Full build / dev venv already has huggingface_hub in-process.
                prev_off = os.environ.get("HF_HUB_OFFLINE")
                prev_ep = os.environ.get("HF_ENDPOINT")
                try:
                    os.environ["HF_HUB_OFFLINE"] = "0"
                    if use_china_mirror:
                        os.environ["HF_ENDPOINT"] = DEFAULT_CHINA_HF
                    from huggingface_hub import snapshot_download

                    job.append_log("正在下载 intfloat/multilingual-e5-small 模型权重 ...")
                    out_p = snapshot_download(
                        "intfloat/multilingual-e5-small",
                        cache_dir=str(cache_dir),
                    )
                    job.append_log(f"E5 模型已下载至：{out_p}")
                finally:
                    if prev_off is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev_off
                    if prev_ep is None:
                        os.environ.pop("HF_ENDPOINT", None)
                    else:
                        os.environ["HF_ENDPOINT"] = prev_ep

            os.environ["ANTENNA_AGENT_MODEL_CACHE"] = str(cache_dir)
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            return

        if plugin == "docling":
            venv_dir = target_override or resolve_plugin_target(workspace, "docling")
            if not _is_ascii_path(venv_dir):
                raise ValueError(f"Docling 目录必须为纯英文路径：{venv_dir}")
            py_exe = venv_dir / "Scripts" / "python.exe"
            venv_dir.parent.mkdir(parents=True, exist_ok=True)
            if not py_exe.is_file():
                cls._run_cmd(
                    [str(uv_exe), "venv", "--python", "3.12", str(venv_dir)],
                    job,
                    env=pip_env,
                )
            cls._run_cmd(
                [str(uv_exe), "pip", "install", "--python", str(py_exe), *index_args, "docling"],
                job,
                env=pip_env,
            )
            os.environ["ANTENNA_AGENT_DOCLING_PYTHON"] = str(py_exe)
            job.append_log(f"已绑定隔离 Docling 解释器：{py_exe}")
            return


__all__ = [
    "PLUGIN_SPECS",
    "InstallJob",
    "PluginInstallerManager",
    "activate_optional_rag_runtime",
    "has_builtin_vector_runtime",
    "resolve_plugin_target",
]
