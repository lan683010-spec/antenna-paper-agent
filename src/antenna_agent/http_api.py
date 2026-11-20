"""Local FastAPI surface & minimal Web Console UI — no arbitrary code exec."""

from pathlib import Path
from typing import Any, Optional

from antenna_agent import __version__
from antenna_agent.paths import PathSafetyError, normalize_workspace, resolve_configured_workspace
from antenna_agent.pipeline.mainline import run_production_pipeline
from antenna_agent.solve.executor import query_solve_run
from antenna_agent.solve.records import load_run_record
from antenna_agent.ui import (
    PluginInstallerManager,
    UISettingsStore,
    detect_and_probe_api_key,
    estimate_usage_cost,
    load_index_html,
    pick_folder_dialog,
    plan_agentic_budget,
    probe_local_environment,
)
from antenna_agent.ui.settings import LocalKeyStoreError
from antenna_agent.validate_config import run_validate_config


def create_app(workspace: Optional[Path] = None, *, secret_store_path: Optional[Path] = None):
    """Build FastAPI app. Requires optional ``fastapi`` extra at runtime."""
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.exception_handlers import request_validation_exception_handler
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import HTMLResponse, JSONResponse, Response
        from pydantic import BaseModel, ConfigDict, SecretStr
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "fastapi is required for HTTP API. Install with: pip install 'antenna-agent[http]'"
        ) from exc

    class ValidateBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        config: str
        workspace: Optional[str] = None

    class PipelineBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        config: Optional[dict[str, Any]] = None
        config_path: Optional[str] = None
        workspace: Optional[str] = None
        hfss_non_graphical: Optional[bool] = None

    class UISettingsBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        workspace: Optional[str] = None
        hfss_non_graphical: Optional[bool] = None
        llm_provider: Optional[str] = None
        llm_base_url: Optional[str] = None
        llm_model: Optional[str] = None
        llm_api_key_env: Optional[str] = None
        llm_context_window_tokens: Optional[int] = None
        llm_max_output_tokens: Optional[int] = None
        llm_request_timeout_seconds: Optional[int] = None
        api_key: Optional[SecretStr] = None
        clear_memory_api_key: bool = False

    class UIAgentRunBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        case_id: str
        question: str
        mode: str = "live"
        workspace: Optional[str] = None
        budget_mode: str = "auto"
        max_model_requests: Optional[int] = None
        max_tool_calls: Optional[int] = None

    class UIOfflineDemoBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        workspace: Optional[str] = None

    class UIPluginInstallBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        plugin: str
        consent: bool = False
        use_china_mirror: bool = True
        target_dir: Optional[str] = None
        workspace: Optional[str] = None

    class UIPickFolderBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        title: str = "请选择文件夹"
        initial_dir: Optional[str] = None

    class UIDetectApiBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        api_key: SecretStr
        provider_hint: Optional[str] = None

    class UIUploadPaperBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        filename: str
        content_base64: str
        case_id: Optional[str] = None
        build_vector: Optional[bool] = None
        workspace: Optional[str] = None

    class UIRetrieveBody(BaseModel):
        model_config = ConfigDict(extra="forbid")
        case_id: str
        query: str
        method: str = "keyword"
        top_k: int = 5
        workspace: Optional[str] = None

    app = FastAPI(
        title="antenna-agent local API",
        version=__version__,
        description="Local constrained API and minimal Web Console. Does not execute arbitrary code.",
    )
    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(request: Request, exc: RequestValidationError):
        route_path = getattr(request.scope.get("route"), "path", request.url.path)
        if route_path in {"/v1/ui/settings", "/v1/ui/detect-api"}:
            # Validation errors normally include the rejected input, potentially the entire body.
            return JSONResponse(status_code=422, content={"detail": "API 设置请求格式无效。"})
        return await request_validation_exception_handler(request, exc)

    ui_store = UISettingsStore(workspace or Path.cwd(), secret_store_path=secret_store_path)
    app.state.ui_store = ui_store
    plugin_installer = PluginInstallerManager()
    app.state.plugin_installer = plugin_installer
    app.state.pick_folder_fn = pick_folder_dialog
    app.state.detect_api_fn = detect_and_probe_api_key
    app.state.allow_shutdown = False

    def _ws(override: Optional[str]) -> Path:
        raw = override if override else ui_store.workspace
        try:
            return normalize_workspace(raw)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _ui_state_payload() -> dict[str, Any]:
        ws = ui_store.workspace
        return {
            "ok": True,
            "version": __version__,
            "settings": ui_store.public_dict(),
            "environment": probe_local_environment(
                ws, custom_plugin_paths=ui_store.get_custom_plugin_paths()
            ),
            "plugin_jobs": plugin_installer.list_jobs(),
        }

    @app.get("/", response_class=HTMLResponse)
    def ui_index() -> HTMLResponse:
        return HTMLResponse(content=load_index_html(), status_code=200)

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @app.post("/v1/ui/shutdown")
    def ui_shutdown() -> dict[str, Any]:
        if not getattr(app.state, "allow_shutdown", False):
            raise HTTPException(status_code=403, detail="当前服务模式未开启远程关闭接口")
        import os
        import threading

        threading.Timer(0.4, lambda: os._exit(0)).start()
        return {"ok": True, "message": "本地后台服务正在安全退出，现在可以关闭浏览器标签页。"}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "antenna-agent",
            "version": __version__,
            "solve_authorized": False,
            "hfss_non_graphical": ui_store.hfss_non_graphical,
            "hfss_window_mode": "headless" if ui_store.hfss_non_graphical else "graphical",
        }

    @app.get("/v1/ui/state")
    def ui_state() -> dict[str, Any]:
        return _ui_state_payload()

    @app.get("/v1/ui/plugins/jobs")
    def ui_plugin_jobs() -> dict[str, Any]:
        return {
            "ok": True,
            "jobs": plugin_installer.list_jobs(),
            "environment": probe_local_environment(
                ui_store.workspace, custom_plugin_paths=ui_store.get_custom_plugin_paths()
            ),
        }

    @app.post("/v1/ui/plugins/install")
    def ui_plugin_install(payload: UIPluginInstallBody) -> dict[str, Any]:
        ws = _ws(payload.workspace)
        try:
            job = plugin_installer.start_install(
                workspace=ws,
                plugin=str(payload.plugin).strip(),
                consent=bool(payload.consent),
                use_china_mirror=bool(payload.use_china_mirror),
                custom_target_dir=payload.target_dir,
                on_success=ui_store.set_custom_plugin_path,
            )
        except (PathSafetyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "job": job, "jobs": plugin_installer.list_jobs()}

    @app.post("/v1/ui/pick-folder")
    def ui_pick_folder(payload: UIPickFolderBody) -> dict[str, Any]:
        try:
            selected = app.state.pick_folder_fn(
                title=payload.title,
                initial_dir=payload.initial_dir or str(ui_store.workspace),
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "cancelled": selected is None, "path": selected}

    @app.post("/v1/ui/detect-api")
    def ui_detect_api(payload: UIDetectApiBody) -> dict[str, Any]:
        import inspect

        raw_key = payload.api_key.get_secret_value().strip()
        if not raw_key:
            raise HTTPException(status_code=400, detail="请先粘贴 API Key。")
        try:
            fn = app.state.detect_api_fn
            if "provider_hint" in inspect.signature(fn).parameters:
                detected = fn(raw_key, provider_hint=payload.provider_hint)
            else:
                detected = fn(raw_key)
            effective_key = str(detected.get("cleaned_key") or raw_key).strip()
            settings = ui_store.update(
                llm_provider=detected["provider"],
                llm_base_url=detected["base_url"],
                llm_model=detected["model"],
                llm_api_key_env=detected["api_key_env"],
                api_key=effective_key,
                pasted_key=raw_key,
                provider_label=detected["provider_label"],
                models=list(detected.get("models") or []),
            )
        except LocalKeyStoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception:  # noqa: BLE001
            raise HTTPException(
                status_code=400,
                detail="API Key 识别失败，请检查密钥，或手动选择对应服务商后重试。",
            ) from None
        state = _ui_state_payload()
        live_verified = detected.get("live_verified") is True
        provider_key = detected.get("provider_key")
        if not isinstance(provider_key, str) or any(
            key and key in provider_key for key in (raw_key, effective_key)
        ):
            provider_key = None
        state["detection"] = {
            "detected": True,
            "live_verified": live_verified,
            "provider_key": provider_key,
            "provider_label": settings["llm_provider_label"],
            "provider": settings["llm_provider"],
            "base_url": settings["llm_base_url"],
            "api_key_env": settings["llm_api_key_env"],
            "model": settings["llm_model"],
            "models": settings["llm_available_models"],
            "pricing": settings["llm_pricing"],
            "note": (
                "已验证 API 并获取可用模型。" if live_verified
                else "已保存服务商配置，尚未通过在线验证。"
            ),
        }
        return state

    @app.post("/v1/ui/usage/reset")
    def ui_usage_reset() -> dict[str, Any]:
        usage = ui_store.reset_usage()
        return {"ok": True, "session_usage": usage}

    @app.post("/v1/ui/upload-paper")
    def ui_upload_paper(payload: UIUploadPaperBody) -> dict[str, Any]:
        import argparse
        import base64
        import hashlib
        import re

        from antenna_agent.cli import _cmd_index
        from antenna_agent.paths import resolve_under_workspace

        ws = _ws(payload.workspace)
        raw_name = Path(payload.filename or "").name.strip()
        suffix = Path(raw_name).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md"}:
            raise HTTPException(
                status_code=400,
                detail="仅支持上传 .pdf、.txt 或 .md 格式的论文文件。",
            )
        try:
            raw_bytes = base64.b64decode(payload.content_base64, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"文件内容解码失败：{exc}") from exc
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上传的文件为空。")
        if len(raw_bytes) > 50 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="单个论文文件不能超过 50 MB。")

        stem = Path(raw_name).stem
        if payload.case_id and payload.case_id.strip():
            cid_raw = payload.case_id.strip()
        else:
            cid_raw = stem
        cid_clean = re.sub(r"[^A-Za-z0-9_-]+", "_", cid_raw).strip("_")
        if not cid_clean:
            cid_clean = "paper_" + hashlib.sha256(raw_bytes[:4096]).hexdigest()[:8]
        case_id = cid_clean[:48]

        source_rel = f"cases/{case_id}/paper{suffix}"
        try:
            dest = resolve_under_workspace(ws, source_rel)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)

        env_now = probe_local_environment(
            ws, custom_plugin_paths=ui_store.get_custom_plugin_paths()
        )
        e5_ready = bool(env_now["plugins"]["embedding_e5"].get("installed"))
        do_vector = bool(payload.build_vector) if payload.build_vector is not None else e5_ready

        ns = argparse.Namespace(
            case_id=case_id,
            source=[source_rel],
            doc_id=[f"{case_id}_paper"],
            chunk_size=400,
            chunk_overlap=80,
            build_vector=do_vector,
            persist_rel="indexes/chroma",
            parser="auto",
            chunk_strategy="structured_v1",
        )
        report, code = _cmd_index(ns, ws)
        if code != 0 or report.get("status") != "ok":
            err = "; ".join(report.get("errors") or []) or "论文解析建库失败"
            raise HTTPException(status_code=400, detail=err)

        return {
            "ok": True,
            "case_id": case_id,
            "filename": raw_name,
            "source_rel": source_rel,
            "chunk_count": int(report.get("chunk_count") or 0),
            "vector_built": do_vector,
            "index_report": report,
            "environment": probe_local_environment(
                ws, custom_plugin_paths=ui_store.get_custom_plugin_paths()
            ),
        }

    @app.post("/v1/ui/retrieve")
    def ui_retrieve(payload: UIRetrieveBody) -> dict[str, Any]:
        """Explicit case retrieval. Default stays keyword; vector and hybrid are opt-in."""
        import argparse

        from antenna_agent.cli import _cmd_retrieve

        method = str(payload.method or "keyword").strip().lower()
        if method not in {"keyword", "vector", "hybrid"}:
            raise HTTPException(status_code=400, detail="method must be keyword, vector, or hybrid")
        if not payload.case_id.strip() or not payload.query.strip():
            raise HTTPException(status_code=400, detail="case_id and query are required")
        top_k = max(1, min(int(payload.top_k), 20))
        ns = argparse.Namespace(
            case_id=payload.case_id.strip(),
            query=payload.query.strip(),
            method=method,
            chunks_json=None,
            persist_rel="indexes/chroma",
            collection=None,
            top_k=top_k,
        )
        report, code = _cmd_retrieve(ns, _ws(payload.workspace))
        report["http_exit_hint"] = code
        if code != 0 or report.get("status") != "ok":
            err = "; ".join(str(item) for item in (report.get("errors") or [])) or "检索失败"
            raise HTTPException(status_code=400, detail=err)
        return report

    @app.post("/v1/ui/settings")
    def ui_update_settings(payload: UISettingsBody) -> dict[str, Any]:
        try:
            ui_store.update(
                workspace=payload.workspace,
                hfss_non_graphical=payload.hfss_non_graphical,
                llm_provider=payload.llm_provider,
                llm_base_url=payload.llm_base_url,
                llm_model=payload.llm_model,
                llm_api_key_env=payload.llm_api_key_env,
                llm_context_window_tokens=payload.llm_context_window_tokens,
                llm_max_output_tokens=payload.llm_max_output_tokens,
                llm_request_timeout_seconds=payload.llm_request_timeout_seconds,
                api_key=payload.api_key.get_secret_value() if payload.api_key is not None else None,
                clear_memory_api_key=payload.clear_memory_api_key,
            )
        except LocalKeyStoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return _ui_state_payload()

    @app.post("/v1/ui/offline-demo")
    def ui_offline_demo(payload: UIOfflineDemoBody) -> dict[str, Any]:
        from antenna_agent.pipeline.offline_demo import run_offline_full_demo

        ws = _ws(payload.workspace)
        return run_offline_full_demo(ws)

    @app.post("/v1/ui/agent-run")
    def ui_agent_run(payload: UIAgentRunBody) -> dict[str, Any]:
        from antenna_agent.agent.run import run_agent

        ws = _ws(payload.workspace)
        mode = str(payload.mode).strip().lower()
        if mode not in {"mock", "live"}:
            raise HTTPException(status_code=400, detail="mode must be 'mock' or 'live'")
        if not payload.case_id.strip() or not payload.question.strip():
            raise HTTPException(status_code=400, detail="case_id and question are required")

        deepseek_rel: Optional[str] = None
        runtime_key: Optional[str] = None
        active_model = "mock"
        if mode == "live":
            try:
                deepseek_rel, runtime_key, active_model = ui_store.prepare_llm_run(ws)
            except LocalKeyStoreError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            except (OSError, PathSafetyError):
                raise HTTPException(status_code=400, detail="无法写入本次运行的 LLM 配置。") from None
            if runtime_key and (
                runtime_key in payload.case_id or runtime_key in payload.question
            ):
                raise HTTPException(status_code=400, detail="请从对话输入中移除 API Key。")

        budget_mode = str(payload.budget_mode or "auto").strip().lower()
        if budget_mode == "manual" or (
            payload.max_model_requests is not None or payload.max_tool_calls is not None
        ):
            auto_plan = plan_agentic_budget(payload.question)
            eff_req = max(
                1,
                min(
                    int(
                        payload.max_model_requests
                        if payload.max_model_requests is not None
                        else auto_plan["max_model_requests"]
                    ),
                    20,
                ),
            )
            eff_tools = max(
                1,
                min(
                    int(
                        payload.max_tool_calls
                        if payload.max_tool_calls is not None
                        else auto_plan["max_tool_calls"]
                    ),
                    30,
                ),
            )
            budget_plan = {
                "mode": "manual",
                "tier": "custom",
                "max_model_requests": eff_req,
                "max_tool_calls": eff_tools,
                "reason": "使用用户手动设定的上限",
            }
        else:
            budget_plan = plan_agentic_budget(payload.question)
            eff_req = int(budget_plan["max_model_requests"])
            eff_tools = int(budget_plan["max_tool_calls"])

        try:
            report, code = run_agent(
                workspace=ws,
                case_id=payload.case_id.strip(),
                question=payload.question.strip(),
                mode=mode,
                deepseek_config=deepseek_rel,
                api_key=runtime_key,
                max_model_requests=eff_req,
                max_tool_calls=eff_tools,
            )
        except Exception as exc:  # noqa: BLE001
            if mode == "live":
                raise HTTPException(status_code=400, detail="大模型运行失败，请检查设置后重试。") from None
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc
        report["http_exit_hint"] = code
        report["budget_plan"] = budget_plan

        # Compute honest cost estimate & context summary for the Agent Chat UI.
        if mode == "live":
            cost_info = estimate_usage_cost(active_model, report.get("token_usage"))
            session_usage = ui_store.record_usage(cost_info)
        else:
            cost_info = {
                "known": True,
                "is_free": True,
                "currency": "CNY",
                "cost_cny": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "note": "离线 mock 模式（不消耗 API 费用）",
            }
            session_usage = ui_store.session_usage_dict()

        tb = report.get("token_budget") if isinstance(report.get("token_budget"), dict) else {}
        tb_trace = (
            report.get("token_budget_trace")
            if isinstance(report.get("token_budget_trace"), dict)
            else {}
        )
        ctx_rep = (
            report.get("context_report")
            if isinstance(report.get("context_report"), dict)
            else {}
        )
        input_budget = tb.get("B") or (ctx_rep.get("limit") or {}).get("input_budget") or 119808
        used_ctx = (
            tb_trace.get("after_P")
            or report.get("prompt_tokens")
            or (report.get("token_usage") or {}).get("prompt_tokens")
            or 0
        )
        used_ctx_int = int(float(used_ctx or 0))
        ratio = min(1.0, used_ctx_int / float(input_budget)) if input_budget else 0.0
        report["cost_estimate"] = cost_info
        report["session_usage"] = session_usage
        report["context_summary"] = {
            "used_tokens": used_ctx_int,
            "input_budget": int(input_budget),
            "window_tokens": int(tb.get("C") or (ctx_rep.get("limit") or {}).get("window") or 128000),
            "ratio": round(ratio, 4),
            "compaction_count": int(ctx_rep.get("compaction_count") or 0),
            "last_strategy": str(ctx_rep.get("last_strategy") or "none"),
            "mode": str(ctx_rep.get("mode") or "token"),
        }
        return report

    @app.post("/v1/validate-config")
    def validate_config(payload: ValidateBody) -> dict[str, Any]:
        report, code = run_validate_config(
            config=payload.config, workspace=_ws(payload.workspace), output=None
        )
        report["http_exit_hint"] = code
        return report

    @app.post("/v1/pipeline-run")
    def pipeline_run(payload: PipelineBody) -> dict[str, Any]:
        merged_cfg = dict(payload.config or {})
        effective_non_graphical = (
            bool(payload.hfss_non_graphical)
            if payload.hfss_non_graphical is not None
            else ui_store.hfss_non_graphical
        )
        if "non_graphical" not in merged_cfg:
            merged_cfg["non_graphical"] = effective_non_graphical
        result = run_production_pipeline(
            _ws(payload.workspace),
            config=merged_cfg,
            config_path=payload.config_path,
        )
        if isinstance(result, dict):
            result.setdefault("hfss_non_graphical", bool(merged_cfg["non_graphical"]))
            result.setdefault(
                "hfss_window_mode",
                "headless" if bool(merged_cfg["non_graphical"]) else "graphical",
            )
        return result

    @app.get("/v1/runs/{case_id}/{run_id}")
    def run_status(
        case_id: str, run_id: str, workspace: Optional[str] = None
    ) -> dict[str, Any]:
        ws = _ws(workspace)
        record = load_run_record(ws, case_id=case_id, run_id=run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run record missing")
        q = query_solve_run(ws, case_id=case_id, run_id=run_id)
        return {
            "case_id": case_id,
            "run_id": run_id,
            "state": q.get("state") or record.get("state"),
            "run_record": record,
            "query": {k: q.get(k) for k in ("ok", "state", "error")},
            "hfss_solved": False,
        }

    @app.get("/v1/runs/{case_id}/{run_id}/report")
    def run_report(
        case_id: str, run_id: str, workspace: Optional[str] = None
    ) -> dict[str, Any]:
        ws = _ws(workspace)
        candidates = [
            f"reports/development/cases/{case_id}/w10_verified_{run_id}.md",
            f"reports/development/pipeline/{case_id}/{run_id}_summary.json",
            f"reports/development/inspect/{case_id}/{run_id}.html",
        ]
        found: dict[str, str] = {}
        for rel in candidates:
            try:
                from antenna_agent.paths import resolve_under_workspace

                p = resolve_under_workspace(ws, rel)
            except Exception:  # noqa: BLE001
                continue
            if p.is_file():
                found[rel] = p.read_text(encoding="utf-8")[:20000]
        if not found:
            raise HTTPException(status_code=404, detail="no report artifacts")
        return {"case_id": case_id, "run_id": run_id, "artifacts": found}

    return app


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m antenna_agent.http_api --workspace ... [--open-browser]``"""
    import argparse
    import threading
    import webbrowser

    parser = argparse.ArgumentParser(description="Local antenna-agent HTTP API & Web Console UI")
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the local Web Console UI in the default browser after startup",
    )
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("uvicorn required: pip install 'antenna-agent[http]'")
        return 4
    ws = resolve_configured_workspace(args.workspace) if args.workspace else Path.cwd()
    app = create_app(ws)
    if args.open_browser:
        url = f"http://{args.host}:{args.port}/"
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
