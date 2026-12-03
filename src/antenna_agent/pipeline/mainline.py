"""One production entry: evidence → RAG → model/tools → model/build → solve → report."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from antenna_agent.experiments.plan import (
    case_doubt_experiment_plan,
    demo_experiment_plan,
    write_experiment_plan,
)
from antenna_agent.experiments.verified_results import compare_run_to_target
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.report_io import (
    replace_owned_pointer_file,
    write_new_json_file,
    write_new_text_file,
)
from antenna_agent.solve.executor import (
    export_solve_data,
    prepare_solve_run,
    query_solve_run,
    submit_solve_run,
)
from antenna_agent.solve.inspect_view import inspect_run, write_inspect_html
from antenna_agent.solve.preflight import validate_run_bundle
from antenna_agent.solve.run_bundle import build_run_bundle, write_run_bundle


PIPELINE_OWNER = "antenna_agent.production_pipeline"
_SYNTH_CASES = frozenset({"EngineeringDemo", "SynthDipole2Port"})


def load_pipeline_config(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("pipeline config must be a JSON object")
    return data


def _chinese_block_report(blocks: list[str], *, case_id: str) -> str:
    lines = [
        f"# 生产主线阻塞报告 — {case_id}",
        "",
        "以下缺失项阻止继续；**不会**伪造几何、零指标或纠错结论。",
        "",
    ]
    for b in blocks:
        lines.append(f"- {b}")
    lines.append("")
    lines.append("合成/scripted 路径未真实 Analyze；live 须单独授权与资源限额。")
    return "\n".join(lines)


def _resolve_config_path(workspace: Path, rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    raw = Path(rel_or_abs)
    if raw.is_file():
        return raw
    try:
        p = resolve_under_workspace(workspace, rel_or_abs)
        if p.is_file():
            return p
    except PathSafetyError:
        pass
    alt = Path(__file__).resolve().parents[3] / rel_or_abs
    if alt.is_file():
        return alt
    return None


def _is_synth_case(case_id: str) -> bool:
    return case_id in _SYNTH_CASES or case_id.startswith("Synth")


def _validate_evidence_identity(
    data: dict[str, Any],
    *,
    case_id: str,
    paper_path: Path | None = None,
    expected_source_hash: str | None = None,
    expected_processing_version: str | None = None,
    require_source_identity: bool = True,
) -> dict[str, Any]:
    """Refuse foreign-case or stale evidence before reuse.

    Missing source_hash / processing_version is not identity_verified.
    When expected_* is provided, absence of the stored field is also a failure.
    """
    errors: list[str] = []
    stored_case = data.get("case_id")
    if stored_case != case_id:
        errors.append(
            f"evidence case_id={stored_case!r} != requested {case_id!r}; refuse reuse"
        )
    source_hash = data.get("source_hash")
    proc = data.get("processing_version")
    if require_source_identity:
        if not source_hash:
            errors.append("evidence missing source_hash; refuse identity_verified reuse")
        if proc is None or proc == "":
            errors.append(
                "evidence missing processing_version; refuse identity_verified reuse"
            )
    if expected_source_hash is not None:
        if not source_hash:
            errors.append("expected_source_hash set but evidence source_hash missing")
        elif str(source_hash) != str(expected_source_hash):
            errors.append("evidence source_hash != expected_source_hash")
    if expected_processing_version is not None:
        if proc is None or proc == "":
            errors.append(
                "expected_processing_version set but evidence processing_version missing"
            )
        elif str(proc) != str(expected_processing_version):
            errors.append("evidence processing_version stale vs expected")
    if paper_path is not None:
        if not paper_path.is_file():
            errors.append("registered paper_path missing; refuse identity_verified reuse")
        elif source_hash:
            from antenna_agent.hashing import sha256_file

            digest = sha256_file(paper_path)
            if str(source_hash).lower() != digest.lower():
                errors.append(
                    "evidence source_hash does not match current paper bytes; refuse stale reuse"
                )
    # Row-level foreign case pollution
    for i, row in enumerate(data.get("rows") or []):
        if not isinstance(row, dict):
            continue
        row_case = row.get("case_id")
        if row_case and row_case != case_id:
            errors.append(f"row[{i}] case_id={row_case!r} foreign; refuse reuse")
            break
    if errors:
        return {"ok": False, "error": errors[0], "errors": errors}
    return {"ok": True, "identity_verified": True}


def _stage_paper_evidence(
    workspace: Path, *, case_id: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Build or load parameter evidence — real call, not a name-only step."""
    evidence_rel = cfg.get("evidence_rel") or (
        f"reports/development/cases/{case_id}/parameter_evidence.json"
    )
    existing = _resolve_config_path(workspace, str(evidence_rel))
    paper_rel = cfg.get("paper_rel")
    paper_path = _resolve_config_path(workspace, str(paper_rel)) if paper_rel else None
    if existing is not None and not cfg.get("rebuild_evidence"):
        try:
            data = json.loads(existing.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "error": f"evidence unreadable: {exc}",
                "evidence_rel": evidence_rel,
            }
        reuse = _validate_evidence_identity(
            data,
            case_id=case_id,
            paper_path=paper_path,
            expected_source_hash=cfg.get("expected_source_hash"),
            expected_processing_version=cfg.get("expected_processing_version"),
        )
        if not reuse.get("ok"):
            return {
                "ok": False,
                "reused": False,
                "error": reuse.get("error"),
                "errors": reuse.get("errors"),
                "evidence_rel": evidence_rel,
                "case_id": data.get("case_id"),
                "refused_foreign_or_stale": True,
            }
        return {
            "ok": True,
            "reused": True,
            "evidence_rel": evidence_rel,
            "paper_found": paper_path is not None,
            "rows": len(data.get("rows") or []),
            "case_id": data.get("case_id"),
            "source_hash": data.get("source_hash"),
            "identity_verified": True,
        }

    # Prefer registered text/PDF under case examples when paper_rel missing.
    if paper_path is None:
        for rel in (
            f"config/examples/cases/{case_id}/paper_en.txt",
            f"config/examples/cases/{case_id}/paper_zh.txt",
            f"cases/{case_id}/paper_en.txt",
        ):
            paper_path = _resolve_config_path(workspace, rel)
            if paper_path is not None:
                paper_rel = rel
                break

    if paper_path is None:
        return {
            "ok": bool(_is_synth_case(case_id)),
            "skipped": True,
            "reason": "no paper/text registered for evidence build",
            "evidence_rel": evidence_rel if existing else None,
            "synth_case": _is_synth_case(case_id),
        }

    try:
        from antenna_agent.papers.evidence import build_parameter_evidence_table
        from antenna_agent.rag.parsers import load_document_pages

        doc_id = f"{case_id}_paper"
        assert paper_path is not None
        try:
            paper_ws_rel = str(paper_path.resolve().relative_to(workspace.resolve())).replace(
                "\\", "/"
            )
        except ValueError:
            # Stage external/example paper into workspace (read-only source copy).
            paper_ws_rel = f"cases/{case_id}/pipeline_staged_paper{paper_path.suffix.lower()}"
            dest = resolve_under_workspace(workspace, paper_ws_rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file():
                dest.write_bytes(paper_path.read_bytes())
        pages = load_document_pages(
            workspace,
            paper_ws_rel,
            case_id=case_id,
            doc_id=doc_id,
            parser=str(cfg.get("parser") or "auto"),
        )
        symbols = list(cfg.get("symbols") or [])
        table = build_parameter_evidence_table(
            pages, case_id=case_id, symbols=symbols or None
        )
        out_rel = f"reports/development/cases/{case_id}/pipeline_parameter_evidence.json"
        path = resolve_under_workspace(workspace, out_rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_new_json_file(path, table)
        return {
            "ok": True,
            "reused": False,
            "built": True,
            "evidence_rel": out_rel,
            "paper_rel": paper_rel or paper_ws_rel,
            "rows": len(table.get("rows") or []),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"evidence build failed: {type(exc).__name__}: {exc}",
            "paper_rel": paper_rel,
        }


def _stage_retrieve(
    workspace: Path, *, case_id: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Keyword retrieve when chunks exist; honest skip otherwise."""
    question = cfg.get("retrieve_question") or cfg.get("question")
    if not question:
        return {"ok": True, "skipped": True, "reason": "no retrieve_question"}
    try:
        from antenna_agent.rag.documents import (
            current_pointer_relative,
            load_chunks_json,
        )

        pointer = resolve_under_workspace(workspace, current_pointer_relative(case_id))
        if not pointer.is_file():
            return {
                "ok": True,
                "skipped": True,
                "reason": "no chunk pointer; run index-docs first",
            }
        ptr = json.loads(pointer.read_text(encoding="utf-8"))
        chunks_rel = ptr.get("chunks_rel") or ptr.get("manifest_rel")
        if not chunks_rel:
            return {"ok": True, "skipped": True, "reason": "chunk pointer missing chunks_rel"}
        chunks = load_chunks_json(resolve_under_workspace(workspace, str(chunks_rel)))
        method = str(cfg.get("retrieve_method") or "keyword")
        top_k = int(cfg.get("top_k") or 5)
        if method == "keyword":
            from antenna_agent.rag.keyword import keyword_search

            hits = keyword_search(
                chunks,
                query=str(question),
                case_id=case_id,
                top_k=top_k,
            )
        elif method == "hybrid":
            from antenna_agent.rag.hybrid import hybrid_search

            hits = hybrid_search(
                chunks,
                str(question),
                workspace=workspace,
                case_id=case_id,
                top_k=top_k,
            )
        elif method == "vector":
            from antenna_agent.rag.embeddings import LocalE5Embedder
            from antenna_agent.rag.index import load_case_index_pointer, vector_search

            meta = load_case_index_pointer(workspace=workspace, case_id=case_id)
            hits = vector_search(
                workspace=workspace,
                persist_rel="indexes/chroma",
                collection_name=str(meta["collection"]),
                case_id=case_id,
                query=str(question),
                embedder=LocalE5Embedder(local_files_only=True),
                top_k=top_k,
                expected_identity_key=meta.get("identity_key"),
            )
        else:
            return {"ok": False, "error": f"retrieve_method not supported: {method}"}
        return {
            "ok": True,
            "hits": len(hits),
            "method": method,
            "top_evidence_ids": [getattr(h, "evidence_id", None) for h in hits[:3]],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"retrieve failed: {type(exc).__name__}: {exc}",
        }


def _structure_support_blocks_build(
    workspace: Path, *, case_id: str, cfg: dict[str, Any]
) -> dict[str, Any] | None:
    """Refuse silent build when case structure_support marks builder unsupported."""
    if cfg.get("ignore_structure_support"):
        return None
    rel = cfg.get("structure_support_rel") or f"cases/{case_id}/structure_support.json"
    try:
        path = resolve_under_workspace(workspace, str(rel))
    except Exception:  # noqa: BLE001
        path = None
    if path is None or not path.is_file():
        repo = Path(__file__).resolve().parents[3] / str(rel)
        path = repo if repo.is_file() else None
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    support = data.get("builder_support") if isinstance(data, dict) else None
    if not isinstance(support, dict):
        return None
    decision = str(support.get("decision") or "")
    if "refuse" not in decision.lower() and support.get("srr_and_switches") != (
        "unsupported_by_current_BUILDER_OPERATIONS"
    ):
        return None
    if cfg.get("modeling_plan_rel") and cfg.get("acknowledge_unsupported_structure"):
        # Explicit plan + operator acknowledge may proceed to validation (still may fail).
        return None
    # Explicit partial patch path: never silent dipole; never claims full SRR reproduction.
    if (
        cfg.get("acknowledge_partial_patch") is True
        and str(cfg.get("family_id") or "") == "microstrip_probe_fed_patch"
        and (cfg.get("modeling_plan_rel") or cfg.get("build_partial_patch"))
    ):
        return None
    return {
        "ok": False,
        "error": (
            f"structure_support blocks modeling for {case_id}: {decision or 'unsupported'}"
        ),
        "structure_support_rel": str(rel).replace("\\", "/"),
        "builder_support": support,
        "gaps": list(data.get("gaps") or []) if isinstance(data, dict) else [],
        "hfss_solved": False,
        "geometry_created": False,
    }


def _stage_modeling(
    workspace: Path,
    *,
    case_id: str,
    cfg: dict[str, Any],
    evidence_stage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Constrained modeling: synth dipole OR explicit registered plan for any case."""
    if not cfg.get("run_modeling_build"):
        return {"ok": True, "skipped": True, "reason": "run_modeling_build not set"}
    blocked = _structure_support_blocks_build(workspace, case_id=case_id, cfg=cfg)
    if blocked is not None:
        return blocked
    try:
        from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan
        from antenna_agent.modeling.plan import validate_modeling_plan
        from antenna_agent.pipeline.proposal import apply_dimension_parameters_to_modeling_plan

        from antenna_agent.modeling.dispatcher import build_plan_from_spec
        from antenna_agent.modeling.patch import FROZEN_PATCH_CASES

        plan: dict[str, Any] | None = None
        plan_source = None
        # Prefer explicit modeling plan (non-synth constrained path).
        plan_rel = cfg.get("modeling_plan_rel")
        if plan_rel:
            path = _resolve_config_path(workspace, str(plan_rel))
            if path is None:
                return {"ok": False, "error": f"modeling_plan_rel missing: {plan_rel}"}
            plan = json.loads(path.read_text(encoding="utf-8"))
            plan_source = str(plan_rel)
            if plan.get("case_id") and plan.get("case_id") != case_id:
                return {
                    "ok": False,
                    "error": (
                        f"modeling plan case_id={plan.get('case_id')!r} "
                        f"!= pipeline case {case_id!r}"
                    ),
                }
            # Evidence must be present/verified when plan cites evidence.
            if evidence_stage and evidence_stage.get("refused_foreign_or_stale"):
                return {"ok": False, "error": "refuse modeling on refused evidence"}
            if cfg.get("require_evidence_for_modeling") and not (
                evidence_stage and evidence_stage.get("ok")
            ):
                return {"ok": False, "error": "modeling requires verified evidence stage"}
        elif "antenna_recipe" in cfg or cfg.get("schema_version") == "antenna_recipe_v1":
            plan = build_plan_from_spec({**cfg, "case_id": case_id})
            if plan.get("case_id") != case_id:
                return {"ok": False, "error": "recipe case_id differs from pipeline case"}
            plan_source = "antenna_recipe_v1"
        elif _is_synth_case(case_id) and not cfg.get("build_partial_patch"):
            from antenna_agent.modeling.dipole import (
                build_center_fed_dipole_plan,
                load_dipole_config,
            )

            cfg_rel = cfg.get("dipole_config") or (
                f"config/examples/cases/{case_id}/dipole_plan.json"
            )
            cfg_path = _resolve_config_path(workspace, str(cfg_rel))
            if cfg_path is None:
                return {"ok": False, "error": f"dipole config missing: {cfg_rel}"}
            config = load_dipole_config(cfg_path)
            plan = build_center_fed_dipole_plan(config)
            plan_source = str(cfg_rel)
        elif (
            case_id in FROZEN_PATCH_CASES
            and cfg.get("build_partial_patch")
            and cfg.get("acknowledge_partial_patch") is True
            and str(cfg.get("family_id") or "") == "microstrip_probe_fed_patch"
        ):
            from antenna_agent.modeling.patch import build_microstrip_probe_patch_plan

            patch_cfg = {
                "case_id": case_id,
                "family_id": "microstrip_probe_fed_patch",
                "design_name": cfg.get("design_name") or f"{case_id}_PartialPatch",
                "project_name": cfg.get("project_name") or f"{case_id}_partial_patch",
                "length_unit": cfg.get("length_unit") or "mm",
                "geometry": dict(cfg.get("patch_geometry") or {}),
                "materials": dict(cfg.get("patch_materials") or {}),
                "port": dict(cfg.get("port") or {}),
                "acknowledge_partial_patch": True,
                "paper_dims": bool(cfg.get("paper_dims")),
                "assumptions": list(cfg.get("assumptions") or []),
            }
            try:
                plan = build_microstrip_probe_patch_plan(patch_cfg)
            except ValueError as exc:
                return {
                    "ok": False,
                    "error": f"partial_patch_refused: {exc}",
                    "partial_structure": True,
                    "hfss_solved": False,
                    "geometry_created": False,
                }
            plan_source = "build_partial_patch"
        else:
            plan = build_plan_from_spec({"case_id": case_id})
            plan_source = "antenna_recipe_v1"

        if plan.get("family_id") == "microstrip_probe_fed_patch" and case_id not in FROZEN_PATCH_CASES:
            plan = build_plan_from_spec({"case_id": case_id})
        if plan.get("status") == "needs_evidence":
            return {"ok": False, "status": "needs_evidence", "operations": [], "paper_exact": False,
                    "geometry_created": False, "missing": plan["missing"],
                    "error": "modeling_plan_rel or a complete antenna_recipe_v1 is required"}
        dim_params = cfg.get("proposal_dimension_parameters")
        if isinstance(dim_params, dict) and dim_params:
            plan = apply_dimension_parameters_to_modeling_plan(plan, dim_params)
        validation = validate_modeling_plan(plan)
        if not validation.get("ok"):
            return {
                "ok": False,
                "error": "modeling plan validation failed",
                "validation": validation,
                "plan_source": plan_source,
            }

        # Live build only when explicitly authorized; default remains scripted/dry.
        use_live_build = bool(
            cfg.get("use_live_build")
            and cfg.get("allow_live_build")
            and str(cfg.get("mode") or "").lower() == "live"
        )
        build_backend: Any = ScriptedBuildBackend()
        backend_label = "scripted"
        output_rel = cfg.get("modeling_output_rel") or (
            f"reports/development/modeling/{case_id}/pipeline_build.aedt"
        )
        dry_run = bool(cfg.get("modeling_dry_run", True))
        if cfg.get("build_via_bridge") or use_live_build:
            bridge_python = str(cfg.get("bridge_python") or cfg.get("hfss_interpreter") or "").strip()
            interpreter = (workspace / Path(bridge_python).expanduser()).resolve() if bridge_python else None
            if interpreter is None or not interpreter.is_file():
                return {
                    "ok": False,
                    "error": (
                        "build_via_bridge requires an available bridge_python interpreter; "
                        "refusing in-process LiveBuildBackend fallback"
                    ),
                    "hfss_solved": False,
                    "geometry_created": False,
                }
            bridge_mode = str(cfg.get("bridge_backend_mode") or ("live" if use_live_build else "scripted")).strip().lower()
            if bridge_mode not in {"live", "scripted", "sdk_stub", "stub", "fake_sdk"}:
                return {"ok": False, "error": f"unsupported bridge_backend_mode: {bridge_mode}"}
            if bridge_mode == "live" and not use_live_build:
                return {"ok": False, "error": "live bridge build requires mode=live, use_live_build and allow_live_build"}
            from antenna_agent.hfss.bridge import bridge_timeout_seconds
            from antenna_agent.hfss.bridge_build import BridgeBuildBackend

            if bridge_mode == "live":
                dry_run = bool(cfg.get("modeling_dry_run", False))
            timeout = bridge_timeout_seconds(
                "build_project", max_wall_time_minutes=cfg.get("max_wall_time_minutes"),
                deadline_unix=cfg.get("deadline_unix"),
            )
            build_backend = BridgeBuildBackend(
                bridge_python=interpreter,
                workspace=workspace,
                plan=plan,
                project_rel=str(output_rel),
                design_name=str(plan.get("design_name") or ""),
                backend_mode=bridge_mode,
                enforce_approval=bridge_mode == "live",
                aedt_version=str(cfg["aedt_version"]) if cfg.get("aedt_version") else None,
                expected_executable=str(
                    cfg.get("expected_aedt_executable") or cfg.get("aedt_executable") or ""
                )
                or None,
                student_version=bool(cfg.get("student_version", False)),
                non_graphical=bool(cfg.get("non_graphical", True)),
                path_alias=cfg.get("path_alias") if isinstance(cfg.get("path_alias"), dict) else None,
                timeout_seconds=timeout,
                deadline_unix=cfg.get("deadline_unix"),
            )
            backend_label = "bridge"

        result = execute_modeling_plan(
            plan,
            backend=build_backend,
            workspace=workspace,
            output_rel=str(output_rel),
            dry_run=dry_run,
            expected_config_hash=plan.get("config_hash"),
            run_id=str(cfg.get("run_id") or "") or None,
            aedt_version=str(cfg["aedt_version"]) if cfg.get("aedt_version") else None,
            persist_reopen=bool(cfg.get("persist_reopen", True)),
        )
        stage = {
            "ok": bool(result.get("ok")),
            "result": {
                k: result.get(k)
                for k in ("ok", "output_rel", "errors", "dry_run", "reopen_evidence")
            },
            "artifact_rels": [result["output_rel"]] if result.get("output_rel") else [],
            "geometry_created": bool(result.get("geometry_created")),
            "hfss_solved": False,
            "plan_source": plan_source,
            "plan_ops": len(plan.get("operations") or plan.get("ops") or []),
            "consumed_evidence": bool(evidence_stage and evidence_stage.get("ok")),
            "build_backend": backend_label,
            "proposal_dimensions_applied": bool(
                plan.get("proposal_dimensions_applied")
            ),
            "proposal_entities_resized": plan.get("proposal_entities_resized"),
            "arm_length": plan.get("arm_length"),
            "partial_structure": bool(plan.get("partial_structure")),
            "reproduction_complete": bool(plan.get("reproduction_complete") is True),
            "family_id": plan.get("family_id"),
            "omitted_structures": list(plan.get("omitted_structures") or []),
            "reopen_evidence": result.get("reopen_evidence"),
        }
        for key in ("state", "pid", "worker_pid", "aedt_pid", "aedt_release", "retried",
                    "failed_op", "failed_op_index", "operations", "created_objects", "saved", "reopened"):
            if key in result:
                stage[key] = result[key]
        if result.get("error"):
            stage["error"] = result["error"]
        return stage
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"modeling failed: {type(exc).__name__}: {exc}"}


def _stage_agent(
    workspace: Path, *, case_id: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Optional agent tool loop; always try to extract a structured proposal."""
    from antenna_agent.pipeline.proposal import extract_structured_proposal, write_proposal

    report: dict[str, Any] | None = None
    code = 0
    if cfg.get("run_agent"):
        question = cfg.get("question") or cfg.get("retrieve_question")
        if not question:
            return {"ok": False, "error": "run_agent set but question missing"}
        mode = str(cfg.get("agent_mode") or "mock")
        try:
            from antenna_agent.agent.run import run_agent

            scripted_adapter = None
            if mode == "mock":
                # Offline contract: proposal variants from cfg drive a real tool loop.
                variants = cfg.get("agent_proposal_variants")
                if isinstance(variants, list) and variants:
                    from antenna_agent.agent.mock_model import (
                        ScriptedModelAdapter,
                        structured_proposal_script,
                    )

                    scripted_adapter = ScriptedModelAdapter(
                        script=structured_proposal_script(
                            case_id=case_id,
                            variants=list(variants),
                            notes=list(cfg.get("agent_proposal_notes") or []),
                        )
                    )
            report, code = run_agent(
                workspace=workspace,
                case_id=case_id,
                question=str(question),
                mode=mode,
                deepseek_config=cfg.get("deepseek_config"),
                scripted_adapter=scripted_adapter,
                max_model_requests=int(cfg.get("max_model_requests") or 4),
                max_tool_calls=int(cfg.get("max_tool_calls") or 8),
                knowledge_allow_shared=bool(cfg.get("knowledge_allow_shared", False)),
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"agent failed: {type(exc).__name__}: {exc}"}
    elif not cfg.get("structured_proposal"):
        return {"ok": True, "skipped": True, "reason": "run_agent not set"}

    proposal = extract_structured_proposal(
        case_id=case_id, agent_report=report, cfg=cfg
    )
    agent_ok = (code == 0) if report is not None else bool(
        proposal.get("ok") or proposal.get("skipped")
    )
    # A validated proposal is enough for downstream engineering even when the
    # retrieval finish path lands on needs_evidence (mock contract / thin index).
    if proposal.get("ok"):
        agent_ok = True
    out: dict[str, Any] = {
        "ok": agent_ok,
        "exit_code": code if report is not None else None,
        "status": (report or {}).get("status"),
        "answer_status": (report or {}).get("answer_status"),
        "model_api_executed": bool((report or {}).get("model_api_executed")),
        "stop_reason": (report or {}).get("stop_reason"),
        "thread_id": (report or {}).get("thread_id"),
        "context_report": (report or {}).get("context_report"),
        "proposal": {
            "ok": proposal.get("ok"),
            "skipped": proposal.get("skipped"),
            "proposal_hash": proposal.get("proposal_hash"),
            "source": proposal.get("source"),
            "errors": proposal.get("errors"),
            "n_variants": len(proposal.get("variants") or []),
        },
    }
    if proposal.get("ok"):
        rel = (
            f"reports/development/proposals/{case_id}/"
            f"{cfg.get('run_id') or 'pipeline'}_proposal.json"
        )
        written = write_proposal(workspace, proposal, rel=rel)
        out["proposal_rel"] = written.get("rel")
        out["proposal_full"] = proposal
    elif cfg.get("require_structured_proposal"):
        out["ok"] = False
        out["error"] = proposal.get("error") or proposal.get("reason") or "proposal required"
    return out


def _delegate_feedback_loop(workspace: Path, cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Enter the loop only when it is enabled and asks for more than one pass."""
    if cfg.get("_inside_feedback_loop"):
        return None
    override = cfg.get("feedback_loop_max_iterations_override")
    raw = cfg.get("feedback_loop")
    if override is not None:
        raw = dict(raw or {})
        raw["enabled"] = True
        raw["max_iterations"] = int(override)
        cfg["feedback_loop"] = raw
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return None
    try:
        iterations = int(raw.get("max_iterations") or 1)
    except (TypeError, ValueError):
        iterations = 1
    if iterations <= 1:
        return None
    from antenna_agent.pipeline.feedback_loop import run_feedback_loop

    return run_feedback_loop(workspace, cfg)


def run_production_pipeline(
    workspace: Path,
    *,
    config: dict[str, Any] | None = None,
    config_path: Path | str | None = None,
    backend: Any | None = None,
) -> dict[str, Any]:
    """Run the production mainline from a unified config.

    Default solve mode is scripted. Live Analyze requires program policy +
    explicit flags — never inferred from strings alone. Critical stage failures
    mark the whole run failed (not overall success).
    """
    started = time.time()
    cfg = dict(config or {})
    if config_path is not None:
        loaded = load_pipeline_config(config_path)
        cfg = {**loaded, **cfg}

    case_id = str(cfg.get("case_id") or "")
    if not case_id:
        return {
            "owner": PIPELINE_OWNER,
            "ok": False,
            "status": "blocked",
            "errors": ["case_id required; refuse EngineeringDemo default for blank"],
            "hfss_solved": False,
            "model_api_executed": False,
        }

    mode = str(cfg.get("mode") or "scripted")
    run_id = str(cfg.get("run_id") or f"pipe_{case_id}_{int(started)}")
    delegated = _delegate_feedback_loop(workspace, cfg)
    if delegated is not None:
        return delegated
    thread_id = cfg.get("thread_id")
    design_name = cfg.get("design_name")
    setup_name = cfg.get("setup_name")
    port_order = cfg.get("port_order")
    frequencies = cfg.get("frequencies_ghz")
    work_copy_rel = cfg.get("work_copy_rel")
    target_value_db = cfg.get("target_value_db")
    tolerance_db = cfg.get("tolerance_db")
    metric = str(cfg.get("metric") or "reflection_db")
    allow_live_analyze = bool(cfg.get("allow_live_analyze", False))
    solve_authorized = bool(cfg.get("solve_authorized", False))

    # Synthetic demos may fill missing geometry fields; real cases may not.
    if _is_synth_case(case_id) and mode == "scripted":
        design_name = design_name or "DipoleDemo"
        setup_name = setup_name or "Setup1"
        port_order = list(port_order or ["P1"])
        frequencies = list(frequencies or [8.0, 10.0, 12.0])
    else:
        port_order = list(port_order) if port_order else None
        frequencies = list(frequencies) if frequencies else None

    steps: list[dict[str, Any]] = []
    blocks: list[str] = []
    artifacts: dict[str, Any] = {}
    critical_failed = False

    out: dict[str, Any] = {
        "owner": PIPELINE_OWNER,
        "schema_version": 2,
        "case_id": case_id,
        "run_id": run_id,
        "mode": mode,
        "ok": False,
        "hfss_solved": False,
        "model_api_executed": False,
        "synthetic": mode in {"scripted", "mock"} or _is_synth_case(case_id),
        "analyze_authorized": False,
        "steps": steps,
        "artifacts": artifacts,
        "blocks": blocks,
        "notes": [
            "Scripted path is synthetic — not a live HFSS pass",
            "allow_live_analyze / solve_authorized stay false unless operator sets them",
            "Caller cannot self-fill ledger_verified",
            "Non-synth cases refuse EngineeringDemo/P1/10GHz silent defaults",
        ],
    }

    # --- Opt-in stage resume (research stages only) ---
    resume = None
    if cfg.get("resume"):
        from antenna_agent.pipeline.resume import open_resume_ledger

        resume = open_resume_ledger(workspace, case_id=case_id, run_id=run_id, cfg=cfg)
        out["resume_ledger_rel"] = resume.rel

    # --- Stage: paper evidence (actual call) ---
    ev = resume.reuse("paper_evidence", cfg) if resume else None
    if ev is None:
        ev = _stage_paper_evidence(workspace, case_id=case_id, cfg=cfg)
        if resume:
            resume.record("paper_evidence", ev, cfg)
    steps.append({"stage": "paper_evidence", **{k: v for k, v in ev.items() if k != "result"}})
    if ev.get("evidence_rel"):
        artifacts["evidence_rel"] = ev["evidence_rel"]
    if not ev.get("ok") and not ev.get("skipped"):
        critical_failed = True

    # --- Stage: retrieve ---
    ret = resume.reuse("retrieve", cfg) if resume else None
    if ret is None:
        ret = _stage_retrieve(workspace, case_id=case_id, cfg=cfg)
        if resume:
            resume.record("retrieve", ret, cfg)
    steps.append({"stage": "retrieve", **{k: v for k, v in ret.items() if k != "result"}})
    if not ret.get("ok") and not ret.get("skipped"):
        critical_failed = True

    # --- Stage: optional agent ---
    agent = resume.reuse("agent", cfg) if resume else None
    if agent is None:
        agent = _stage_agent(workspace, case_id=case_id, cfg=cfg)
        if resume:
            resume.record("agent", agent, cfg)
    steps.append({"stage": "agent", **agent})
    if agent.get("model_api_executed"):
        out["model_api_executed"] = True
    if not agent.get("ok") and not agent.get("skipped"):
        critical_failed = True

    # --- Stage: optional modeling (proposal modeling_plan or explicit rel) ---
    modeling_cfg = dict(cfg)
    modeling_cfg["mode"] = mode
    proposal_full = agent.get("proposal_full") if isinstance(agent, dict) else None
    run_overlay: dict[str, Any] | None = None
    if proposal_full and proposal_full.get("ok"):
        from antenna_agent.pipeline.proposal import (
            apply_variant_parameters_to_run_inputs,
            proposal_modeling_plan,
        )

        run_overlay = apply_variant_parameters_to_run_inputs(
            design_name=design_name,
            setup_name=setup_name,
            port_order=list(port_order) if port_order else None,
            frequencies_ghz=list(frequencies) if frequencies else None,
            proposal=proposal_full,
        )
        if run_overlay.get("applied"):
            if run_overlay.get("design_name"):
                design_name = run_overlay["design_name"]
            if run_overlay.get("setup_name"):
                setup_name = run_overlay["setup_name"]
            if run_overlay.get("port_order"):
                port_order = list(run_overlay["port_order"])
            if run_overlay.get("frequencies_ghz"):
                frequencies = list(run_overlay["frequencies_ghz"])
            if run_overlay.get("dimension_parameters"):
                modeling_cfg["proposal_dimension_parameters"] = dict(
                    run_overlay["dimension_parameters"]
                )
            artifacts["proposal_run_parameters"] = {
                "variant_id": run_overlay.get("variant_id"),
                "parameters_hash": run_overlay.get("parameters_hash"),
                "changed_fields": run_overlay.get("changed_fields"),
                "run_parameters": run_overlay.get("run_parameters"),
            }
            steps.append(
                {
                    "stage": "proposal_run_overlay",
                    "ok": True,
                    "variant_id": run_overlay.get("variant_id"),
                    "changed_fields": run_overlay.get("changed_fields"),
                    "parameters_hash": run_overlay.get("parameters_hash"),
                }
            )

        mp = proposal_modeling_plan(proposal_full)
        if mp is not None and not modeling_cfg.get("modeling_plan_rel"):
            # Materialize proposal modeling plan then consume via frozen rel.
            mp = dict(mp)
            mp.setdefault("case_id", case_id)
            mp_rel = (
                f"reports/development/modeling/{case_id}/"
                f"{run_id}_from_proposal.json"
            )
            mp_path = resolve_under_workspace(workspace, mp_rel)
            mp_path.parent.mkdir(parents=True, exist_ok=True)
            write_new_json_file(mp_path, mp)
            modeling_cfg["modeling_plan_rel"] = mp_rel
            modeling_cfg["run_modeling_build"] = True
            modeling_cfg["proposal_hash"] = proposal_full.get("proposal_hash")
    model_stage = resume.reuse("modeling", modeling_cfg) if resume else None
    if model_stage is None:
        model_stage = _stage_modeling(
            workspace, case_id=case_id, cfg=modeling_cfg, evidence_stage=ev
        )
        if resume:
            resume.record("modeling", model_stage, modeling_cfg)
    steps.append({"stage": "modeling", **{k: v for k, v in model_stage.items() if k != "result"}})
    if not model_stage.get("ok") and not model_stage.get("skipped"):
        critical_failed = True
    if model_stage.get("result") and model_stage["result"].get("output_rel"):
        artifacts["modeling_output"] = model_stage["result"]["output_rel"]
    if modeling_cfg.get("proposal_hash"):
        artifacts["proposal_hash"] = modeling_cfg["proposal_hash"]
    if resume:
        # Persist before engineering execution: a later solve failure must not
        # lose the proof that research stages already completed.
        resume.flush()
        out["resume"] = resume.summary()

    # --- Stage: experiment plan (structured proposal, not model-name trimming) ---
    from antenna_agent.pipeline.proposal import apply_proposal_to_experiment_plan

    if case_id == "EngineeringDemo":
        plan = demo_experiment_plan(workspace)
    else:
        plan = case_doubt_experiment_plan(workspace, case_id=case_id)
    if proposal_full:
        plan = apply_proposal_to_experiment_plan(plan, proposal_full)
        if proposal_full.get("ok") is False and cfg.get("require_structured_proposal"):
            critical_failed = True
    # Record model name for audit only — never as the decision itself.
    model_name = cfg.get("model") or cfg.get("deepseek_model")
    if model_name:
        plan = dict(plan)
        notes = list(plan.get("notes") or [])
        notes.append(f"model_name_audit_only={model_name}")
        plan["notes"] = notes
        plan["model_name_audit"] = str(model_name)
    if ev.get("ok") and ev.get("rows"):
        plan = dict(plan)
        plan["evidence_rows_consumed"] = int(ev.get("rows") or 0)
        plan["evidence_rel"] = ev.get("evidence_rel")
    if ret.get("ok") and ret.get("top_evidence_ids"):
        plan = dict(plan)
        plan["retrieve_top_evidence_ids"] = list(ret.get("top_evidence_ids") or [])
    # Freeze identity for downstream solve/build.
    from antenna_agent.modeling.identity import canonical_json, sha256_text

    reused_plan = resume.reuse("experiment_plan", cfg) if resume else None
    if reused_plan is not None:
        # Research inputs unchanged: keep the recorded plan identity. A byte-identical
        # rewrite is impossible because created_at is wall-clock and is hashed here.
        plan_hash = str(reused_plan.get("plan_hash") or "")
        artifacts["experiment_plan"] = reused_plan.get("plan_rel")
        artifacts["plan_hash"] = plan_hash
        steps.append(dict(reused_plan.get("step") or {"stage": "experiment_plan", "ok": True}))
    else:
        # Hash content only: created_at is wall-clock and must not make an
        # otherwise identical rerun look like a different plan.
        plan_hash = sha256_text(
            canonical_json(
                {k: v for k, v in plan.items() if k not in {"plan_hash", "created_at"}}
            )
        )
        plan = dict(plan)
        plan["plan_hash"] = plan_hash
        plan_written = write_experiment_plan(
            workspace,
            plan,
            rel=f"reports/development/experiment_plans/{case_id}/pipeline_{run_id}_plan.json",
        )
        artifacts["experiment_plan"] = plan_written.get("rel")
        artifacts["plan_hash"] = plan_hash
        step_payload = {
            "stage": "experiment_plan",
            "ok": True,
            "authorize_solve": plan.get("authorize_solve"),
            "variants": len(plan.get("variants") or []),
            "blocked": len(plan.get("blocked") or []),
            "proposed_only": True,
            "proposal_applied": plan.get("proposal_applied"),
            "proposal_hash": plan.get("proposal_hash"),
            "plan_hash": plan_hash,
            "evidence_rows_consumed": plan.get("evidence_rows_consumed"),
        }
        steps.append(step_payload)
        if resume:
            resume.record(
                "experiment_plan",
                {
                    "ok": True,
                    "plan_hash": plan_hash,
                    "plan_rel": artifacts["experiment_plan"],
                    "step": step_payload,
                },
                cfg,
            )
            resume.flush()
            out["resume"] = resume.summary()

    # --- Gates for geometry / live ---
    if mode == "live":
        if not design_name or not setup_name:
            blocks.append("live 模式缺少 design_name / setup_name，拒绝造模默认值")
        if not work_copy_rel:
            blocks.append("live 模式缺少 work_copy_rel（自有副本路径）")
        if not port_order:
            blocks.append("live 模式缺少 port_order")
        if not frequencies:
            blocks.append("live 模式缺少 frequencies_ghz")
        if not allow_live_analyze or not solve_authorized:
            blocks.append(
                "live Analyze 未授权：allow_live_analyze="
                f"{allow_live_analyze}, solve_authorized={solve_authorized}"
            )
    elif not _is_synth_case(case_id):
        if not design_name or not setup_name:
            blocks.append("非合成案例缺少 design_name / setup_name，拒绝套用 EngineeringDemo 默认")
        if not port_order:
            blocks.append("非合成案例缺少 port_order，拒绝默认 P1")
        if not frequencies:
            blocks.append("非合成案例缺少 frequencies_ghz，拒绝默认 10GHz")

    if blocks:
        report_rel = f"reports/development/pipeline/{case_id}/{run_id}_blocked.md"
        path = resolve_under_workspace(workspace, report_rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_new_text_file(path, _chinese_block_report(blocks, case_id=case_id))
        artifacts["block_report"] = report_rel
        out["status"] = "blocked"
        out["blocks"] = blocks
        steps.append({"stage": "gates", "ok": False, "blocks": blocks})
        _write_pipeline_summary(workspace, out)
        return out

    if critical_failed and cfg.get("fail_on_upstream", True):
        out["status"] = "failed"
        out["errors"] = ["upstream stage failed; refuse to claim overall success"]
        steps.append({"stage": "upstream_gate", "ok": False})
        _write_pipeline_summary(workspace, out)
        return out

    assert design_name and setup_name and port_order and frequencies

    # --- RunBundle + preflight ---
    bundle = build_run_bundle(
        workspace,
        case_id=case_id,
        design_name=str(design_name),
        setup_name=str(setup_name),
        port_order=list(port_order),
        frequencies_ghz=[float(f) for f in frequencies],
        mode=mode,
        work_copy_rel=work_copy_rel,
        notes=[f"pipeline run_id={run_id}", f"mode={mode}"],
    )
    bw = write_run_bundle(
        workspace,
        bundle,
        rel=f"reports/development/run_bundles/{case_id}/pipeline_{run_id}.json",
    )
    artifacts["run_bundle"] = bw.get("rel")
    pre = validate_run_bundle(
        workspace,
        bundle,
        policy={
            "allow_live_analyze": allow_live_analyze,
            "allow_readonly_precheck": True,
            "allow_live_export": bool(cfg.get("allow_live_export", False)),
        },
    )
    steps.append(
        {
            "stage": "preflight",
            "ok": bool(pre.get("schema_valid")),
            "ready": pre.get("ready"),
            "analyze_authorized": pre.get("analyze_authorized"),
            "capability": pre.get("capability"),
        }
    )
    out["analyze_authorized"] = bool(pre.get("analyze_authorized"))
    if not pre.get("ready") and mode == "live":
        blocks.append("预检未就绪，拒绝提交 Analyze")
        out["status"] = "blocked"
        out["preflight"] = pre
        out["blocks"] = blocks
        _write_pipeline_summary(workspace, out)
        return out

    # --- prepare → submit → query → export ---
    prep = prepare_solve_run(
        workspace,
        case_id=case_id,
        run_id=run_id,
        thread_id=thread_id,
        plan_hash=plan_hash,
        design_name=str(design_name),
        setup_name=str(setup_name),
        port_order=list(port_order),
        frequencies_ghz=[float(f) for f in frequencies],
        work_copy_rel=work_copy_rel,
        mode=mode if mode in {"scripted", "replay", "live"} else "scripted",
        solve_authorized=solve_authorized if mode == "live" else False,
        aedt_version=cfg.get("aedt_version"),
        backend=backend,
    )
    steps.append(
        {
            "stage": "prepare",
            "ok": bool(prep.get("ok")),
            "reused": prep.get("reused"),
            "error": prep.get("error"),
        }
    )
    if not prep.get("ok"):
        out["status"] = "failed"
        out["prepare"] = prep
        out["errors"] = [prep.get("error") or "prepare failed"]
        _write_pipeline_summary(workspace, out)
        return out

    sub = submit_solve_run(
        workspace,
        case_id=case_id,
        run_id=run_id,
        backend=backend,
        allow_live_analyze=allow_live_analyze,
    )
    steps.append(
        {
            "stage": "submit",
            "ok": bool(sub.get("ok")),
            "state": sub.get("state"),
            "error": sub.get("error"),
        }
    )
    if not sub.get("ok") and sub.get("state") not in {"running", "succeeded", "unknown"}:
        out["status"] = "failed"
        out["submit"] = sub
        out["errors"] = [sub.get("error") or "submit failed"]
        _write_pipeline_summary(workspace, out)
        return out

    q = query_solve_run(workspace, case_id=case_id, run_id=run_id, backend=backend)
    steps.append({"stage": "query", "ok": bool(q.get("ok")), "state": q.get("state")})
    if q.get("state") == "unknown":
        out["status"] = "unknown"
        out["query"] = q
        out["notes"].append("post-boundary unknown — do not blind-resubmit")
        _write_pipeline_summary(workspace, out)
        return out

    if (q.get("state") or sub.get("state")) != "succeeded":
        out["status"] = str(q.get("state") or sub.get("state") or "failed")
        out["query"] = q
        _write_pipeline_summary(workspace, out)
        return out

    exp = export_solve_data(workspace, case_id=case_id, run_id=run_id, backend=backend)
    steps.append(
        {
            "stage": "export",
            "ok": bool(exp.get("ok")),
            "export_rel": exp.get("export_rel"),
            "data_hash": exp.get("data_hash"),
        }
    )
    if not exp.get("ok"):
        out["status"] = "failed"
        out["export"] = exp
        out["errors"] = list(exp.get("errors") or [exp.get("error") or "export failed"])
        _write_pipeline_summary(workspace, out)
        return out
    artifacts["export_rel"] = exp.get("export_rel")
    artifacts["data_hash"] = exp.get("data_hash")

    freq = float(frequencies[len(frequencies) // 2])
    cmp_out = compare_run_to_target(
        workspace,
        case_id=case_id,
        run_id=run_id,
        metric=metric,
        port=str(port_order[0]),
        frequency=freq,
        target_value_db=float(target_value_db) if target_value_db is not None else None,
        tolerance_db=float(tolerance_db) if tolerance_db is not None else None,
        candidate_id=f"{case_id}:{run_id}",
        write_report=True,
    )
    steps.append(
        {
            "stage": "verified_compare",
            "ok": bool(cmp_out.get("ok")),
            "ledger_verified": (cmp_out.get("resolved") or {}).get("ledger_verified"),
            "board": (cmp_out.get("comparison") or {}).get("board"),
        }
    )
    if not cmp_out.get("ok"):
        out["status"] = "failed"
        out["errors"] = ["verified compare failed; refuse overall success"]
        out["comparison"] = cmp_out.get("comparison")
        _write_pipeline_summary(workspace, out)
        return out

    artifacts["verified_report"] = (cmp_out.get("written") or {}).get("markdown")
    artifacts["verified_json"] = (cmp_out.get("written") or {}).get("json")

    view = inspect_run(workspace, case_id=case_id, run_id=run_id, write_chart=True)
    html = write_inspect_html(workspace, view) if view.get("ok") else None
    steps.append({"stage": "inspect", "ok": bool(view.get("ok"))})
    if html:
        artifacts["inspect_html"] = html.get("rel")

    out["ok"] = True
    out["status"] = "succeeded"
    out["comparison"] = cmp_out.get("comparison")
    out["selection"] = cmp_out.get("selection")
    out["metric"] = cmp_out.get("metric")
    out["resolved"] = cmp_out.get("resolved")
    out["elapsed_s"] = round(time.time() - started, 3)
    # Aggregate real solve evidence only — never invent True from scripted success.
    solved_bits = [
        bool(model_stage.get("hfss_solved")),
        bool(sub.get("hfss_solved")),
        bool(q.get("hfss_solved")),
        bool(exp.get("hfss_solved")),
        bool((q.get("state") == "succeeded") and mode == "live" and solve_authorized),
    ]
    # Live authorized success still requires backend-reported solve flag when present.
    if mode == "live" and (sub.get("hfss_solved") or q.get("hfss_solved")):
        out["hfss_solved"] = True
    else:
        out["hfss_solved"] = False
    out["hfss_solved_evidence"] = {
        "modeling": bool(model_stage.get("hfss_solved")),
        "submit": bool(sub.get("hfss_solved")),
        "query": bool(q.get("hfss_solved")),
        "export": bool(exp.get("hfss_solved")),
        "mode": mode,
        "solve_authorized": solve_authorized,
        "any_true": any(solved_bits[:4]),
    }
    if cfg.get("build_delivery"):
        from antenna_agent.delivery.pack import build_delivery_pack

        delivery_type = str(cfg.get("delivery_type") or "offline_partial")
        evidence_rel = artifacts.get("evidence_rel") or ev.get("evidence_rel")
        export_rel = artifacts.get("export_rel")
        report_rel = artifacts.get("verified_report")
        # Use real artifact paths only — never the historical W10 draft name.
        include: list[str] = []
        critical: list[str] = []
        for rel in (evidence_rel, export_rel, report_rel):
            if rel and rel not in include:
                include.append(str(rel).replace("\\", "/"))
        if evidence_rel:
            critical.append(str(evidence_rel).replace("\\", "/"))
        if export_rel:
            critical.append(str(export_rel).replace("\\", "/"))
        if report_rel:
            critical.append(str(report_rel).replace("\\", "/"))
        if artifacts.get("inspect_html"):
            include.append(str(artifacts["inspect_html"]).replace("\\", "/"))
        if artifacts.get("verified_json"):
            include.append(str(artifacts["verified_json"]).replace("\\", "/"))

        pack = build_delivery_pack(
            workspace,
            case_id=case_id,
            run_id=run_id,
            include_rels=include or None,
            critical_rels=critical or None,
            require_critical=True,
            require_native_project=False,
            # Scripted sparam is listed when present; require_sparam False so
            # offline_partial does not demand live attestation.
            require_sparam=False,
            make_relocatable=False,
            delivery_type=delivery_type,
            work_copy_rel=None,
        )
        steps.append(
            {
                "stage": "delivery",
                "ok": bool(pack.get("ok")),
                "delivery_type": delivery_type,
                "delivery_complete": (pack.get("pack") or {}).get("delivery_complete"),
                "partial": (pack.get("pack") or {}).get("partial"),
                "json": pack.get("json"),
                "markdown": pack.get("markdown"),
                "missing_critical": pack.get("missing_critical"),
                "unusable": pack.get("unusable"),
            }
        )
        artifacts["delivery_json"] = pack.get("json")
        artifacts["delivery_markdown"] = pack.get("markdown")
        out["delivery"] = {
            "ok": bool(pack.get("ok")),
            "json": pack.get("json"),
            "markdown": pack.get("markdown"),
            "delivery_complete": (pack.get("pack") or {}).get("delivery_complete"),
            "partial": (pack.get("pack") or {}).get("partial"),
            "delivery_type": delivery_type,
            "missing_critical": pack.get("missing_critical"),
            "unusable": pack.get("unusable"),
        }
        if not pack.get("ok"):
            out["ok"] = False
            out["status"] = "failed"
            out.setdefault("errors", []).append(
                "delivery pack failed; refuse overall success"
            )

    # Single exclusive summary write (includes delivery when enabled).
    _write_pipeline_summary(workspace, out)
    return out


def _write_pipeline_summary(workspace: Path, payload: dict[str, Any]) -> str:
    case_id = payload.get("case_id") or "unknown"
    run_id = payload.get("run_id") or "run"
    rel = f"reports/development/pipeline/{case_id}/{run_id}_summary.json"
    path = resolve_under_workspace(workspace, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        # Same case+run summary may be refreshed (resume); anything else refuses.
        replace_owned_pointer_file(
            path,
            payload,
            owner_key=PIPELINE_OWNER,
            expect_identity={"case_id": case_id, "run_id": run_id},
        )
    else:
        write_new_json_file(path, payload)
    payload.setdefault("artifacts", {})["summary"] = rel.replace("\\", "/")
    return rel.replace("\\", "/")
