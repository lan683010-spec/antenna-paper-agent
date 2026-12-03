"""CLI entrypoints for offline core, workflow, and RAG helpers."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from antenna_agent import WORKSPACE_ENV, __version__
from antenna_agent.inventory import run_inventory
from antenna_agent.optional_deps import OptionalDependencyError
from antenna_agent.paths import (
    PathSafetyError,
    WorkspaceConfigError,
    resolve_configured_workspace,
    resolve_under_workspace,
)
from antenna_agent.report_io import emit_stdout_json
from antenna_agent.security.approval import APPROVAL_OPS
from antenna_agent.validate_config import run_validate_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="antenna_agent",
        description=(
            "Antenna paper reproduction agent CLI. "
            f"Data workspace: --workspace or {WORKSPACE_ENV}."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_ws(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--workspace",
            default=None,
            help=f"Data workspace root (or set {WORKSPACE_ENV})",
        )

    inv = sub.add_parser("inventory", help="Inspect registered local files only")
    add_ws(inv)
    inv.add_argument("--manifest", default=None)
    inv.add_argument("--output", default=None)

    val = sub.add_parser("validate-config", help="Validate case configuration declarations")
    val.add_argument("--config", required=True)
    add_ws(val)
    val.add_argument("--output", default=None)

    wf = sub.add_parser("workflow", help="Deterministic LangGraph offline workflow")
    add_ws(wf)
    wf.add_argument("--config", required=True)

    idx = sub.add_parser("index-docs", help="Chunk registered docs and optionally build vector index")
    add_ws(idx)
    idx.add_argument("--case-id", required=True)
    idx.add_argument(
        "--source",
        action="append",
        required=True,
        help="Workspace-relative source path (repeatable). .txt/.pdf",
    )
    idx.add_argument("--doc-id", action="append", default=None, help="Optional doc ids aligned to --source")
    idx.add_argument("--chunk-size", type=int, default=400)
    idx.add_argument("--chunk-overlap", type=int, default=80)
    idx.add_argument("--build-vector", action="store_true")
    idx.add_argument("--persist-rel", default="indexes/chroma")
    idx.add_argument(
        "--parser",
        default="auto",
        choices=["auto", "pypdf", "docling", "mineru"],
        help="Page-extraction backend. auto = plaintext for .txt/.md, pypdf for .pdf",
    )
    idx.add_argument(
        "--chunk-strategy",
        default=None,
        choices=["legacy_v1", "structured_v1", "tablerows_v1"],
        help="Optional chunk strategy override (default: backend-specific legacy/tablerows)",
    )

    pin = sub.add_parser(
        "parse-inspect",
        help="Measure what a page extractor recovers from one file (writes no index)",
    )
    add_ws(pin)
    pin.add_argument("--source", required=True, help="Workspace-relative .pdf/.txt source")
    pin.add_argument(
        "--parser",
        default="auto",
        choices=["auto", "pypdf", "docling", "mineru"],
    )

    ret = sub.add_parser("retrieve", help="Keyword or vector retrieval inside one case")
    add_ws(ret)
    ret.add_argument("--case-id", required=True)
    ret.add_argument("--query", required=True)
    ret.add_argument("--method", choices=["keyword", "vector", "hybrid"], default="keyword")
    ret.add_argument(
        "--chunks-json",
        default=None,
        help="Optional manifest path; default uses per-case current pointer",
    )
    ret.add_argument("--persist-rel", default="indexes/chroma")
    ret.add_argument("--collection", default=None)
    ret.add_argument("--top-k", type=int, default=5)

    rag = sub.add_parser("rag-answer", help="Two-step RAG with citation verification")
    add_ws(rag)
    rag.add_argument("--case-id", required=True)
    rag.add_argument("--query", required=True)
    rag.add_argument("--method", choices=["keyword", "vector", "hybrid"], default="keyword")
    rag.add_argument("--chunks-json", default=None)
    rag.add_argument("--persist-rel", default="indexes/chroma")
    rag.add_argument("--collection", default=None)
    rag.add_argument("--top-k", type=int, default=5)
    rag.add_argument("--generator", choices=["mock", "deepseek"], default="mock")

    demo = sub.add_parser("demo-w01", help="Run the unified W01/W01-R learning demonstration")
    add_ws(demo)
    demo.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Load cached local embedding model (explicit integration only)",
    )
    demo.add_argument("--model-cache", default=None)

    agent = sub.add_parser("agent-run", help="Agentic RAG tool loop (mock by default)")
    add_ws(agent)
    agent.add_argument("--case-id", required=True)
    agent.add_argument("--question", required=True)
    agent.add_argument("--config", default=None)
    agent.add_argument("--mode", choices=["mock", "live"], default="mock")
    agent.add_argument("--thread-id", default=None)
    agent.add_argument("--chunks-json", default=None)
    agent.add_argument("--persist-rel", default="indexes/chroma")
    agent.add_argument("--deepseek-config", default=None)
    agent.add_argument("--max-model-requests", type=int, default=None)
    agent.add_argument("--max-http-attempts", type=int, default=None)
    agent.add_argument("--max-tool-calls", type=int, default=None)
    agent.add_argument("--tool-profile", choices=["full", "qa_readonly"], default="full")
    agent.add_argument(
        "--script",
        choices=["two_search", "conflict", "no_answer", "illegal", "cross_case", "vector_probe"],
        default="two_search",
    )
    agent.add_argument(
        "--enable-conflict-interrupt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Trusted conflict interrupt policy (not derived from --script)",
    )
    agent.add_argument("--allow-vector", action="store_true", help="Enable vector_search tool backend")
    agent.add_argument(
        "--allow-web-search",
        action="store_true",
        default=False,
        help="Explicitly authorize policy-gated online web_search tool (default: disabled)",
    )
    agent.add_argument("--collection", default=None, help="Vector collection name when --allow-vector")
    agent.add_argument("--model-cache", default=None, help="Local embedding cache for vector tool")
    agent.add_argument(
        "--context-compaction",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ordinary token-saving compaction (does not disable send-capacity guard)",
    )
    agent.add_argument(
        "--context-compact-each-turn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run ordinary compaction before every model turn after the first",
    )

    agent_res = sub.add_parser("agent-resume", help="Resume an interrupted agent thread")
    add_ws(agent_res)
    agent_res.add_argument("--thread-id", required=True)
    agent_res.add_argument("--case-id", required=True)
    agent_res.add_argument("--decision", required=True, help="User decision text/JSON")
    agent_res.add_argument("--config", default=None)
    agent_res.add_argument("--question", default=None)
    agent_res.add_argument("--mode", choices=["mock", "live"], default=None)
    agent_res.add_argument("--chunks-json", default=None)
    agent_res.add_argument("--persist-rel", default=None, help="Override only when matching stored identity")
    agent_res.add_argument(
        "--script",
        choices=["two_search", "conflict", "no_answer", "vector_probe"],
        default="two_search",
    )
    agent_res.add_argument(
        "--enable-conflict-interrupt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override stored conflict policy; default keeps thread meta",
    )
    agent_res.add_argument(
        "--allow-vector",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Restore vector tool; default keeps stored thread allow_vector",
    )
    agent_res.add_argument("--collection", default=None, help="Must match stored index collection when set")
    agent_res.add_argument(
        "--model-cache",
        default=None,
        help="Local embedding cache; required path for offline vector resume",
    )

    agent_st = sub.add_parser("agent-status", help="Inspect persisted agent thread state")
    add_ws(agent_st)
    agent_st.add_argument("--thread-id", required=True)

    demo2 = sub.add_parser("demo-w02", help="Unified W02 Agentic RAG + persistence demonstration")
    add_ws(demo2)

    inst = sub.add_parser("check-install", help="Verify unique antenna-agent install identity")
    add_ws(inst)

    reg = sub.add_parser("register-paper", help="Register a workspace paper/source for one case")
    add_ws(reg)
    reg.add_argument("--case-id", required=True)
    reg.add_argument("--doc-id", required=True)
    reg.add_argument("--source", required=True, help="Workspace-relative source path")
    reg.add_argument("--media-type", default="application/pdf")
    reg.add_argument("--source-url", default=None)
    reg.add_argument("--license-note", default=None)
    reg.add_argument("--expected-sha256", default=None)
    reg.add_argument("--public", action="store_true")

    imp = sub.add_parser(
        "import-paper",
        help="Import a hash-checked external registered PDF into the workspace (no download)",
    )
    add_ws(imp)
    imp.add_argument("--case-id", required=True)
    imp.add_argument("--doc-id", required=True)
    imp.add_argument("--external", required=True, help="Absolute path to already-local PDF")
    imp.add_argument("--dest", required=True, help="Workspace-relative destination")
    imp.add_argument("--expected-sha256", required=True)
    imp.add_argument("--source-url", default=None)
    imp.add_argument("--license-note", default=None)

    pev = sub.add_parser("paper-evidence", help="Build parameter evidence table from registered PDF/text")
    add_ws(pev)
    pev.add_argument("--case-id", required=True)
    pev.add_argument("--source", required=True, help="Workspace-relative PDF/TXT already registered")
    pev.add_argument("--doc-id", required=True)
    pev.add_argument("--symbol", action="append", default=None)

    vision = sub.add_parser(
        "vision-extract",
        help="Opt-in two-pass paper vision extraction (uses the selected provider)",
    )
    add_ws(vision)
    vision.add_argument("--case-id", required=True)
    vision.add_argument("--source", required=True, help="Workspace-relative source PDF")
    vision.add_argument("--provider", choices=["gemini", "deepseek", "openai_compatible"], default="gemini")
    vision.add_argument("--model", default=None)
    vision.add_argument("--base-url", default=None)
    vision.add_argument("--pages", default=None, help="Comma-separated one-based PDF pages")
    vision.add_argument("--dpi", type=int, default=300)
    vision.add_argument("--crop-json", default=None, help="Workspace-relative crop-region JSON")

    hf = sub.add_parser("hfss-readonly", help="Read-only HFSS work-copy inspection (no solve)")
    add_ws(hf)
    hf.add_argument("--config", default="config/hfss.json")
    hf.add_argument("--design", required=True)
    hf.add_argument("--work-copy-rel", required=True, help="Workspace-relative .aedt copy path")
    hf.add_argument("--expected-source-sha256", default=None)
    mode = hf.add_mutually_exclusive_group()
    mode.add_argument("--graphical", dest="non_graphical", action="store_false")
    mode.add_argument("--headless", dest="non_graphical", action="store_true")
    hf.set_defaults(non_graphical=None)
    hf.add_argument(
        "--backend",
        choices=["scripted", "bridge"],
        default="scripted",
        help="scripted=offline injectable; bridge=HFSS interpreter JSON bridge",
    )
    hf.add_argument("--bridge-python", default=None)
    hf.add_argument("--prepare-copy-from-source", action="store_true")

    from antenna_agent.hfss.cli_commands import add_hfss_commands

    add_hfss_commands(sub, add_ws)

    from antenna_agent.part5_cli import add_part5_commands

    add_part5_commands(sub, add_ws)

    mp = sub.add_parser("modeling-plan", help="Validate a ModelingPlan draft (no HFSS file creation)")
    add_ws(mp)
    source = mp.add_mutually_exclusive_group(required=True)
    source.add_argument("--case-id")
    source.add_argument("--from-spec", help="Workspace-relative JSON containing an antenna_recipe_v1 blueprint")
    mp.add_argument("--mode", default="1x1", help="Compatibility flag. Set array dimensions in the blueprint.")
    mp.add_argument("--allow-engineering-defaults", action="store_true",
                    help="Compatibility flag. Specify engineering assumptions in the blueprint.")
    mp.add_argument("--preflight", action=argparse.BooleanOptionalAction, default=True)
    mp.add_argument("--design-name", default=None)
    mp.add_argument("--missing", action="append", default=None)

    gmap = sub.add_parser(
        "geometry-map",
        help="Build Chinese geometry/port mapping from a readonly HFSS report (no HFSS open)",
    )
    add_ws(gmap)
    gmap.add_argument("--case-id", required=True)
    gmap.add_argument(
        "--readonly-report",
        required=True,
        help="Workspace-relative HFSS readonly JSON",
    )
    gmap.add_argument(
        "--evidence-report",
        default=None,
        help="Optional workspace-relative parameter evidence JSON",
    )

    mbuild = sub.add_parser(
        "modeling-build",
        help="Dry-run or execute a constrained ModelingPlan (no solve)",
    )
    add_ws(mbuild)
    mbuild.add_argument(
        "--config",
        default="config/examples/cases/EngineeringDemo/dipole_plan.json",
        help="Dipole/EngineeringDemo config JSON",
    )
    mbuild.add_argument("--output-rel", required=True, help="New .aedt path under workspace")
    mbuild.add_argument("--dry-run", action="store_true")
    mbuild.add_argument(
        "--backend",
        choices=["scripted", "live"],
        default="scripted",
        help="scripted=offline placeholder; live=PyAEDT new project",
    )
    mbuild.add_argument("--hfss-config", default="config/hfss.json")
    mb_mode = mbuild.add_mutually_exclusive_group()
    mb_mode.add_argument(
        "--graphical",
        dest="non_graphical",
        action="store_false",
        help="Show HFSS GUI window while building so operator can supervise AI modeling",
    )
    mb_mode.add_argument(
        "--headless",
        dest="non_graphical",
        action="store_true",
        help="Run HFSS in background non-graphical mode",
    )
    mbuild.set_defaults(non_graphical=None)

    kb = sub.add_parser(
        "kb",
        help="Layered knowledge library management (register/ingest/route/formula)",
    )
    add_ws(kb)
    kb.add_argument(
        "action",
        choices=[
            "seed",
            "register",
            "list",
            "show",
            "validate",
            "ingest",
            "rebuild",
            "disable",
            "history",
            "stats",
            "health",
            "route",
            "formula",
            "publish-vector",
            "vector-query",
            "vector-status",
            "import-pack",
            "install-packs",
            "rebuild-catalog",
            "query",
            "sync",
            "import-private-pdf",
            "web-search",
        ],
    )
    kb.add_argument("--source-id")
    kb.add_argument("--scope", choices=["case", "shared"])
    kb.add_argument("--case-id")
    kb.add_argument("--library-id")
    kb.add_argument("--role")
    kb.add_argument("--status")
    kb.add_argument("--title")
    kb.add_argument("--version")
    kb.add_argument("--path-rel")
    kb.add_argument("--access", default="public_sample")
    kb.add_argument("--aedt-version")
    kb.add_argument("--pyaedt-version")
    kb.add_argument("--pending-reason")
    kb.add_argument("--question")
    kb.add_argument("--formula-id")
    kb.add_argument("--frequency", type=float)
    kb.add_argument("--frequency-unit", default="GHz")
    kb.add_argument("--length-unit", default="mm")
    kb.add_argument("--velocity-factor", type=float, default=1.0)
    kb.add_argument("--activate", action="store_true", default=True)
    kb.add_argument("--no-activate", action="store_true")
    kb.add_argument(
        "--publish-vector",
        action="store_true",
        help="During ingest/rebuild, also publish shared Chroma (cached E5 only)",
    )
    kb.add_argument(
        "--model-cache",
        default=None,
        help="Local embedding cache dir for kb publish-vector / vector-query",
    )
    kb.add_argument(
        "--no-shared",
        action="store_true",
        help="Refuse all shared libraries for this route (trusted CLI flag)",
    )
    kb.add_argument("--payload-json", help="JSON object for register")
    kb.add_argument("--top-k", type=int, default=5)
    kb.add_argument("--manifest", help="Workspace-relative pack manifest for import-pack")
    kb.add_argument("--dry-run", action="store_true")
    kb.add_argument(
        "--chunk-strategy",
        default=None,
        choices=["legacy_v1", "structured_v1", "tablerows_v1"],
    )
    kb.add_argument(
        "--parser",
        default=None,
        choices=["auto", "pypdf", "docling"],
        help="Parser for kb ingest/rebuild/import-pack",
    )
    kb.add_argument("--include-extended", action="store_true", help="kb seed: also register EXTENDED_REFERENCE_SOURCES")
    kb.add_argument("--er", type=float, help="Substrate er for microstrip_patch_estimate")
    kb.add_argument("--substrate-height-mm", type=float, help="Substrate height mm for microstrip_patch_estimate")
    kb.add_argument("--max-scan-deg", type=float, help="Max scan angle for array_grating_lobe_max_spacing")
    kb.add_argument("--query", help="Search query text for kb query / sync / web-search")
    kb.add_argument("--pack-id", action="append", default=None, help="Select pack_id(s) for kb install-packs")
    kb.add_argument(
        "--init-trust-and-approve",
        action="store_true",
        default=False,
        help="Operator-only: initialize trust and sign each core-pack registry approval",
    )
    kb.add_argument("--providers", default=None, help="Comma-separated providers for kb sync (crossref,openalex,arxiv)")
    kb.add_argument("--provider", default="auto", help="Provider for kb web-search (auto|ddg|academic|tavily|brave|serper|deepseek_search)")
    kb.add_argument("--year-min", type=int, default=None, help="Minimum publication year filter")
    kb.add_argument("--year-max", type=int, default=None, help="Maximum publication year filter")
    kb.add_argument("--max-per-provider", type=int, default=10, help="Max records per provider for kb sync")
    kb.add_argument("--max-results", type=int, default=5, help="Max results for kb web-search")
    kb.add_argument("--topic", action="append", default=None, help="Topic tag(s) for kb query or import-private-pdf")
    kb.add_argument("--material", default=None, help="Material name lookup for kb query")
    kb.add_argument("--pdf", default=None, help="Local PDF path (read-only) for kb import-private-pdf")
    kb.add_argument("--markdown", default=None, help="Local extracted Markdown path for kb import-private-pdf")
    kb.add_argument("--max-pages", type=int, default=None, help="Optional page limit for kb import-private-pdf")
    kb.add_argument("--allow-web-search", action="store_true", default=False, help="Explicitly allow network in kb web-search")
    kb.add_argument("--include-private", action="store_true", default=False, help="Include local private sources in kb route")

    suggest = sub.add_parser(
        "evidence-plan",
        help="Evidence-backed modeling suggestion / Chinese check report (offline)",
    )
    add_ws(suggest)
    suggest.add_argument("--case-id", required=True)
    suggest.add_argument("--task", required=True, help="User modeling task text")
    suggest.add_argument(
        "--evidence-report",
        default=None,
        help="Workspace-relative parameter evidence JSON",
    )
    suggest.add_argument(
        "--geometry-map",
        default=None,
        help="Optional workspace-relative geometry mapping JSON",
    )
    suggest.add_argument(
        "--dipole-config",
        default=None,
        help="Optional EngineeringDemo dipole config (synthetic only)",
    )
    suggest.add_argument(
        "--output-rel",
        default=None,
        help="Optional workspace-relative JSON output path",
    )
    suggest.add_argument(
        "--chinese-report-rel",
        default=None,
        help="Optional workspace-relative Markdown report path",
    )

    pipe = sub.add_parser(
        "pipeline-run",
        help="Production mainline: evidence→bundle→preflight→run→metrics→report",
    )
    add_ws(pipe)
    pipe.add_argument(
        "--config",
        default="config/examples/pipeline.engineering_demo.json",
        help="Unified pipeline JSON config",
    )
    pipe.add_argument("--case-id", default=None)
    pipe.add_argument("--run-id", default=None)
    pipe.add_argument("--mode", default=None, choices=["scripted", "replay", "live"])
    pipe.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Reuse completed research stages (paper_evidence/retrieve/agent/modeling/"
            "experiment_plan) when the input fingerprint of the same case+run still matches"
        ),
    )
    pipe.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help=(
            "Explicit feedback-loop iteration cap (1..10). "
            "Does not enable live analyze. Omitted leaves the single-pass path."
        ),
    )

    offline = sub.add_parser(
        "offline-demo",
        help=(
            "One-command offline full demo: package assets→index→RAG→mock agent→"
            "modeling→scripted solve→Chinese report→offline_partial delivery"
        ),
    )
    add_ws(offline)
    offline.add_argument("--run-id", default=None, help="Override demo run_id")

    vcmp = sub.add_parser(
        "verified-compare",
        help="Trusted run_id→ledger→export→metrics→compare (no caller ledger_verified)",
    )
    add_ws(vcmp)
    vcmp.add_argument("--case-id", required=True)
    vcmp.add_argument("--run-id", required=True)
    vcmp.add_argument("--metric", default="reflection_db")
    vcmp.add_argument("--port", default=None)
    vcmp.add_argument("--port-j", help="Second port for ordered coupling comparisons")
    vcmp.add_argument("--farfield-rel", default=None)
    vcmp.add_argument("--frequency", type=float, default=None)
    vcmp.add_argument("--target-value-db", type=float, default=None)
    vcmp.add_argument("--tolerance-db", type=float, default=None)

    live_req = sub.add_parser(
        "live-run-request",
        help="Write concrete W10 live-run request artifacts (no Analyze/paid calls)",
    )
    add_ws(live_req)
    live_req.add_argument("--case-id", default="C01")
    live_req.add_argument("--baseline-run-id", default=None)
    live_req.add_argument("--experiment-plan-rel", default=None)
    live_req.add_argument("--run-bundle-rel", default=None)

    draft = sub.add_parser(
        "case-draft",
        help="Write Chinese case baseline draft from registered evidence",
    )
    add_ws(draft)
    draft.add_argument("--case-id", required=True)
    draft.add_argument("--verified-run-id", default=None)

    mig = sub.add_parser(
        "migration-preflight",
        help="Second-case migration preflight (no solve; awaiting_real_paper if needed)",
    )
    add_ws(mig)
    mig.add_argument("--case-id", required=True)
    mig.add_argument("--paper-rel", default=None)

    c03 = sub.add_parser(
        "c03-boundaries",
        help="Run C03 failure-boundary scenarios (honest stop; no invented success)",
    )
    add_ws(c03)
    c03.add_argument("--scenario-id", default=None, help="One scenario id; default=all")

    pdf = sub.add_parser(
        "pdf-pack",
        help="Write a PDF from Markdown with CJK font support",
    )
    add_ws(pdf)
    pdf.add_argument("--case-id", required=True)
    pdf.add_argument("--markdown-rel", required=True)
    pdf.add_argument("--pdf-rel", default=None)

    appr = sub.add_parser("approve", help="Issue a one-time operator approval token")
    add_ws(appr)
    appr.add_argument("--op", required=True, choices=sorted(APPROVAL_OPS))
    appr.add_argument("--target", required=True, help="Workspace-relative target path")
    appr.add_argument("--reason", required=True)
    appr.add_argument("--ttl", type=int, default=10, help="Minutes until expiry (max 1440)")
    appr.add_argument("--target-hash", default=None)
    appr.add_argument("--content-hash", default=None, help="Frozen request digest for a content-bound approval")
    appr.add_argument("--issued-by", default="operator")

    appr_list = sub.add_parser("approvals", help="List pending approval tokens")
    add_ws(appr_list)
    appr_list.add_argument("--all", action="store_true", help="Include consumed tokens")

    appr_revoke = sub.add_parser("revoke", help="Revoke an unused approval token")
    add_ws(appr_revoke)
    appr_revoke.add_argument("--approval-id", required=True)

    return parser


def emit_report(report: dict[str, Any]) -> None:
    emit_stdout_json(report)


def _resolve_chunks_path(workspace: Path, case_id: str, chunks_json: str | None) -> Path:
    from antenna_agent.paths import resolve_under_workspace
    from antenna_agent.rag.documents import current_pointer_relative

    if chunks_json:
        return resolve_under_workspace(workspace, chunks_json)
    pointer = resolve_under_workspace(workspace, current_pointer_relative(case_id))
    if not pointer.is_file():
        raise FileNotFoundError(
            f"no current chunk pointer for case {case_id!r}; run index-docs first"
        )
    meta = json.loads(pointer.read_text(encoding="utf-8"))
    if meta.get("case_id") != case_id:
        raise PathSafetyError(
            f"chunk pointer case_id mismatch: pointer={meta.get('case_id')!r} request={case_id!r}"
        )
    return resolve_under_workspace(workspace, meta["manifest_rel"])


def _load_chunks(workspace: Path, case_id: str, chunks_json: str | None):
    from antenna_agent.rag.documents import load_chunks_json

    path = _resolve_chunks_path(workspace, case_id, chunks_json)
    chunks = load_chunks_json(path)
    return [c for c in chunks if c.case_id == case_id], path


def _allowed_hashes_from_chunks(chunks) -> set[str]:
    return {c.source_hash for c in chunks}


def _cmd_index(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.paths import resolve_under_workspace
    from antenna_agent.rag.documents import (
        activate_chunk_pointer,
        chunk_pages,
        write_chunk_manifest_safe,
    )
    from antenna_agent.rag.parsers import ParserUnavailable, load_document_pages, resolve_backend
    from antenna_agent.rag.processing_identity import (
        parse_identity_from_pages,
        resolve_batch_processing_version,
        resolve_chunk_strategy,
    )

    sources = list(args.source)
    doc_ids = list(args.doc_id or [])
    if doc_ids and len(doc_ids) != len(sources):
        return {"status": "failed", "errors": ["--doc-id count must match --source"]}, 2
    if not doc_ids:
        doc_ids = [f"doc{i}" for i in range(len(sources))]

    # Resolve and register inputs before any parsing/writing.
    registered_inputs: list[Path] = []
    for source in sources:
        path = resolve_under_workspace(workspace, source)
        if not path.is_file():
            return {
                "status": "failed",
                "errors": [f"source missing: {source}"],
                "case_id": args.case_id,
            }, 2
        registered_inputs.append(path)

    requested_parser = getattr(args, "parser", "auto")
    # Load and chunk per source so TXT helpers cannot force PDF tables onto legacy.
    per_source_pages: list[list[dict[str, Any]]] = []
    source_parts: list[dict[str, Any]] = []
    try:
        for source, doc_id in zip(sources, doc_ids):
            pages = load_document_pages(
                workspace,
                source,
                case_id=args.case_id,
                doc_id=doc_id,
                parser=requested_parser,
            )
            identity = parse_identity_from_pages(pages)
            backend = identity.get("backend") or resolve_backend(
                requested_parser, suffix=Path(source).suffix
            )
            strategy = getattr(args, "chunk_strategy", None) or resolve_chunk_strategy(
                backend=str(backend)
            )
            source_parts.append(
                {
                    "backend": backend,
                    "backend_version": identity.get("backend_version"),
                    "chunk_strategy": strategy,
                    "parse_options": {
                        "page_policy": "physical_prov_v1",
                        "item_locator": "per_item_v1",
                    }
                    if backend == "docling"
                    else None,
                    "source": source,
                }
            )
            per_source_pages.append(pages)
    except ParserUnavailable as exc:
        return {
            "status": "failed",
            "case_id": args.case_id,
            "errors": [str(exc)],
            "parser": requested_parser,
            "model_api_executed": False,
        }, 2

    processing_version = resolve_batch_processing_version(source_parts)
    chunks = []
    strategies_used: list[str] = []
    for pages, part in zip(per_source_pages, source_parts):
        strategy = str(part["chunk_strategy"])
        strategies_used.append(strategy)
        chunks.extend(
            chunk_pages(
                pages,
                chunk_size_chars=args.chunk_size,
                chunk_overlap_chars=args.chunk_overlap,
                processing_version=processing_version,
                chunk_strategy=strategy,
            )
        )

    backends = sorted({str(p["backend"]) for p in source_parts})
    backend_label = backends[0] if len(backends) == 1 else "mixed"
    # Defer pointer activation when vector publish is requested so a failed
    # embedding/index step cannot leave keyword pointing at a new revision alone.
    defer_activate = bool(args.build_vector)
    written = write_chunk_manifest_safe(
        workspace=workspace,
        chunks=chunks,
        registered_inputs=registered_inputs,
        case_id=args.case_id,
        processing_version=processing_version,
        chunk_size_chars=args.chunk_size,
        chunk_overlap_chars=args.chunk_overlap,
        activate=not defer_activate,
    )
    report: dict[str, Any] = {
        "status": "ok",
        "case_id": args.case_id,
        "chunk_count": len(chunks),
        "chunks_path": written["manifest_path"],
        "chunks_rel": written["manifest_rel"],
        "pointer_rel": written["pointer_rel"],
        "processing_version": processing_version,
        "chunk_strategy": strategies_used[0] if len(set(strategies_used)) == 1 else "per_source",
        "chunk_strategies": strategies_used,
        "backend": backend_label,
        "backend_version": next(
            (p.get("backend_version") for p in source_parts if p.get("backend_version")),
            None,
        ),
        "source_identities": source_parts,
        "parser_requested": requested_parser,
        "chunk_size_chars": args.chunk_size,
        "chunk_overlap_chars": args.chunk_overlap,
        "parser": requested_parser,
        "extraction_methods": sorted(
            {
                str(page.get("extraction_method"))
                for group in per_source_pages
                for page in group
            }
        ),
        "pointer_activated": bool(written.get("activated")),
        "metering": "characters",
        "model_api_executed": False,
        "hfss_executed": False,
        "solve_authorized": False,
        "evidence_verified": False,
    }
    if args.build_vector:
        from antenna_agent.rag.embeddings import LocalE5Embedder
        from antenna_agent.rag.index import (
            IndexIdentity,
            build_or_replace_index,
            commit_staged_index_pointer,
            discard_staged_index,
            load_case_index_pointer,
        )
        from antenna_agent.rag.publish_guard import (
            clear_publish_block,
            write_publish_block,
        )
        from antenna_agent.rag.resource_id import chunk_pointer_rel

        hashes = tuple(sorted({c.source_hash for c in chunks}))
        chunk_pointer_path = resolve_under_workspace(
            workspace, chunk_pointer_rel(args.case_id)
        )
        previous_chunk_pointer = None
        if chunk_pointer_path.is_file():
            try:
                previous_chunk_pointer = json.loads(
                    chunk_pointer_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                previous_chunk_pointer = None

        from antenna_agent.security.coordinated_publish import (
            coordinated_publish_session,
            mark_coordinated_rollback,
            preflight_dual_pointer_publish,
        )

        staged_vector: dict[str, Any] | None = None
        chunk_activated = False
        try:
            embedder = LocalE5Embedder()
            index_identity = IndexIdentity(
                case_id=args.case_id,
                source_hashes=hashes,
                chunk_size_chars=args.chunk_size,
                chunk_overlap_chars=args.chunk_overlap,
                embedding_model_id=embedder.info.model_id,
                embedding_revision=embedder.info.revision,
                embedding_dimension=embedder.info.dimension,
                processing_version=processing_version,
            )
            # Stage vector without flipping its active pointer, then activate
            # chunk + vector in order. If chunk activation fails, discard staging
            # and leave both active pointers on the previous revision.
            staged_vector = build_or_replace_index(
                workspace=workspace,
                persist_rel=args.persist_rel,
                identity=index_identity,
                chunks=chunks,
                embedder=embedder,
                activate=False,
            )
            from antenna_agent.hashing import sha256_text

            chunk_bind = sha256_text(
                f"{processing_version}|{written['manifest_rel']}|{len(chunks)}"
            )
            vector_bind = sha256_text(index_identity.key())
            with coordinated_publish_session(case_id=args.case_id, persist_rel=args.persist_rel):
                preflight = preflight_dual_pointer_publish(
                    workspace,
                    case_id=args.case_id,
                    persist_rel=args.persist_rel,
                    chunk_content_hash=f"sha256:{chunk_bind}",
                    vector_content_hash=f"sha256:{vector_bind}",
                )
                if not preflight.get("ok"):
                    if staged_vector is not None and not staged_vector.get("committed"):
                        discard_staged_index(workspace=workspace, staged=staged_vector)
                    report["status"] = "failed"
                    report["errors"] = [
                        f"coordinated publish preflight: {preflight.get('error_type') or preflight.get('error')}"
                    ]
                    report["pointer_activated"] = bool(chunk_pointer_path.is_file())
                    return report, 2
                activate_chunk_pointer(
                    workspace=workspace,
                    registered_inputs=registered_inputs,
                    case_id=args.case_id,
                    manifest_rel=written["manifest_rel"],
                    processing_version=processing_version,
                    source_hashes=hashes,
                    chunk_count=len(chunks),
                )
                chunk_activated = True
                built = commit_staged_index_pointer(
                    workspace=workspace, staged=staged_vector
                )
            clear_publish_block(workspace=workspace, case_id=args.case_id)
            report["vector_index"] = built
            report["pointer_activated"] = True
            if built.get("post_commit_cleanup_failed") or built.get("cleanup_warnings"):
                report["cleanup_warnings"] = list(built.get("cleanup_warnings") or [])
                report["pending_cleanup"] = list(built.get("pending_cleanup") or [])
                report["note"] = (
                    "vector pointer committed; post-commit cleanup warnings only "
                    "(active dual pointers retained)"
                )
        except Exception as exc:  # noqa: BLE001
            # If the vector pointer already committed, never roll back chunk or
            # discard the active collection — cleanup failures are non-fatal.
            vector_committed = bool(staged_vector and staged_vector.get("committed"))
            if not vector_committed and staged_vector is not None:
                try:
                    active = load_case_index_pointer(
                        workspace=workspace,
                        case_id=args.case_id,
                        persist_rel=args.persist_rel,
                    )
                    if str(active.get("collection") or "") == str(
                        staged_vector.get("collection") or ""
                    ):
                        vector_committed = True
                        staged_vector["committed"] = True
                except Exception:  # noqa: BLE001
                    pass

            if vector_committed:
                clear_publish_block(workspace=workspace, case_id=args.case_id)
                report["status"] = "ok"
                report["pointer_activated"] = True
                report["vector_index"] = staged_vector
                report["cleanup_warnings"] = [
                    f"post_commit_path_exception_retained_active_index: {exc}"
                ]
                report["note"] = (
                    "vector pointer already committed; retained dual pointers and "
                    "refused discard/rollback"
                )
                return report, 0

            mixed_blocked = False
            if chunk_activated and previous_chunk_pointer is not None:
                try:
                    mark_coordinated_rollback()
                    activate_chunk_pointer(
                        workspace=workspace,
                        registered_inputs=registered_inputs,
                        case_id=args.case_id,
                        manifest_rel=str(previous_chunk_pointer["manifest_rel"]),
                        processing_version=str(
                            previous_chunk_pointer.get("processing_version")
                            or processing_version
                        ),
                        source_hashes=tuple(
                            previous_chunk_pointer.get("source_hashes") or hashes
                        ),
                        chunk_count=int(
                            previous_chunk_pointer.get("chunk_count") or len(chunks)
                        ),
                    )
                    mixed_blocked = True
                    clear_publish_block(workspace=workspace, case_id=args.case_id)
                except Exception as restore_exc:  # noqa: BLE001
                    write_publish_block(
                        workspace=workspace,
                        case_id=args.case_id,
                        reason="chunk_restore_failed_after_partial_publish",
                        details={
                            "error": str(exc),
                            "restore_error": str(restore_exc),
                            "new_manifest_rel": written["manifest_rel"],
                            "previous_manifest_rel": previous_chunk_pointer.get(
                                "manifest_rel"
                            ),
                        },
                    )
                    report["status"] = "failed"
                    report["errors"] = [
                        "coordinated publish failed after chunk activation; "
                        f"chunk restore also failed; reads blocked: {exc}; "
                        f"restore_error={restore_exc}"
                    ]
                    report["staged_manifest_rel"] = written["manifest_rel"]
                    report["pointer_activated"] = True
                    report["mixed_revision_risk"] = True
                    report["publish_blocked"] = True
                    if staged_vector is not None and not staged_vector.get("committed"):
                        try:
                            discard_staged_index(workspace=workspace, staged=staged_vector)
                        except Exception:  # noqa: BLE001
                            pass
                    return report, 2
            elif chunk_activated and previous_chunk_pointer is None:
                # First publish: revoke the newly activated chunk pointer.
                try:
                    if chunk_pointer_path.is_file():
                        chunk_pointer_path.unlink()
                    clear_publish_block(workspace=workspace, case_id=args.case_id)
                except OSError as revoke_exc:
                    write_publish_block(
                        workspace=workspace,
                        case_id=args.case_id,
                        reason="first_publish_revoke_failed",
                        details={"error": str(exc), "revoke_error": str(revoke_exc)},
                    )
                    report["publish_blocked"] = True

            if staged_vector is not None and not staged_vector.get("committed"):
                try:
                    discard_staged_index(workspace=workspace, staged=staged_vector)
                except Exception as discard_exc:  # noqa: BLE001
                    report.setdefault("errors", [])
                    if not isinstance(report.get("errors"), list):
                        report["errors"] = []
                    report["errors"].append(
                        f"discard_staged_index refused_or_failed: {discard_exc}"
                    )

            report["status"] = "failed"
            if mixed_blocked:
                report["errors"] = [
                    "coordinated publish failed before vector commit; chunk pointer "
                    f"restored and staged vector discarded: {exc}"
                ]
            elif chunk_activated and previous_chunk_pointer is None:
                report.setdefault("errors", [])
                if not isinstance(report.get("errors"), list):
                    report["errors"] = []
                report["errors"].append(
                    "coordinated publish failed on first activation; new chunk "
                    f"pointer revoked when possible: {exc}"
                )
                report["pointer_activated"] = False
            else:
                report["errors"] = [
                    "coordinated publish failed before dual activation; "
                    f"active chunk/vector pointers unchanged: {exc}"
                ]
            report["staged_manifest_rel"] = written["manifest_rel"]
            if "pointer_activated" not in report:
                report["pointer_activated"] = False
            report["mixed_revision_blocked"] = mixed_blocked
            return report, 2
    return report, 0


def _cmd_parse_inspect(
    args: argparse.Namespace, workspace: Path
) -> tuple[dict[str, Any], int]:
    from antenna_agent.rag.parsers import ParserUnavailable, inspect_document

    try:
        report = inspect_document(
            workspace, args.source, parser=getattr(args, "parser", "auto")
        )
    except ParserUnavailable as exc:
        return {
            "status": "failed",
            "errors": [str(exc)],
            "parser": getattr(args, "parser", "auto"),
        }, 2
    if not report.get("ok"):
        return {"status": "failed", "errors": [report.get("error")]}, 2
    report["status"] = "ok"
    report["parser"] = getattr(args, "parser", "auto")
    return report, 0


def _retrieve_hybrid(args, workspace, chunks, allowed):
    from antenna_agent.rag.hybrid import HybridSearchError, hybrid_search

    try:
        hits = hybrid_search(
            chunks, args.query, workspace=workspace, case_id=args.case_id,
            top_k=args.top_k, persist_rel=args.persist_rel, collection=args.collection,
            allowed_source_hashes=allowed,
        )
    except HybridSearchError as exc:
        return [], None, {
            "status": "failed",
            "error_type": exc.error_type,
            "errors": [str(exc)],
            "method": "hybrid",
        }
    return hits, args.collection, None


def _cmd_retrieve(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.rag.keyword import keyword_search
    from antenna_agent.rag.publish_guard import check_publish_consistency

    require_vector = args.method in {"vector", "hybrid"}
    consistency = check_publish_consistency(
        workspace=workspace,
        case_id=args.case_id,
        persist_rel=getattr(args, "persist_rel", None) or "indexes/chroma",
        require_vector=require_vector,
    )
    if not consistency.get("ok"):
        return {
            "status": "failed",
            "errors": [
                "publish consistency blocked retrieve: "
                f"{consistency.get('reason') or 'blocked'}"
            ],
            "publish_consistency": consistency,
            "model_api_executed": False,
            "evidence_verified": False,
            "solve_authorized": False,
            "hfss_executed": False,
        }, 2

    chunks, chunks_path = _load_chunks(workspace, args.case_id, args.chunks_json)
    allowed = _allowed_hashes_from_chunks(chunks)
    if args.method == "hybrid":
        hits, collection, error = _retrieve_hybrid(args, workspace, chunks, allowed)
        if error:
            return error, 2
    elif args.method == "keyword":
        hits = keyword_search(
            chunks,
            args.query,
            case_id=args.case_id,
            top_k=args.top_k,
            allowed_source_hashes=allowed,
        )
        collection = None
    else:
        from antenna_agent.rag.embeddings import LocalE5Embedder
        from antenna_agent.rag.index import load_case_index_pointer, vector_search

        embedder = LocalE5Embedder()
        collection = args.collection
        expected_key = None
        if not collection:
            try:
                meta = load_case_index_pointer(
                    workspace=workspace,
                    case_id=args.case_id,
                    persist_rel=args.persist_rel,
                )
            except (FileNotFoundError, PathSafetyError) as exc:
                return {
                    "status": "failed",
                    "errors": [
                        f"{exc}; pass --collection or run index-docs --build-vector"
                    ],
                }, 2
            collection = meta["collection"]
            expected_key = meta.get("identity_key")
        hits = vector_search(
            workspace=workspace,
            persist_rel=args.persist_rel,
            collection_name=collection,
            case_id=args.case_id,
            query=args.query,
            embedder=embedder,
            top_k=args.top_k,
            allowed_source_hashes=allowed,
            expected_identity_key=expected_key,
        )
    return {
        "status": "ok",
        "case_id": args.case_id,
        "method": args.method,
        "query": args.query,
        "chunks_path": str(chunks_path),
        "collection": collection,
        "hits": [h.to_dict(method="hybrid" if args.method == "hybrid" else "keyword") for h in hits],
        "publish_consistency": consistency,
        "model_api_executed": False,
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
    }, 0


def _cmd_rag_answer(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.rag.generate import DeepSeekChatAdapter, MockGenerator, two_step_rag
    from antenna_agent.rag.keyword import keyword_search
    from antenna_agent.rag.publish_guard import check_publish_consistency

    require_vector = args.method in {"vector", "hybrid"}
    consistency = check_publish_consistency(
        workspace=workspace,
        case_id=args.case_id,
        persist_rel=getattr(args, "persist_rel", None) or "indexes/chroma",
        require_vector=require_vector,
    )
    if not consistency.get("ok"):
        return {
            "status": "failed",
            "errors": [
                "publish consistency blocked rag-answer: "
                f"{consistency.get('reason') or 'blocked'}"
            ],
            "publish_consistency": consistency,
            "model_api_executed": False,
            "evidence_verified": False,
            "solve_authorized": False,
            "hfss_executed": False,
        }, 2

    chunks, chunks_path = _load_chunks(workspace, args.case_id, args.chunks_json)
    allowed = _allowed_hashes_from_chunks(chunks)
    if args.method == "hybrid":
        hits, collection, error = _retrieve_hybrid(args, workspace, chunks, allowed)
        if error:
            return error, 2
    elif args.method == "keyword":
        hits = keyword_search(
            chunks,
            args.query,
            case_id=args.case_id,
            top_k=args.top_k,
            allowed_source_hashes=allowed,
        )
        collection = None
    else:
        from antenna_agent.rag.embeddings import LocalE5Embedder
        from antenna_agent.rag.index import load_case_index_pointer, vector_search

        embedder = LocalE5Embedder()
        collection = args.collection
        expected_key = None
        if not collection:
            try:
                meta = load_case_index_pointer(
                    workspace=workspace,
                    case_id=args.case_id,
                    persist_rel=args.persist_rel,
                )
            except (FileNotFoundError, PathSafetyError) as exc:
                return {
                    "status": "failed",
                    "errors": [str(exc)],
                }, 2
            collection = meta["collection"]
            expected_key = meta.get("identity_key")
        hits = vector_search(
            workspace=workspace,
            persist_rel=args.persist_rel,
            collection_name=collection,
            case_id=args.case_id,
            query=args.query,
            embedder=embedder,
            top_k=args.top_k,
            allowed_source_hashes=allowed,
            expected_identity_key=expected_key,
        )
    generator: Any
    if args.generator == "mock":
        generator = MockGenerator()
    else:
        cfg = workspace / "config" / "examples" / "deepseek.example.json"
        if not cfg.is_file():
            cfg = Path(__file__).resolve().parents[2] / "config" / "examples" / "deepseek.example.json"
        generator = DeepSeekChatAdapter(config_path=cfg if cfg.is_file() else None)
    result = two_step_rag(question=args.query, hits=hits, generator=generator)
    result["case_id"] = args.case_id
    result["method"] = args.method
    result["chunks_path"] = str(chunks_path)
    result["collection"] = collection
    result["publish_consistency"] = consistency
    result["status"] = "ok" if result.get("citation_ok", False) or result.get("answer_status") in {
        "abstained",
        "needs_evidence",
        "not_executed",
        "conflict_reported",
    } else "failed"
    exit_code = 0
    if result.get("answer_status") == "citation_rejected":
        exit_code = 2
    return result, exit_code


def _cmd_demo(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.rag.documents import (
        PROCESSING_VERSION,
        chunk_pages,
        load_pdf_pages,
        load_text_pages,
        write_chunk_manifest_safe,
    )
    from antenna_agent.rag.generate import MockGenerator, two_step_rag
    from antenna_agent.rag.keyword import keyword_search
    from antenna_agent.workflow.graph import build_workflow_graph
    from antenna_agent.workflow.run import run_workflow

    demo: dict[str, Any] = {
        "demo": "w01r",
        "package_version": __version__,
        "processing_version": PROCESSING_VERSION,
        "steps": [],
        "model_api_executed": False,
        "deepseek_status": "not_implemented",
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
    }

    # Real graph structure (not a hand-written Mermaid that can drift).
    try:
        graph = build_workflow_graph()
        mermaid = graph.get_graph().draw_mermaid()
        demo["workflow_mermaid"] = mermaid
        demo["steps"].append({"label": "graph_structure", "status": "ok"})
    except Exception as exc:  # noqa: BLE001
        demo["steps"].append(
            {
                "label": "graph_structure",
                "status": "failed",
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
        )

    for label, rel in [
        ("valid", "config/examples/config.example.json"),
        ("needs_evidence", "tests/fixtures/valid_inferred.json"),
        ("invalid", "tests/fixtures/duplicate_keys.json"),
    ]:
        path = workspace / rel
        if not path.is_file():
            # Fall back to package fixtures for demo workspace.
            repo_path = Path(__file__).resolve().parents[2] / rel
            if repo_path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(repo_path.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                demo["steps"].append(
                    {"label": label, "skipped": True, "reason": f"missing {rel}"}
                )
                continue
        report, code = run_workflow(workspace=workspace, config=rel)
        demo["steps"].append(
            {
                "label": label,
                "exit_code": code,
                "status": report.get("status"),
                "trace_nodes": [t.get("node") for t in report.get("trace") or []],
            }
        )

    # PDF/text → chunk → keyword retrieve → mock generate → citation verify.
    cases_root = Path(__file__).resolve().parents[2] / "config" / "examples" / "cases"
    alpha_txt = cases_root / "case_alpha" / "paper_en.txt"
    alpha_pdf = cases_root / "case_alpha" / "synthetic_alpha.pdf"
    if alpha_txt.is_file():
        dest_dir = workspace / "config" / "examples" / "cases" / "case_alpha"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_txt = dest_dir / "paper_en.txt"
        if not dest_txt.exists():
            dest_txt.write_text(alpha_txt.read_text(encoding="utf-8"), encoding="utf-8")
        if alpha_pdf.is_file() and not (dest_dir / "synthetic_alpha.pdf").exists():
            (dest_dir / "synthetic_alpha.pdf").write_bytes(alpha_pdf.read_bytes())
        pages = load_text_pages(
            workspace,
            "config/examples/cases/case_alpha/paper_en.txt",
            case_id="case_alpha",
            doc_id="alpha_en",
        )
        if (dest_dir / "synthetic_alpha.pdf").is_file():
            pages.extend(
                load_pdf_pages(
                    workspace,
                    "config/examples/cases/case_alpha/synthetic_alpha.pdf",
                    case_id="case_alpha",
                    doc_id="alpha_pdf",
                )
            )
        chunks = chunk_pages(pages, chunk_size_chars=400, chunk_overlap_chars=80)
        registered = [
            workspace / "config" / "examples" / "cases" / "case_alpha" / "paper_en.txt"
        ]
        if (dest_dir / "synthetic_alpha.pdf").is_file():
            registered.append(dest_dir / "synthetic_alpha.pdf")
        written = write_chunk_manifest_safe(
            workspace=workspace,
            chunks=chunks,
            registered_inputs=registered,
            case_id="case_alpha",
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )
        hits = keyword_search(
            chunks, "length_demo", case_id="case_alpha", top_k=3
        )
        rag = two_step_rag(
            question="What is length_demo?",
            hits=hits,
            generator=MockGenerator(),
        )
        demo["steps"].append(
            {
                "label": "docs_keyword_rag",
                "status": "ok",
                "chunk_count": len(chunks),
                "manifest_rel": written["manifest_rel"],
                "hit_count": len(hits),
                "answer_status": rag.get("answer_status"),
                "citation_ok": rag.get("citation_ok"),
                "generator": "mock_extractive",
            }
        )
        # Intentional forged page must fail.
        from antenna_agent.rag.generate import verify_citations, build_context_blocks

        blocks = build_context_blocks(hits)
        forged = verify_citations(
            [{"evidence_id": blocks[0]["evidence_id"], "page": 999}] if blocks else [],
            blocks,
        )
        demo["steps"].append(
            {
                "label": "citation_forge_rejected",
                "status": "ok" if forged["ok"] is False else "failed",
                "ok": forged["ok"],
                "reasons": forged.get("reasons"),
            }
        )
    else:
        demo["steps"].append(
            {
                "label": "docs_keyword_rag",
                "skipped": True,
                "reason": "example cases missing in repo",
            }
        )

    # Collision-prone case ids (identity demo; lightweight keyword path).
    from antenna_agent.rag.resource_id import chunk_pointer_rel, index_pointer_rel

    demo["steps"].append(
        {
            "label": "identity_collision_paths",
            "status": "ok",
            "chunk_pointers": {
                "case-a": chunk_pointer_rel("case-a"),
                "case.a": chunk_pointer_rel("case.a"),
                "case_a": chunk_pointer_rel("case_a"),
            },
            "index_pointers": {
                "chroma": index_pointer_rel("case_a", "indexes/chroma"),
                "chroma_b": index_pointer_rel("case_a", "indexes/chroma_b"),
            },
            "distinct_chunk_ptrs": len(
                {
                    chunk_pointer_rel("case-a"),
                    chunk_pointer_rel("case.a"),
                    chunk_pointer_rel("case_a"),
                }
            )
            == 3,
        }
    )

    if args.with_embeddings:
        demo_chunks = locals().get("chunks")
        if not demo_chunks:
            demo["steps"].append(
                {
                    "label": "vector_rag",
                    "skipped": True,
                    "reason": "no chunks available for embedding demo",
                }
            )
        else:
            try:
                from antenna_agent.rag.embeddings import LocalE5Embedder, PINNED_REVISION
                from antenna_agent.rag.index import (
                    IndexIdentity,
                    PublishHooks,
                    build_or_replace_index,
                    vector_search,
                )

                embedder = LocalE5Embedder(cache_folder=args.model_cache)
                identity = IndexIdentity(
                    case_id="case_alpha",
                    source_hashes=tuple(sorted({c.source_hash for c in demo_chunks})),
                    chunk_size_chars=400,
                    chunk_overlap_chars=80,
                    embedding_model_id=embedder.info.model_id,
                    embedding_revision=embedder.info.revision,
                    embedding_dimension=embedder.info.dimension,
                    processing_version=PROCESSING_VERSION,
                )
                built = build_or_replace_index(
                    workspace=workspace,
                    persist_rel="indexes/chroma",
                    identity=identity,
                    chunks=demo_chunks,
                    embedder=embedder,
                )
                # Failed update must keep prior pointer/collection.
                failed_ok = False
                try:
                    build_or_replace_index(
                        workspace=workspace,
                        persist_rel="indexes/chroma",
                        identity=identity,
                        chunks=demo_chunks,
                        embedder=embedder,
                        hooks=PublishHooks(
                            after_embed=lambda: (_ for _ in ()).throw(
                                RuntimeError("demo injected embed failure")
                            )
                        ),
                    )
                except RuntimeError:
                    failed_ok = True
                vec_hits = vector_search(
                    workspace=workspace,
                    persist_rel="indexes/chroma",
                    collection_name=built["collection"],
                    case_id="case_alpha",
                    query="length_demo",
                    embedder=embedder,
                    top_k=3,
                    allowed_source_hashes={c.source_hash for c in demo_chunks},
                    expected_identity_key=built["identity"],
                )
                enc_reject = False
                try:
                    from antenna_agent.rag.embeddings import EmbeddingModelInfo

                    class _Bad:
                        info = EmbeddingModelInfo(
                            model_id=embedder.info.model_id,
                            revision=embedder.info.revision,
                            dimension=embedder.info.dimension,
                            license_note="t",
                            query_prefix="WRONG: ",
                            passage_prefix=embedder.info.passage_prefix,
                            normalize=embedder.info.normalize,
                        )

                        def embed_queries(self, texts):
                            return embedder.embed_queries(texts)

                    vector_search(
                        workspace=workspace,
                        persist_rel="indexes/chroma",
                        collection_name=built["collection"],
                        case_id="case_alpha",
                        query="length_demo",
                        embedder=_Bad(),  # type: ignore[arg-type]
                        top_k=1,
                        allowed_source_hashes={c.source_hash for c in demo_chunks},
                        expected_identity_key=built["identity"],
                    )
                except (ValueError, AttributeError, TypeError):
                    enc_reject = True
                demo["steps"].append(
                    {
                        "label": "vector_rag",
                        "status": "ok",
                        "collection": built["collection"],
                        "embedding_revision": embedder.info.revision,
                        "pinned_revision": PINNED_REVISION,
                        "hit_count": len(vec_hits),
                        "failed_update_preserved": failed_ok,
                        "encoding_mismatch_rejected": enc_reject,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                demo["steps"].append(
                    {
                        "label": "vector_rag",
                        "status": "failed",
                        "errors": [f"{type(exc).__name__}: {exc}"],
                        "note": "explicit --with-embeddings requested; dependency/cache missing",
                    }
                )
    else:
        demo["steps"].append(
            {
                "label": "vector_rag",
                "skipped": True,
                "reason": "pass --with-embeddings for explicit local embedding integration",
            }
        )

    demo["status"] = "ok"
    return demo, 0


def _script_adapter(name: str):
    from antenna_agent.agent.mock_model import (
        ScriptedModelAdapter,
        conflict_interrupt_script,
        cross_case_arg_script,
        default_two_search_script,
        illegal_tool_script,
        no_answer_script,
        vector_then_finish_script,
    )

    mapping = {
        "two_search": default_two_search_script,
        "conflict": conflict_interrupt_script,
        "no_answer": no_answer_script,
        "vector_probe": vector_then_finish_script,
        "illegal": illegal_tool_script,
        "cross_case": cross_case_arg_script,
    }
    factory = mapping[name]
    return ScriptedModelAdapter(script=factory())


def _cmd_agent_run(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.agent.run import run_agent

    adapter = _script_adapter(args.script) if args.mode == "mock" else None
    embedder = None
    collection = args.collection
    identity_key = None
    if args.allow_vector:
        from antenna_agent.rag.embeddings import LocalE5Embedder
        from antenna_agent.rag.index import load_case_index_pointer

        # Resolve trusted index identity BEFORE loading embedding weights.
        try:
            pointer = load_case_index_pointer(
                workspace=workspace,
                case_id=args.case_id,
                persist_rel=args.persist_rel,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "failed",
                "errors": [f"vector backend not configured: {exc}"],
                "vector_executed": False,
            }, 2
        # Index contract field is ``collection`` (not collection_name).
        collection = collection or pointer.get("collection")
        identity_key = pointer.get("identity_key")
        if not collection or not identity_key:
            return {
                "status": "failed",
                "errors": [
                    "index pointer missing collection/identity_key; rebuild index"
                ],
                "vector_executed": False,
            }, 2
        embedder = LocalE5Embedder(cache_folder=args.model_cache)
    return run_agent(
        workspace=workspace,
        case_id=args.case_id,
        question=args.question,
        config=args.config,
        mode=args.mode,
        thread_id=args.thread_id,
        chunks_json=args.chunks_json,
        persist_rel=args.persist_rel,
        deepseek_config=args.deepseek_config,
        scripted_adapter=adapter,
        max_model_requests=args.max_model_requests,
        max_http_attempts=args.max_http_attempts,
        max_tool_calls=args.max_tool_calls,
        tool_profile=args.tool_profile,
        enable_interrupt_on_conflict=bool(args.enable_conflict_interrupt),
        allow_vector=bool(args.allow_vector),
        collection_name=collection,
        expected_identity_key=identity_key,
        embedder=embedder,
        context_compaction=getattr(args, "context_compaction", None),
        context_compact_each_turn=getattr(args, "context_compact_each_turn", None),
        allow_web_search=bool(getattr(args, "allow_web_search", False)),
    )


def _cmd_agent_resume(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.agent.persistence import load_thread_meta
    from antenna_agent.agent.run import resume_agent

    decision: Any
    try:
        decision = json.loads(args.decision)
    except json.JSONDecodeError:
        decision = args.decision
    adapter = _script_adapter(args.script) if (args.mode or "mock") == "mock" else None

    # Restore the same trusted vector backend the original run used (cache only).
    embedder = None
    collection = args.collection
    identity_key = None
    persist_rel = args.persist_rel
    allow_vector = args.allow_vector
    try:
        meta = load_thread_meta(workspace, args.thread_id)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "errors": [f"cannot load thread meta for resume: {exc}"],
            "vector_executed": False,
        }, 2
    stored_allow = bool(meta.get("allow_vector", False))
    use_vector = stored_allow if allow_vector is None else bool(allow_vector)
    if use_vector:
        from antenna_agent.rag.embeddings import LocalE5Embedder
        from antenna_agent.rag.index import load_case_index_pointer

        stored_retrieval = dict(meta.get("retrieval_identity") or {})
        persist_rel = persist_rel or stored_retrieval.get("persist_rel") or "indexes/chroma"
        try:
            pointer = load_case_index_pointer(
                workspace=workspace,
                case_id=args.case_id,
                persist_rel=persist_rel,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "failed",
                "errors": [f"vector backend not configured for resume: {exc}"],
                "vector_executed": False,
                "allow_vector_requested": True,
            }, 2
        collection = collection or pointer.get("collection") or stored_retrieval.get("collection_name")
        identity_key = pointer.get("identity_key") or stored_retrieval.get("expected_identity_key")
        if not collection or not identity_key:
            return {
                "status": "failed",
                "errors": [
                    "index pointer missing collection/identity_key on resume; rebuild index"
                ],
                "vector_executed": False,
            }, 2
        embedder = LocalE5Embedder(cache_folder=args.model_cache)

    return resume_agent(
        workspace=workspace,
        thread_id=args.thread_id,
        case_id=args.case_id,
        decision=decision,
        question=args.question,
        config=args.config,
        mode=args.mode,
        chunks_json=args.chunks_json,
        persist_rel=persist_rel,
        scripted_adapter=adapter,
        enable_interrupt_on_conflict=args.enable_conflict_interrupt,
        allow_vector=use_vector if stored_allow or allow_vector is not None else None,
        collection_name=collection,
        expected_identity_key=identity_key,
        embedder=embedder,
    )


def _cmd_agent_status(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.agent.run import status_agent

    return status_agent(workspace=workspace, thread_id=args.thread_id)


def _cmd_demo_w02(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    """Unified W02 demo: mock tool loop, interrupt/resume cross-process, scripted HTTP client."""
    import shutil
    import subprocess
    import sys

    from antenna_agent.agent.mock_model import ScriptedModelAdapter, conflict_interrupt_script, default_two_search_script
    from antenna_agent.agent.run import resume_agent, run_agent
    from antenna_agent.llm.client import DeepSeekClient
    from antenna_agent.llm.config import load_deepseek_config
    from antenna_agent.llm.transport import ScriptedTransport, TransportResponse
    from antenna_agent.rag.documents import (
        PROCESSING_VERSION,
        chunk_pages,
        load_text_pages,
        write_chunk_manifest_safe,
    )

    demo: dict[str, Any] = {
        "demo": "w02",
        "package_version": __version__,
        "steps": [],
        "model_api_executed": False,
        "deepseek_live_executed": False,
        "evidence_verified": False,
        "solve_authorized": False,
        "hfss_executed": False,
    }
    def _find_repo_root() -> Path:
        # Editable/src: .../src/antenna_agent/cli.py -> parents[2]
        # Wheel install: site-packages has no cases; walk cwd/workspace parents for markers.
        candidates = [
            Path(__file__).resolve().parents[2],
            Path.cwd(),
            workspace,
            *Path.cwd().resolve().parents,
            *workspace.resolve().parents,
            *Path(__file__).resolve().parents,
        ]
        for base in candidates:
            if (base / "config" / "examples" / "cases").is_dir() and (
                base / "pyproject.toml"
            ).is_file():
                return base
        return Path(__file__).resolve().parents[2]

    repo = _find_repo_root()
    cases = repo / "config" / "examples" / "cases"
    # Seed alpha + beta papers for retrieval/conflict.
    for case_id, rel in [
        ("case_alpha", "case_alpha/paper_en.txt"),
        ("case_beta", "case_beta/paper_en.txt"),
    ]:
        src = cases / rel
        if not src.is_file():
            continue
        dest = workspace / "config" / "examples" / "cases" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(src, dest)
        pages = load_text_pages(
            workspace,
            f"config/examples/cases/{rel}".replace("\\", "/"),
            case_id=case_id,
            doc_id=f"{case_id}_en",
        )
        chunks = chunk_pages(pages)
        write_chunk_manifest_safe(
            workspace=workspace,
            chunks=chunks,
            registered_inputs=[dest],
            case_id=case_id,
            processing_version=PROCESSING_VERSION,
            chunk_size_chars=400,
            chunk_overlap_chars=80,
        )

    # 1) mock two-search path
    r1, c1 = run_agent(
        workspace=workspace,
        case_id="case_alpha",
        question="What is length_demo?",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=default_two_search_script()),
        enable_interrupt_on_conflict=False,
    )
    demo["steps"].append(
        {
            "label": "mock_two_searches",
            "exit_code": c1,
            "status": r1.get("status"),
            "answer_status": r1.get("answer_status"),
            "tool_calls": r1.get("tool_calls"),
            "model_requests": r1.get("model_requests"),
            "trace_nodes": [t.get("node") for t in r1.get("trace") or []],
            "model_api_executed": r1.get("model_api_executed"),
        }
    )

    # 2) conflict interrupt then 3) new-process resume
    r2, _ = run_agent(
        workspace=workspace,
        case_id="case_beta",
        question="Resolve length_demo conflict",
        mode="mock",
        thread_id="demo_w02_conflict",
        scripted_adapter=ScriptedModelAdapter(script=conflict_interrupt_script()),
        enable_interrupt_on_conflict=True,
    )
    demo["steps"].append(
        {
            "label": "conflict_interrupt",
            "status": r2.get("status"),
            "interrupt": bool(r2.get("interrupt_payload")),
            "thread_id": r2.get("thread_id"),
            "model_requests_before_resume": r2.get("model_requests"),
        }
    )
    resume_script = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from antenna_agent.agent.mock_model import ScriptedModelAdapter, default_two_search_script\n"
        "from antenna_agent.agent.run import resume_agent\n"
        f"ws=Path({str(workspace)!r})\n"
        "adapter=ScriptedModelAdapter(script=default_two_search_script())\n"
        "report,code=resume_agent(workspace=ws, thread_id='demo_w02_conflict', case_id='case_beta',"
        " decision={'chosen':'0.85 mm'}, scripted_adapter=adapter)\n"
        "print(json.dumps({'code':code,'status':report.get('status'),"
        "'answer_status':report.get('answer_status'),"
        "'model_requests':report.get('model_requests'),"
        "'tool_calls':report.get('tool_calls')}))\n"
    )
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(repo / "src") + __import__("os").pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", resume_script],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    resume_payload = {}
    if proc.returncode == 0 and proc.stdout.strip():
        resume_payload = json.loads(proc.stdout.strip().splitlines()[-1])
    demo["steps"].append(
        {
            "label": "cross_process_resume",
            "subprocess_exit": proc.returncode,
            "result": resume_payload,
            "stderr_preview": (proc.stderr or "")[-400:],
        }
    )

    # 4) no-answer / illegal / protocol reject / HTTP budget boundary
    from antenna_agent.agent.mock_model import no_answer_script, illegal_tool_script

    r4, _ = run_agent(
        workspace=workspace,
        case_id="case_alpha",
        question="unknown quantity",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=no_answer_script()),
        enable_interrupt_on_conflict=False,
    )
    r5, _ = run_agent(
        workspace=workspace,
        case_id="case_alpha",
        question="hack",
        mode="mock",
        scripted_adapter=ScriptedModelAdapter(script=illegal_tool_script()),
        enable_interrupt_on_conflict=False,
    )
    proto_body = {
        "id": "chatcmpl_proto",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": None,
                            "type": "function",
                            "function": {
                                "name": "finish_needs_evidence",
                                "arguments": json.dumps({"reason": "truncated"}),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {},
    }
    r_proto, _ = run_agent(
        workspace=workspace,
        case_id="case_alpha",
        question="protocol",
        mode="live",
        thread_id="demo_w02_protocol",
        transport=ScriptedTransport(
            responses=[
                TransportResponse(
                    status_code=200,
                    headers={},
                    body=json.dumps(proto_body).encode("utf-8"),
                )
            ]
        ),
        api_key="demo-scripted-key",
        max_model_requests=2,
        max_http_attempts=2,
        enable_interrupt_on_conflict=False,
    )
    budget_transport = ScriptedTransport(
        responses=[
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
            TransportResponse(status_code=429, headers={}, body=b'{"error":"rate"}'),
        ]
    )
    r_budget, _ = run_agent(
        workspace=workspace,
        case_id="case_alpha",
        question="http budget",
        mode="live",
        thread_id="demo_w02_budget",
        transport=budget_transport,
        api_key="demo-scripted-key",
        max_model_requests=1,
        max_http_attempts=1,
        enable_interrupt_on_conflict=False,
    )
    demo["steps"].append(
        {
            "label": "no_answer_illegal_protocol_budget",
            "no_answer_status": r4.get("answer_status") or r4.get("status"),
            "illegal_status": r5.get("status"),
            "illegal_stop": r5.get("stop_reason"),
            "protocol_stop": r_proto.get("stop_reason"),
            "protocol_status": r_proto.get("status"),
            "http_budget_attempts": r_budget.get("http_attempts"),
            "http_budget_calls": len(budget_transport.calls),
            "http_budget_status": r_budget.get("status"),
        }
    )

    # 5) DeepSeek client with scripted HTTP (no live call)
    cfg = load_deepseek_config(
        repo / "config" / "examples" / "deepseek.example.json"
        if (repo / "config" / "examples" / "deepseek.example.json").is_file()
        else None
    )
    body = {
        "id": "chatcmpl_demo",
        "model": cfg.model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_demo",
                            "type": "function",
                            "function": {
                                "name": "keyword_search",
                                "arguments": json.dumps({"query": "length_demo"}),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    transport = ScriptedTransport(
        responses=[
            TransportResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(body).encode("utf-8"),
            )
        ]
    )
    client = DeepSeekClient(cfg, transport=transport, api_key="sk-test-not-real")
    chat = client.chat_completions(
        messages=[{"role": "user", "content": "q"}],
        tools=[{"type": "function", "function": {"name": "keyword_search", "parameters": {}}}],
    )
    auth_header = transport.calls[0]["headers"].get("Authorization", "")
    demo["steps"].append(
        {
            "label": "deepseek_scripted_http",
            "transport": "ScriptedTransport",
            "status_code": chat.transport_status,
            "tool_call_id": (chat.message.get("tool_calls") or [{}])[0].get("id"),
            "authorization_redacted_in_log": auth_header == "<redacted>",
            "usage": chat.usage,
            "live_deepseek": False,
            "note": "scripted HTTP success is not official DeepSeek service verification",
        }
    )
    demo["status"] = "ok"
    return demo, 0


def _cmd_check_install(_args: argparse.Namespace, _workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.install_identity import check_install_identity

    report = check_install_identity()
    return report, 0 if report.get("ok") else 2


def _cmd_register_paper(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.papers.registry import register_case_source

    report = register_case_source(
        workspace,
        case_id=args.case_id,
        doc_id=args.doc_id,
        workspace_rel=args.source,
        media_type=args.media_type,
        source_url=args.source_url,
        license_note=args.license_note,
        public=bool(args.public),
        expected_sha256=args.expected_sha256,
    )
    return report, 0


def _cmd_import_paper(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.papers.registry import import_registered_source

    report = import_registered_source(
        workspace,
        case_id=args.case_id,
        doc_id=args.doc_id,
        external_path=args.external,
        dest_rel=args.dest,
        expected_sha256=args.expected_sha256,
        source_url=args.source_url,
        license_note=args.license_note,
    )
    return report, 0


def _cmd_paper_evidence(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.papers.evidence import build_parameter_evidence_table
    from antenna_agent.papers.registry import require_registered_source
    from antenna_agent.papers.report import write_parameter_evidence_reports
    from antenna_agent.paths import PathSafetyError
    from antenna_agent.rag.documents import load_pdf_pages, load_text_pages

    src = args.source.replace("\\", "/")
    try:
        registered = require_registered_source(
            workspace,
            case_id=args.case_id,
            doc_id=args.doc_id,
            workspace_rel=src,
        )
    except (PathSafetyError, FileNotFoundError) as exc:
        return {
            "status": "failed",
            "errors": [f"{type(exc).__name__}: {exc}"],
            "case_id": args.case_id,
            "doc_id": args.doc_id,
            "geometry_equivalence_verified": False,
            "correction_verified": False,
            "hfss_executed": False,
        }, 2
    if src.lower().endswith(".pdf"):
        pages = load_pdf_pages(
            workspace, src, case_id=args.case_id, doc_id=args.doc_id
        )
    else:
        pages = load_text_pages(
            workspace, src, case_id=args.case_id, doc_id=args.doc_id
        )
    table = build_parameter_evidence_table(
        pages,
        case_id=args.case_id,
        symbols=args.symbol,
        workspace=workspace,
        include_known_doubts=True,
        processing_version=__import__("antenna_agent").__version__,
    )
    written = write_parameter_evidence_reports(workspace, table)
    return {
        "status": "ok",
        "case_id": args.case_id,
        "doc_id": args.doc_id,
        "registered": {
            "sha256": registered["sha256"],
            "workspace_rel": registered["workspace_rel"],
        },
        "pages": len(pages),
        "extraction_method": pages[0].get("extraction_method") if pages else None,
        "table": table,
        "written": written,
        "geometry_equivalence_verified": False,
        "correction_verified": False,
        "hfss_executed": False,
    }, 0


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _cmd_vision_extract(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.papers.modeling_spec import validate_modeling_spec
    from antenna_agent.papers.vision_extract import (
        OpenAICompatibleVisionClient,
        VisionExtractionError,
        extract_paper_modeling_spec,
        redact_secrets,
    )
    from antenna_agent.paths import PathSafetyError

    spec_rel = f"reports/development/cases/{args.case_id}/modeling_spec.json"
    verification_rel = f"reports/development/cases/{args.case_id}/vision_verification.json"
    try:
        source = resolve_under_workspace(workspace, args.source)
        pages = None
        if args.pages is not None:
            pages = [int(item.strip()) for item in args.pages.split(",") if item.strip()]
            if not pages:
                raise ValueError("--pages must contain one-based page numbers")
        crop_regions = None
        if args.crop_json:
            crop_path = resolve_under_workspace(workspace, args.crop_json)
            raw_crops = json.loads(crop_path.read_text(encoding="utf-8"))
            if not isinstance(raw_crops, dict):
                raise ValueError("crop JSON must be an object")
            crop_regions = {
                str(name): (int(value[0]), tuple(float(x) for x in value[1]))
                for name, value in raw_crops.items()
            }
        client = OpenAICompatibleVisionClient(
            args.provider,
            base_url=args.base_url,
            model=args.model,
        )
        output_dir = resolve_under_workspace(
            workspace, f"reports/development/cases/{args.case_id}/vision_pages"
        )
        spec, verification = extract_paper_modeling_spec(
            source,
            case_id=args.case_id,
            output_dir=output_dir,
            client=client,
            pages=pages,
            dpi=args.dpi,
            crop_regions=crop_regions,
        )
        validation = validate_modeling_spec(spec)
        if not validation.get("ok"):
            raise VisionExtractionError("Extracted modeling spec failed validation")
        _atomic_write_json(resolve_under_workspace(workspace, spec_rel), spec)
        _atomic_write_json(resolve_under_workspace(workspace, verification_rel), verification)
        return {
            "ok": True,
            "case_id": args.case_id,
            "spec_rel": spec_rel,
            "verification_rel": verification_rel,
            "validation": validation,
            "n_parameters": len(spec.get("parameters") or {}),
            "n_unknowns": len(spec.get("unknowns") or []),
            "hfss_solved": False,
        }, 0
    except (VisionExtractionError, PathSafetyError, ValueError, OSError) as exc:
        return {
            "ok": False,
            "case_id": args.case_id,
            "spec_rel": spec_rel,
            "verification_rel": verification_rel,
            "error_type": type(exc).__name__,
            "error": redact_secrets(str(exc)),
            "hfss_solved": False,
        }, 1


def _cmd_hfss_readonly(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.hfss.config import load_hfss_config
    from antenna_agent.hfss.copy_guard import prepare_work_copy
    from antenna_agent.hfss.readonly import read_project_readonly
    from antenna_agent.hfss.scripted import ScriptedHfssBackend
    from antenna_agent.paths import resolve_under_workspace

    cfg_path = resolve_under_workspace(workspace, args.config) if not Path(args.config).is_absolute() else Path(args.config)
    # Machine-local config may live outside workspace; allow absolute config path only.
    if not cfg_path.is_file() and Path(args.config).is_file():
        cfg_path = Path(args.config)
    if not cfg_path.is_file():
        return {
            "status": "failed",
            "errors": [f"hfss config missing: {args.config}"],
            "hfss_opened": False,
            "hfss_solved": False,
            "read_executed": False,
        }, 2
    cfg = load_hfss_config(cfg_path)
    source = Path(cfg["source_project"])
    work_rel = args.work_copy_rel
    prepare = None
    if args.prepare_copy_from_source:
        prepare = prepare_work_copy(
            source=source,
            workspace=workspace,
            dest_rel=work_rel,
            expected_source_sha256=args.expected_source_sha256,
        )
    work_copy = resolve_under_workspace(workspace, work_rel)
    non_graphical = cfg["non_graphical"] if args.non_graphical is None else bool(args.non_graphical)
    if args.backend == "scripted":
        backend = ScriptedHfssBackend(design_list=[args.design], design_name=args.design)
        source_for_read = source
        if not source.is_file():
            # Offline scripted mode: pair work_copy with a distinct stub of identical bytes.
            if args.expected_source_sha256 is not None:
                return {
                    "status": "failed",
                    "errors": [
                        "expected_source_sha256 set but configured source_project is missing"
                    ],
                    "hfss_opened": False,
                    "hfss_solved": False,
                    "read_executed": False,
                    "live_hfss": False,
                }, 2
            if not work_copy.is_file():
                return {
                    "status": "failed",
                    "errors": [f"work copy missing for scripted offline read: {work_rel}"],
                    "hfss_opened": False,
                    "hfss_solved": False,
                    "read_executed": False,
                    "live_hfss": False,
                }, 2
            stub = resolve_under_workspace(workspace, "hfss_work/_scripted_source_stub.aedt")
            stub.parent.mkdir(parents=True, exist_ok=True)
            if not stub.exists():
                stub.write_bytes(work_copy.read_bytes())
            source_for_read = stub
        report = read_project_readonly(
            backend=backend,
            source=source_for_read,
            work_copy=work_copy,
            design_name=args.design,
            non_graphical=non_graphical,
            expected_source_sha256=args.expected_source_sha256,
        )
        if source_for_read != source:
            report["note_offline"] = (
                "scripted offline used workspace stub source with identical bytes; "
                "not a live HFSS read"
            )
        report["backend"] = "scripted"
        report["prepare"] = prepare
        report["live_hfss"] = False
        return report, 0 if report.get("ok") else 1

    from antenna_agent.hfss.bridge import run_bridge

    bridge_python = args.bridge_python or cfg.get("bridge_python")
    if not bridge_python:
        return {
            "status": "failed",
            "errors": ["bridge backend requires --bridge-python or config.bridge_python"],
            "hfss_opened": False,
            "hfss_solved": False,
            "read_executed": False,
            "live_hfss": False,
        }, 2
    if not source.is_file():
        return {
            "status": "failed",
            "errors": [f"source project missing: {source}"],
            "hfss_opened": False,
            "hfss_solved": False,
            "read_executed": False,
            "live_hfss": False,
        }, 2
    bridge = run_bridge(
        bridge_python=bridge_python,
        operation="read_readonly",
        payload={
            "source": str(source),
            "work_copy": str(work_copy),
            "design_name": args.design,
            "non_graphical": non_graphical,
            "expected_source_sha256": args.expected_source_sha256,
            "aedt_version": cfg["aedt_version"],
            "expected_executable": cfg["expected_executable"],
            "student_version": cfg["student_version"],
            "new_desktop": cfg["new_desktop"],
            # HFSS project paths must be ASCII; design names may be Chinese.
            "path_alias": cfg.get("path_alias"),
        },
        timeout_seconds=300.0,
    )
    bridge["prepare"] = prepare
    bridge["backend"] = "bridge"
    bridge["live_hfss"] = True
    code = 0 if bridge.get("status") == "ok" else 1
    return bridge, code


def _cmd_modeling_plan(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.modeling.plan import build_modeling_plan

    if args.from_spec is not None:
        import json

        from antenna_agent.modeling.dispatcher import build_plan_from_spec
        from antenna_agent.paths import PathSafetyError, require_workspace_relative, resolve_under_workspace

        try:
            require_workspace_relative(args.from_spec)
            source = resolve_under_workspace(workspace, args.from_spec)
            spec = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, PathSafetyError) as exc:
            return {"status": "invalid", "errors": [str(exc)], "hfss_file_created": False, "hfss_solved": False}, 2
        options = {"design_name": args.design_name} if args.design_name else {}
        plan = build_plan_from_spec(
            spec, mode=args.mode, allow_engineering_defaults=args.allow_engineering_defaults,
            run_preflight=args.preflight, **options,
        )
        is_executable = plan["status"] == "executable"
        ok = is_executable and plan.get("preflight", {}).get("ok", True)
        status = "ok" if ok else "preflight_failed" if is_executable else "needs_evidence"
        return {"status": status, "workspace": str(workspace), "plan": plan,
                "hfss_file_created": False, "hfss_solved": False}, 0 if ok else 2

    plan = build_modeling_plan(
        case_id=args.case_id,
        design_name=args.design_name,
        missing=list(args.missing or ["entities_unspecified"]),
    )
    return {
        "status": "ok" if plan["validation"]["ok"] else "invalid",
        "workspace": str(workspace),
        "plan": plan,
        "hfss_file_created": False,
        "hfss_solved": False,
    }, 0 if plan["validation"]["ok"] else 2


def _cmd_geometry_map(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    import json

    from antenna_agent.hfss.geometry_map import (
        build_geometry_mapping_report,
        render_geometry_mapping_markdown,
    )
    from antenna_agent.paths import resolve_under_workspace
    from antenna_agent.report_io import write_new_json_file, write_new_text_file

    readonly_path = resolve_under_workspace(workspace, args.readonly_report)
    if not readonly_path.is_file():
        return {
            "status": "failed",
            "errors": [f"readonly report missing: {args.readonly_report}"],
            "hfss_solved": False,
        }, 2
    readonly = json.loads(readonly_path.read_text(encoding="utf-8"))
    evidence = None
    if args.evidence_report:
        ev_path = resolve_under_workspace(workspace, args.evidence_report)
        if ev_path.is_file():
            evidence = json.loads(ev_path.read_text(encoding="utf-8"))
    report = build_geometry_mapping_report(
        case_id=args.case_id,
        readonly_report=readonly,
        parameter_evidence=evidence,
    )
    json_rel = f"reports/development/cases/{args.case_id}/geometry_mapping.json"
    md_rel = f"reports/development/cases/{args.case_id}/geometry_mapping.md"
    json_path = resolve_under_workspace(workspace, json_rel)
    md_path = resolve_under_workspace(workspace, md_rel)
    if json_path.exists():
        json_path.unlink()
    if md_path.exists():
        md_path.unlink()
    write_new_json_file(json_path, report)
    write_new_text_file(md_path, render_geometry_mapping_markdown(report))
    return {
        "status": "ok",
        "case_id": args.case_id,
        "json_rel": json_rel,
        "md_rel": md_rel,
        "geometry_equivalence_verified": False,
        "hfss_solved": False,
        "report": report,
    }, 0


def _cmd_kb(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.knowledge.bootstrap import seed_minimal_pack
    from antenna_agent.knowledge.formulas import run_formula
    from antenna_agent.knowledge.manage import (
        disable_source,
        health_and_stats,
        ingest_source,
        mark_stale_if_changed,
    )
    from antenna_agent.knowledge.registry import (
        get_source,
        list_sources,
        register_source,
    )
    from antenna_agent.knowledge.route import route_query
    from antenna_agent.paths import PathSafetyError

    action = args.action
    try:
        if action == "seed":
            return seed_minimal_pack(
                workspace,
                ingest=True,
                include_extended=bool(getattr(args, "include_extended", False)),
            ), 0
        if action == "import-pack":
            from antenna_agent.knowledge.pack_import import import_knowledge_pack

            if not args.manifest:
                return {"ok": False, "errors": ["--manifest required for import-pack"]}, 2
            activate = not bool(args.no_activate)
            result = import_knowledge_pack(
                workspace,
                args.manifest,
                dry_run=bool(args.dry_run),
                chunk_strategy=args.chunk_strategy,
                parser=args.parser,
                publish_vector=bool(args.publish_vector),
                activate=activate,
            )
            return result, 0 if result["ok"] else 1
        if action == "register":
            if args.payload_json:
                payload = json.loads(args.payload_json)
            else:
                if not args.source_id or not args.role or not args.scope:
                    return {
                        "ok": False,
                        "errors": ["register requires --source-id --role --scope or --payload-json"],
                    }, 2
                payload = {
                    "source_id": args.source_id,
                    "knowledge_role": args.role,
                    "scope": args.scope,
                    "case_id": args.case_id,
                    "library_id": args.library_id,
                    "title": args.title or args.source_id,
                    "version": args.version or "unspecified",
                    "path_rel": args.path_rel,
                    "access": args.access,
                    "aedt_version": args.aedt_version,
                    "pyaedt_version": args.pyaedt_version,
                    "status": args.status or "registered",
                    "pending_reason": args.pending_reason,
                }
            row = register_source(workspace, payload)
            return {"ok": True, "source": row}, 0
        if action == "list":
            rows = list_sources(
                workspace,
                scope=args.scope,
                role=args.role,
                status=args.status,
                case_id=args.case_id,
                library_id=args.library_id,
            )
            return {"ok": True, "count": len(rows), "sources": rows}, 0
        if action == "show":
            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            row = get_source(workspace, args.source_id)
            if not row:
                return {"ok": False, "errors": [f"unknown source {args.source_id}"]}, 2
            return {"ok": True, "source": row}, 0
        if action == "validate":
            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            row = get_source(workspace, args.source_id)
            if not row:
                return {"ok": False, "errors": [f"unknown source {args.source_id}"]}, 2
            stale = mark_stale_if_changed(workspace, args.source_id) if row.get("path_rel") else {
                "ok": True,
                "stale": False,
                "note": "no path to hash",
            }
            return {
                "ok": True,
                "source_id": args.source_id,
                "status": get_source(workspace, args.source_id),
                "stale_check": stale,
                "retrievable": bool((get_source(workspace, args.source_id) or {}).get("retrievable")),
            }, 0
        if action in {"ingest", "rebuild"}:
            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            activate = not bool(args.no_activate)
            ingest_options = {}
            if getattr(args, "chunk_strategy", None):
                ingest_options["chunk_strategy"] = args.chunk_strategy
            if getattr(args, "parser", None):
                ingest_options["parser"] = args.parser
            result = ingest_source(
                workspace,
                args.source_id,
                activate=activate,
                publish_vector_index=bool(getattr(args, "publish_vector", False)),
                ingest_options=ingest_options or None,
            )
            return result, 0 if result.get("ok") else 1
        if action == "disable":
            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            return disable_source(workspace, args.source_id), 0
        if action == "history":
            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            row = get_source(workspace, args.source_id)
            if not row:
                return {"ok": False, "errors": [f"unknown source {args.source_id}"]}, 2
            return {"ok": True, "source_id": args.source_id, "history": row.get("history") or []}, 0
        if action in {"stats", "health"}:
            return {"ok": True, **health_and_stats(workspace)}, 0
        if action == "route":
            from antenna_agent.knowledge.policy import ACCESS_PRIVATE, operator_policy

            if not args.question:
                return {"ok": False, "errors": ["--question required"]}, 2
            # Operator CLI grants workspace whitelist intersection explicitly.
            allow_shared = not bool(getattr(args, "no_shared", False))
            priv_sources = None
            if bool(getattr(args, "include_private", False)):
                priv_sources = frozenset(
                    str(s.get("source_id"))
                    for s in list_sources(workspace)
                    if s.get("access") == ACCESS_PRIVATE and s.get("source_id")
                )
            policy = operator_policy(
                workspace,
                case_id=args.case_id,
                allow_shared=allow_shared,
                allowed_private_sources=priv_sources,
                aedt_version=args.aedt_version,
                pyaedt_version=args.pyaedt_version,
            )
            result = route_query(
                workspace,
                args.question,
                policy=policy,
                roles=[args.role] if args.role else None,
            )
            return result, 0
        if action == "formula":
            if not args.formula_id:
                return {"ok": False, "errors": ["--formula-id required"]}, 2
            kwargs: dict[str, Any] = {}
            if args.frequency is not None:
                kwargs["frequency"] = args.frequency
                kwargs["frequency_unit"] = args.frequency_unit
                kwargs["length_unit"] = args.length_unit
            if args.formula_id == "half_wave_dipole_length":
                kwargs["velocity_factor"] = args.velocity_factor
            if args.formula_id == "microstrip_patch_estimate":
                if args.er is not None:
                    kwargs["er"] = args.er
                if args.substrate_height_mm is not None:
                    kwargs["substrate_height_mm"] = args.substrate_height_mm
            if args.formula_id == "array_grating_lobe_max_spacing":
                if args.max_scan_deg is not None:
                    kwargs["max_scan_deg"] = args.max_scan_deg
            result = run_formula(args.formula_id, **kwargs)
            return result, 0 if result.get("ok") else 1
        if action == "publish-vector":
            from antenna_agent.knowledge.vector_index import publish_source_revision_index
            from antenna_agent.rag.embeddings import LocalE5Embedder

            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            row = get_source(workspace, args.source_id)
            if not row:
                return {"ok": False, "errors": [f"unknown source {args.source_id}"]}, 2
            rev = row.get("current_revision")
            if not rev:
                return {
                    "ok": False,
                    "errors": ["source has no current_revision; ingest first"],
                    "degraded": True,
                }, 1
            try:
                emb = LocalE5Embedder(
                    local_files_only=True,
                    cache_folder=getattr(args, "model_cache", None),
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "degraded": True,
                    "errors": [f"embedder_unavailable:{type(exc).__name__}:{exc}"],
                    "note": "Cached E5 required; refuse implicit weight download",
                }, 1
            result = publish_source_revision_index(
                workspace, args.source_id, str(rev), embedder=emb
            )
            return result, 0 if result.get("ok") else 1
        if action == "vector-status":
            from antenna_agent.knowledge.vector_index import load_source_vector_pointer

            if not args.source_id:
                return {"ok": False, "errors": ["--source-id required"]}, 2
            row = get_source(workspace, args.source_id) or {}
            pointer = load_source_vector_pointer(workspace, args.source_id)
            match = bool(
                pointer
                and pointer.get("revision_id")
                and pointer.get("revision_id") == row.get("current_revision")
            )
            return {
                "ok": True,
                "source_id": args.source_id,
                "source_status": row.get("status"),
                "current_revision": row.get("current_revision"),
                "pointer": pointer,
                "revision_match": match,
                "usable": match and row.get("status") == "active",
                "note": (
                    "usable requires active source + pointer revision match; "
                    "missing/mismatch is reported, not treated as Chroma pass"
                ),
            }, 0
        if action == "vector-query":
            from antenna_agent.knowledge.policy import operator_policy
            from antenna_agent.knowledge.manage import load_visible_corpus
            from antenna_agent.knowledge.vector_index import search_filtered_knowledge
            from antenna_agent.rag.embeddings import LocalE5Embedder

            if not args.question:
                return {"ok": False, "errors": ["--question required"]}, 2
            allow_shared = not bool(getattr(args, "no_shared", False))
            policy = operator_policy(
                workspace,
                case_id=args.case_id,
                allow_shared=allow_shared,
                aedt_version=args.aedt_version,
                pyaedt_version=args.pyaedt_version,
            )
            corpus, notes = load_visible_corpus(workspace, policy)
            try:
                emb = LocalE5Embedder(
                    local_files_only=True,
                    cache_folder=getattr(args, "model_cache", None),
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "degraded": True,
                    "errors": [f"embedder_unavailable:{type(exc).__name__}:{exc}"],
                    "hits": [],
                    "ranking": {
                        "method": "unavailable",
                        "vector_ok": False,
                        "degraded": True,
                    },
                }, 1
            hits, ranking = search_filtered_knowledge(
                workspace,
                args.question,
                corpus,
                embedder=emb,
                top_k=int(getattr(args, "top_k", 5) or 5),
            )
            return {
                "ok": bool(ranking.get("vector_ok")),
                "question": args.question,
                "hits": hits,
                "ranking": ranking,
                "freshness_notes": notes[:20],
                "degraded": bool(ranking.get("degraded")),
            }, 0 if ranking.get("vector_ok") else 1
        if action == "install-packs":
            from antenna_agent.knowledge.catalog_db import rebuild_catalog
            from antenna_agent.knowledge.packs import install_core_knowledge_packs
            from antenna_agent.security.approval import ApprovalDenied

            activate = not bool(args.no_activate)
            try:
                installed = install_core_knowledge_packs(
                    workspace,
                    pack_ids=args.pack_id,
                    ingest=True,
                    activate=activate,
                    init_trust_and_approve=bool(args.init_trust_and_approve),
                )
            except ApprovalDenied as exc:
                payload = getattr(exc, "payload", {}) or {}
                return {
                    "ok": False,
                    "error_type": str(payload.get("error_type") or "approval_denied"),
                    "error": str(exc),
                    "approval": payload,
                    "remediation": (
                        "Re-run `kb install-packs --init-trust-and-approve` to initialize "
                        "workspace trust and record signed operator approvals for bundled core packs."
                    ),
                }, 1
            cat = rebuild_catalog(workspace) if installed.get("ok") else None
            return {"ok": bool(installed.get("ok")), "install": installed, "catalog": cat}, (
                0 if installed.get("ok") else 1
            )
        if action == "rebuild-catalog":
            from antenna_agent.knowledge.catalog_db import catalog_stats, rebuild_catalog

            built = rebuild_catalog(workspace)
            stats = catalog_stats(workspace) if built.get("ok") else None
            return {"ok": bool(built.get("ok")), "rebuild": built, "stats": stats}, (
                0 if built.get("ok") else 1
            )
        if action == "query":
            from antenna_agent.knowledge.catalog_db import search_catalog

            q = args.query or args.question
            if not q and not args.material:
                return {"ok": False, "errors": ["--query (or --question / --material) required"]}, 2
            res = search_catalog(
                workspace,
                q or str(args.material),
                knowledge_role=args.role,
                library_id=args.library_id,
                aedt_version=args.aedt_version,
                pyaedt_version=args.pyaedt_version,
                topics=args.topic,
                year_min=args.year_min,
                year_max=args.year_max,
                material_name=args.material,
                freq_ghz=args.frequency,
                top_k=int(getattr(args, "top_k", 5) or 5),
            )
            return res, 0 if res.get("ok") else 1
        if action == "sync":
            from antenna_agent.knowledge.catalog_db import rebuild_catalog
            from antenna_agent.knowledge.ieee_sync import sync_ieee_advances_to_workspace

            q = args.query or args.question
            if not q:
                return {"ok": False, "errors": ["--query required for kb sync"]}, 2
            provs = (
                [p.strip() for p in str(args.providers).split(",") if p.strip()]
                if args.providers
                else None
            )
            synced = sync_ieee_advances_to_workspace(
                workspace,
                q,
                providers=provs,
                max_per_provider=int(args.max_per_provider or 10),
                year_min=args.year_min,
            )
            cat = rebuild_catalog(workspace) if synced.get("ingested_sources") else None
            return {"ok": bool(synced.get("ok")), "sync": synced, "catalog": cat}, (
                0 if synced.get("ok") else 1
            )
        if action == "import-private-pdf":
            from antenna_agent.knowledge.catalog_db import rebuild_catalog
            from antenna_agent.knowledge.ieee_sync import (
                import_private_local_markdown,
                import_private_local_pdf,
            )

            activate = not bool(args.no_activate)
            if args.markdown:
                if not args.source_id or not args.title:
                    return {
                        "ok": False,
                        "errors": ["--source-id and --title required with --markdown"],
                    }, 2
                res = import_private_local_markdown(
                    workspace,
                    Path(args.markdown),
                    source_id=args.source_id,
                    title=args.title,
                    library_id=args.library_id or "shared_theory",
                    knowledge_role=args.role or "theory",
                    topics=args.topic,
                    aedt_version=args.aedt_version,
                    pyaedt_version=args.pyaedt_version,
                    activate=activate,
                )
            elif args.pdf:
                res = import_private_local_pdf(
                    workspace,
                    Path(args.pdf),
                    title=args.title,
                    source_id=args.source_id,
                    library_id=args.library_id or "shared_theory",
                    knowledge_role=args.role or "theory",
                    topics=args.topic,
                    aedt_version=args.aedt_version,
                    pyaedt_version=args.pyaedt_version,
                    max_pages=args.max_pages,
                    activate=activate,
                )
            else:
                return {"ok": False, "errors": ["--pdf or --markdown required"]}, 2
            cat = rebuild_catalog(workspace) if res.get("ok") else None
            return {"ok": bool(res.get("ok")), "import": res, "catalog": cat}, (
                0 if res.get("ok") else 1
            )
        if action == "web-search":
            from antenna_agent.knowledge.web_search import web_search

            q = args.query or args.question
            if not q:
                return {"ok": False, "errors": ["--query required for kb web-search"]}, 2
            res = web_search(
                q,
                allow_web_search=bool(args.allow_web_search),
                provider=args.provider or "auto",
                max_results=int(args.max_results or 5),
            )
            return res, 0 if res.get("ok") else 1
    except (PathSafetyError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        return {"ok": False, "errors": [str(exc)]}, 2
    return {"ok": False, "errors": [f"unhandled kb action {action}"]}, 2


def _cmd_evidence_plan(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.modeling.evidence_plan import (
        offline_precheck_plan,
        suggest_evidence_plan,
        write_evidence_plan_outputs,
    )

    allow_demo = bool(args.dipole_config) and args.case_id == "EngineeringDemo"
    report = suggest_evidence_plan(
        workspace=workspace,
        case_id=args.case_id,
        task=args.task,
        evidence_report_rel=args.evidence_report,
        geometry_map_rel=args.geometry_map,
        dipole_config_rel=args.dipole_config,
        allow_engineering_demo_defaults=allow_demo,
    )
    written = write_evidence_plan_outputs(
        workspace,
        report,
        output_rel=args.output_rel,
        chinese_report_rel=args.chinese_report_rel,
        protected_inputs=list(report.get("protected_inputs") or []),
    )
    report["written"] = written
    if report.get("candidate_plan"):
        report["offline_precheck"] = offline_precheck_plan(
            report["candidate_plan"],
            workspace=workspace,
            dependency_snapshot=report.get("dependency_snapshot"),
            resolve_live=True,
        )
    code = 0 if written.get("ok", True) else 1
    if report.get("judgments", {}).get("paper_reproduction_claimed"):
        code = 1
    return report, code


def _cmd_pipeline_run(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from pathlib import Path as _Path

    from antenna_agent.pipeline.mainline import load_pipeline_config, run_production_pipeline
    from antenna_agent.paths import resolve_under_workspace

    cfg_path = _Path(args.config)
    if not cfg_path.is_file():
        try:
            cfg_path = resolve_under_workspace(workspace, args.config)
        except Exception:  # noqa: BLE001
            cfg_path = _Path(__file__).resolve().parents[2] / args.config
    if not cfg_path.is_file():
        alt = _Path(__file__).resolve().parents[2] / args.config
        if alt.is_file():
            cfg_path = alt
    if not cfg_path.is_file():
        return {
            "status": "failed",
            "errors": [f"pipeline config missing: {args.config}"],
            "hfss_executed": False,
            "model_api_executed": False,
        }, 2
    overrides: dict[str, Any] = {}
    if args.case_id:
        overrides["case_id"] = args.case_id
    if args.run_id:
        overrides["run_id"] = args.run_id
    if args.mode:
        overrides["mode"] = args.mode
    if getattr(args, "resume", False):
        overrides["resume"] = True
    if getattr(args, "max_iterations", None) is not None:
        count = int(args.max_iterations)
        if count < 1 or count > 10:
            return {
                "status": "blocked",
                "errors": ["--max-iterations must be between 1 and 10"],
                "hfss_executed": False,
                "model_api_executed": False,
            }, 2
        overrides["feedback_loop_max_iterations_override"] = count
    result = run_production_pipeline(
        workspace, config=overrides, config_path=cfg_path
    )
    code = 0 if result.get("ok") else (1 if result.get("status") != "blocked" else 3)
    result["hfss_executed"] = bool(result.get("hfss_solved"))
    result["model_api_executed"] = False
    return result, code


def _cmd_offline_demo(
    args: argparse.Namespace, workspace: Path
) -> tuple[dict[str, Any], int]:
    from antenna_agent.pipeline.offline_demo import run_offline_full_demo

    result = run_offline_full_demo(workspace, run_id=args.run_id)
    code = 0 if result.get("ok") else (1 if result.get("status") != "blocked" else 3)
    result["hfss_executed"] = bool(result.get("hfss_solved"))
    result["model_api_executed"] = bool(result.get("model_api_executed"))
    return result, code


def _cmd_verified_compare(
    args: argparse.Namespace, workspace: Path
) -> tuple[dict[str, Any], int]:
    from antenna_agent.experiments.verified_results import compare_run_to_target

    result = compare_run_to_target(
        workspace,
        case_id=args.case_id,
        run_id=args.run_id,
        metric=args.metric,
        port=args.port,
        port_j=args.port_j,
        frequency=args.frequency,
        target_value_db=args.target_value_db,
        tolerance_db=args.tolerance_db,
        farfield_rel=args.farfield_rel,
    )
    # Refuse any attempt to pass ledger_verified via CLI — service owns it.
    result["cli_note"] = "ledger_verified resolved by trusted service only"
    result["hfss_executed"] = False
    result["model_api_executed"] = False
    code = 0 if result.get("ok") else 1
    return result, code


def _cmd_live_run_request(
    args: argparse.Namespace, workspace: Path
) -> tuple[dict[str, Any], int]:
    from antenna_agent.pipeline.live_request import write_live_run_request

    # Always write into the repo reports/ when workspace lacks development tree;
    # prefer workspace-relative path under reports/development.
    out = write_live_run_request(
        workspace,
        case_id=args.case_id,
        baseline_run_id=args.baseline_run_id,
        experiment_plan_rel=args.experiment_plan_rel,
        run_bundle_rel=args.run_bundle_rel,
    )
    out["hfss_executed"] = False
    out["model_api_executed"] = False
    out["approvals"] = (out.get("request") or {}).get("approvals")
    return out, 0 if out.get("ok") else 1


def _cmd_case_draft(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.pipeline.case_draft import write_case_baseline_draft

    out = write_case_baseline_draft(
        workspace,
        case_id=args.case_id,
        verified_run_id=args.verified_run_id,
    )
    out["hfss_executed"] = False
    out["model_api_executed"] = False
    return out, 0 if out.get("ok") else 1


def _cmd_migration_preflight(
    args: argparse.Namespace, workspace: Path
) -> tuple[dict[str, Any], int]:
    from antenna_agent.pipeline.case_draft import second_case_migration_preflight

    out = second_case_migration_preflight(
        workspace, case_id=args.case_id, paper_rel=args.paper_rel
    )
    out["hfss_executed"] = False
    out["model_api_executed"] = False
    code = 0 if out.get("ok") else 1
    return out, code


def _cmd_c03_boundaries(
    args: argparse.Namespace, workspace: Path
) -> tuple[dict[str, Any], int]:
    from antenna_agent.pipeline.c03_boundaries import (
        run_all_c03_boundaries,
        run_boundary_scenario,
    )

    if args.scenario_id:
        out = run_boundary_scenario(workspace, scenario_id=str(args.scenario_id))
    else:
        out = run_all_c03_boundaries(workspace)
    out["hfss_executed"] = False
    out["model_api_executed"] = False
    return out, 0 if out.get("ok") else 1


def _cmd_pdf_pack(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from antenna_agent.delivery.pdf_report import write_markdown_pdf_pack

    out = write_markdown_pdf_pack(
        workspace,
        case_id=args.case_id,
        markdown_rel=args.markdown_rel,
        pdf_rel=args.pdf_rel,
    )
    out["hfss_executed"] = False
    out["model_api_executed"] = False
    return out, 0 if out.get("ok") else 1


def _cmd_modeling_build(args: argparse.Namespace, workspace: Path) -> tuple[dict[str, Any], int]:
    from pathlib import Path as _Path

    from antenna_agent.modeling.builder import ScriptedBuildBackend, execute_modeling_plan
    from antenna_agent.modeling.dipole import build_center_fed_dipole_plan, load_dipole_config
    from antenna_agent.paths import resolve_under_workspace

    cfg_path = (
        resolve_under_workspace(workspace, args.config)
        if not _Path(args.config).is_absolute()
        else _Path(args.config)
    )
    if not cfg_path.is_file() and _Path(args.config).is_file():
        cfg_path = _Path(args.config)
    if not cfg_path.is_file():
        # Fall back to package example.
        pkg = _Path(__file__).resolve().parents[2] / args.config
        if pkg.is_file():
            cfg_path = pkg
    if not cfg_path.is_file():
        return {
            "status": "failed",
            "errors": [f"dipole config missing: {args.config}"],
            "hfss_solved": False,
            "geometry_created": False,
        }, 2
    config = load_dipole_config(cfg_path)
    plan = build_center_fed_dipole_plan(config)
    if args.backend == "scripted":
        backend = ScriptedBuildBackend()
        non_graphical = (
            True
            if getattr(args, "non_graphical", None) is None
            else bool(args.non_graphical)
        )
    else:
        from antenna_agent.hfss.config import load_hfss_config
        from antenna_agent.hfss.bridge_build import BridgeBuildBackend
        from antenna_agent.hfss.cli_commands import _bridge_python

        hfss_cfg_path = (
            resolve_under_workspace(workspace, args.hfss_config)
            if not _Path(args.hfss_config).is_absolute()
            else _Path(args.hfss_config)
        )
        if not hfss_cfg_path.is_file() and _Path(args.hfss_config).is_file():
            hfss_cfg_path = _Path(args.hfss_config)
        if not hfss_cfg_path.is_file():
            return {
                "status": "failed",
                "errors": [f"hfss config missing for live build: {args.hfss_config}"],
                "hfss_solved": False,
                "geometry_created": False,
                "live_hfss": False,
            }, 2
        hfss_cfg = load_hfss_config(hfss_cfg_path)
        non_graphical = (
            bool(hfss_cfg.get("non_graphical", True))
            if getattr(args, "non_graphical", None) is None
            else bool(args.non_graphical)
        )
        try:
            interpreter = _bridge_python(workspace, hfss_cfg, "live")
        except ValueError as exc:
            return {
                "status": "refused", "error_type": "bridge_configuration_invalid",
                "errors": [str(exc)], "hfss_solved": False, "geometry_created": False,
            }, 2
        backend = BridgeBuildBackend(
            bridge_python=interpreter, workspace=workspace, plan=plan,
            project_rel=args.output_rel, backend_mode="live", enforce_approval=True,
            aedt_version=str(hfss_cfg["aedt_version"]),
            expected_executable=str(hfss_cfg["expected_executable"]),
            student_version=bool(hfss_cfg.get("student_version", False)),
            non_graphical=non_graphical,
            path_alias=hfss_cfg.get("path_alias"),
        )
    result = execute_modeling_plan(
        plan,
        backend=backend,
        workspace=workspace,
        output_rel=args.output_rel,
        dry_run=bool(args.dry_run),
        expected_config_hash=plan.get("config_hash"),
    )
    result["backend"] = args.backend
    result["non_graphical"] = non_graphical
    result["hfss_window_mode"] = "headless" if non_graphical else "graphical"
    result["config_path"] = str(cfg_path)
    result["plan"] = plan
    code = 0 if result.get("ok") else 1
    return result, code


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code)

    from antenna_agent.part5_cli import PART5_COMMANDS, run_part5_command

    try:
        workspace = resolve_configured_workspace(args.workspace)
    except WorkspaceConfigError as exc:
        if args.command == "eval-run" and args.conformance_only and args.out_dir is None:
            report, code = run_part5_command(args, Path.cwd())
            emit_report(report)
            return code
        emit_report(
            {
                "status": "invalid",
                "errors": [str(exc)],
                "missing_evidence": [],
                "case_id": None,
                "evidence_verified": False,
                "validation_scope": "declarations_only",
                "solve_authorized": False,
                "hfss_executed": False,
                "model_api_executed": False,
            }
        )
        return 2

    try:
        if args.command in PART5_COMMANDS:
            report, code = run_part5_command(args, workspace)
            emit_report(report)
            return code
        if args.command == "inventory":
            report, code = run_inventory(
                workspace=workspace,
                manifest=args.manifest,
                output=args.output,
            )
            emit_report(report)
            return code
        if args.command == "validate-config":
            report, code = run_validate_config(
                config=args.config,
                workspace=workspace,
                output=args.output,
            )
            emit_report(report)
            return code
        if args.command == "workflow":
            from antenna_agent.workflow.run import run_workflow

            report, code = run_workflow(workspace=workspace, config=args.config)
            emit_report(report)
            return code
        if args.command == "index-docs":
            report, code = _cmd_index(args, workspace)
            emit_report(report)
            return code
        if args.command == "parse-inspect":
            report, code = _cmd_parse_inspect(args, workspace)
            emit_report(report)
            return code
        if args.command == "retrieve":
            report, code = _cmd_retrieve(args, workspace)
            emit_report(report)
            return code
        if args.command == "rag-answer":
            report, code = _cmd_rag_answer(args, workspace)
            emit_report(report)
            return code
        if args.command == "demo-w01":
            report, code = _cmd_demo(args, workspace)
            emit_report(report)
            return code
        if args.command == "agent-run":
            report, code = _cmd_agent_run(args, workspace)
            emit_report(report)
            return code
        if args.command == "agent-resume":
            report, code = _cmd_agent_resume(args, workspace)
            emit_report(report)
            return code
        if args.command == "agent-status":
            report, code = _cmd_agent_status(args, workspace)
            emit_report(report)
            return code
        if args.command == "demo-w02":
            report, code = _cmd_demo_w02(args, workspace)
            emit_report(report)
            return code
        if args.command == "check-install":
            report, code = _cmd_check_install(args, workspace)
            emit_report(report)
            return code
        if args.command == "register-paper":
            report, code = _cmd_register_paper(args, workspace)
            emit_report(report)
            return code
        if args.command == "import-paper":
            report, code = _cmd_import_paper(args, workspace)
            emit_report(report)
            return code
        if args.command == "paper-evidence":
            report, code = _cmd_paper_evidence(args, workspace)
            emit_report(report)
            return code
        if args.command == "vision-extract":
            report, code = _cmd_vision_extract(args, workspace)
            emit_report(report)
            return code
        if args.command in {"hfss-build", "hfss-solve", "hfss-export"}:
            from antenna_agent.hfss.cli_commands import run_hfss_command

            report, code = run_hfss_command(args, workspace)
            emit_report(report)
            return code
        if args.command == "hfss-readonly":
            report, code = _cmd_hfss_readonly(args, workspace)
            emit_report(report)
            return code
        if args.command == "modeling-plan":
            report, code = _cmd_modeling_plan(args, workspace)
            emit_report(report)
            return code
        if args.command == "geometry-map":
            report, code = _cmd_geometry_map(args, workspace)
            emit_report(report)
            return code
        if args.command == "modeling-build":
            report, code = _cmd_modeling_build(args, workspace)
            emit_report(report)
            return code
        if args.command == "evidence-plan":
            report, code = _cmd_evidence_plan(args, workspace)
            emit_report(report)
            return code
        if args.command == "pipeline-run":
            report, code = _cmd_pipeline_run(args, workspace)
            emit_report(report)
            return code
        if args.command == "offline-demo":
            report, code = _cmd_offline_demo(args, workspace)
            emit_report(report)
            return code
        if args.command == "verified-compare":
            report, code = _cmd_verified_compare(args, workspace)
            emit_report(report)
            return code
        if args.command == "live-run-request":
            report, code = _cmd_live_run_request(args, workspace)
            emit_report(report)
            return code
        if args.command == "case-draft":
            report, code = _cmd_case_draft(args, workspace)
            emit_report(report)
            return code
        if args.command == "migration-preflight":
            report, code = _cmd_migration_preflight(args, workspace)
            emit_report(report)
            return code
        if args.command == "c03-boundaries":
            report, code = _cmd_c03_boundaries(args, workspace)
            emit_report(report)
            return code
        if args.command == "pdf-pack":
            report, code = _cmd_pdf_pack(args, workspace)
            emit_report(report)
            return code
        if args.command == "approve":
            from antenna_agent.security.approval import issue_approval

            report = issue_approval(
                args.op,
                workspace=workspace,
                target=args.target,
                ttl_minutes=args.ttl,
                reason=args.reason,
                issued_by=args.issued_by,
                target_hash=args.target_hash,
                content_hash=args.content_hash,
            )
            emit_report(report)
            return 0 if report.get("ok") else 2
        if args.command == "approvals":
            from antenna_agent.security.approval import list_approvals

            rows = list_approvals(workspace, include_consumed=bool(args.all))
            emit_report({"ok": True, "approvals": rows, "count": len(rows)})
            return 0
        if args.command == "revoke":
            from antenna_agent.security.approval import revoke_approval

            report = revoke_approval(workspace, args.approval_id)
            emit_report(report)
            return 0 if report.get("ok") else 2
        if args.command == "kb":
            report, code = _cmd_kb(args, workspace)
            emit_report(report)
            return code
        parser.error(f"unknown command: {args.command}")
        return 2
    except OptionalDependencyError as exc:
        emit_report(
            {
                "status": "failed",
                "errors": [str(exc)],
                "evidence_verified": False,
                "solve_authorized": False,
                "hfss_executed": False,
                "model_api_executed": False,
            }
        )
        return 4
    except PathSafetyError as exc:
        emit_report(
            {
                "status": "failed",
                "errors": [str(exc)],
                "evidence_verified": False,
                "solve_authorized": False,
                "hfss_executed": False,
                "model_api_executed": False,
            }
        )
        return 2
    except Exception as exc:  # noqa: BLE001
        emit_report(
            {
                "status": "invalid",
                "errors": [f"unhandled error: {type(exc).__name__}: {exc}"],
                "missing_evidence": [],
                "case_id": None,
                "evidence_verified": False,
                "validation_scope": "declarations_only",
                "solve_authorized": False,
                "hfss_executed": False,
                "model_api_executed": False,
            }
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
