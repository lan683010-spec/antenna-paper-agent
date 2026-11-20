"""W05-R3 offline eval extras (contract checks)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from antenna_agent.knowledge.bootstrap import seed_minimal_pack
from antenna_agent.knowledge.html_extract import extract_declared_doc_version, extract_html_units
from antenna_agent.knowledge.manage import load_published_revision
from antenna_agent.knowledge.policy import operator_policy
from antenna_agent.knowledge.route import route_query
from antenna_agent.knowledge.registry import get_source


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ws = Path(tempfile.mkdtemp(prefix="w05r3_eval_"))
    seed_minimal_pack(ws, ingest=True)
    policy = operator_policy(ws, case_id="EngineeringDemo", allow_shared=True)
    rows = []

    # Official body
    routed = route_query(
        ws, "Hfss lumped_port API", policy=policy, roles=["api_reference"]
    )
    hit = next((h for h in routed["hits"] if h["source_id"] == "official.pyaedt.lumped_port"), None)
    rows.append(
        {
            "id": "official_api_body",
            "ok": bool(hit) and "lumped" in (hit.get("text") or "").lower(),
            "revision": (hit or {}).get("revision_id"),
            "anchor": (hit or {}).get("heading"),
        }
    )

    html = (
        ws / "config/examples/knowledge/shared/official/pyaedt_lumped_port.html"
    ).read_text(encoding="utf-8", errors="replace")
    rows.append(
        {
            "id": "declared_version",
            "ok": extract_declared_doc_version(html) == "1.9.0"
            and get_source(ws, "official.pyaedt.lumped_port")["pyaedt_version"] == "1.9.0",
        }
    )

    units = extract_html_units(
        (ws / "config/examples/knowledge/shared/official/ansys_hfss_getting_started.html").read_text(
            encoding="utf-8", errors="replace"
        ),
        source_id="official.hfss.getting_started",
    )
    rows.append(
        {
            "id": "html_units_bounded",
            "ok": bool(units)
            and all(not (u.get("text") or "").lstrip().startswith("<!DOCTYPE") for u in units),
            "unit_count": len(units),
        }
    )

    # Getting started must not be sole support claim for port procedure in notes.
    gs = get_source(ws, "official.hfss.getting_started")
    rows.append(
        {
            "id": "getting_started_toc_note",
            "ok": "TOC" in (gs.get("notes") or "") or "directory" in (gs.get("notes") or "").lower(),
        }
    )

    e5 = {"id": "unseen_zh_e5", "ok": False, "skipped": False}
    try:
        from antenna_agent.rag.embeddings import LocalE5Embedder

        emb = LocalE5Embedder(local_files_only=True)
        r = route_query(
            ws, "真空中电磁波的空间周期大约怎么算", policy=policy, embedder=emb
        )
        e5["ranking"] = r.get("ranking")
        e5["hit0"] = (r["hits"][0]["source_id"] if r["hits"] else None)
        e5["revision"] = (r["hits"][0].get("revision_id") if r["hits"] else None)
        e5["ok"] = (
            r["ranking"].get("vector_ok") is True
            and e5["hit0"] == "theory.free_space_wavelength"
        )
    except Exception as exc:  # noqa: BLE001
        e5["skipped"] = True
        e5["reason"] = f"{type(exc).__name__}: {exc}"
    rows.append(e5)

    report = {
        "suite_id": "w05r3_eval",
        "workspace": str(ws),
        "results": rows,
        "all_ok": all(r.get("ok") or r.get("skipped") for r in rows) and any(
            r["id"] == "unseen_zh_e5" and r.get("ok") for r in rows
        ),
        "note": "Contract/offline only; not DeepSeek accuracy.",
    }
    out = root / "reports/development/W05R3_eval_20q.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Merge pointer to prior 20q if present.
    prior = root / "reports/development/W05R2_eval_20q.json"
    report["prior_20q"] = str(prior) if prior.is_file() else None
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": report["all_ok"], "out": str(out)}, ensure_ascii=False))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
