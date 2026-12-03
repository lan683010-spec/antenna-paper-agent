"""Chroma local persistence with case/storage identity and publish transactions."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from antenna_agent.optional_deps import require_chromadb
from antenna_agent.paths import PathSafetyError, resolve_under_workspace
from antenna_agent.rag.documents import ChunkRecord
from antenna_agent.rag.embeddings import LocalE5Embedder
from antenna_agent.rag.keyword import RetrievalHit
from antenna_agent.rag.resource_id import (
    collection_name,
    index_lock_rel,
    index_pointer_rel,
    normalize_persist_rel,
)
from antenna_agent.report_io import ExclusiveFileLock, replace_owned_pointer_file, write_new_json_file

INDEX_POINTER_OWNER = "antenna_agent.index_pointer"
ENCODING_META_KEYS = (
    "embedding_model_id",
    "embedding_revision",
    "embedding_dimension",
    "normalize",
    "query_prefix",
    "passage_prefix",
)


@dataclass(frozen=True)
class IndexIdentity:
    case_id: str
    source_hashes: tuple[str, ...]
    chunk_size_chars: int
    chunk_overlap_chars: int
    embedding_model_id: str
    embedding_revision: str
    embedding_dimension: int
    processing_version: str
    normalize: bool = True
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "

    def key(self) -> str:
        payload = {
            "case_id": self.case_id,
            "source_hashes": list(self.source_hashes),
            "chunk_size_chars": self.chunk_size_chars,
            "chunk_overlap_chars": self.chunk_overlap_chars,
            "embedding_model_id": self.embedding_model_id,
            "embedding_revision": self.embedding_revision,
            "embedding_dimension": self.embedding_dimension,
            "processing_version": self.processing_version,
            "normalize": self.normalize,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def encoding_contract(self) -> dict[str, Any]:
        return {
            "embedding_model_id": self.embedding_model_id,
            "embedding_revision": self.embedding_revision,
            "embedding_dimension": self.embedding_dimension,
            "normalize": self.normalize,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
        }


@dataclass
class PublishHooks:
    """Deterministic failure injection points for transaction tests."""

    after_embed: Callable[[], None] | None = None
    after_add: Callable[[], None] | None = None
    after_validate: Callable[[], None] | None = None
    before_sidecar: Callable[[Path], None] | None = None
    before_pointer: Callable[[Path], None] | None = None
    after_commit_before_gc: Callable[[], None] | None = None
    gc_delete: Callable[[Any, str], None] | None = None


def _client(persist_dir: Path):
    chromadb, Settings = require_chromadb()
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def _clear_chroma_system_cache() -> None:
    """Drop process-local PersistentClient handles so Windows HNSW files can settle.

    Chroma rust backends have shown 'Nothing found on disk' when a prior
    PersistentClient still holds handles after create/delete cycles on the same
    persist directory. Clearing is best-effort and does not claim cross-process
    durability.
    """
    try:
        import chromadb

        clear = getattr(
            getattr(chromadb, "api", None) and getattr(chromadb.api, "client", None),
            "SharedSystemClient",
            None,
        )
        if clear is not None and hasattr(clear, "clear_system_cache"):
            clear.clear_system_cache()
    except Exception:  # noqa: BLE001
        pass


def _chroma_access_lock(persist_dir: Path) -> ExclusiveFileLock:
    return ExclusiveFileLock(persist_dir / ".antenna_chroma_access.lock")


def _clean_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in meta.items():
        if value is None:
            cleaned[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


def assert_embedder_matches(identity: IndexIdentity, embedder: LocalE5Embedder) -> None:
    info = embedder.info
    if info.model_id != identity.embedding_model_id:
        raise ValueError("embedder model_id does not match index identity")
    if info.revision != identity.embedding_revision:
        raise ValueError("embedder revision/commit does not match index identity")
    if info.dimension != identity.embedding_dimension:
        raise ValueError("embedder dimension does not match index identity")
    if info.normalize != identity.normalize:
        raise ValueError("embedder normalize flag does not match index identity")
    if info.query_prefix != identity.query_prefix or info.passage_prefix != identity.passage_prefix:
        raise ValueError("embedder prefixes do not match index identity")


def assert_chunks_match_identity(identity: IndexIdentity, chunks: list[ChunkRecord]) -> None:
    scoped = [c for c in chunks if c.case_id == identity.case_id]
    if not scoped:
        raise ValueError("no chunks for identity.case_id")
    hashes = tuple(sorted({c.source_hash for c in scoped}))
    if hashes != tuple(sorted(identity.source_hashes)):
        raise ValueError(
            "chunk source_hash set does not match index identity source_hashes"
        )
    for chunk in scoped:
        if chunk.processing_version != identity.processing_version:
            raise ValueError("chunk processing_version mismatch")
        if chunk.chunk_size_chars != identity.chunk_size_chars:
            raise ValueError("chunk_size_chars mismatch")
        if chunk.chunk_overlap_chars != identity.chunk_overlap_chars:
            raise ValueError("chunk_overlap_chars mismatch")


def _assert_replace_index_pointer(
    workspace: Path,
    *,
    pointer_rel: str,
    pointer_path: Path,
    content_hash: str | None = None,
) -> None:
    if not pointer_path.is_file():
        return
    from antenna_agent.hashing import sha256_file
    from antenna_agent.security.approval import assert_approval

    digest = sha256_file(pointer_path)
    assert_approval(
        "replace_index_pointer",
        workspace=workspace,
        target=pointer_rel.replace("\\", "/"),
        target_hash=f"sha256:{digest}",
        content_hash=content_hash,
    )


def case_index_pointer_rel(case_id: str, persist_rel: str = "indexes/chroma") -> str:
    return index_pointer_rel(case_id, persist_rel)


def _collection_publish_metadata(
    identity: IndexIdentity,
    *,
    persist_rel_norm: str,
    status: str,
) -> dict[str, Any]:
    return {
        "case_id": identity.case_id,
        "embedding_model_id": identity.embedding_model_id,
        "embedding_revision": identity.embedding_revision,
        "embedding_dimension": str(identity.embedding_dimension),
        "processing_version": identity.processing_version,
        "identity_key": identity.key(),
        "normalize": str(identity.normalize),
        "query_prefix": identity.query_prefix,
        "passage_prefix": identity.passage_prefix,
        "persist_rel": persist_rel_norm,
        "status": status,
    }


def _validate_staging_exact(collection: Any, ordered: list[ChunkRecord]) -> None:
    expected_ids = [c.evidence_id for c in ordered]
    count = collection.count()
    if count != len(ordered):
        raise RuntimeError(f"staging count {count} != expected {len(ordered)}")
    probe = collection.get(ids=expected_ids, include=["metadatas"])
    got_ids = list(probe.get("ids") or [])
    if set(got_ids) != set(expected_ids) or len(got_ids) != len(expected_ids):
        raise RuntimeError(
            f"staging id set mismatch: got={len(got_ids)} expected={len(expected_ids)}"
        )
    metas = probe.get("metadatas") or []
    by_id = {eid: meta for eid, meta in zip(got_ids, metas)}
    for chunk in ordered:
        meta = by_id.get(chunk.evidence_id) or {}
        if meta.get("case_id") != chunk.case_id:
            raise RuntimeError(f"staging metadata case_id mismatch for {chunk.evidence_id}")
        if str(meta.get("source_hash") or "") != chunk.source_hash:
            raise RuntimeError(f"staging metadata source_hash mismatch for {chunk.evidence_id}")


def _read_pointer(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PathSafetyError(f"index pointer is not an object: {path}")
    return data


def load_case_index_pointer(
    *,
    workspace: Path,
    case_id: str,
    persist_rel: str,
) -> dict[str, Any]:
    persist_norm = normalize_persist_rel(persist_rel)
    pointer_rel = case_index_pointer_rel(case_id, persist_norm)
    pointer_path = resolve_under_workspace(workspace, pointer_rel)
    data = _read_pointer(pointer_path)
    if data is None:
        raise FileNotFoundError(f"no index pointer for case {case_id!r} under {persist_norm}")
    if data.get("owner") != INDEX_POINTER_OWNER:
        raise PathSafetyError(f"foreign index pointer: {pointer_path}")
    for field in ("case_id", "persist_rel", "collection", "identity_key"):
        if field not in data:
            raise PathSafetyError(
                f"legacy index pointer missing {field!r} at {pointer_path}; "
                "rebuild index rather than guessing ownership"
            )
    if data["case_id"] != case_id:
        raise PathSafetyError(
            f"index pointer case_id mismatch: {data['case_id']!r} != {case_id!r}"
        )
    if normalize_persist_rel(str(data["persist_rel"])) != persist_norm:
        raise PathSafetyError(
            f"index pointer persist_rel mismatch: {data['persist_rel']!r} != {persist_norm!r}"
        )
    return {**data, "pointer_rel": pointer_rel, "pointer_path": str(pointer_path)}


def assert_collection_encoding(
    meta: dict[str, Any],
    embedder: LocalE5Embedder,
    *,
    case_id: str,
    expected_identity_key: str | None = None,
) -> None:
    if meta.get("case_id") != case_id:
        raise ValueError("collection case_id does not match request")
    for key in ENCODING_META_KEYS:
        if key not in meta or meta.get(key) in (None, ""):
            raise ValueError(
                f"collection metadata missing encoding field {key!r}; "
                "refuse query on legacy/incomplete identity (rebuild required)"
            )
    if expected_identity_key is not None and meta.get("identity_key") != expected_identity_key:
        raise ValueError("collection identity_key does not match expected version")
    if meta.get("embedding_model_id") != embedder.info.model_id:
        raise ValueError("query embedder model_id mismatches collection")
    if meta.get("embedding_revision") != embedder.info.revision:
        raise ValueError("query embedder revision mismatches collection")
    if int(meta.get("embedding_dimension")) != embedder.info.dimension:
        raise ValueError("query embedder dimension mismatches collection")
    normalize_meta = str(meta.get("normalize")).lower() in {"1", "true", "yes"}
    if normalize_meta != bool(embedder.info.normalize):
        raise ValueError("query embedder normalize flag mismatches collection")
    if meta.get("query_prefix") != embedder.info.query_prefix:
        raise ValueError("query embedder query_prefix mismatches collection")
    if meta.get("passage_prefix") != embedder.info.passage_prefix:
        raise ValueError("query embedder passage_prefix mismatches collection")


def _owned_collection_for_gc(
    client: Any,
    *,
    name: str,
    case_id: str,
    persist_rel_norm: str,
) -> bool:
    try:
        coll = client.get_collection(name)
    except Exception:  # noqa: BLE001
        return False
    meta = coll.metadata or {}
    if meta.get("case_id") != case_id:
        return False
    stored = meta.get("persist_rel")
    if stored and normalize_persist_rel(str(stored)) != persist_rel_norm:
        return False
    return True


def build_or_replace_index(
    *,
    workspace: Path,
    persist_rel: str,
    identity: IndexIdentity,
    chunks: Iterable[ChunkRecord],
    embedder: LocalE5Embedder,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    hooks: PublishHooks | None = None,
    activate: bool = True,
) -> dict[str, Any]:
    """Build staging, validate, write sidecar, optionally commit the pointer.

    When ``activate=True`` (default), commit point is the pointer replace.
    When ``activate=False``, the staging collection + sidecar are retained and the
    active pointer is left unchanged so a later coordinated activate can commit
    or discard. Failures before commit leave the previous pointer unchanged.
    """
    hooks = hooks or PublishHooks()
    assert_embedder_matches(identity, embedder)
    records = [c for c in chunks if c.case_id == identity.case_id]
    assert_chunks_match_identity(identity, records)

    persist_norm = normalize_persist_rel(persist_rel)
    persist_dir = resolve_under_workspace(workspace, persist_norm)
    lock_path = resolve_under_workspace(workspace, index_lock_rel(identity.case_id, persist_norm))
    pointer_rel = case_index_pointer_rel(identity.case_id, persist_norm)
    pointer_path = resolve_under_workspace(workspace, pointer_rel)

    unique: dict[str, ChunkRecord] = {}
    for chunk in records:
        if chunk.evidence_id in unique and unique[chunk.evidence_id].text != chunk.text:
            raise ValueError(f"conflicting duplicate evidence_id: {chunk.evidence_id}")
        unique[chunk.evidence_id] = chunk
    ordered = list(unique.values())
    if not ordered:
        raise ValueError("refusing to publish empty index")

    build_id = uuid.uuid4().hex
    staging_name = collection_name(
        case_id=identity.case_id,
        identity_key=identity.key(),
        build_id=build_id,
    )
    sidecar_path = persist_dir / f"{staging_name}.identity.json"
    cleanup_warnings: list[str] = []
    pending_cleanup: list[str] = []
    previous = None
    pointer_payload: dict[str, Any] | None = None

    with ExclusiveFileLock(lock_path):
        with _chroma_access_lock(persist_dir):
            client = _client(persist_dir)
            if pointer_path.exists():
                previous = load_case_index_pointer(
                    workspace=workspace,
                    case_id=identity.case_id,
                    persist_rel=persist_norm,
                )

            collection = client.create_collection(
                name=staging_name,
                metadata=_collection_publish_metadata(
                    identity, persist_rel_norm=persist_norm, status="staging"
                ),
            )
            committed = False
            staged_ok = False
            try:
                texts = [c.text for c in ordered]
                encode = embed_fn or embedder.embed_passages
                vectors = encode(texts)
                if hooks.after_embed:
                    hooks.after_embed()
                if len(vectors) != len(ordered):
                    raise RuntimeError("embedding count mismatch")
                if any(len(v) != identity.embedding_dimension for v in vectors):
                    raise RuntimeError("embedding dimension mismatch in vectors")
                ids = [c.evidence_id for c in ordered]
                metadatas = []
                for c in ordered:
                    meta = c.to_metadata()
                    meta["gaps"] = ",".join(c.gaps)
                    meta["page_span"] = ",".join(str(p) for p in c.page_span)
                    meta["page_locator_status"] = c.page_locator_status
                    metadatas.append(_clean_metadata(meta))
                collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
                if hooks.after_add:
                    hooks.after_add()
                _validate_staging_exact(collection, ordered)
                if hooks.after_validate:
                    hooks.after_validate()

                sidecar_payload = {
                    "owner": INDEX_POINTER_OWNER,
                    "case_id": identity.case_id,
                    "collection": staging_name,
                    "canonical_basename": staging_name,
                    "identity_key": identity.key(),
                    "encoding": identity.encoding_contract(),
                    "persist_rel": persist_norm,
                    "count": len(ordered),
                    "rebuildable": True,
                    "note": "sidecar is a rebuildable cache; authoritative publish record is the pointer",
                }
                if hooks.before_sidecar:
                    hooks.before_sidecar(sidecar_path)
                if sidecar_path.exists():
                    raise RuntimeError(f"sidecar path unexpectedly exists: {sidecar_path}")
                write_new_json_file(sidecar_path, sidecar_payload)
                staged_ok = True

                pointer_payload = {
                    "owner": INDEX_POINTER_OWNER,
                    "case_id": identity.case_id,
                    "collection": staging_name,
                    "identity_key": identity.key(),
                    "encoding": identity.encoding_contract(),
                    "embedding_revision": identity.embedding_revision,
                    "embedding_model_id": identity.embedding_model_id,
                    "embedding_dimension": identity.embedding_dimension,
                    "normalize": identity.normalize,
                    "query_prefix": identity.query_prefix,
                    "passage_prefix": identity.passage_prefix,
                    "source_hashes": list(identity.source_hashes),
                    "count": len(ordered),
                    "persist_rel": persist_norm,
                    "sidecar_rel": f"{persist_norm}/{sidecar_path.name}".replace("\\", "/"),
                    "commit_status": "committed",
                }
                if activate:
                    if hooks.before_pointer:
                        hooks.before_pointer(pointer_path)
                    from antenna_agent.hashing import sha256_text

                    _assert_replace_index_pointer(
                        workspace,
                        pointer_rel=pointer_rel,
                        pointer_path=pointer_path,
                        content_hash=f"sha256:{sha256_text(identity.key())}",
                    )
                    replace_owned_pointer_file(
                        pointer_path,
                        pointer_payload,
                        owner_key=INDEX_POINTER_OWNER,
                        expect_identity={
                            "case_id": identity.case_id,
                            "persist_rel": persist_norm,
                        }
                        if previous is not None
                        else None,
                    )
                    committed = True
                    if hooks.after_commit_before_gc:
                        hooks.after_commit_before_gc()
                    _gc_previous_collection(
                        client,
                        previous=previous,
                        staging_name=staging_name,
                        case_id=identity.case_id,
                        persist_rel_norm=persist_norm,
                        hooks=hooks,
                        cleanup_warnings=cleanup_warnings,
                        pending_cleanup=pending_cleanup,
                    )
            except Exception:
                if not committed and not (staged_ok and not activate):
                    try:
                        client.delete_collection(staging_name)
                    except Exception:  # noqa: BLE001
                        pending_cleanup.append(staging_name)
                    _clear_chroma_system_cache()
                    if sidecar_path.exists():
                        try:
                            sidecar_path.unlink()
                        except OSError:
                            pass
                elif not committed and staged_ok and not activate:
                    # Staging completed but a later activate hook failed before return;
                    # keep staged artifacts for the caller to discard explicitly.
                    pass
                raise
            finally:
                _clear_chroma_system_cache()

    return {
        "collection": staging_name,
        "count": len(ordered),
        "persist_dir": str(persist_dir),
        "persist_rel": persist_norm,
        "identity": identity.key(),
        "pointer_rel": pointer_rel,
        "pointer_path": str(pointer_path),
        "embedding_revision": identity.embedding_revision,
        "committed": committed,
        "commit_status": "committed" if committed else "staged",
        "staged": staged_ok and not committed,
        "pointer_payload": pointer_payload,
        "previous_pointer": previous,
        "cleanup_warnings": cleanup_warnings,
        "pending_cleanup": pending_cleanup,
        "authoritative_record": "case_index_pointer",
        "sidecar_rebuildable": True,
    }


def _gc_previous_collection(
    client: Any,
    *,
    previous: dict[str, Any] | None,
    staging_name: str,
    case_id: str,
    persist_rel_norm: str,
    hooks: PublishHooks,
    cleanup_warnings: list[str],
    pending_cleanup: list[str],
) -> None:
    if previous is None:
        return
    old_name = previous.get("collection")
    if (
        isinstance(old_name, str)
        and old_name
        and old_name != staging_name
        and _owned_collection_for_gc(
            client,
            name=old_name,
            case_id=case_id,
            persist_rel_norm=persist_rel_norm,
        )
    ):
        try:
            if hooks.gc_delete:
                hooks.gc_delete(client, old_name)
            else:
                client.delete_collection(old_name)
            _clear_chroma_system_cache()
        except Exception as exc:  # noqa: BLE001
            cleanup_warnings.append(
                f"post-commit GC failed for {old_name}: {type(exc).__name__}: {exc}"
            )
            pending_cleanup.append(old_name)
    elif isinstance(old_name, str) and old_name and old_name != staging_name:
        cleanup_warnings.append(
            f"skipped GC of {old_name}: ownership/storage metadata not verified"
        )


def commit_staged_index_pointer(
    *,
    workspace: Path,
    staged: dict[str, Any],
    hooks: PublishHooks | None = None,
) -> dict[str, Any]:
    """Activate a previously staged vector index by switching the case pointer.

    Commit point: successful ``replace_owned_pointer_file``. Failures *before*
    that point raise and leave the previous pointer unchanged. Failures *after*
    that point are recorded as ``cleanup_warnings`` / ``pending_cleanup``; the
    new pointer remains active and ``committed`` is set True (also mutated into
    the caller's ``staged`` dict so discard paths cannot treat it as uncommitted).
    """
    hooks = hooks or PublishHooks()
    if staged.get("committed"):
        return {**staged, "commit_status": "already_committed"}
    payload = staged.get("pointer_payload")
    if not isinstance(payload, dict):
        raise ValueError("staged index missing pointer_payload")
    persist_norm = normalize_persist_rel(str(staged["persist_rel"]))
    pointer_path = resolve_under_workspace(workspace, str(staged["pointer_rel"]))
    lock_path = resolve_under_workspace(
        workspace, index_lock_rel(str(payload["case_id"]), persist_norm)
    )
    previous = staged.get("previous_pointer")
    cleanup_warnings: list[str] = list(staged.get("cleanup_warnings") or [])
    pending_cleanup: list[str] = list(staged.get("pending_cleanup") or [])
    pointer_switched = False
    with ExclusiveFileLock(lock_path):
        with _chroma_access_lock(resolve_under_workspace(workspace, persist_norm)):
            if hooks.before_pointer:
                hooks.before_pointer(pointer_path)
            from antenna_agent.hashing import sha256_text

            vec_bind = str(payload.get("identity_key") or "")
            _assert_replace_index_pointer(
                workspace,
                pointer_rel=str(staged["pointer_rel"]),
                pointer_path=pointer_path,
                content_hash=f"sha256:{sha256_text(vec_bind)}",
            )
            replace_owned_pointer_file(
                pointer_path,
                payload,
                owner_key=INDEX_POINTER_OWNER,
                expect_identity={
                    "case_id": payload["case_id"],
                    "persist_rel": persist_norm,
                }
                if previous is not None
                else None,
            )
            # Commit point reached: mark immediately so callers/discard see truth.
            pointer_switched = True
            staged["committed"] = True
            staged["commit_status"] = "committed"
            staged["staged"] = False
            try:
                client = _client(resolve_under_workspace(workspace, persist_norm))
                if hooks.after_commit_before_gc:
                    hooks.after_commit_before_gc()
                _gc_previous_collection(
                    client,
                    previous=previous if isinstance(previous, dict) else None,
                    staging_name=str(staged["collection"]),
                    case_id=str(payload["case_id"]),
                    persist_rel_norm=persist_norm,
                    hooks=hooks,
                    cleanup_warnings=cleanup_warnings,
                    pending_cleanup=pending_cleanup,
                )
                _clear_chroma_system_cache()
            except Exception as exc:  # noqa: BLE001 — post-commit cleanup only
                cleanup_warnings.append(
                    "post_commit_cleanup_failed:"
                    f"{type(exc).__name__}: {exc}"
                )
                pending_cleanup.append(str(staged.get("previous_pointer", {}).get("collection") or ""))
                staged["cleanup_warnings"] = cleanup_warnings
                staged["pending_cleanup"] = [p for p in pending_cleanup if p]
                staged["post_commit_cleanup_failed"] = True
    result = {
        **staged,
        "committed": True,
        "commit_status": "committed",
        "staged": False,
        "pointer_switched": pointer_switched,
        "cleanup_warnings": cleanup_warnings,
        "pending_cleanup": [p for p in pending_cleanup if p],
    }
    staged.update(result)
    return result


def discard_staged_index(
    *,
    workspace: Path,
    staged: dict[str, Any],
) -> dict[str, Any]:
    """Drop a staged (uncommitted) vector collection and sidecar.

    Refuses to delete the live active collection even if the caller forgot to
    flip ``committed`` after a successful pointer switch.
    """
    if staged.get("committed"):
        raise ValueError("refusing to discard an already-committed index")
    persist_norm = normalize_persist_rel(str(staged["persist_rel"]))
    persist_dir = resolve_under_workspace(workspace, persist_norm)
    case_id = str((staged.get("pointer_payload") or {}).get("case_id") or "")
    name = str(staged["collection"])
    lock_path = resolve_under_workspace(workspace, index_lock_rel(case_id, persist_norm))
    warnings: list[str] = []
    with ExclusiveFileLock(lock_path):
        with _chroma_access_lock(persist_dir):
            # Re-check under lock.
            try:
                active2 = load_case_index_pointer(
                    workspace=workspace, case_id=case_id, persist_rel=persist_norm
                )
            except FileNotFoundError:
                active2 = None
            if active2 is not None and str(active2.get("collection") or "") == name:
                raise PathSafetyError(
                    f"refusing to discard active vector collection {name!r} for case {case_id!r}"
                )
            payload = staged["pointer_payload"]
            identity = staged.get("identity")
            rel = f"{persist_norm}/{name}.identity.json"
            if (not identity or staged.get("staged") is not True
                    or staged.get("commit_status") != "staged"
                    or staged.get("pointer_rel") != case_index_pointer_rel(case_id, persist_norm)
                    or name != collection_name(case_id=case_id, identity_key=identity, build_id=name.rsplit("_", 1)[-1])
                    or payload.get("sidecar_rel") != rel):
                raise PathSafetyError("invalid staged collection descriptor")
            sidecar = resolve_under_workspace(workspace, rel)
            expected = {"case_id": case_id, "persist_rel": persist_norm, "identity_key": identity}
            owned = {**expected, "owner": INDEX_POINTER_OWNER, "collection": name}
            if any(payload.get(k) != v for k, v in owned.items()):
                raise PathSafetyError("staged pointer identity mismatch")
            if sidecar != persist_dir / f"{name}.identity.json":
                raise PathSafetyError("staged sidecar path mismatch")
            side = _read_pointer(sidecar)
            if not side or any(side.get(k) != v for k, v in {**owned, "canonical_basename": name}.items()):
                raise PathSafetyError("staged sidecar identity mismatch")
            client = _client(persist_dir)
            try:
                meta = client.get_collection(name).metadata or {}
                if any(meta.get(k) != v for k, v in {**expected, "status": "staging"}.items()):
                    raise PathSafetyError("staged collection ownership mismatch")
                client.delete_collection(name)
                try:
                    sidecar.unlink()
                except OSError as exc:
                    warnings.append(f"discard sidecar failed: {exc}")
            finally:
                _clear_chroma_system_cache()
    return {"discarded": name, "warnings": warnings, "refused": False}


def _where_for_query(
    *,
    case_id: str,
    allowed_source_hashes: set[str] | None,
) -> dict[str, Any]:
    if allowed_source_hashes is None:
        return {"case_id": case_id}
    hashes = sorted(allowed_source_hashes)
    if not hashes:
        raise ValueError("allowed_source_hashes is empty")
    if len(hashes) == 1:
        return {"$and": [{"case_id": case_id}, {"source_hash": hashes[0]}]}
    return {
        "$and": [
            {"case_id": case_id},
            {"source_hash": {"$in": hashes}},
        ]
    }


def vector_search(
    *,
    workspace: Path,
    persist_rel: str,
    collection_name: str,
    case_id: str,
    query: str,
    embedder: LocalE5Embedder,
    top_k: int = 5,
    allowed_source_hashes: set[str] | None = None,
    expected_identity_key: str | None = None,
) -> list[RetrievalHit]:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not str(query).strip():
        raise ValueError("query must be non-empty")

    persist_norm = normalize_persist_rel(persist_rel)
    persist_dir = resolve_under_workspace(workspace, persist_norm)
    with _chroma_access_lock(persist_dir):
        try:
            client = _client(persist_dir)
            collection = client.get_collection(collection_name)
            meta = collection.metadata or {}
            assert_collection_encoding(
                meta,
                embedder,
                case_id=case_id,
                expected_identity_key=expected_identity_key,
            )
            stored_persist = meta.get("persist_rel")
            if stored_persist and normalize_persist_rel(str(stored_persist)) != persist_norm:
                raise ValueError("collection persist_rel mismatches request storage namespace")

            where = _where_for_query(case_id=case_id, allowed_source_hashes=allowed_source_hashes)
            query_vec = embedder.embed_queries([query])[0]
            result = collection.query(
                query_embeddings=[query_vec],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            ids = (result.get("ids") or [[]])[0]
            docs = (result.get("documents") or [[]])[0]
            metas = (result.get("metadatas") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            hits: list[RetrievalHit] = []
            for chunk_id, text, item_meta, distance in zip(ids, docs, metas, distances):
                if item_meta.get("case_id") != case_id:
                    continue
                source_hash = str(item_meta.get("source_hash") or "")
                if allowed_source_hashes is not None and source_hash not in allowed_source_hashes:
                    continue
                score = 1.0 / (1.0 + float(distance))
                evidence_id = str(item_meta.get("evidence_id") or chunk_id)
                gaps_raw = item_meta.get("gaps") or ""
                if isinstance(gaps_raw, str):
                    gaps = tuple(g for g in gaps_raw.split(",") if g)
                else:
                    gaps = tuple(str(g) for g in gaps_raw)
                span_raw = item_meta.get("page_span") or ""
                if isinstance(span_raw, str) and span_raw.strip():
                    page_span = tuple(
                        int(p) for p in span_raw.split(",") if str(p).strip().isdigit()
                    )
                elif isinstance(span_raw, (list, tuple)):
                    page_span = tuple(int(p) for p in span_raw)
                else:
                    page_span = ()
                locator = str(
                    item_meta.get("page_locator_status") or "unknown_legacy"
                )
                hits.append(
                    RetrievalHit(
                        chunk_id=str(chunk_id),
                        case_id=str(item_meta.get("case_id")),
                        doc_id=str(item_meta.get("doc_id")),
                        page=int(item_meta.get("page") or 0),
                        source_hash=source_hash,
                        score=score,
                        matched_terms=(),
                        text=str(text),
                        evidence_id=evidence_id,
                        processing_version=str(item_meta.get("processing_version") or ""),
                        gaps=gaps,
                        page_span=page_span,
                        page_locator_status=locator,
                    )
                )
            return hits
        finally:
            _clear_chroma_system_cache()


def delete_case_collections(
    *,
    workspace: Path,
    persist_rel: str,
    case_id: str,
) -> list[str]:
    from antenna_agent.security.approval import assert_approval

    persist_norm = normalize_persist_rel(persist_rel)
    ptr_rel = case_index_pointer_rel(case_id, persist_norm)
    assert_approval(
        "delete_case_collection",
        workspace=workspace,
        target=ptr_rel.replace("\\", "/"),
    )
    persist_dir = resolve_under_workspace(workspace, persist_norm)
    client = _client(persist_dir)
    removed: list[str] = []
    for collection in client.list_collections():
        meta = collection.metadata or {}
        if meta.get("case_id") != case_id:
            continue
        stored = meta.get("persist_rel")
        if stored and normalize_persist_rel(str(stored)) != persist_norm:
            continue
        client.delete_collection(collection.name)
        removed.append(collection.name)
    pointer_path = resolve_under_workspace(
        workspace, case_index_pointer_rel(case_id, persist_norm)
    )
    if pointer_path.exists():
        meta = json.loads(pointer_path.read_text(encoding="utf-8"))
        if (
            isinstance(meta, dict)
            and meta.get("owner") == INDEX_POINTER_OWNER
            and meta.get("case_id") == case_id
            and normalize_persist_rel(str(meta.get("persist_rel"))) == persist_norm
        ):
            pointer_path.unlink()
    return removed
