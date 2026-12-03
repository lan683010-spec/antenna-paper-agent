"""Local embedding adapter (multilingual-e5-small, pinned immutable revision)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from antenna_agent.optional_deps import require_sentence_transformers

DEFAULT_MODEL_ID = "intfloat/multilingual-e5-small"
DEFAULT_DIMENSION = 384
# Immutable commit verified in local cache / Hugging Face history for W01-R.
PINNED_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
_EMBEDDING_MODEL_CACHE: dict[tuple[str, str | None], Any] = {}


@dataclass(frozen=True)
class EmbeddingModelInfo:
    model_id: str
    revision: str
    dimension: int
    license_note: str
    query_prefix: str
    passage_prefix: str
    normalize: bool
    trust_remote_code: bool = False


E5_SMALL = EmbeddingModelInfo(
    model_id=DEFAULT_MODEL_ID,
    revision=PINNED_REVISION,
    dimension=DEFAULT_DIMENSION,
    license_note="MIT (check current model card before redistribution)",
    query_prefix="query: ",
    passage_prefix="passage: ",
    normalize=True,
    trust_remote_code=False,
)


class LocalE5Embedder:
    """CPU-friendly E5 embedder with required query/passage prefixes."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = PINNED_REVISION,
        cache_folder: str | Path | None = None,
        normalize: bool = True,
        local_files_only: bool | None = None,
    ) -> None:
        if revision in {"", "main", "master"}:
            raise ValueError(
                "embedding revision must be an immutable commit id; "
                f"refusing mutable alias {revision!r}"
            )
        SentenceTransformer = require_sentence_transformers()
        cache = str(cache_folder) if cache_folder is not None else os.environ.get(
            "ANTENNA_AGENT_MODEL_CACHE"
        )
        if local_files_only is None:
            local_files_only = os.environ.get("HF_HUB_OFFLINE", "").strip() in {
                "1",
                "true",
                "True",
            } or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in {
                "1",
                "true",
                "True",
            }
        kwargs: dict = {
            "trust_remote_code": False,
            "revision": revision,
        }
        if cache:
            kwargs["cache_folder"] = cache
        # Prefer offline cache when requested; do not silently drop revision.
        cache_key = (model_id, cache)
        if cache_key not in _EMBEDDING_MODEL_CACHE:
            try:
                _EMBEDDING_MODEL_CACHE[cache_key] = SentenceTransformer(
                    model_id,
                    local_files_only=bool(local_files_only),
                    **kwargs,
                )
            except TypeError as exc:
                raise RuntimeError(
                    "SentenceTransformer API rejected revision/local_files_only arguments; "
                    "refusing to load an unpinned model snapshot. "
                    f"details: {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"failed to load embedding model {model_id}@{revision} "
                    f"(local_files_only={local_files_only}). "
                    "Use the verified cache under ANTENNA_AGENT_MODEL_CACHE / "
                    f"pinned commit {PINNED_REVISION}."
                ) from exc
        self._model = _EMBEDDING_MODEL_CACHE[cache_key]

        if hasattr(self._model, "get_embedding_dimension"):
            dimension = int(self._model.get_embedding_dimension())
        else:
            dimension = int(self._model.get_sentence_embedding_dimension())
        if dimension != DEFAULT_DIMENSION and model_id == DEFAULT_MODEL_ID:
            raise RuntimeError(
                f"unexpected embedding dimension {dimension} for {model_id}@{revision}"
            )
        self.info = EmbeddingModelInfo(
            model_id=model_id,
            revision=revision,
            dimension=dimension,
            license_note=E5_SMALL.license_note,
            query_prefix=E5_SMALL.query_prefix,
            passage_prefix=E5_SMALL.passage_prefix,
            normalize=normalize,
            trust_remote_code=False,
        )
        self.normalize = normalize

    def passage_fits(self, text: str) -> bool:
        """Check the untruncated token count including prefix and special tokens."""
        tokens = self._model.tokenizer(
            self.info.passage_prefix + text, truncation=False, verbose=False,
        )
        return len(tokens["input_ids"]) <= self._model.max_seq_length

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        prefixed = [self.info.passage_prefix + text for text in texts]
        vectors = self._model.encode(
            prefixed,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts or any(not str(t).strip() for t in texts):
            raise ValueError("query text must be non-empty")
        prefixed = [self.info.query_prefix + text for text in texts]
        vectors = self._model.encode(
            prefixed,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]
