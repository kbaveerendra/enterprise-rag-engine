"""Hybrid BM25 + ChromaDB (all-MiniLM-L6-v2) retriever with strict RBAC filtering and RRF."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import EmbeddingFunction
from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
    OpenAIEmbeddingFunction,
)
from rank_bm25 import BM25Okapi

from app.ingestion import load_chunks_from_json
from app.schemas import DocumentChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_REDACTED_PLACEHOLDER_RE = re.compile(r"\[REDACTED_[A-Z_]+\]")
_STOP_TOKENS = frozenset(
    {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "where", "which", "who", "with"}
)


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving hyphenated codes and ignoring PII placeholders."""
    cleaned = _REDACTED_PLACEHOLDER_RE.sub(" ", text)
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(cleaned.lower()):
        if len(raw) >= 2 and raw not in _STOP_TOKENS:
            tokens.append(raw)
        if "-" in raw:
            for part in raw.split("-"):
                if len(part) >= 2 and part not in _STOP_TOKENS:
                    tokens.append(part)
    return tokens


def is_role_authorized(allowed_roles: list[str], user_role: str) -> bool:
    """Return True if user_role is in allowed_roles or 'all' is in allowed_roles."""
    role_norm = user_role.strip().lower()
    if not role_norm:
        return False
    roles_norm = {r.strip().lower() for r in allowed_roles if r.strip()}
    return "all" in roles_norm or role_norm in roles_norm


def _role_meta_key(role: str) -> str:
    """Convert a role string into a safe boolean ChromaDB metadata key."""
    cleaned = re.sub(r"[^a-z0-9_]+", "_", role.strip().lower()).strip("_")
    return f"role_{cleaned}" if cleaned else ""


def _build_chroma_metadata(chunk: DocumentChunk) -> dict[str, str | int | bool]:
    """Serialize DocumentChunk metadata into ChromaDB-compatible scalar values."""
    normalized_roles = [r.strip().lower() for r in chunk.allowed_roles if r.strip()]
    metadata: dict[str, str | int | bool] = {
        "source_file": chunk.source_file,
        "department": chunk.department,
        "page_number": chunk.page_number if chunk.page_number is not None else -1,
        "allowed_roles": ",".join(normalized_roles),
    }
    for role in normalized_roles:
        key = _role_meta_key(role)
        if key:
            metadata[key] = True
    return metadata


def create_embedding_function(
    provider: str = "default",
    openai_api_key: str | None = None,
    embedding_model: str = "text-embedding-3-small",
) -> EmbeddingFunction[Any]:
    """Create the configured ChromaDB embedding function (defaults to all-MiniLM-L6-v2 ONNX)."""
    if provider.strip().lower() == "openai" and openai_api_key:
        return OpenAIEmbeddingFunction(api_key=openai_api_key, model_name=embedding_model)
    # ChromaDB DefaultEmbeddingFunction runs local all-MiniLM-L6-v2 via ONNX Runtime.
    return DefaultEmbeddingFunction()


@dataclass(slots=True)
class RetrievedChunk:
    """A retrieved DocumentChunk with fused RRF score and per-retriever ranks."""

    chunk: DocumentChunk
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None


class HybridRetriever:
    """Combines BM25Okapi and persistent ChromaDB vector search with RBAC filtering and RRF."""

    def __init__(
        self,
        chroma_persist_dir: Path,
        chunks_json_path: Path,
        collection_name: str = "enterprise_chunks",
        embedding_function: EmbeddingFunction[Any] | None = None,
        candidate_k: int = 10,
        rrf_k: int = 60,
        max_cosine_distance: float | None = 0.68,
    ) -> None:
        self.chroma_persist_dir = chroma_persist_dir
        self.chunks_json_path = chunks_json_path
        self.collection_name = collection_name
        self.embedding_function = embedding_function or DefaultEmbeddingFunction()
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.max_cosine_distance = max_cosine_distance

        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_function,
        )

        self._chunks: list[DocumentChunk] = []
        self._chunk_by_id: dict[str, DocumentChunk] = {}
        self._chunk_token_sets: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

        self._hydrate_bm25_if_ready()

    def _hydrate_bm25_if_ready(self) -> None:
        """Hydrate BM25 on startup, or auto-build BM25 + ChromaDB if vectors are missing/stale."""
        chunks = load_chunks_from_json(self.chunks_json_path)
        if not chunks:
            return

        chroma_count = self._collection.count()
        if chroma_count == 0 or chroma_count != len(chunks):
            logger.info(
                "ChromaDB collection '%s' has %d vectors for %d persisted chunks; auto-building indexes.",
                self.collection_name,
                chroma_count,
                len(chunks),
            )
            self.index_chunks(chunks)
            return

        self._build_bm25(chunks)
        logger.info(
            "Hydrated BM25 index with %d chunks alongside %d Chroma vectors.",
            len(chunks),
            chroma_count,
        )

    def _build_bm25(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        self._chunk_by_id = {c.chunk_id: c for c in self._chunks}
        tokenized = [tokenize(c.text) or ["_empty_"] for c in self._chunks]
        self._chunk_token_sets = [set(toks) for toks in tokenized]
        self._bm25 = BM25Okapi(tokenized)

    def index_from_json(self, json_path: Path | None = None) -> tuple[int, int]:
        """Load processed chunks from JSON and rebuild BM25 + ChromaDB indexes."""
        target = json_path or self.chunks_json_path
        chunks = load_chunks_from_json(target)
        if not chunks:
            raise ValueError(
                f"No processed chunks found at '{target}'. "
                "Upload at least one document via POST /ingest first."
            )
        return self.index_chunks(chunks)

    def index_chunks(self, chunks: list[DocumentChunk]) -> tuple[int, int]:
        """Rebuild both BM25Okapi and ChromaDB indexes from the supplied chunks."""
        if not chunks:
            raise ValueError("Cannot build indexes from an empty chunk list.")

        self._build_bm25(chunks)

        # Reset collection so deleted or updated documents never leave stale vectors behind.
        existing_names = {
            c.name if hasattr(c, "name") else str(c) for c in self._client.list_collections()
        }
        if self.collection_name in existing_names:
            self._client.delete_collection(name=self.collection_name)

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_function,
        )

        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[_build_chroma_metadata(c) for c in batch],
            )

        chroma_count = self._collection.count()
        logger.info("Indexed %d chunks into BM25 and %d vectors into ChromaDB.", len(chunks), chroma_count)
        return len(self._chunks), chroma_count

    def stats(self) -> tuple[int, int]:
        """Return (bm25_document_count, chroma_vector_count)."""
        return len(self._chunks), self._collection.count()

    def _query_chroma(
        self,
        question: str,
        user_role: str,
        limit: int,
    ) -> list[DocumentChunk]:
        """Return up to `limit` RBAC-authorized chunks ranked by ChromaDB cosine similarity."""
        if self._collection.count() == 0:
            return []

        role_key = _role_meta_key(user_role)
        where_filter: dict[str, Any] = (
            {"role_all": True}
            if role_key in {"role_all", ""}
            else {"$or": [{"role_all": True}, {role_key: True}]}
        )

        matched = self._collection.get(where=where_filter, include=[])
        eligible_ids = matched.get("ids") or []
        if not eligible_ids:
            return []

        n_results = min(len(eligible_ids), limit)
        result = self._collection.query(
            query_texts=[question],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        ranked: list[DocumentChunk] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, distances):
            if self.max_cosine_distance is not None and dist is not None and dist > self.max_cosine_distance:
                continue
            cached = self._chunk_by_id.get(chunk_id)
            if cached is not None:
                chunk = cached
            else:
                raw_roles = str((meta or {}).get("allowed_roles", "")).split(",")
                roles = [r.strip() for r in raw_roles if r.strip()] or ["all"]
                raw_page = (meta or {}).get("page_number", -1)
                page_num = int(raw_page) if isinstance(raw_page, int) and raw_page > 0 else None
                chunk = DocumentChunk(
                    chunk_id=chunk_id,
                    source_file=str((meta or {}).get("source_file", "unknown")),
                    page_number=page_num,
                    department=str((meta or {}).get("department", "general")),
                    allowed_roles=roles,
                    text=doc_text or "",
                )

            if is_role_authorized(chunk.allowed_roles, user_role):
                ranked.append(chunk)
        return ranked

    def _query_bm25(
        self,
        question: str,
        user_role: str,
        limit: int,
    ) -> list[DocumentChunk]:
        """Return up to `limit` RBAC-authorized chunks ranked by BM25Okapi score."""
        if self._bm25 is None or not self._chunks:
            return []

        q_tokens = tokenize(question)
        if not q_tokens:
            return []

        unique_q = set(q_tokens)
        min_required_hits = 1 if len(unique_q) <= 2 else max(2, int(len(unique_q) * 0.35 + 0.999))

        scores = self._bm25.get_scores(q_tokens)
        scored_pairs: list[tuple[float, DocumentChunk]] = []
        for chunk, chunk_tokens, score in zip(self._chunks, self._chunk_token_sets, scores):
            # Enforce RBAC and minimum lexical query coverage before collecting top-N BM25 candidates.
            if (
                score > 0
                and is_role_authorized(chunk.allowed_roles, user_role)
                and len(unique_q & chunk_tokens) >= min_required_hits
            ):
                scored_pairs.append((float(score), chunk))

        scored_pairs.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored_pairs[:limit]]

    def search(
        self,
        question: str,
        user_role: str,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Query top-10 permitted BM25 + ChromaDB hits and merge via RRF: 1/(60+r_bm25) + 1/(60+r_vec)."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not question.strip():
            raise ValueError("question must not be empty.")
        if not user_role.strip():
            raise ValueError("user_role must not be empty.")

        per_leg_limit = max(self.candidate_k, top_k)
        bm25_hits = self._query_bm25(question, user_role, limit=per_leg_limit)
        vector_hits = self._query_chroma(question, user_role, limit=per_leg_limit)

        if not bm25_hits and not vector_hits:
            return []

        chunks_map: dict[str, DocumentChunk] = {}
        bm25_ranks: dict[str, int] = {}
        vector_ranks: dict[str, int] = {}
        rrf_scores: dict[str, float] = {}

        for rank_bm25, chunk in enumerate(bm25_hits, start=1):
            if not is_role_authorized(chunk.allowed_roles, user_role):
                continue
            chunks_map[chunk.chunk_id] = chunk
            bm25_ranks[chunk.chunk_id] = rank_bm25
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (self.rrf_k + rank_bm25)
            )

        for rank_vector, chunk in enumerate(vector_hits, start=1):
            if not is_role_authorized(chunk.allowed_roles, user_role):
                continue
            chunks_map[chunk.chunk_id] = chunk
            vector_ranks[chunk.chunk_id] = rank_vector
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (self.rrf_k + rank_vector)
            )

        ranked_results = [
            RetrievedChunk(
                chunk=chunks_map[cid],
                score=round(rrf_score, 6),
                vector_rank=vector_ranks.get(cid),
                bm25_rank=bm25_ranks.get(cid),
            )
            for cid, rrf_score in rrf_scores.items()
        ]
        ranked_results.sort(
            key=lambda item: (
                -item.score,
                item.vector_rank if item.vector_rank is not None else 10**6,
                item.bm25_rank if item.bm25_rank is not None else 10**6,
                item.chunk.chunk_id,
            )
        )
        return ranked_results[:top_k]
