"""Pydantic schemas for ingested document chunks, indexing, and RAG query responses."""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Normalized text chunk with source, page, and RBAC metadata."""

    chunk_id: str
    source_file: str
    page_number: int | None = None
    department: str
    allowed_roles: List[str]
    text: str


class IngestResponse(BaseModel):
    """Summary returned by POST /ingest."""

    file: str
    chunks_created: int = Field(..., ge=0)
    sample_chunk: DocumentChunk | None = None


class ChunkListResponse(BaseModel):
    """Response returned by GET /chunks."""

    total_chunks: int = Field(..., ge=0)
    chunks: List[DocumentChunk] = Field(default_factory=list)


class IndexResponse(BaseModel):
    """Summary returned by POST /index after rebuilding BM25 + ChromaDB indexes."""

    status: Literal["success"] = "success"
    chunks_indexed: int = Field(..., ge=0)
    bm25_documents: int = Field(..., ge=0)
    chroma_documents: int = Field(..., ge=0)
    chroma_persist_dir: str


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(..., min_length=1)
    user_role: str = Field(..., min_length=1)  # e.g., "hr", "engineering", "finance", "admin"
    top_k: int = Field(default=4, ge=1, le=20)


class Citation(BaseModel):
    """Structured citation pointing to a retrieved source chunk."""

    chunk_id: str
    source_file: str
    page_number: int | None = None
    score: float


class QueryResponse(BaseModel):
    """Generated answer and grounded source citations returned by POST /query."""

    answer: str
    citations: List[Citation]


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    processed_chunks_file: str
    chunks_stored: int = Field(..., ge=0)
    bm25_documents: int = Field(default=0, ge=0)
    chroma_documents: int = Field(default=0, ge=0)
