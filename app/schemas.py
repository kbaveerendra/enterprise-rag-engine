"""Pydantic schemas for ingested document chunks and API responses."""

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


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    processed_chunks_file: str
    chunks_stored: int = Field(..., ge=0)
