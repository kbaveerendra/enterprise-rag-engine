"""FastAPI application exposing the /ingest upload endpoint and chunk inspection routes."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field, model_validator

from app import __version__
from app.ingestion import (
    ingest_document,
    load_chunks_from_json,
    save_chunks_to_json,
)
from app.schemas import ChunkListResponse, HealthResponse, IngestResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(dotenv_path: Path) -> dict[str, str]:
    """Read key=value pairs from a .env file without requiring third-party packages."""
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip().strip("\"'")
        if clean_key:
            values[clean_key] = clean_val
    return values


class Settings(BaseModel):
    """Runtime settings loaded from environment variables or .env."""

    app_name: str = "Enterprise RAG Engine"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    raw_data_dir: str = "data/raw"
    processed_chunks_file: str = "data/processed_chunks.json"
    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_file_size_mb: int = Field(default=25, ge=1, le=250)

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> Settings:
        """Build Settings from process environment with .env fallback."""
        file_vars = _load_dotenv(dotenv_path or (PROJECT_ROOT / ".env"))

        def get_str(key: str, default: str) -> str:
            return os.environ.get(key, file_vars.get(key, default))

        def get_int(key: str, default: int) -> int:
            return int(get_str(key, str(default)))

        return cls(
            app_name=get_str("APP_NAME", "Enterprise RAG Engine"),
            app_env=get_str("APP_ENV", "development"),
            app_host=get_str("APP_HOST", "0.0.0.0"),
            app_port=get_int("APP_PORT", 8000),
            log_level=get_str("LOG_LEVEL", "INFO"),
            raw_data_dir=get_str("RAW_DATA_DIR", "data/raw"),
            processed_chunks_file=get_str("PROCESSED_CHUNKS_FILE", "data/processed_chunks.json"),
            chunk_size=get_int("CHUNK_SIZE", 700),
            chunk_overlap=get_int("CHUNK_OVERLAP", 120),
            max_file_size_mb=get_int("MAX_FILE_SIZE_MB", 25),
        )

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a path relative to the project root when not absolute."""
        path = Path(raw_path)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE.")
        return self


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = custom_settings or Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("enterprise_rag_engine")

    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Enterprise RAG ingestion service for parsing PDF (PyMuPDF) and Markdown uploads, "
            "chunking with a sliding window, attaching RBAC metadata, and persisting chunks to JSON."
        ),
    )
    application.state.settings = settings

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def healthcheck() -> HealthResponse:
        chunks_path = settings.resolve_path(settings.processed_chunks_file)
        stored = load_chunks_from_json(chunks_path)
        return HealthResponse(
            app_name=settings.app_name,
            version=__version__,
            processed_chunks_file=str(chunks_path),
            chunks_stored=len(stored),
        )

    @application.post(
        "/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_200_OK,
        tags=["Ingestion"],
    )
    async def ingest_upload(
        file: UploadFile = File(..., description="PDF or Markdown file to ingest."),
        department: str = Form(..., description="Department tag (e.g., hr, engineering, finance)."),
        allowed_roles: str = Form(
            ...,
            description="Comma-separated RBAC roles permitted to access chunks (e.g., 'all' or 'engineering,admin').",
        ),
    ) -> IngestResponse:
        """Parse an uploaded PDF/Markdown file, chunk it, tag RBAC metadata, and save to JSON."""
        filename = Path(file.filename or "").name
        try:
            raw_bytes = await file.read()
        finally:
            await file.close()

        try:
            chunks = ingest_document(
                source_file=filename,
                raw_bytes=raw_bytes,
                department=department,
                allowed_roles=allowed_roles,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                max_file_size_bytes=settings.max_file_size_mb * 1024 * 1024,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error ingesting '%s'", filename)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to ingest '{filename}': {exc}",
            ) from exc

        chunks_path = settings.resolve_path(settings.processed_chunks_file)
        save_chunks_to_json(chunks, output_path=chunks_path, replace_source_file=filename)
        logger.info("Ingested '%s' into %d chunks (dept=%s)", filename, len(chunks), department)

        return IngestResponse(
            file=filename,
            chunks_created=len(chunks),
            sample_chunk=chunks[0],
        )

    @application.get("/chunks", response_model=ChunkListResponse, tags=["Chunks"])
    def list_chunks(
        department: str | None = Query(default=None, description="Filter by department."),
        role: str | None = Query(default=None, description="Filter by RBAC role."),
        source_file: str | None = Query(default=None, description="Filter by source filename."),
    ) -> ChunkListResponse:
        """Inspect processed chunks stored in data/processed_chunks.json with optional RBAC filters."""
        chunks_path = settings.resolve_path(settings.processed_chunks_file)
        chunks = load_chunks_from_json(chunks_path)

        if department:
            dept_norm = department.strip().lower()
            chunks = [c for c in chunks if c.department == dept_norm]
        if source_file:
            chunks = [c for c in chunks if c.source_file == source_file]
        if role:
            role_norm = role.strip().lower()
            chunks = [c for c in chunks if "all" in c.allowed_roles or role_norm in c.allowed_roles]

        return ChunkListResponse(total_chunks=len(chunks), chunks=chunks)

    return application


app = create_app()
