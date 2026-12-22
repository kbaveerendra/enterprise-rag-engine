"""FastAPI application exposing ingestion, hybrid indexing, and RBAC RAG query endpoints."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile, status
from pydantic import BaseModel, Field, model_validator

from app import __version__
from app.generator import AnswerGenerator
from app.guardrails import (
    check_prompt_injection,
    redact_pii,
    redact_retrieved_context,
    sanitize_output_text,
)
from app.ingestion import (
    ingest_document,
    load_chunks_from_json,
    save_chunks_to_json,
)
from app.retriever import HybridRetriever, create_embedding_function
from app.schemas import (
    ChunkListResponse,
    HealthResponse,
    IndexResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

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
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "enterprise_chunks"

    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_file_size_mb: int = Field(default=25, ge=1, le=250)

    embedding_provider: str = "default"
    embedding_model: str = "text-embedding-3-small"
    rrf_candidate_k: int = Field(default=10, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=500)

    openai_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = "gpt-4o-mini"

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
            chroma_persist_dir=get_str("CHROMA_PERSIST_DIR", "data/chroma_db"),
            chroma_collection_name=get_str("CHROMA_COLLECTION_NAME", "enterprise_chunks"),
            chunk_size=get_int("CHUNK_SIZE", 700),
            chunk_overlap=get_int("CHUNK_OVERLAP", 120),
            max_file_size_mb=get_int("MAX_FILE_SIZE_MB", 25),
            embedding_provider=get_str("EMBEDDING_PROVIDER", "default"),
            embedding_model=get_str("EMBEDDING_MODEL", "text-embedding-3-small"),
            rrf_candidate_k=get_int("RRF_CANDIDATE_K", 10),
            rrf_k=get_int("RRF_K", 60),
            openai_api_key=get_str("OPENAI_API_KEY", ""),
            llm_base_url=get_str("LLM_BASE_URL", ""),
            llm_model=get_str("LLM_MODEL", "gpt-4o-mini"),
        )

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a path relative to the project root when not absolute."""
        path = Path(raw_path)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @model_validator(mode="after")
    def validate_settings(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE.")
        return self


def create_app(
    custom_settings: Settings | None = None,
    custom_retriever: HybridRetriever | None = None,
    custom_generator: AnswerGenerator | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = custom_settings or Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("enterprise_rag_engine")

    chunks_path = settings.resolve_path(settings.processed_chunks_file)
    chroma_path = settings.resolve_path(settings.chroma_persist_dir)

    retriever = custom_retriever or HybridRetriever(
        chroma_persist_dir=chroma_path,
        chunks_json_path=chunks_path,
        collection_name=settings.chroma_collection_name,
        embedding_function=create_embedding_function(
            provider=settings.embedding_provider,
            openai_api_key=settings.openai_api_key or None,
            embedding_model=settings.embedding_model,
        ),
        candidate_k=settings.rrf_candidate_k,
        rrf_k=settings.rrf_k,
    )
    generator = custom_generator or AnswerGenerator(
        api_key=settings.openai_api_key or None,
        base_url=settings.llm_base_url or None,
        model=settings.llm_model,
    )

    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Enterprise RAG engine featuring PDF/Markdown ingestion, BM25 + ChromaDB hybrid retrieval, "
            "role-based access control (RBAC), and strictly cited answer generation."
        ),
    )
    application.state.settings = settings
    application.state.retriever = retriever
    application.state.generator = generator

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def healthcheck() -> HealthResponse:
        stored = load_chunks_from_json(chunks_path)
        bm25_count, chroma_count = retriever.stats()
        return HealthResponse(
            app_name=settings.app_name,
            version=__version__,
            processed_chunks_file=str(chunks_path),
            chunks_stored=len(stored),
            bm25_documents=bm25_count,
            chroma_documents=chroma_count,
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

        save_chunks_to_json(chunks, output_path=chunks_path, replace_source_file=filename)
        logger.info("Ingested '%s' into %d chunks (dept=%s)", filename, len(chunks), department)

        return IngestResponse(
            file=filename,
            chunks_created=len(chunks),
            sample_chunk=chunks[0],
        )

    @application.get("/chunks", response_model=ChunkListResponse, tags=["Ingestion"])
    def list_chunks(
        department: str | None = Query(default=None, description="Filter by department."),
        role: str | None = Query(default=None, description="Filter by RBAC role."),
        source_file: str | None = Query(default=None, description="Filter by source filename."),
    ) -> ChunkListResponse:
        """Inspect processed chunks stored in data/processed_chunks.json with optional RBAC filters."""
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

    @application.post(
        "/index",
        response_model=IndexResponse,
        status_code=status.HTTP_200_OK,
        tags=["Retrieval"],
    )
    def build_indexes() -> IndexResponse:
        """Load processed chunks from JSON and build BM25 + ChromaDB vector indexes."""
        try:
            bm25_count, chroma_count = retriever.index_from_json()
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return IndexResponse(
            chunks_indexed=bm25_count,
            bm25_documents=bm25_count,
            chroma_documents=chroma_count,
            chroma_persist_dir=str(chroma_path),
        )

    @application.post(
        "/query",
        response_model=QueryResponse,
        status_code=status.HTTP_200_OK,
        tags=["Retrieval"],
    )
    def query_rag(request: QueryRequest, response: Response) -> QueryResponse:
        """Run security guardrails, RBAC-filtered hybrid retrieval, and cited generation."""
        injection = check_prompt_injection(request.question)
        if injection.is_injection:
            logger.warning(
                "Blocked query for role='%s': %s",
                request.user_role,
                injection.reason,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Query blocked by security guardrails: {injection.reason}",
            )

        pii_check = redact_pii(request.question)
        sanitized_question = pii_check.redacted_text
        if pii_check.had_pii:
            logger.info("Redacted input PII categories: %s", pii_check.redactions)

        bm25_count, chroma_count = retriever.stats()
        if bm25_count == 0 and chroma_count == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Retrieval indexes are empty. Call POST /index after ingesting documents.",
            )

        try:
            retrieved = retriever.search(
                question=sanitized_question,
                user_role=request.user_role,
                top_k=request.top_k,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        safe_retrieved, context_had_pii = redact_retrieved_context(retrieved)
        generated = generator.generate(
            question=sanitized_question,
            user_role=request.user_role,
            results=safe_retrieved,
        )
        output_check = sanitize_output_text(generated.answer)
        if pii_check.had_pii or context_had_pii or output_check.had_pii:
            response.headers["X-PII-Redacted"] = "true"

        return QueryResponse(
            answer=output_check.redacted_text,
            citations=generated.citations,
        )

    return application


app = create_app()
