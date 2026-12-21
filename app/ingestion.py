"""PDF (PyMuPDF) and Markdown text extraction, cleaning, and sliding-window chunking."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable

import pymupdf

from app.schemas import DocumentChunk

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".markdown"})

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_BOUNDARY_PATTERNS: tuple[tuple[str, int], ...] = (
    ("\n\n", 0),
    ("\n", 0),
    (". ", 1),
    ("? ", 1),
    ("! ", 1),
    ("; ", 1),
    (" ", 0),
)


def clean_text(text: str) -> str:
    """Collapse excessive blank lines, strip trailing spaces, and normalize line endings."""
    normalized = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\xa0", " ")
        .replace("\x00", "")
    )
    lines = [line.rstrip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def parse_allowed_roles(raw_roles: str | list[str]) -> list[str]:
    """Parse a comma-separated role string or list into deduplicated lowercase roles."""
    if isinstance(raw_roles, str):
        tokens = [role.strip().lower() for role in raw_roles.split(",") if role.strip()]
    else:
        tokens = [str(role).strip().lower() for role in raw_roles if str(role).strip()]

    deduped = list(dict.fromkeys(tokens))
    if not deduped:
        raise ValueError("allowed_roles must contain at least one non-empty role (e.g., 'all' or 'engineering,admin').")
    return deduped


def extract_pdf_pages(raw_bytes: bytes, filename: str) -> list[tuple[int | None, str]]:
    """Extract cleaned text page-by-page from a PDF using PyMuPDF."""
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Unable to open PDF '{filename}': {exc}") from exc

    pages: list[tuple[int | None, str]] = []
    try:
        if doc.is_encrypted:
            raise ValueError(f"PDF '{filename}' is encrypted and cannot be parsed without decryption.")
        for page_num, page in enumerate(doc, start=1):
            cleaned = clean_text(page.get_text("text") or "")
            if cleaned:
                pages.append((page_num, cleaned))
    finally:
        doc.close()

    if not pages:
        raise ValueError(
            f"No extractable text found in PDF '{filename}'. Image-only PDFs require OCR."
        )
    return pages


def extract_markdown_pages(raw_bytes: bytes, filename: str) -> list[tuple[int | None, str]]:
    """Decode and clean Markdown file contents while stripping optional YAML frontmatter."""
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Markdown file '{filename}' is not valid UTF-8.") from exc

    normalized_newlines = decoded.replace("\r\n", "\n").replace("\r", "\n")
    frontmatter_match = _FRONTMATTER_RE.match(normalized_newlines)
    body = normalized_newlines[frontmatter_match.end() :] if frontmatter_match else normalized_newlines

    cleaned = clean_text(body)
    if not cleaned:
        raise ValueError(f"Markdown file '{filename}' contains no extractable text.")
    return [(None, cleaned)]


EXTRACTORS: dict[str, Callable[[bytes, str], list[tuple[int | None, str]]]] = {
    ".pdf": extract_pdf_pages,
    ".md": extract_markdown_pages,
    ".markdown": extract_markdown_pages,
}


def _find_split_end(text: str, start: int, hard_end: int) -> int:
    """Snap the window end backward to a natural sentence/line/word boundary when available."""
    min_cut = start + (hard_end - start) // 2
    for marker, keep_chars in _BOUNDARY_PATTERNS:
        pos = text.rfind(marker, min_cut, hard_end)
        if pos != -1:
            candidate = pos + keep_chars
            if candidate > start:
                return candidate
    return hard_end


def _snap_overlap_start(text: str, target_start: int, window_end: int, min_start: int) -> int:
    """Advance overlap start to the nearest word boundary without skipping past window_end."""
    if target_start <= min_start:
        return min_start
    pos = target_start
    # If landing inside a word, move forward past that partial token so overlap stays readable.
    if not text[pos - 1].isspace() and not text[pos].isspace():
        while pos < window_end and not text[pos].isspace():
            pos += 1
    while pos < window_end and text[pos].isspace():
        pos += 1
    if pos >= window_end:
        return max(min_start, target_start)
    return pos


def sliding_window_chunk(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text using a sliding character window with natural-boundary snapping."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        hard_end = min(start + chunk_size, total_len)
        end = _find_split_end(cleaned, start, hard_end) if hard_end < total_len else total_len

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)

        if end >= total_len:
            break

        raw_next_start = max(start + 1, end - chunk_overlap)
        start = _snap_overlap_start(cleaned, raw_next_start, end, min_start=start + 1)

    return chunks


def ingest_document(
    source_file: str,
    raw_bytes: bytes,
    department: str,
    allowed_roles: str | list[str],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    max_file_size_bytes: int = 25 * 1024 * 1024,
) -> list[DocumentChunk]:
    """Extract, clean, chunk, and attach RBAC metadata to a PDF or Markdown upload."""
    clean_filename = Path(source_file).name
    if not clean_filename:
        raise ValueError("Uploaded file must have a valid filename.")
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{clean_filename}' is empty.")
    if len(raw_bytes) > max_file_size_bytes:
        raise ValueError(
            f"Uploaded file '{clean_filename}' exceeds maximum allowed size ({max_file_size_bytes} bytes)."
        )

    clean_department = department.strip().lower()
    if not clean_department:
        raise ValueError("department must not be empty.")

    roles = parse_allowed_roles(allowed_roles)

    ext = Path(clean_filename).suffix.lower()
    extractor = EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported file extension '{ext}' for '{clean_filename}'. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    pages = extractor(raw_bytes, clean_filename)

    file_hash = hashlib.sha256(clean_filename.encode("utf-8")).hexdigest()[:8]
    slug = re.sub(r"[^a-z0-9]+", "-", Path(clean_filename).stem.lower()).strip("-")[:32] or "doc"

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for page_number, page_text in pages:
        for chunk_text in sliding_window_chunk(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{slug}-{file_hash}-chunk-{chunk_idx:04d}",
                    source_file=clean_filename,
                    page_number=page_number,
                    department=clean_department,
                    allowed_roles=roles,
                    text=chunk_text,
                )
            )
            chunk_idx += 1

    if not chunks:
        raise ValueError(f"No chunks were produced from '{clean_filename}'.")
    return chunks


def load_chunks_from_json(output_path: Path) -> list[DocumentChunk]:
    """Load persisted DocumentChunk entries from a local JSON file."""
    if not output_path.exists():
        return []
    raw_content = output_path.read_text(encoding="utf-8").strip()
    if not raw_content:
        return []
    data = json.loads(raw_content)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in '{output_path}'.")
    return [DocumentChunk.model_validate(item) for item in data]


def save_chunks_to_json(
    new_chunks: list[DocumentChunk],
    output_path: Path,
    replace_source_file: str | None = None,
) -> list[DocumentChunk]:
    """Upsert processed chunks by source_file and persist them to local JSON."""
    existing = load_chunks_from_json(output_path)
    if replace_source_file:
        existing = [chunk for chunk in existing if chunk.source_file != replace_source_file]

    combined = existing + new_chunks
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [chunk.model_dump(mode="json") for chunk in combined]
    output_path.write_text(json.dumps(serialized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return combined
