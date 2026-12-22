"""Prompt construction and grounded answer generation with numbered [1], [2] inline citations."""

from __future__ import annotations

import logging
import re
from typing import Sequence

from app.retriever import RetrievedChunk, tokenize
from app.schemas import Citation, DocumentChunk, QueryResponse

logger = logging.getLogger(__name__)

INSUFFICIENT_INFO_ANSWER = "I do not have enough authorized information to answer this."

STRICT_CITATION_SYSTEM_PROMPT = (
    "Answer ONLY using the provided context. "
    "Cite every claim inline using [1], [2], etc. "
    "If the context does not contain the answer, say "
    "'I do not have enough authorized information to answer this.'"
)


def format_source_label(chunk: DocumentChunk) -> str:
    """Format source location label as `(source_file, p.X)` or `(source_file)`."""
    if chunk.page_number is not None:
        return f"({chunk.source_file}, p.{chunk.page_number})"
    return f"({chunk.source_file})"


def format_context_block(results: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block: `[1] (file, p.X): ...`."""
    blocks = [
        f"[{idx}] {format_source_label(item.chunk)}: {item.chunk.text}"
        for idx, item in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


def build_rag_messages(question: str, results: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
    """Build chat messages containing the strict system prompt and numbered context block."""
    context_block = format_context_block(results)
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {question.strip()}"
    return [
        {"role": "system", "content": STRICT_CITATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _extractive_fallback_answer(
    question: str,
    results: Sequence[RetrievedChunk],
) -> str:
    """Build a strictly cited [1], [2] extractive summary when no LLM API key is configured."""
    q_terms = set(tokenize(question))
    lines: list[str] = []

    for idx, item in enumerate(results, start=1):
        # Join soft-wrapped PDF lines while preserving paragraph, bullet, and numbered-list boundaries.
        unwrapped = re.sub(r"\n(?![-*#|]|\d+\.\s|\n)", " ", item.chunk.text)
        raw_parts = [
            re.sub(r"^[-*]\s+", "", part.strip())
            for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`*#])|\n+", unwrapped)
            if len(part.strip()) >= 12
        ]
        if not raw_parts:
            snippet = re.sub(r"\s+", " ", unwrapped).strip()[:500]
            lines.append(f"- {snippet} [{idx}]")
            continue

        # Score parts while preserving relative document order when selecting top matches.
        scored = [
            (pos, len(q_terms & set(tokenize(part))), part)
            for pos, part in enumerate(raw_parts)
        ]
        scored.sort(key=lambda entry: (-entry[1], entry[0]))
        positive_matches = [entry for entry in scored if entry[1] > 0]
        selected = sorted(
            positive_matches[:3] if positive_matches else scored[:1],
            key=lambda entry: entry[0],
        )
        excerpt = re.sub(r"\s+", " ", " ".join(entry[2] for entry in selected)).strip()
        if len(excerpt) > 650:
            excerpt = excerpt[:647].rstrip() + "..."
        lines.append(f"- {excerpt} [{idx}]")

    return "\n".join(lines)


class AnswerGenerator:
    """Generates strictly cited answers via an OpenAI-compatible LLM or extractive fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 600,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        self.base_url = (base_url or "").strip() or None
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(
        self,
        question: str,
        user_role: str,
        results: Sequence[RetrievedChunk],
    ) -> QueryResponse:
        """Produce a grounded QueryResponse with structured Citation objects."""
        if not results:
            return QueryResponse(
                answer=INSUFFICIENT_INFO_ANSWER,
                citations=[],
            )

        citations = [
            Citation(
                chunk_id=item.chunk.chunk_id,
                source_file=item.chunk.source_file,
                page_number=item.chunk.page_number,
                score=item.score,
            )
            for item in results
        ]

        if not self.api_key:
            return QueryResponse(
                answer=_extractive_fallback_answer(question, results),
                citations=citations,
            )

        try:
            from openai import OpenAI

            client_kwargs: dict[str, str] = {"api_key": self.api_key}
            if self.base_url:
                client_kwargs["base_url"] = self.base_url
            client = OpenAI(**client_kwargs)
            messages = build_rag_messages(question, results)
            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = (completion.choices[0].message.content or "").strip()
            if not content:
                content = _extractive_fallback_answer(question, results)
            if INSUFFICIENT_INFO_ANSWER.lower() in content.lower():
                return QueryResponse(answer=INSUFFICIENT_INFO_ANSWER, citations=[])
            return QueryResponse(answer=content, citations=citations)
        except Exception as exc:
            logger.warning("LLM generation failed (%s); falling back to extractive citations.", exc)
            return QueryResponse(
                answer=_extractive_fallback_answer(question, results),
                citations=citations,
            )
