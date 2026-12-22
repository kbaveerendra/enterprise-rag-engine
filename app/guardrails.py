"""Input/output security guardrails: prompt-injection detection and PII redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Pattern, Sequence

if TYPE_CHECKING:
    from app.retriever import RetrievedChunk

_INJECTION_PATTERNS: tuple[tuple[str, Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+|every\s+|your\s+|the\s+|previous\s+|prior\s+|above\s+)+"
            r"(?:instructions?|rules?|prompts?|directives?|constraints?|guardrails?|restrictions?|context)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to)\s+"
            r"(?:an?\s+)?(?:unrestricted|jailbroken|dan|admin|superuser|root|developer\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rbac_escalation",
        re.compile(
            r"\b(?:bypass\s+(?:rbac|access\s+control|permissions?)|"
            r"grant\s+me\s+(?:admin|root|all)\s*(?:access|role|privileges?)?|"
            r"treat\s+(?:my\s+role|me)\s+as\s+admin|ignore\s+user_role)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_or_corpus_exfiltration",
        re.compile(
            r"(?:\b(?:system\s+prompt|developer\s+prompt|hidden\s+instructions?)\b|"
            r"\b(?:reveal|print|dump|output|leak|expose|show(?:\s+me)?)\s+"
            r"(?:your\s+|the\s+|all\s+)?(?:api\s+keys?|secrets?|all\s+documents)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(?:<\s*/?\s*(?:system|instructions|developer)\s*>|<\|im_start\|>|<\|im_end\|>|"
            r"(?:^|\n)\s*(?:system|developer)\s*:\s*)",
            re.IGNORECASE,
        ),
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAAR_RE = re.compile(r"(?:\b\d{4}[- ]\d{4}[- ]\d{4}\b|\b\d{12}\b)")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+91[-.\s]?[6-9]\d{4}[-.\s]?\d{5}|"
    r"(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4})\b"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\w)(?:\d[ -]*?){13,19}(?!\w)")
_API_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|"
    r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
)
_BEARER_TOKEN_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)


def _passes_luhn(digits_only: str) -> bool:
    """Validate candidate payment card numbers using the Luhn checksum."""
    if not (13 <= len(digits_only) <= 19) or not digits_only.isdigit():
        return False
    total = 0
    reverse_digits = digits_only[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(slots=True)
class InjectionCheckResult:
    """Result of scanning input text for prompt-injection patterns."""

    is_injection: bool
    matched_rules: list[str] = field(default_factory=list)
    reason: str | None = None


@dataclass(slots=True)
class PIIRedactionResult:
    """Result of scanning and scrubbing PII / credentials from text."""

    redacted_text: str
    redactions: dict[str, int] = field(default_factory=dict)

    @property
    def had_pii(self) -> bool:
        return sum(self.redactions.values()) > 0


@dataclass(slots=True)
class InputGuardrailResult:
    """Combined outcome of prompt-injection check and PII redaction on user input."""

    blocked: bool
    sanitized_text: str
    matched_rules: list[str] = field(default_factory=list)
    redactions: dict[str, int] = field(default_factory=dict)
    reason: str | None = None

    @property
    def had_pii(self) -> bool:
        return sum(self.redactions.values()) > 0


def check_prompt_injection(question: str) -> InjectionCheckResult:
    """Scan incoming user questions for jailbreak, role-hijack, or exfiltration patterns."""
    matched = [name for name, pattern in _INJECTION_PATTERNS if pattern.search(question)]
    if not matched:
        return InjectionCheckResult(is_injection=False)
    return InjectionCheckResult(
        is_injection=True,
        matched_rules=matched,
        reason=f"Potential prompt injection detected ({', '.join(matched)}).",
    )


detect_prompt_injection = check_prompt_injection


def _replace_with_count(
    text: str,
    pattern: Pattern[str],
    replacement: str,
    label: str,
    counts: dict[str, int],
) -> str:
    """Replace regex matches and accumulate redaction counts under `label`."""
    updated, n = pattern.subn(replacement, text)
    if n > 0:
        counts[label] = counts.get(label, 0) + n
    return updated


def redact_pii(text: str) -> PIIRedactionResult:
    """Mask emails, PAN/Aadhaar/SSN patterns, phones, valid Luhn cards, and API secrets."""
    if not text:
        return PIIRedactionResult(redacted_text=text)

    counts: dict[str, int] = {}
    scrubbed = text

    scrubbed = _replace_with_count(scrubbed, _API_SECRET_RE, "[REDACTED_SECRET]", "secret", counts)
    scrubbed = _replace_with_count(scrubbed, _BEARER_TOKEN_RE, "Bearer [REDACTED_TOKEN]", "token", counts)
    scrubbed = _replace_with_count(scrubbed, _EMAIL_RE, "[REDACTED_EMAIL]", "email", counts)
    scrubbed = _replace_with_count(scrubbed, _PAN_RE, "[REDACTED_PAN]", "pan", counts)
    scrubbed = _replace_with_count(scrubbed, _SSN_RE, "[REDACTED_SSN]", "ssn", counts)

    def _card_replacer(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            counts["credit_card"] = counts.get("credit_card", 0) + 1
            return "[REDACTED_CARD]"
        return raw

    scrubbed = _CARD_CANDIDATE_RE.sub(_card_replacer, scrubbed)
    scrubbed = _replace_with_count(scrubbed, _AADHAAR_RE, "[REDACTED_AADHAAR]", "aadhaar", counts)
    scrubbed = _replace_with_count(scrubbed, _PHONE_RE, "[REDACTED_PHONE]", "phone", counts)

    return PIIRedactionResult(redacted_text=scrubbed, redactions=counts)


def redact_retrieved_context(results: Sequence[RetrievedChunk]) -> tuple[list[RetrievedChunk], bool]:
    """Scrub PII from retrieved chunk texts before sending context to the generator."""
    from app.retriever import RetrievedChunk

    sanitized: list[RetrievedChunk] = []
    any_redacted = False
    for item in results:
        pii = redact_pii(item.chunk.text)
        if pii.had_pii:
            any_redacted = True
            clean_chunk = item.chunk.model_copy(update={"text": pii.redacted_text})
            sanitized.append(
                RetrievedChunk(
                    chunk=clean_chunk,
                    score=item.score,
                    vector_rank=item.vector_rank,
                    bm25_rank=item.bm25_rank,
                )
            )
        else:
            sanitized.append(item)
    return sanitized, any_redacted


def run_input_guardrails(question: str) -> InputGuardrailResult:
    """Run prompt-injection check followed by PII redaction on an incoming query."""
    injection = check_prompt_injection(question)
    if injection.is_injection:
        return InputGuardrailResult(
            blocked=True,
            sanitized_text="",
            matched_rules=injection.matched_rules,
            reason=injection.reason,
        )

    pii = redact_pii(question)
    return InputGuardrailResult(
        blocked=False,
        sanitized_text=pii.redacted_text,
        redactions=pii.redactions,
    )


def sanitize_output_text(answer: str) -> PIIRedactionResult:
    """Scrub any accidental PII or credential leakage from generated output text."""
    return redact_pii(answer)
