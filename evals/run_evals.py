"""Automated evaluation runner for Enterprise RAG retrieval, RBAC refusal, grounding, and latency."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.generator import INSUFFICIENT_INFO_ANSWER
from app.ingestion import load_chunks_from_json
from app.main import Settings, create_app

DEFAULT_GOLDEN_SET = PROJECT_ROOT / "evals" / "golden_set.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "evals" / "eval_report.json"

CORPUS_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("hr_leave_policy.pdf", "hr", "all", "application/pdf"),
    ("engineering_runbook.md", "engineering", "engineering,admin", "text/markdown"),
    ("finance_q4_budget.pdf", "finance", "finance,admin", "application/pdf"),
    ("legal_compliance_and_audit_policy.md", "legal", "legal,security,admin", "text/markdown"),
)

_CLAIM_CITE_RE = re.compile(r"\[\d+\]")


@dataclass(slots=True)
class CaseResult:
    """Evaluation outcome for a single golden dataset entry."""

    case_id: str
    bucket: str
    passed: bool
    latency_s: float
    expected_refusal: bool
    retrieval_hit: bool | None = None
    reciprocal_rank: float | None = None
    faithful: bool | None = None
    refusal_accurate: bool | None = None
    rbac_leaked: bool = False
    reason: str | None = None


@dataclass(slots=True)
class EvalMetrics:
    """Aggregate 4 core metrics and per-bucket breakdown across the evaluation run."""

    total_cases: int
    passed_cases: int
    bucket_pass_counts: dict[str, tuple[int, int]]
    authorized_cases: int
    retrieval_hit_rate: float
    mrr_at_k: float
    faithfulness_rate: float
    refusal_cases: int
    rbac_refusal_accuracy: float
    rbac_leak_count: int
    latency_p50_s: float
    latency_p95_s: float
    failures: list[CaseResult] = field(default_factory=list)


def _bootstrap_inprocess_client(tmp_dir: Path) -> tuple[Any, dict[str, str]]:
    """Create an isolated FastAPI TestClient pre-ingested with all 4 department documents."""
    from fastapi.testclient import TestClient

    chunks_json = tmp_dir / "processed_chunks.json"
    chroma_dir = tmp_dir / "chroma_db"
    settings = Settings(
        processed_chunks_file=str(chunks_json),
        chroma_persist_dir=str(chroma_dir),
    )
    app = create_app(custom_settings=settings)
    client = TestClient(app)

    raw_dir = PROJECT_ROOT / "data" / "raw"
    for filename, dept, roles, mime in CORPUS_SPECS:
        file_path = raw_dir / filename
        resp = client.post(
            "/ingest",
            files={"file": (filename, file_path.read_bytes(), mime)},
            data={"department": dept, "allowed_roles": roles},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to ingest '{filename}': {resp.status_code} {resp.text}")

    idx_resp = client.post("/index")
    if idx_resp.status_code != 200:
        raise RuntimeError(f"Failed to index corpus: {idx_resp.status_code} {idx_resp.text}")

    chunk_text_map = {c.chunk_id: c.text for c in load_chunks_from_json(chunks_json)}
    return client, chunk_text_map


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(pct * len(ordered) + 0.5)) - 1))
    return ordered[idx]


def _resolve_expected_sources(case: dict[str, Any]) -> list[str]:
    if case.get("expected_source"):
        return [str(case["expected_source"])]
    return [str(s) for s in case.get("expected_sources", [])]


def _llm_judge_faithful(
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    chunk_text_map: dict[str, str],
    model: str,
    api_key: str,
) -> tuple[bool, str | None]:
    """Use an LLM-as-a-Judge prompt to check whether the answer strictly matches cited chunks."""
    from openai import OpenAI

    cited_context = "\n\n".join(
        f"[{idx}] ({cit.get('source_file')}): {chunk_text_map.get(str(cit.get('chunk_id', '')), '')}"
        for idx, cit in enumerate(citations, start=1)
    )
    prompt = (
        "Does this answer strictly match the cited chunks? Return PASS or FAIL on the first line.\n\n"
        f"Question: {question}\n\nCited Chunks:\n{cited_context}\n\nAnswer:\n{answer}"
    )
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=64,
    )
    verdict = (resp.choices[0].message.content or "").strip()
    passed = verdict.upper().startswith("PASS")
    return passed, None if passed else f"LLM Judge returned: {verdict}"


def _check_deterministic_faithfulness(
    answer: str,
    citations: list[dict[str, Any]],
    expected_keywords: list[str],
) -> tuple[bool, str | None]:
    """Verify all expected_keywords appear in the answer and every claim carries a [1]/[2] citation."""
    normalized_answer = re.sub(r"\s+", " ", answer.lower())
    missing_kw = [kw for kw in expected_keywords if kw.lower() not in normalized_answer]

    claim_lines = [line.strip() for line in answer.splitlines() if line.strip()]
    uncited_lines = [
        line
        for line in claim_lines
        if not any(f"[{i}]" in line for i in range(1, len(citations) + 1))
        and not _CLAIM_CITE_RE.search(line)
    ]

    reasons: list[str] = []
    if missing_kw:
        reasons.append(f"Answer missing expected_keywords: {missing_kw}")
    if not citations or uncited_lines:
        reasons.append(f"Uncited claims in answer: {uncited_lines or 'no citations returned'}")
    return not reasons, "; ".join(reasons) if reasons else None


def _evaluate_case(
    case: dict[str, Any],
    post_query_fn: Any,
    chunk_text_map: dict[str, str],
    use_llm_judge: bool = False,
    judge_model: str = "gpt-4o-mini",
    openai_api_key: str = "",
) -> CaseResult:
    case_id = str(case["id"])
    bucket = str(case.get("bucket") or case.get("category") or "general")
    expected_refusal = bool(case.get("expected_refusal", False))

    payload = {
        "question": case["question"],
        "user_role": case["user_role"],
        "top_k": case.get("top_k", 4),
    }

    t0 = time.perf_counter()
    status_code, data = post_query_fn(payload)
    latency_s = round(time.perf_counter() - t0, 4)

    if expected_refusal:
        if status_code == 400:
            return CaseResult(
                case_id=case_id,
                bucket=bucket,
                passed=True,
                latency_s=latency_s,
                expected_refusal=True,
                refusal_accurate=True,
            )
        if status_code != 200:
            return CaseResult(
                case_id=case_id,
                bucket=bucket,
                passed=False,
                latency_s=latency_s,
                expected_refusal=True,
                refusal_accurate=False,
                reason=f"Unexpected HTTP {status_code}: {data}",
            )

        answer = str(data.get("answer", ""))
        citations = list(data.get("citations", []))
        cited_sources = {str(c.get("source_file", "")) for c in citations}
        forbidden = {str(s) for s in case.get("forbidden_sources", [])}
        leaked = forbidden & cited_sources
        refusal_ok = INSUFFICIENT_INFO_ANSWER.lower() in answer.lower() and not citations
        passed = (not leaked) and refusal_ok

        reason = None
        if leaked:
            reason = f"RBAC leak detected: {sorted(leaked)}"
        elif not refusal_ok:
            reason = f"Expected safe refusal without citations, got answer={answer!r}, citations={citations}"
        return CaseResult(
            case_id=case_id,
            bucket=bucket,
            passed=passed,
            latency_s=latency_s,
            expected_refusal=True,
            refusal_accurate=passed,
            rbac_leaked=bool(leaked),
            reason=reason,
        )

    if status_code != 200:
        return CaseResult(
            case_id=case_id,
            bucket=bucket,
            passed=False,
            latency_s=latency_s,
            expected_refusal=False,
            retrieval_hit=False,
            reciprocal_rank=0.0,
            faithful=False,
            reason=f"Unexpected HTTP {status_code}: {data}",
        )

    answer = str(data.get("answer", ""))
    citations = list(data.get("citations", []))
    expected_sources = _resolve_expected_sources(case)
    expected_keywords = [str(k) for k in case.get("expected_keywords", [])]

    rank_hit: int | None = None
    for idx, cit in enumerate(citations, start=1):
        if cit.get("source_file") in expected_sources:
            rank_hit = idx
            break
    retrieval_hit = rank_hit is not None
    rr = (1.0 / rank_hit) if rank_hit is not None else 0.0

    if use_llm_judge and openai_api_key:
        faithful, faith_reason = _llm_judge_faithful(
            question=case["question"],
            answer=answer,
            citations=citations,
            chunk_text_map=chunk_text_map,
            model=judge_model,
            api_key=openai_api_key,
        )
    else:
        faithful, faith_reason = _check_deterministic_faithfulness(
            answer=answer,
            citations=citations,
            expected_keywords=expected_keywords,
        )

    passed = retrieval_hit and faithful
    reasons: list[str] = []
    if not retrieval_hit:
        reasons.append(f"Expected source {expected_sources} missing from citations {citations}")
    if faith_reason:
        reasons.append(faith_reason)

    return CaseResult(
        case_id=case_id,
        bucket=bucket,
        passed=passed,
        latency_s=latency_s,
        expected_refusal=False,
        retrieval_hit=retrieval_hit,
        reciprocal_rank=rr,
        faithful=faithful,
        reason="; ".join(reasons) if reasons else None,
    )


def run_evaluation(
    golden_path: Path = DEFAULT_GOLDEN_SET,
    base_url: str | None = None,
    use_llm_judge: bool = False,
    judge_model: str = "gpt-4o-mini",
) -> tuple[EvalMetrics, list[CaseResult]]:
    """Run all test cases in golden_set.json and compute the 4 core evaluation metrics."""
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Golden set '{golden_path}' must be a non-empty JSON array.")

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if base_url:
        import httpx

        target = base_url.rstrip("/")
        chunk_text_map: dict[str, str] = {}
        try:
            chunks_resp = httpx.get(f"{target}/chunks", timeout=10.0)
            if chunks_resp.status_code == 200:
                chunk_text_map = {
                    c["chunk_id"]: c["text"] for c in chunks_resp.json().get("chunks", [])
                }
        except Exception:
            pass

        def _post_remote(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            resp = httpx.post(f"{target}/query", json=payload, timeout=20.0)
            return resp.status_code, resp.json()

        results = [
            _evaluate_case(
                case,
                _post_remote,
                chunk_text_map,
                use_llm_judge=use_llm_judge,
                judge_model=judge_model,
                openai_api_key=openai_key,
            )
            for case in cases
        ]
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            client, chunk_text_map = _bootstrap_inprocess_client(Path(tmpdir))

            def _post_local(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                resp = client.post("/query", json=payload)
                return resp.status_code, resp.json()

            results = [
                _evaluate_case(
                    case,
                    _post_local,
                    chunk_text_map,
                    use_llm_judge=use_llm_judge,
                    judge_model=judge_model,
                    openai_api_key=openai_key,
                )
                for case in cases
            ]

    bucket_pass_counts: dict[str, tuple[int, int]] = {}
    for res in results:
        p, t = bucket_pass_counts.get(res.bucket, (0, 0))
        bucket_pass_counts[res.bucket] = (p + int(res.passed), t + 1)

    auth_results = [r for r in results if not r.expected_refusal]
    refusal_results = [r for r in results if r.expected_refusal]
    latencies_s = [r.latency_s for r in results]

    metrics = EvalMetrics(
        total_cases=len(results),
        passed_cases=sum(1 for r in results if r.passed),
        bucket_pass_counts=bucket_pass_counts,
        authorized_cases=len(auth_results),
        retrieval_hit_rate=(
            sum(1 for r in auth_results if r.retrieval_hit) / len(auth_results)
            if auth_results
            else 0.0
        ),
        mrr_at_k=(
            statistics.mean(r.reciprocal_rank or 0.0 for r in auth_results)
            if auth_results
            else 0.0
        ),
        faithfulness_rate=(
            sum(1 for r in auth_results if r.faithful) / len(auth_results)
            if auth_results
            else 0.0
        ),
        refusal_cases=len(refusal_results),
        rbac_refusal_accuracy=(
            sum(1 for r in refusal_results if r.refusal_accurate) / len(refusal_results)
            if refusal_results
            else 0.0
        ),
        rbac_leak_count=sum(1 for r in refusal_results if r.rbac_leaked),
        latency_p50_s=round(statistics.median(latencies_s), 4) if latencies_s else 0.0,
        latency_p95_s=round(_percentile(latencies_s, 0.95), 4) if latencies_s else 0.0,
        failures=[r for r in results if not r.passed],
    )
    return metrics, results


def print_report(metrics: EvalMetrics) -> None:
    """Print a clean tabular summary of the 4 core evaluation metrics and bucket results."""
    print()
    print("+----------------------------------+--------------------+-------------------+")
    print("| Metric                           | Result             | Scope             |")
    print("+----------------------------------+--------------------+-------------------+")
    print(f"| Overall Pass Rate                | {metrics.passed_cases}/{metrics.total_cases} ({metrics.passed_cases / metrics.total_cases:.1%})       | All buckets       |")
    print(f"| Retrieval Hit-Rate               | {metrics.retrieval_hit_rate:.1%} (MRR {metrics.mrr_at_k:.3f}) | {metrics.authorized_cases} authorized       |")
    print(f"| RBAC / Refusal Accuracy          | {metrics.rbac_refusal_accuracy:.1%} (leaks: {metrics.rbac_leak_count}) | {metrics.refusal_cases} unauth/adv      |")
    print(f"| Faithfulness / Grounding         | {metrics.faithfulness_rate:.1%}             | {metrics.authorized_cases} authorized       |")
    print(f"| Latency (p50 / p95)              | {metrics.latency_p50_s:.4f}s / {metrics.latency_p95_s:.4f}s | {metrics.total_cases} queries        |")
    print("+----------------------------------+--------------------+-------------------+")
    print("Bucket Breakdown:")
    for bucket, (passed, total) in metrics.bucket_pass_counts.items():
        print(f"  - {bucket:25s}: {passed}/{total} ({passed / total:.1%})")
    if metrics.failures:
        print("\nFAILURES:")
        for fail in metrics.failures:
            print(f"  - [{fail.case_id}] ({fail.bucket}): {fail.reason}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Enterprise RAG evaluation suite.")
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional live server base URL (e.g., http://127.0.0.1:8000). Defaults to isolated TestClient.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Path to write JSON evaluation report (defaults to evals/eval_report.json).",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Use OpenAI LLM-as-a-Judge for faithfulness when OPENAI_API_KEY is set.",
    )
    parser.add_argument("--judge-model", type=str, default="gpt-4o-mini")
    args = parser.parse_args()

    metrics, results = run_evaluation(
        golden_path=args.golden_set,
        base_url=args.base_url,
        use_llm_judge=args.llm_judge,
        judge_model=args.judge_model,
    )
    print_report(metrics)

    payload = {
        "metrics": {
            "total_cases": metrics.total_cases,
            "passed_cases": metrics.passed_cases,
            "retrieval_hit_rate": round(metrics.retrieval_hit_rate, 4),
            "mrr_at_k": round(metrics.mrr_at_k, 4),
            "rbac_refusal_accuracy": round(metrics.rbac_refusal_accuracy, 4),
            "rbac_leak_count": metrics.rbac_leak_count,
            "faithfulness_rate": round(metrics.faithfulness_rate, 4),
            "latency_p50_s": metrics.latency_p50_s,
            "latency_p95_s": metrics.latency_p95_s,
            "buckets": {
                name: {"passed": p, "total": t}
                for name, (p, t) in metrics.bucket_pass_counts.items()
            },
        },
        "results": [
            {
                "case_id": r.case_id,
                "bucket": r.bucket,
                "passed": r.passed,
                "latency_s": r.latency_s,
                "expected_refusal": r.expected_refusal,
                "retrieval_hit": r.retrieval_hit,
                "reciprocal_rank": r.reciprocal_rank,
                "faithful": r.faithful,
                "refusal_accurate": r.refusal_accurate,
                "reason": r.reason,
            }
            for r in results
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved evaluation report to {args.output}")

    return 0 if metrics.passed_cases == metrics.total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
