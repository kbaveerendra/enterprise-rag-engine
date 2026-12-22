# Enterprise RAG Engine

RBAC-enforced enterprise RAG engine combining **BM25 + ChromaDB (`all-MiniLM-L6-v2`) hybrid retrieval with RRF**, deterministic prompt-injection & PII guardrails, strictly cited FastAPI answers, and a **Streamlit** demo UI.

- **Streamlit Demo UI:** `http://localhost:8501` *(Streamlit Community Cloud: `https://your-app.streamlit.app`)*
- **FastAPI Swagger Docs:** `http://localhost:8000/docs` *(Render API: `https://your-app.onrender.com/docs`)*
- **Health Check:** `http://localhost:8000/health`
- **Demo Walkthrough (GIF / Loom):** *Coming soon — walkthrough clip & UI capture slot (`docs/demo.gif`)*

## Architecture Flow

```text
Docs (PDF / MD) ─▶ Ingestion & Sliding-Window Chunking + RBAC Metadata ─▶ data/processed_chunks.json
                                                                                 │
User Query + Role ─▶ Regex Guardrails (Injection Block + PII Mask)               ▼
                          │                                              BM25Okapi + ChromaDB
                          └───────▶ Pre-Filtered RBAC Hybrid Search (RRF 1/(60+rank)) ───────┘
                                                      │
                                                      ▼
                              Output PII Scrub + Grounded LLM ([1], [2] Citations)
```

```mermaid
flowchart LR
    Docs["Docs<br/>(PDF / MD)"] -->|"POST /ingest"| Chunk["Chunking + RBAC Metadata<br/>(PyMuPDF + Sliding Window)"]
    Chunk --> Store["processed_chunks.json"]
    Store -->|"Startup / POST /index"| Index["BM25 + Vector Indexes<br/>(BM25Okapi + ChromaDB)"]
    Query["User Query + Role"] -->|"POST /query"| GuardIn["Guardrails<br/>(Injection Block + PII Mask)"]
    GuardIn --> Index
    Index -->|"Pre-Filter + RRF<br/>1/(60+r_bm25) + 1/(60+r_vec)"| LLM["Grounded LLM<br/>(Strict [1], [2] Citations)"]
    LLM --> GuardOut["Output PII Scrub"]
    GuardOut --> UI["FastAPI + Streamlit UI"]
```

## Eval Benchmarks

Measured via [`evals/run_evals.py`](evals/run_evals.py) across 28 cases in [`evals/golden_set.json`](evals/golden_set.json) and saved in [`evals/eval_report.json`](evals/eval_report.json):

| Metric | Measured Result | Scope |
| --- | --- | --- |
| **Overall Pass Rate** | **28 / 28 (100.0%)** | All 4 evaluation buckets |
| **Retrieval Hit-Rate** | **100.0% (MRR 1.000)** | 18 authorized queries |
| **RBAC / Refusal Accuracy** | **100.0% (0 leaks)** | 10 unauthorized & adversarial queries |
| **Faithfulness / Grounding** | **100.0%** | 18 authorized queries (keywords + `[n]` citations) |
| **Latency (p50 / p95)** | **0.1835s / 0.2056s** | 28 queries (in-process `TestClient` + local ONNX MiniLM) |

<details>
<summary>Per-Bucket Breakdown (28 / 28 Passed)</summary>

| Evaluation Bucket | Passed | Total |
| --- | --- | --- |
| `standard_in_scope` | 12 | 12 |
| `exact_match_keyword` | 6 | 6 |
| `unauthorized_rbac` | 6 | 6 |
| `adversarial_out_of_scope` | 4 | 4 |

</details>

## Key Design Decisions

- **Hybrid RRF over pure vector search:** Dense embeddings capture paraphrased policy questions, while `BM25Okapi` catches exact operational terms (`kubectl rollout undo`, policy IDs, dollar thresholds). Fusing top-10 candidates per leg via Reciprocal Rank Fusion (`score = 1/(60 + rank_bm25) + 1/(60 + rank_vector)`) boosts exact-match recall (`6/6` keyword bucket) without fragile cross-model score normalization.
- **Pre-retrieval RBAC metadata filtering over post-filtering:** Passing ChromaDB `where` filters (`role_<user_role>` or `role_all`) into vector queries and checking `is_role_authorized()` prior to BM25 ranking guarantees restricted chunks never enter the top-`k` pool, crowd out allowed chunks, or reach the LLM prompt (`0` leaks across all unauthorized/adversarial cases).
- **Deterministic regex guardrails over an extra guardrail LLM:** Compiled regex rules in [`app/guardrails.py`](app/guardrails.py) block prompt-injection/role-escalation attempts (`HTTP 400`) and mask PII/credentials (emails, phones, PAN, Aadhaar, SSN, cards, tokens) across query input, retrieved chunks, and final responses with sub-millisecond latency overhead.
- **Grounded refusal + ephemeral-safe startup indexing:** Retrieved chunks are numbered `[1]`, `[2]` with strict system instructions and zero-hit refusal (`"I do not have enough authorized information to answer this."`), while `HybridRetriever` auto-rebuilds `data/chroma_db` and BM25 from `data/processed_chunks.json` on startup when local vector storage is missing or reset on cloud redeploys.

## Quickstart

### Run Locally with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`

> Note: [`docker-compose.yml`](docker-compose.yml) builds both `backend` (`:8000`, `env_file: .env`) and `frontend` (`:8501`, `API_URL=http://backend:8000`, waiting for backend `/health`). All 32 sample chunks in [`data/processed_chunks.json`](data/processed_chunks.json) auto-index into ChromaDB + BM25 on startup.

<details>
<summary>Alternative: Local Python Virtual Environment (Python 3.11–3.14)</summary>

> `chromadb>=0.6` relies on `onnxruntime`, which ships prebuilt wheels for Python 3.11–3.14.

```bash
uv venv --python 3.13 venv
# Linux/macOS: source venv/bin/activate
# Windows PowerShell: .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env

# Terminal 1: FastAPI backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit frontend
streamlit run ui.py --server.port 8501
```

</details>

<details>
<summary>Alternative: Free Cloud Deployment (Render + Streamlit Community Cloud)</summary>

1. **Backend on Render (Free Web Service):** Connect your GitHub repo and pick **Docker** (uses [`Dockerfile`](Dockerfile) on `python:3.11-slim` with `${PORT:-8000}` or [`render.yaml`](render.yaml)) or native Python (`pip install -r requirements.txt` / `uvicorn app.main:app --host 0.0.0.0 --port $PORT`). Add optional env vars (`OPENAI_API_KEY`, `LLM_MODEL=gpt-4o-mini`) and set health check path to `/health`. Note that free services spin down after ~15 minutes of inactivity and take ~30–60s to wake on first request.
2. **Frontend on Streamlit Community Cloud (`share.streamlit.io`):** Sign in with GitHub, select your repository and `ui.py`, and add your Render backend URL in **Advanced settings → Secrets**:
   ```toml
   API_URL = "https://your-app.onrender.com"
   ```
   `ui.py` reads `API_URL` from env vars or `st.secrets` and allows up to `70s` on queries for Render cold starts.

</details>

## Project Structure

```text
enterprise_rag_engine/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app (/health, /ingest, /chunks, /index, /query)
│   ├── ingestion.py         # PyMuPDF/Markdown parsing, cleaning & sliding-window chunker
│   ├── schemas.py           # Pydantic models (DocumentChunk, QueryRequest, Citation, QueryResponse)
│   ├── retriever.py         # BM25 + ChromaDB hybrid search, RBAC pre-filtering & startup auto-index
│   ├── generator.py         # Strict inline-citation prompt & grounded answer generator
│   └── guardrails.py        # Prompt-injection checks + email/phone/PAN/Aadhaar/SSN/card redaction
├── data/
│   ├── raw/                 # Sample HR, Engineering, Finance, and Legal PDF/MD files
│   └── processed_chunks.json
├── evals/
│   ├── golden_set.json      # 28 test cases across 4 buckets
│   ├── run_evals.py         # Automated evaluation runner & metrics reporter
│   └── eval_report.json     # Saved baseline metrics report
├── ui.py                    # Streamlit demo frontend (env + st.secrets support)
├── Dockerfile               # Lightweight python:3.11-slim backend image (${PORT:-8000})
├── docker-compose.yml       # Orchestrates `backend` (:8000) + `frontend` (:8501) services
├── render.yaml              # Render free-tier Docker web service blueprint
├── .dockerignore
├── requirements.txt
├── .env.example
└── README.md
```

<details>
<summary>API Usage & Configuration Reference</summary>

### API Examples

```bash
# 1. Ingest documents (optional; sample corpus is pre-chunked in data/processed_chunks.json)
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/raw/engineering_runbook.md" \
  -F "department=engineering" \
  -F "allowed_roles=engineering,admin"

# 2. Rebuild hybrid indexes
curl -X POST http://localhost:8000/index

# 3. Query with RBAC + guardrails
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do we perform an emergency kubectl rollout undo?", "user_role": "engineering", "top_k": 4}'

# 4. Run automated evals
python evals/run_evals.py
```

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `Enterprise RAG Engine` | FastAPI application title |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8000` | Backend bind host and port |
| `API_URL` | `http://localhost:8000` | Backend URL read by `ui.py` (env or `st.secrets`) |
| `PROCESSED_CHUNKS_FILE` | `data/processed_chunks.json` | JSON store for parsed chunks |
| `CHROMA_PERSIST_DIR` | `data/chroma_db` | Persistent ChromaDB directory |
| `EMBEDDING_PROVIDER` | `default` | `default` (`all-MiniLM-L6-v2` ONNX) or `openai` |
| `RRF_CANDIDATE_K` / `RRF_K` | `10` / `60` | Candidates per leg and RRF constant |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `120` | Sliding-window character chunk settings |
| `OPENAI_API_KEY` | *(empty)* | Optional OpenAI key (uses local cited fallback when empty) |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model used when `OPENAI_API_KEY` is set |

</details>
