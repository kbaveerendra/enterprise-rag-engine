# Enterprise RAG Engine

A FastAPI-based Enterprise RAG engine featuring PDF (`PyMuPDF`) and Markdown ingestion, sliding-window chunking, hybrid search (`BM25` + `ChromaDB` with Reciprocal Rank Fusion), Role-Based Access Control (RBAC), and strictly cited answer generation.

## Project Structure

```text
enterprise_rag_engine/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, /ingest, /chunks, /index, and /query endpoints
│   ├── ingestion.py         # PyMuPDF/Markdown parsing, cleaning & sliding-window chunker
│   ├── schemas.py           # DocumentChunk, QueryRequest, Citation, QueryResponse & API models
│   ├── retriever.py         # BM25 + ChromaDB hybrid search + RBAC filtering
│   ├── generator.py         # Strict citation LLM prompt & grounded answer generator
│   └── guardrails.py        # Prompt-injection detection & PII redaction
├── data/
│   └── raw/                 # Sample HR, Engineering, Finance, and Legal PDF/MD files
├── evals/
│   ├── golden_set.json      # 28 test Q&A pairs, RBAC negative cases & guardrail checks
│   └── run_evals.py         # Automated RAG + security evaluation runner & metrics report
├── requirements.txt
├── .env.example
└── README.md
```

## Quickstart

> **Python Version Note:** Modern `chromadb` (`>=0.6`) depends on `onnxruntime`, which provides prebuilt wheels for **Python 3.11–3.14** (not yet Python 3.15). Create your virtual environment with Python 3.12 or 3.13 (for example, `uv venv --python 3.13 venv`).

### 1. Create a virtual environment and install dependencies

```bash
uv venv --python 3.13 venv
# Linux/macOS:
source venv/bin/activate
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Optional: set `OPENAI_API_KEY` in `.env` to enable OpenAI chat completions for `/query`. When left blank, `generator.py` uses a deterministic extractive fallback that preserves strict `[1]`, `[2]` inline citations.

### 3. Run the FastAPI server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.

## API Usage

### 1. Health Check (`GET /health`)

```bash
curl http://localhost:8000/health
```

### 2. Ingest Documents (`POST /ingest`)

Upload PDF or Markdown files with `department` and comma-separated `allowed_roles` form fields. Processed chunks are upserted by `source_file` into `data/processed_chunks.json`.

```bash
# HR Policy (accessible to all roles)
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/raw/hr_leave_policy.pdf" \
  -F "department=hr" \
  -F "allowed_roles=all"

# Engineering Runbook (restricted to engineering & admin)
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/raw/engineering_runbook.md" \
  -F "department=engineering" \
  -F "allowed_roles=engineering,admin"

# Finance Q4 Budget (restricted to finance & admin)
curl -X POST http://localhost:8000/ingest \
  -F "file=@data/raw/finance_q4_budget.pdf" \
  -F "department=finance" \
  -F "allowed_roles=finance,admin"
```

### 3. Build Hybrid Indexes (`POST /index`)

Load `data/processed_chunks.json` into both `BM25Okapi` and `ChromaDB` (`data/chroma_db`):

```bash
curl -X POST http://localhost:8000/index
```

### 4. Query with RBAC & Citations (`POST /query`)

```bash
# Engineering role can retrieve engineering runbook + universal HR policy
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do we perform an emergency Kubernetes rollback?",
    "user_role": "engineering",
    "top_k": 4
  }'

# Finance role can retrieve Q4 budget details with page citations
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the total Q4 operating budget and CapEx approval threshold?",
    "user_role": "finance",
    "top_k": 4
  }'
```

Example `QueryResponse`:

```json
{
  "answer": "...",
  "citations": [
    {
      "chunk_id": "finance-q4-budget-3eafd182-chunk-0000",
      "source_file": "finance_q4_budget.pdf",
      "page_number": 1,
      "score": 0.032787
    }
  ]
}
```

### Inspect Stored Chunks (`GET /chunks`)

```bash
curl "http://localhost:8000/chunks?role=engineering"
```

### Run Automated Evaluations (`evals/run_evals.py`)

Run the 28-case evaluation suite (covering HR, Engineering, Finance, Legal, cross-role RBAC isolation, prompt-injection blocking, and PII redaction):

```bash
python evals/run_evals.py
# Saves metrics and per-case results to evals/eval_report.json
# Or evaluate a running server:
python evals/run_evals.py --base-url http://127.0.0.1:8000
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `Enterprise RAG Engine` | FastAPI application title |
| `APP_ENV` | `development` | Environment label |
| `APP_HOST` | `0.0.0.0` | Server bind host |
| `APP_PORT` | `8000` | Server bind port |
| `LOG_LEVEL` | `INFO` | Application logging level |
| `RAW_DATA_DIR` | `data/raw` | Directory holding sample raw files |
| `PROCESSED_CHUNKS_FILE` | `data/processed_chunks.json` | JSON output path for processed chunks |
| `CHROMA_PERSIST_DIR` | `data/chroma_db` | Persistent ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | `enterprise_chunks` | ChromaDB collection name |
| `EMBEDDING_PROVIDER` | `default` | `default` (local `all-MiniLM-L6-v2` ONNX) or `openai` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model when `EMBEDDING_PROVIDER=openai` |
| `RRF_CANDIDATE_K` | `10` | Top permitted chunks fetched per leg (BM25 and ChromaDB) |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant (`1/(k+rank_bm25) + 1/(k+rank_vec)`) |
| `CHUNK_SIZE` | `700` | Sliding-window target maximum characters per chunk |
| `CHUNK_OVERLAP` | `120` | Character overlap between consecutive chunks |
| `MAX_FILE_SIZE_MB` | `25` | Maximum allowed upload size in MB |
