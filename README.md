# Enterprise RAG Engine

A FastAPI-based document ingestion service that extracts text from PDF (`PyMuPDF` / `fitz`) and Markdown uploads, cleans formatting noise, splits text using a sliding-window character chunker, attaches RBAC metadata, and persists chunks to `data/processed_chunks.json`.

## Project Structure

```text
enterprise_rag_engine/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, /ingest upload endpoint & /chunks route
│   ├── ingestion.py         # PyMuPDF/Markdown parsing, cleaning & sliding-window chunker
│   └── schemas.py           # Pydantic DocumentChunk & API response models
├── data/
│   └── raw/                 # Sample HR, Engineering, Finance, and Legal PDF/MD files
├── requirements.txt
├── .env.example
└── README.md
```

## Schema (`DocumentChunk`)

Every chunk written to `data/processed_chunks.json` conforms to:

```json
{
  "chunk_id": "hr-leave-policy-f4517bb8-chunk-0000",
  "source_file": "hr_leave_policy.pdf",
  "page_number": 1,
  "department": "hr",
  "allowed_roles": ["all"],
  "text": "..."
}
```

## Quickstart

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

### 3. Run the FastAPI server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### Ingest Documents (`POST /ingest`)

Upload a PDF or Markdown file along with `department` and comma-separated `allowed_roles` form fields. Processed chunks are upserted by `source_file` into `data/processed_chunks.json`.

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

Example response:

```json
{
  "file": "hr_leave_policy.pdf",
  "chunks_created": 12,
  "sample_chunk": {
    "chunk_id": "hr-leave-policy-f4517bb8-chunk-0000",
    "source_file": "hr_leave_policy.pdf",
    "page_number": 1,
    "department": "hr",
    "allowed_roles": ["all"],
    "text": "..."
  }
}
```

### Inspect Stored Chunks (`GET /chunks`)

```bash
# List all chunks in data/processed_chunks.json
curl http://localhost:8000/chunks

# Filter by department or RBAC role
curl "http://localhost:8000/chunks?department=finance"
curl "http://localhost:8000/chunks?role=engineering"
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
| `CHUNK_SIZE` | `700` | Sliding-window target maximum characters per chunk |
| `CHUNK_OVERLAP` | `120` | Character overlap between consecutive chunks |
| `MAX_FILE_SIZE_MB` | `25` | Maximum allowed upload size in MB |

## Sample Dataset (`data/raw/`)

- `hr_leave_policy.pdf` — Multi-page HR leave policy with accrual & holiday tables (`department: hr`, `allowed_roles: ["all"]`)
- `engineering_runbook.md` — Production engineering runbook with SLO tables & rollback commands (`department: engineering`, `allowed_roles: ["engineering", "admin"]`)
- `finance_q4_budget.pdf` — Multi-page FY2026 Q4 budget & CapEx allocation tables (`department: finance`, `allowed_roles: ["finance", "admin"]`)
- `legal_compliance_and_audit_policy.md` — Data classification & regulatory breach notification SLAs (`department: legal`, `allowed_roles: ["legal", "security", "admin"]`)
