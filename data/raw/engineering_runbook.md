---
title: Production Platform Engineering Runbook
department: engineering
allowed_roles:
  - engineering
  - admin
owner: Platform & Site Reliability Engineering
effective_date: 2026-04-01
classification: internal-restricted
---

# Production Platform Engineering Runbook

This operational runbook governs production deployments, incident triage, on-call escalation, and disaster recovery for the Enterprise RAG Platform and supporting microservices. Access is restricted to Engineering and Admin roles.

## 1. Service Topology and Ownership

| Service | Runtime | Primary Store | Owning Squad | P95 Latency SLO |
| --- | --- | --- | --- | --- |
| `rag-gateway` | Go 1.24 / Envoy | Redis Cluster | Edge Infra | 45 ms |
| `rag-ingestion-api` | Python 3.13 / FastAPI | PostgreSQL 16 + S3 | Data Ingestion | 1,800 ms |
| `vector-retrieval` | Rust / Tonic gRPC | Qdrant HNSW | Search Core | 180 ms |
| `auth-policy-pdp` | Go / OPA | PostgreSQL Replica | Security Platform | 20 ms |

### 1.1 Access Control Enforcement Flow

Every retrieval call passes caller claims (`user_id`, `department`, `roles`) from `rag-gateway` to `vector-retrieval`. Metadata filters apply strict intersection checks against `allowed_roles` before ranking:

- Callers with `role=engineering` retrieve chunks tagged `["all"]` or containing `"engineering"`.
- Callers with `role=finance` retrieve chunks tagged `["all"]` or containing `"finance"`.
- Callers with `role=admin` may audit restricted cross-department corpora when an active incident ticket ID is supplied in the `X-Audit-Reason` header.

## 2. Standard Deployment and Rollback Gates

All production releases require green integration tests, backward-compatible database migrations (expand-and-contract pattern), and a 15-minute canary soak at 10% traffic.

### 2.1 Emergency Rollback Procedure

Execute an immediate rollback if canary 5xx errors exceed 0.5% or P95 latency exceeds 2x SLO for 3 consecutive minutes:

```bash
# Verify rollout revision history and roll back immediately
kubectl rollout history deployment/rag-ingestion-api -n prod-rag
kubectl rollout undo deployment/rag-ingestion-api -n prod-rag
kubectl rollout status deployment/rag-ingestion-api -n prod-rag --timeout=180s
```

Notice that `#` comments inside fenced shell blocks must never split Markdown sections or corrupt heading breadcrumbs.

## 3. Incident Severity Matrix and On-Call Escalation

### 3.1 Severity Classification

- **SEV-1 (Critical):** Full outage of query, ingestion, or RBAC policy evaluation affecting all tenants, or confirmed unauthorized cross-tenant/cross-role document leak. Response SLA: 5 minutes; executive bridge opened within 15 minutes.
- **SEV-2 (High):** Partial degradation (>20% error rate in one region), ingestion worker backlog exceeding 30 minutes, or stale vector index lag >15 minutes. Response SLA: 15 minutes.
- **SEV-3 (Medium):** Single-connector parsing failure or non-critical alert noise with an active mitigation. Triaged within 4 business hours.
- **SEV-4 (Low):** Minor documentation drift or cosmetic dashboard defect scheduled into next sprint.

### 3.2 Escalation Contacts and Postmortem SLA

1. Declare incidents in Slack using `/incident declare` (automatically provisions a dedicated channel and pages the primary SRE via PagerDuty).
2. Assign an **Incident Commander (IC)** and **Communications Lead** within 10 minutes for SEV-1/SEV-2 events.
3. Publish a blameless postmortem within 48 hours of resolution, capturing root cause timeline, RBAC or observability gaps, and assigned remediation owners with due dates.

## 4. Disaster Recovery and Backup Verification

PostgreSQL metadata snapshots run every 15 minutes via WAL archiving to cross-region encrypted S3 buckets (`us-west-2`), with an RPO of <= 5 minutes and RTO of <= 30 minutes. Automated restore drills run on the first Tuesday of every month in staging, validating document counts, SHA-256 checksums, and RBAC `allowed_roles` integrity.
