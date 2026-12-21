---
title: Information Security, Data Classification, and Compliance Policy
department: legal
allowed_roles:
  - legal
  - security
  - admin
owner: Legal & InfoSec Governance
effective_date: 2026-02-01
classification: confidential
---

# Information Security, Data Classification, and Compliance Policy

This policy defines enterprise data classification tiers, encryption standards, audit retention schedules, and statutory breach notification obligations across all Acme Enterprise systems.

## 1. Data Classification Matrix

| Tier | Label | Examples | Required Controls | Permitted Roles |
| --- | --- | --- | --- | --- |
| Tier 1 | Public | Marketing copy, open-source docs | Integrity checksum | `all` |
| Tier 2 | Internal | HR leave policy, office guides | SSO auth, TLS 1.3 | `all` authenticated |
| Tier 3 | Restricted | Architecture runbooks, Q4 budgets | Department RBAC + audit logs | Named department + `admin` |
| Tier 4 | Confidential | M&A memos, PII datasets, audit findings | Hardware MFA + field encryption | `legal`, `security`, `admin` |

## 2. Retention and Audit Logging Requirements

- All document ingestion, permission updates, and chunk retrieval queries must emit immutable JSON audit records containing `actor_id`, `roles`, `document_id`, and `timestamp`.
- Audit logs are retained for 7 years in write-once object storage to satisfy SOC 2 Type II and ISO 27001 controls.
- Customer PII discovered during document ingestion must be flagged for redaction or isolated inside Tier 4 access-controlled indexes within 24 hours.

## 3. Regulatory Breach Notification SLAs

In the event of confirmed unauthorized disclosure of personal or regulated financial data, Legal Counsel and the CISO must coordinate notifications within statutory windows:

- **GDPR (EU Supervisory Authorities):** Initial notification within 72 hours of becoming aware of a personal data breach.
- **SEC Form 8-K (Material Cybersecurity Incidents):** Filing determination within 4 business days of materiality assessment.
- **Enterprise Customer Notification:** Written customer security advisory issued within 24 hours of confirmed tenant impact.
