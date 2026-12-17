# jw-enterprise-rag-agent

企业本地知识库与多智能体审批工作流 · Local Enterprise RAG & Multi-Agent Orchestrator with Hybrid Retrieval, Guardrails, and Audit Trails.

[![CI](https://github.com/jerrywongace/jw-enterprise-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/jerrywongace/jw-enterprise-rag-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Overview

A zero-dependency Python 3.11+ multi-agent RAG engine built for internal enterprise operations (SOP lookup, procurement approval routing, and ops runbooks). It separates **intake classification**, **hybrid BM25 + TF-IDF retrieval**, **input/output security guardrails**, and **JSONL trace auditing** into testable modules.

### Architecture

```mermaid
flowchart LR
    U[User Request] --> G1[GuardrailAuditor: Prompt Injection Check]
    G1 -->|Blocked| B[Reject & Log Trace]
    G1 -->|Allowed| I[IntakeAgent: Intent & Risk Classification]
    I --> R[RetrieverAgent: BM25 + TF-IDF Hybrid Search]
    R -->|No Evidence| E[Escalate to Ops Owner]
    R -->|Grounded Chunks| G2[GuardrailAuditor: PII / Secret Redaction]
    G2 --> O[Structured Response + Citations + JSONL Audit Log]
```

## Key Features

- **Hybrid Local Retrieval (`src/retriever.py`)**: Combines BM25 lexical matching and TF-IDF cosine similarity with mixed EN/ZH tokenization and paragraph-aware overlapping markdown chunking.
- **Role-Separated Agents (`src/agents.py`)**:
  - `IntakeAgent`: Routes queries into `policy_approval`, `ops_runbook`, or `general_kb`, and flags high-risk operations (`打款`, `退款`, `权限变更`) for human-in-the-loop approval.
  - `GuardrailAuditor`: Blocks prompt-injection patterns and redacts leaked keys/phone patterns before output.
- **Auditable Execution (`src/audit_log.py`)**: Appends structured JSONL trace events with `trace_id`, agent name, status, and hit IDs.

## Quick Start

```bash
python -m src.cli --kb examples/sample_kb --query "大额打款怎么审批？"
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Directory Structure

```text
jw-enterprise-rag-agent/
├── .github/workflows/ci.yml
├── examples/sample_kb/
│   ├── ops_runbook.md
│   └── procurement_policy.md
├── src/
│   ├── agents.py
│   ├── audit_log.py
│   ├── cli.py
│   └── retriever.py
├── tests/
│   └── test_rag_agent.py
├── LICENSE
└── README.md
```

## License

MIT © 2026 Jerry Wong
