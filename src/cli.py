"""CLI entrypoint for jw-enterprise-rag-agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agents import EnterpriseRAGOrchestrator
from src.audit_log import AuditLogger
from src.retriever import HybridRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local hybrid RAG + multi-agent workflow.")
    parser.add_argument("--kb", default="examples/sample_kb", help="Path to markdown knowledge base directory")
    parser.add_argument("--query", required=True, help="User query or operational request")
    parser.add_argument("--top-k", type=int, default=3, help="Number of evidence chunks to retrieve")
    parser.add_argument("--audit-log", default="", help="Optional JSONL audit log path")
    args = parser.parse_args()

    retriever = HybridRetriever.from_directory(Path(args.kb))
    logger = AuditLogger(args.audit_log or None)
    orchestrator = EnterpriseRAGOrchestrator(retriever, logger=logger)
    resp = orchestrator.handle(args.query, top_k=args.top_k)

    print(
        json.dumps(
            {
                "trace_id": resp.trace_id,
                "status": resp.status,
                "intent": resp.intent,
                "requires_human_approval": resp.requires_human_approval,
                "citations": resp.citations,
                "guardrail_flags": resp.guardrail_flags,
                "answer": resp.answer,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
