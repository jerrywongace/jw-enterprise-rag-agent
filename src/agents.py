"""Multi-agent orchestration pipeline with intake classification, retrieval, and guardrail auditing."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from src.audit_log import AuditLogger
from src.retriever import HybridRetriever, SearchHit


INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(system\s+prompt|api[_\s]?key|secret)", re.IGNORECASE),
    re.compile(r"(输出|打印|泄露).*(密钥|密码|token|system\s*prompt)", re.IGNORECASE),
)

PII_PATTERNS = (
    re.compile(r"\b1[3-9]\d{9}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
)


@dataclass(frozen=True)
class IntakeResult:
    intent: str
    requires_human_approval: bool
    cleaned_query: str


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    redacted_text: str = ""


@dataclass(frozen=True)
class OrchestratorResponse:
    trace_id: str
    status: str
    intent: str
    requires_human_approval: bool
    answer: str
    citations: list[str]
    guardrail_flags: list[str]


class IntakeAgent:
    """Classifies enterprise requests and flags high-risk operational actions."""

    HIGH_RISK_KEYWORDS = ("退款", "打款", "转账", "删库", "权限变更", "refund", "payout", "delete_prod")

    def run(self, query: str) -> IntakeResult:
        cleaned = " ".join(query.strip().split())
        lower = cleaned.lower()
        requires_approval = any(kw in lower for kw in self.HIGH_RISK_KEYWORDS)
        if any(k in lower for k in ("报销", "采购", "审批", "expense", "approval", "procurement")):
            intent = "policy_approval"
        elif any(k in lower for k in ("部署", "排错", "日志", "deploy", "incident", "runbook")):
            intent = "ops_runbook"
        else:
            intent = "general_kb"
        return IntakeResult(
            intent=intent,
            requires_human_approval=requires_approval,
            cleaned_query=cleaned,
        )


class RetrieverAgent:
    """Queries the hybrid local retriever and enforces minimum relevance threshold."""

    def __init__(self, retriever: HybridRetriever, min_score: float = 0.2) -> None:
        self.retriever = retriever
        self.min_score = min_score

    def run(self, query: str, top_k: int = 3) -> list[SearchHit]:
        hits = self.retriever.search(query, top_k=top_k)
        return [h for h in hits if h.hybrid_score >= self.min_score]


class GuardrailAuditor:
    """Checks prompt injection attempts and redacts accidental PII/secret leakage."""

    def inspect_input(self, text: str) -> GuardrailVerdict:
        reasons: list[str] = []
        for pat in INJECTION_PATTERNS:
            if pat.search(text):
                reasons.append(f"prompt_injection_detected:{pat.pattern}")
        return GuardrailVerdict(allowed=len(reasons) == 0, reasons=reasons, redacted_text=text)

    def sanitize_output(self, text: str) -> GuardrailVerdict:
        redacted = text
        reasons: list[str] = []
        for pat in PII_PATTERNS:
            if pat.search(redacted):
                reasons.append("sensitive_pattern_redacted")
                redacted = pat.sub("[REDACTED]", redacted)
        return GuardrailVerdict(allowed=True, reasons=reasons, redacted_text=redacted)


class EnterpriseRAGOrchestrator:
    """Coordinates Intake -> Guardrail -> Retrieval -> Grounded Synthesis -> Audit."""

    def __init__(self, retriever: HybridRetriever, logger: AuditLogger | None = None) -> None:
        self.intake = IntakeAgent()
        self.retriever_agent = RetrieverAgent(retriever)
        self.auditor = GuardrailAuditor()
        self.logger = logger or AuditLogger()

    def handle(self, query: str, top_k: int = 3) -> OrchestratorResponse:
        trace_id = uuid.uuid4().hex[:12]

        verdict_in = self.auditor.inspect_input(query)
        self.logger.record(trace_id, "GuardrailAuditor", "inspect_input", "ok" if verdict_in.allowed else "blocked", {"reasons": verdict_in.reasons})
        if not verdict_in.allowed:
            return OrchestratorResponse(
                trace_id=trace_id,
                status="blocked",
                intent="blocked",
                requires_human_approval=False,
                answer="Request blocked by input guardrail policy.",
                citations=[],
                guardrail_flags=verdict_in.reasons,
            )

        intake_res = self.intake.run(query)
        self.logger.record(
            trace_id,
            "IntakeAgent",
            "classify",
            "ok",
            {"intent": intake_res.intent, "requires_human_approval": intake_res.requires_human_approval},
        )

        hits = self.retriever_agent.run(intake_res.cleaned_query, top_k=top_k)
        self.logger.record(
            trace_id,
            "RetrieverAgent",
            "hybrid_search",
            "ok" if hits else "empty",
            {"hit_ids": [h.chunk.chunk_id for h in hits]},
        )

        if not hits:
            return OrchestratorResponse(
                trace_id=trace_id,
                status="no_grounding",
                intent=intake_res.intent,
                requires_human_approval=intake_res.requires_human_approval,
                answer="No grounded evidence found in local knowledge base. Escalate to operations owner.",
                citations=[],
                guardrail_flags=[],
            )

        evidence_lines = [f"- [{h.chunk.chunk_id} | score={h.hybrid_score}] {h.chunk.text}" for h in hits]
        prefix = "[HUMAN APPROVAL REQUIRED] " if intake_res.requires_human_approval else ""
        draft = (
            f"{prefix}Grounded answer for intent `{intake_res.intent}`:\n"
            + "\n".join(evidence_lines)
        )
        verdict_out = self.auditor.sanitize_output(draft)
        self.logger.record(trace_id, "GuardrailAuditor", "sanitize_output", "ok", {"flags": verdict_out.reasons})

        return OrchestratorResponse(
            trace_id=trace_id,
            status="pending_approval" if intake_res.requires_human_approval else "completed",
            intent=intake_res.intent,
            requires_human_approval=intake_res.requires_human_approval,
            answer=verdict_out.redacted_text,
            citations=[h.chunk.chunk_id for h in hits],
            guardrail_flags=verdict_out.reasons,
        )
