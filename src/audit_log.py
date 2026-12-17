"""JSONL execution trace logger for auditable multi-agent workflows."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    timestamp: str
    trace_id: str
    agent: str
    action: str
    status: str
    detail: dict[str, Any]


class AuditLogger:
    """Append-only structured audit trail writer."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self.events: list[TraceEvent] = []

    def record(
        self,
        trace_id: str,
        agent: str,
        action: str,
        status: str,
        detail: dict[str, Any] | None = None,
    ) -> TraceEvent:
        event = TraceEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            trace_id=trace_id,
            agent=agent,
            action=action,
            status=status,
            detail=detail or {},
        )
        self.events.append(event)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return event
