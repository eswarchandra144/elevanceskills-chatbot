"""Monitoring, telemetry, audit logging, and post-activation health evaluation."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.security import mask_sensitive_data, mask_structure


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def from_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass
class HealthCheckResult:
    healthy: bool
    within_window: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


class MonitoringStore:
    """SQLite-backed telemetry and masked audit trail for chatbot & KB operations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    kb_version TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    masked_query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    confidence REAL NOT NULL,
                    grounding_score REAL NOT NULL,
                    escalated INTEGER NOT NULL,
                    escalation_reason TEXT NOT NULL,
                    error_message TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )

    def log_query(
        self,
        *,
        query: str,
        kb_version: str,
        user_id: str,
        role: str,
        status: str,
        latency_ms: float,
        confidence: float,
        grounding_score: float = 0.0,
        escalated: bool = False,
        escalation_reason: str = "",
        error_message: str = "",
        timestamp: Optional[datetime] = None,
    ) -> None:
        ts = to_iso(timestamp or utc_now())
        masked_q = mask_sensitive_data(query)
        masked_err = mask_sensitive_data(error_message)
        masked_reason = mask_sensitive_data(escalation_reason)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_events (
                    timestamp, kb_version, user_id, role, masked_query, status,
                    latency_ms, confidence, grounding_score, escalated,
                    escalation_reason, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    kb_version,
                    user_id,
                    role,
                    masked_q,
                    status,
                    float(latency_ms),
                    float(confidence),
                    float(grounding_score),
                    1 if escalated else 0,
                    masked_reason,
                    masked_err,
                ),
            )

    def log_audit(
        self,
        *,
        event_type: str,
        actor_id: str = "system",
        actor_role: str = "system",
        version_id: str = "",
        severity: str = "INFO",
        details: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        ts = to_iso(timestamp or utc_now())
        safe_details = mask_structure(details or {})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    timestamp, event_type, actor_id, actor_role, version_id, severity, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    event_type,
                    actor_id,
                    actor_role,
                    version_id,
                    severity,
                    json.dumps(safe_details, ensure_ascii=False),
                ),
            )

    def get_metrics(
        self,
        *,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        kb_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        clauses = ["1=1"]
        params: List[Any] = []
        if since is not None:
            clauses.append("timestamp >= ?")
            params.append(to_iso(since))
        if until is not None:
            clauses.append("timestamp <= ?")
            params.append(to_iso(until))
        if kb_version is not None:
            clauses.append("kb_version = ?")
            params.append(kb_version)

        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT status, latency_ms, confidence, grounding_score, escalated FROM query_events WHERE {where_sql}",
                params,
            ).fetchall()

            audit_clauses = ["1=1"]
            audit_params: List[Any] = []
            if since is not None:
                audit_clauses.append("timestamp >= ?")
                audit_params.append(to_iso(since))
            if until is not None:
                audit_clauses.append("timestamp <= ?")
                audit_params.append(to_iso(until))
            audit_rows = conn.execute(
                f"SELECT event_type FROM audit_events WHERE {' AND '.join(audit_clauses)}",
                audit_params,
            ).fetchall()

        total = len(rows)
        latencies = sorted(float(r["latency_ms"]) for r in rows)
        confidences = [float(r["confidence"]) for r in rows if r["status"] == "ok"]
        failures = sum(1 for r in rows if r["status"] == "failure")
        blocked_injections = sum(1 for r in rows if r["status"] == "blocked_injection")
        escalations = sum(1 for r in rows if int(r["escalated"]) == 1)
        unauthorized_attempts = sum(1 for r in audit_rows if r["event_type"] == "unauthorized_access")

        p95_latency = 0.0
        if latencies:
            idx = max(0, min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1))
            p95_latency = latencies[idx]

        return {
            "total_requests": total,
            "success_count": sum(1 for r in rows if r["status"] == "ok"),
            "failure_count": failures,
            "failure_rate": round(failures / total, 4) if total else 0.0,
            "avg_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
            "p95_latency_ms": round(p95_latency, 2),
            "avg_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
            "low_confidence_count": sum(1 for c in confidences if c < 0.35),
            "escalation_count": escalations,
            "escalation_rate": round(escalations / total, 4) if total else 0.0,
            "blocked_injection_count": blocked_injections,
            "unauthorized_attempts": unauthorized_attempts,
        }

    def get_recent_query_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json", "{}"))
            result.append(item)
        return result

    def evaluate_window_health(
        self,
        *,
        version_id: str,
        activated_at: datetime,
        now: datetime,
        window_minutes: int,
        max_error_rate: float,
        max_avg_latency_ms: float,
        min_avg_confidence: float,
        simulated_probe_ok: bool = True,
    ) -> HealthCheckResult:
        """Evaluate post-activation health within the configured 5-minute watch window."""
        watch_end = activated_at + timedelta(minutes=window_minutes)
        within_window = activated_at <= now <= watch_end
        metrics = self.get_metrics(since=activated_at, until=now, kb_version=version_id)

        reasons: List[str] = []
        if not simulated_probe_ok:
            reasons.append("health_probe_failed")
        if metrics["total_requests"] > 0:
            if metrics["failure_rate"] > max_error_rate:
                reasons.append(
                    f"failure_rate_exceeded ({metrics['failure_rate']:.2f} > {max_error_rate:.2f})"
                )
            if metrics["avg_latency_ms"] > max_avg_latency_ms:
                reasons.append(
                    f"latency_exceeded ({metrics['avg_latency_ms']:.1f}ms > {max_avg_latency_ms:.1f}ms)"
                )
            if metrics["success_count"] > 0 and metrics["avg_confidence"] < min_avg_confidence:
                reasons.append(
                    f"confidence_below_threshold ({metrics['avg_confidence']:.2f} < {min_avg_confidence:.2f})"
                )

        return HealthCheckResult(
            healthy=len(reasons) == 0,
            within_window=within_window,
            reasons=reasons,
            metrics=metrics,
        )
