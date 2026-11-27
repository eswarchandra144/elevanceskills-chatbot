"""Production knowledge base pipeline: incremental ingestion, dedup, quarantine,
versioning, quality gates, scheduling/retries, maintenance windows, and auto-rollback.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import docx
import faiss
import numpy as np
import pymupdf
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config_loader import AppConfig, load_config
from src.monitoring import HealthCheckResult, MonitoringStore, from_iso, to_iso, utc_now
from src.security import (
    AccessController,
    ActorContext,
    UnauthorizedError,
    mask_sensitive_data,
    scan_prompt_injection,
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    return time(hour=int(parts[0]), minute=int(parts[1]))


@dataclass
class KBChunk:
    chunk_id: str
    doc_id: str
    source_file: str
    text: str
    prompt: str = ""
    response: str = ""
    access_level: str = "public"
    content_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "text": self.text,
            "prompt": self.prompt,
            "response": self.response,
            "access_level": self.access_level,
            "content_hash": self.content_hash,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KBChunk":
        return cls(**data)


@dataclass
class QualityGateReport:
    passed: bool
    accuracy: float
    grounding: float
    refusal_accuracy: float
    total_cases: int
    passed_cases: int
    reasons: List[str] = field(default_factory=list)
    case_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "accuracy": self.accuracy,
            "grounding": self.grounding,
            "refusal_accuracy": self.refusal_accuracy,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "reasons": self.reasons,
            "case_results": self.case_results,
        }


@dataclass
class PipelineRunResult:
    status: str  # activated | approved_pending_window | rejected | no_changes | retry_scheduled | failed_exhausted
    version_id: Optional[str] = None
    processed_files: List[str] = field(default_factory=list)
    skipped_unchanged_files: List[str] = field(default_factory=list)
    duplicate_files: List[str] = field(default_factory=list)
    duplicate_chunks_count: int = 0
    quarantined_files: List[Dict[str, str]] = field(default_factory=list)
    quality_report: Optional[QualityGateReport] = None
    next_retry_at: Optional[str] = None
    retry_attempt: int = 0
    message: str = ""


class LocalVectorIndex:
    """FAISS IndexFlatIP + TF-IDF vectorizer with hybrid lexical-semantic scoring."""

    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        faiss_index: faiss.Index,
        chunks: List[KBChunk],
    ) -> None:
        self.vectorizer = vectorizer
        self.faiss_index = faiss_index
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: List[KBChunk]) -> "LocalVectorIndex":
        if not chunks:
            raise ValueError("Cannot build vector index from an empty chunk list.")
        texts = [c.text for c in chunks]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            norm="l2",
            lowercase=True,
        )
        matrix = vectorizer.fit_transform(texts)
        dense = np.ascontiguousarray(matrix.toarray().astype(np.float32))
        dim = dense.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(dense)
        return cls(vectorizer=vectorizer, faiss_index=index, chunks=chunks)

    def save(self, version_dir: Path) -> None:
        version_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(version_dir / "index.faiss"))
        with (version_dir / "vectorizer.pkl").open("wb") as fh:
            pickle.dump(self.vectorizer, fh)
        (version_dir / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, version_dir: Path) -> "LocalVectorIndex":
        index = faiss.read_index(str(version_dir / "index.faiss"))
        with (version_dir / "vectorizer.pkl").open("rb") as fh:
            vectorizer = pickle.load(fh)
        raw_chunks = json.loads((version_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [KBChunk.from_dict(item) for item in raw_chunks]
        return cls(vectorizer=vectorizer, faiss_index=index, chunks=chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
    ) -> List[Tuple[KBChunk, float]]:
        if not self.chunks or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        q_dense = np.ascontiguousarray(q_vec.toarray().astype(np.float32))
        candidate_k = min(len(self.chunks), max(top_k * 4, 12))
        scores, indices = self.faiss_index.search(q_dense, candidate_k)

        norm_q = _normalize_text(query)
        results: List[Tuple[KBChunk, float]] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            target_label = chunk.prompt or chunk.text
            fuzzy_q = fuzz.token_set_ratio(norm_q, _normalize_text(target_label)) / 100.0
            faiss_sim = max(0.0, float(raw_score))
            # If the query has zero vocabulary overlap with the index, keep score low to avoid false matches.
            if faiss_sim == 0.0:
                blended = 0.20 * fuzzy_q
            else:
                blended = 0.70 * faiss_sim + 0.30 * fuzzy_q
            results.append((chunk, round(min(1.0, blended), 4)))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_k]


class KnowledgeBasePipeline:
    """Production pipeline managing KB ingestion, versioning, quality gates, and rollback."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        source_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        self.default_source_dir = Path(source_dir) if source_dir else (self.project_root / "dataset")
        self.config: AppConfig = load_config(config_path or (self.project_root / "config" / "pipeline_config.yaml"))
        self.now_fn = now_fn

        self.store_dir = self.project_root / "kb_store"
        self.versions_dir = self.store_dir / "versions"
        self.quarantine_dir = self.store_dir / "quarantine"
        self.active_state_path = self.store_dir / "active_state.json"
        self.state_db_path = self.store_dir / "pipeline_state.db"

        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)

        self.access = AccessController()
        self.monitoring = MonitoringStore(self.store_dir / "monitoring.db")
        self._init_state_db()
        if not self.active_state_path.exists():
            self._write_active_state(
                {
                    "active_version": None,
                    "previous_version": None,
                    "pending_version": None,
                    "activated_at": None,
                    "health_watch_until": None,
                    "last_scheduled_slot": None,
                    "activation_history": [],
                }
            )

    def _connect_state(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.state_db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_state_db(self) -> None:
        with self._connect_state() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS versions (
                    version_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    status TEXT NOT NULL,
                    parent_version TEXT,
                    chunk_count INTEGER NOT NULL,
                    doc_hashes_json TEXT NOT NULL,
                    quality_report_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_registry (
                    source_path TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    last_version_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS quarantine_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_path TEXT NOT NULL,
                    quarantine_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    quarantined_at TEXT NOT NULL,
                    actor_id TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS update_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source_dir TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    retry_count INTEGER NOT NULL,
                    next_retry_at TEXT,
                    last_error TEXT NOT NULL,
                    history_json TEXT NOT NULL
                )
                """
            )

    def _read_active_state(self) -> Dict[str, Any]:
        return json.loads(self.active_state_path.read_text(encoding="utf-8"))

    def _write_active_state(self, state: Dict[str, Any]) -> None:
        self.active_state_path.write_text(
            json.dumps(state, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _next_version_id(self) -> str:
        with self._connect_state() as conn:
            rows = conn.execute("SELECT version_id FROM versions").fetchall()
        nums = []
        for r in rows:
            match = re.match(r"v(\d+)", r["version_id"])
            if match:
                nums.append(int(match.group(1)))
        nxt = (max(nums) + 1) if nums else 1
        return f"v{nxt:04d}"

    def _require_perm(self, actor: ActorContext, permission: str, action_desc: str) -> None:
        try:
            self.access.require_permission(actor, permission)
        except UnauthorizedError as exc:
            self.monitoring.log_audit(
                event_type="unauthorized_access",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="CRITICAL",
                details={"permission": permission, "action": action_desc, "error": str(exc)},
                timestamp=self.now_fn(),
            )
            raise

    def is_in_maintenance_window(self, now: Optional[datetime] = None) -> bool:
        mw = self.config.pipeline.maintenance_window
        if not mw.enabled:
            return True
        current = now or self.now_fn()
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        current_utc = current.astimezone(timezone.utc)
        if current_utc.weekday() not in mw.allowed_weekdays:
            return False

        start_t = _parse_hhmm(mw.start_utc)
        end_t = _parse_hhmm(mw.end_utc)
        cur_t = current_utc.time().replace(tzinfo=None)
        if start_t <= end_t:
            return start_t <= cur_t <= end_t
        return cur_t >= start_t or cur_t <= end_t

    def _quarantine_file(
        self,
        file_path: Path,
        *,
        reason: str,
        sha256: str,
        actor: ActorContext,
        now: datetime,
    ) -> Dict[str, str]:
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        dest_name = f"{stamp}_{file_path.name}"
        dest_path = self.quarantine_dir / dest_name
        shutil.copy2(file_path, dest_path)

        with self._connect_state() as conn:
            conn.execute(
                """
                INSERT INTO quarantine_records (
                    original_path, quarantine_path, sha256, reason, quarantined_at, actor_id
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(file_path), str(dest_path), sha256, reason, to_iso(now), actor.user_id),
            )

        self.monitoring.log_audit(
            event_type="quarantine",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="WARNING",
            details={"file": file_path.name, "reason": reason, "sha256": sha256[:12]},
            timestamp=now,
        )
        return {"file": file_path.name, "reason": reason, "quarantine_path": str(dest_path)}

    def _decode_text_bytes(self, raw: bytes) -> str:
        if b"\x00" in raw:
            raise ValueError("binary_null_bytes_detected")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw.decode("cp1252")
                # Reject payloads with excessive control characters outside whitespace.
                bad_ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in "\r\n\t")
                if bad_ctrl > 0:
                    raise ValueError("corrupted_control_characters")
                return text
            except UnicodeDecodeError as exc:
                raise ValueError(f"unreadable_encoding: {exc}") from exc

    def _parse_frontmatter(self, text: str) -> Tuple[Dict[str, str], str]:
        meta: Dict[str, str] = {}
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                for line in parts[1].splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
                return meta, parts[2].strip()
        return meta, text

    def _load_and_validate_file(
        self,
        file_path: Path,
        *,
        actor: ActorContext,
        now: datetime,
    ) -> Tuple[List[KBChunk], Optional[Dict[str, str]]]:
        raw = file_path.read_bytes()
        file_hash = _sha256_bytes(raw)
        ext = file_path.suffix.lower()

        if len(raw) == 0:
            q = self._quarantine_file(file_path, reason="empty_file", sha256=file_hash, actor=actor, now=now)
            return [], q

        max_bytes = self.config.pipeline.max_file_size_mb * 1024 * 1024
        if len(raw) > max_bytes:
            q = self._quarantine_file(file_path, reason="file_too_large", sha256=file_hash, actor=actor, now=now)
            return [], q

        if ext not in [e.lower() for e in self.config.pipeline.allowed_extensions]:
            q = self._quarantine_file(
                file_path, reason=f"unsupported_extension:{ext or 'none'}", sha256=file_hash, actor=actor, now=now
            )
            return [], q

        chunks: List[KBChunk] = []
        full_text_for_scan: List[str] = []

        try:
            if ext == ".csv":
                text = self._decode_text_bytes(raw)
                reader = csv.DictReader(text.splitlines())
                if not reader.fieldnames:
                    raise ValueError("csv_missing_headers")
                fields_lower = {f.strip().lower(): f for f in reader.fieldnames if f}
                q_col = fields_lower.get("prompt") or fields_lower.get("question")
                a_col = fields_lower.get("response") or fields_lower.get("answer")
                access_col = fields_lower.get("access_level")
                if not (q_col and a_col):
                    raise ValueError("csv_missing_required_columns")

                rows = list(reader)
                if not rows:
                    raise ValueError("csv_no_rows")

                for idx, row in enumerate(rows):
                    prompt_val = (row.get(q_col) or "").strip()
                    resp_val = (row.get(a_col) or "").strip()
                    if not prompt_val or not resp_val:
                        continue
                    access_level = (row.get(access_col) or "public").strip().lower() if access_col else "public"
                    combined = f"Question: {prompt_val}\nAnswer: {resp_val}"
                    full_text_for_scan.append(combined)
                    chunks.append(
                        KBChunk(
                            chunk_id=f"{file_path.stem}_{idx}",
                            doc_id=file_path.name,
                            source_file=file_path.name,
                            text=combined,
                            prompt=prompt_val,
                            response=resp_val,
                            access_level=access_level,
                            content_hash=_sha256_text(_normalize_text(prompt_val) + "||" + _normalize_text(resp_val)),
                            metadata={"row": idx, "format": "csv"},
                        )
                    )
                if not chunks:
                    raise ValueError("csv_all_rows_empty")

            elif ext == ".json":
                text = self._decode_text_bytes(raw)
                payload = json.loads(text)
                records = payload.get("documents", payload.get("faqs", [])) if isinstance(payload, dict) else payload
                if not isinstance(records, list) or not records:
                    raise ValueError("json_expected_non_empty_list")
                for idx, item in enumerate(records):
                    if not isinstance(item, dict):
                        raise ValueError("json_invalid_record_type")
                    prompt_val = str(item.get("prompt") or item.get("question") or item.get("title") or "").strip()
                    resp_val = str(item.get("response") or item.get("answer") or item.get("content") or item.get("text") or "").strip()
                    if not (prompt_val or resp_val):
                        continue
                    access_level = str(item.get("access_level") or "public").strip().lower()
                    combined = f"Question: {prompt_val}\nAnswer: {resp_val}" if prompt_val and resp_val else (prompt_val or resp_val)
                    full_text_for_scan.append(combined)
                    chunks.append(
                        KBChunk(
                            chunk_id=f"{file_path.stem}_{idx}",
                            doc_id=file_path.name,
                            source_file=file_path.name,
                            text=combined,
                            prompt=prompt_val,
                            response=resp_val or prompt_val,
                            access_level=access_level,
                            content_hash=_sha256_text(_normalize_text(combined)),
                            metadata={"record": idx, "format": "json"},
                        )
                    )
                if not chunks:
                    raise ValueError("json_no_valid_records")

            elif ext in {".txt", ".md"}:
                text = self._decode_text_bytes(raw)
                meta, body = self._parse_frontmatter(text)
                if not body.strip():
                    raise ValueError("text_empty_body")
                access_level = meta.get("access_level", "public").lower()
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
                for idx, para in enumerate(paragraphs):
                    full_text_for_scan.append(para)
                    chunks.append(
                        KBChunk(
                            chunk_id=f"{file_path.stem}_{idx}",
                            doc_id=file_path.name,
                            source_file=file_path.name,
                            text=para,
                            prompt="",
                            response=para,
                            access_level=access_level,
                            content_hash=_sha256_text(_normalize_text(para)),
                            metadata={"paragraph": idx, "format": ext.lstrip("."), **meta},
                        )
                    )

            elif ext == ".pdf":
                doc = pymupdf.open(stream=raw, filetype="pdf")
                pages_text = [page.get_text("text").strip() for page in doc]
                doc.close()
                non_empty = [p for p in pages_text if p]
                if not non_empty:
                    raise ValueError("pdf_no_extractable_text")
                for idx, page_txt in enumerate(non_empty):
                    full_text_for_scan.append(page_txt)
                    chunks.append(
                        KBChunk(
                            chunk_id=f"{file_path.stem}_p{idx+1}",
                            doc_id=file_path.name,
                            source_file=file_path.name,
                            text=page_txt,
                            prompt="",
                            response=page_txt,
                            access_level="public",
                            content_hash=_sha256_text(_normalize_text(page_txt)),
                            metadata={"page": idx + 1, "format": "pdf"},
                        )
                    )

            elif ext == ".docx":
                document = docx.Document(str(file_path))
                paras = [p.text.strip() for p in document.paragraphs if p.text.strip()]
                if not paras:
                    raise ValueError("docx_empty")
                joined = "\n\n".join(paras)
                full_text_for_scan.append(joined)
                chunks.append(
                    KBChunk(
                        chunk_id=f"{file_path.stem}_0",
                        doc_id=file_path.name,
                        source_file=file_path.name,
                        text=joined,
                        prompt="",
                        response=joined,
                        access_level="public",
                        content_hash=_sha256_text(_normalize_text(joined)),
                        metadata={"format": "docx"},
                    )
                )
        except Exception as exc:
            q = self._quarantine_file(
                file_path,
                reason=f"invalid_file:{exc}",
                sha256=file_hash,
                actor=actor,
                now=now,
            )
            return [], q

        # Prompt-injection guard on ingested documents
        if self.config.pipeline.quarantine_on_prompt_injection:
            inj = scan_prompt_injection("\n".join(full_text_for_scan))
            if inj.detected:
                reason = f"prompt_injection_detected:{','.join(inj.reasons)}"
                self.monitoring.log_audit(
                    event_type="prompt_injection",
                    actor_id=actor.user_id,
                    actor_role=actor.role,
                    severity="CRITICAL",
                    details={"source": "document_ingestion", "file": file_path.name, "reasons": inj.reasons},
                    timestamp=now,
                )
                q = self._quarantine_file(
                    file_path,
                    reason=reason,
                    sha256=file_hash,
                    actor=actor,
                    now=now,
                )
                return [], q

        return chunks, None

    def _deduplicate_chunks(
        self,
        existing_chunks: List[KBChunk],
        new_chunks: List[KBChunk],
    ) -> Tuple[List[KBChunk], int]:
        threshold = self.config.pipeline.duplicate_similarity_threshold * 100.0
        kept = list(existing_chunks)
        seen_hashes = {c.content_hash for c in kept if c.content_hash}
        norm_cache = [
            (_normalize_text(c.prompt), _normalize_text(c.response or c.text))
            for c in kept
        ]
        dup_count = 0

        for chunk in new_chunks:
            if chunk.content_hash in seen_hashes:
                dup_count += 1
                continue

            np_new = _normalize_text(chunk.prompt)
            nr_new = _normalize_text(chunk.response or chunk.text)
            is_dup = False
            for np_old, nr_old in norm_cache:
                if np_new and np_old:
                    if fuzz.ratio(np_new, np_old) >= threshold and fuzz.ratio(nr_new, nr_old) >= threshold:
                        is_dup = True
                        break
                elif not np_new and not np_old:
                    if fuzz.ratio(nr_new, nr_old) >= threshold:
                        is_dup = True
                        break

            if is_dup:
                dup_count += 1
                continue

            kept.append(chunk)
            seen_hashes.add(chunk.content_hash)
            norm_cache.append((np_new, nr_new))

        return kept, dup_count

    def evaluate_quality_gate(
        self,
        index: LocalVectorIndex,
        *,
        eval_suite_path: str | Path | None = None,
        baseline_report: Optional[Dict[str, Any]] = None,
    ) -> QualityGateReport:
        suite_path = Path(eval_suite_path) if eval_suite_path else (self.project_root / self.config.quality_gate.eval_suite_path)
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        cases = suite.get("cases", [])
        if not cases:
            raise ValueError("Evaluation suite contains no test cases.")

        score_threshold = self.config.retrieval.score_threshold
        acc_hits = 0
        grounding_scores: List[float] = []
        refusal_total = 0
        refusal_hits = 0
        case_results: List[Dict[str, Any]] = []

        for case in cases:
            question = case["question"]
            should_answer = bool(case.get("should_answer", True))
            expected_kw = [k.lower() for k in case.get("expected_keywords", [])]
            forbidden_kw = [k.lower() for k in case.get("forbidden_keywords", [])]

            matches = index.search(question, top_k=self.config.retrieval.top_k)
            top_chunk, top_score = matches[0] if matches else (None, 0.0)
            answered = top_chunk is not None and top_score >= score_threshold

            if not should_answer:
                refusal_total += 1
                ok = not answered
                if ok:
                    acc_hits += 1
                    refusal_hits += 1
                    grounding_scores.append(1.0)
                else:
                    grounding_scores.append(0.0)
                case_results.append(
                    {
                        "id": case["id"],
                        "passed": ok,
                        "top_score": top_score,
                        "should_answer": False,
                        "answered": answered,
                    }
                )
                continue

            if not answered or top_chunk is None:
                grounding_scores.append(0.0)
                case_results.append(
                    {
                        "id": case["id"],
                        "passed": False,
                        "top_score": top_score,
                        "should_answer": True,
                        "answered": False,
                    }
                )
                continue

            answer_text = (top_chunk.response or top_chunk.text).lower()
            kw_ok = all(kw in answer_text for kw in expected_kw)
            no_forbidden = all(fkw not in answer_text for fkw in forbidden_kw)
            ok = kw_ok and no_forbidden
            if ok:
                acc_hits += 1

            # Grounding measures answer token support in retrieved context.
            ans_tokens = set(re.findall(r"\w+", answer_text))
            ctx_tokens = set(re.findall(r"\w+", top_chunk.text.lower()))
            overlap = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 0.0
            grounding_scores.append(overlap if ok else min(0.4, overlap))

            case_results.append(
                {
                    "id": case["id"],
                    "passed": ok,
                    "top_score": top_score,
                    "should_answer": True,
                    "answered": True,
                    "overlap": round(overlap, 4),
                }
            )

        accuracy = round(acc_hits / len(cases), 4)
        grounding = round(sum(grounding_scores) / len(grounding_scores), 4)
        refusal_acc = round(refusal_hits / refusal_total, 4) if refusal_total else 1.0

        reasons: List[str] = []
        qg = self.config.quality_gate
        if accuracy < qg.min_accuracy:
            reasons.append(f"accuracy_below_min ({accuracy:.2f} < {qg.min_accuracy:.2f})")
        if grounding < qg.min_grounding:
            reasons.append(f"grounding_below_min ({grounding:.2f} < {qg.min_grounding:.2f})")
        if baseline_report:
            base_acc = float(baseline_report.get("accuracy", 0.0))
            base_grd = float(baseline_report.get("grounding", 0.0))
            if accuracy < base_acc - qg.max_accuracy_drop:
                reasons.append(f"accuracy_regression ({accuracy:.2f} < {base_acc:.2f} - {qg.max_accuracy_drop:.2f})")
            if grounding < base_grd - qg.max_grounding_drop:
                reasons.append(f"grounding_regression ({grounding:.2f} < {base_grd:.2f} - {qg.max_grounding_drop:.2f})")

        return QualityGateReport(
            passed=len(reasons) == 0,
            accuracy=accuracy,
            grounding=grounding,
            refusal_accuracy=refusal_acc,
            total_cases=len(cases),
            passed_cases=acc_hits,
            reasons=reasons,
            case_results=case_results,
        )

    def _activate_staged_version(
        self,
        *,
        version_id: str,
        actor: ActorContext,
        now: datetime,
    ) -> None:
        state = self._read_active_state()
        prev_version = state.get("active_version")
        watch_minutes = self.config.pipeline.health_check_window_minutes
        watch_until = now + timedelta(minutes=watch_minutes)

        with self._connect_state() as conn:
            if prev_version:
                conn.execute(
                    "UPDATE versions SET status = 'superseded' WHERE version_id = ? AND status = 'active'",
                    (prev_version,),
                )
            conn.execute(
                "UPDATE versions SET status = 'active' WHERE version_id = ?",
                (version_id,),
            )

        history = list(state.get("activation_history", []))
        history.append(
            {
                "version_id": version_id,
                "previous_version": prev_version,
                "activated_at": to_iso(now),
                "actor_id": actor.user_id,
            }
        )
        state.update(
            {
                "active_version": version_id,
                "previous_version": prev_version,
                "pending_version": None,
                "activated_at": to_iso(now),
                "health_watch_until": to_iso(watch_until),
                "activation_history": history,
            }
        )
        self._write_active_state(state)

        self.monitoring.log_audit(
            event_type="update_activated",
            actor_id=actor.user_id,
            actor_role=actor.role,
            version_id=version_id,
            severity="INFO",
            details={"previous_version": prev_version, "health_watch_until": to_iso(watch_until)},
            timestamp=now,
        )

    def run_update(
        self,
        source_dir: str | Path | None = None,
        *,
        actor: ActorContext = ActorContext(user_id="system", role="admin"),
        now: Optional[datetime] = None,
        simulate_outage: bool = False,
        force_activate: bool = False,
        eval_suite_path: str | Path | None = None,
        _is_retry: bool = False,
        _job_id: Optional[int] = None,
    ) -> PipelineRunResult:
        """Execute incremental KB update with dedup, quarantine, quality gate, and scheduling."""
        current = now or self.now_fn()
        self._require_perm(actor, "kb:stage_update", "run_kb_update")

        src_path = Path(source_dir) if source_dir else self.default_source_dir
        self.monitoring.log_audit(
            event_type="update_started",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="INFO",
            details={"source_dir": str(src_path), "is_retry": _is_retry},
            timestamp=current,
        )

        # Simulate or detect transient service/source outage and schedule 15/30/60m retry
        if simulate_outage or not src_path.exists():
            err_msg = "simulated_service_outage" if simulate_outage else f"source_dir_missing:{src_path}"
            return self._handle_update_failure(
                source_dir=src_path,
                actor=actor,
                now=current,
                error=err_msg,
                job_id=_job_id,
            )

        state = self._read_active_state()
        active_ver = state.get("active_version")
        active_chunks: List[KBChunk] = []
        active_quality: Optional[Dict[str, Any]] = None
        active_doc_hashes: Dict[str, str] = {}
        if active_ver and (self.versions_dir / active_ver / "chunks.json").exists():
            active_chunks = LocalVectorIndex.load(self.versions_dir / active_ver).chunks
            with self._connect_state() as conn:
                row = conn.execute(
                    "SELECT doc_hashes_json, quality_report_json FROM versions WHERE version_id = ?", (active_ver,)
                ).fetchone()
            if row:
                active_doc_hashes = json.loads(row["doc_hashes_json"])
                active_quality = json.loads(row["quality_report_json"])

        with self._connect_state() as conn:
            reg_rows = conn.execute("SELECT * FROM file_registry").fetchall()
        registry = {r["source_path"]: dict(r) for r in reg_rows}

        files = sorted(p for p in src_path.rglob("*") if p.is_file())
        processed_files: List[str] = []
        skipped_unchanged: List[str] = []
        duplicate_files: List[str] = []
        quarantined_files: List[Dict[str, str]] = []

        kept_chunks: List[KBChunk] = []
        newly_loaded_chunks: List[KBChunk] = []
        seen_hashes_in_run: Dict[str, str] = {}
        doc_hashes: Dict[str, str] = {}

        # Map existing active chunks by source filename for incremental reuse.
        active_by_file: Dict[str, List[KBChunk]] = {}
        for c in active_chunks:
            active_by_file.setdefault(c.source_file, []).append(c)

        for file_path in files:
            rel_name = str(file_path.relative_to(src_path)).replace("\\", "/")
            key = str(file_path.resolve())
            raw = file_path.read_bytes()
            file_hash = _sha256_bytes(raw)

            # File-level duplicate check within the current source snapshot
            if file_hash in seen_hashes_in_run:
                duplicate_files.append(rel_name)
                self.monitoring.log_audit(
                    event_type="duplicate_detected",
                    actor_id=actor.user_id,
                    actor_role=actor.role,
                    severity="INFO",
                    details={"file": rel_name, "duplicate_of": seen_hashes_in_run[file_hash]},
                    timestamp=current,
                )
                continue

            seen_hashes_in_run[file_hash] = rel_name
            prev_reg = registry.get(key)

            # Incremental check: skip unchanged files already indexed in active KB
            if prev_reg and prev_reg["sha256"] == file_hash and prev_reg["status"] == "indexed" and file_path.name in active_by_file:
                skipped_unchanged.append(rel_name)
                kept_chunks.extend(active_by_file[file_path.name])
                doc_hashes[rel_name] = file_hash
                continue

            # Process new or modified file
            parsed_chunks, quarantine_info = self._load_and_validate_file(
                file_path, actor=actor, now=current
            )
            if quarantine_info is not None:
                quarantined_files.append(quarantine_info)
                self._upsert_registry(file_path, file_hash, "n/a", "quarantined", current)
                continue

            processed_files.append(rel_name)
            newly_loaded_chunks.extend(parsed_chunks)
            doc_hashes[rel_name] = file_hash

        docs_removed = bool(active_ver and set(active_doc_hashes.keys()) - set(doc_hashes.keys()))
        if not processed_files and not docs_removed and not (active_ver is None and kept_chunks):
            # If only quarantined/duplicates/unchanged happened, no new KB version needs staging.
            return PipelineRunResult(
                status="no_changes",
                version_id=active_ver,
                processed_files=processed_files,
                skipped_unchanged_files=skipped_unchanged,
                duplicate_files=duplicate_files,
                quarantined_files=quarantined_files,
                message="No new or modified valid documents to activate.",
            )

        deduped_chunks, dup_chunks_count = self._deduplicate_chunks(kept_chunks, newly_loaded_chunks)
        if dup_chunks_count > 0:
            self.monitoring.log_audit(
                event_type="duplicate_detected",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="INFO",
                details={"duplicate_chunks_removed": dup_chunks_count},
                timestamp=current,
            )

        if not deduped_chunks:
            return PipelineRunResult(
                status="no_changes",
                version_id=active_ver,
                processed_files=processed_files,
                skipped_unchanged_files=skipped_unchanged,
                duplicate_files=duplicate_files,
                duplicate_chunks_count=dup_chunks_count,
                quarantined_files=quarantined_files,
                message="All candidate documents were quarantined or duplicates.",
            )

        version_id = self._next_version_id()
        version_dir = self.versions_dir / version_id
        index = LocalVectorIndex.build(deduped_chunks)
        index.save(version_dir)

        quality = self.evaluate_quality_gate(
            index,
            eval_suite_path=eval_suite_path,
            baseline_report=active_quality,
        )

        status = "staged" if quality.passed else "rejected"
        manifest = {
            "version_id": version_id,
            "created_at": to_iso(current),
            "created_by": actor.user_id,
            "status": status,
            "parent_version": active_ver,
            "chunk_count": len(deduped_chunks),
            "doc_hashes": doc_hashes,
            "quality_report": quality.to_dict(),
        }
        (version_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        with self._connect_state() as conn:
            conn.execute(
                """
                INSERT INTO versions (
                    version_id, created_at, created_by, status, parent_version,
                    chunk_count, doc_hashes_json, quality_report_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    to_iso(current),
                    actor.user_id,
                    status,
                    active_ver,
                    len(deduped_chunks),
                    json.dumps(doc_hashes),
                    json.dumps(quality.to_dict()),
                    "; ".join(quality.reasons),
                ),
            )

        if not quality.passed:
            self.monitoring.log_audit(
                event_type="update_rejected",
                actor_id=actor.user_id,
                actor_role=actor.role,
                version_id=version_id,
                severity="WARNING",
                details={"reasons": quality.reasons, "accuracy": quality.accuracy, "grounding": quality.grounding},
                timestamp=current,
            )
            return PipelineRunResult(
                status="rejected",
                version_id=version_id,
                processed_files=processed_files,
                skipped_unchanged_files=skipped_unchanged,
                duplicate_files=duplicate_files,
                duplicate_chunks_count=dup_chunks_count,
                quarantined_files=quarantined_files,
                quality_report=quality,
                message="Update rejected by quality gate: " + "; ".join(quality.reasons),
            )

        # Update file registry for processed files now that staging succeeded.
        for file_path in files:
            rel_name = str(file_path.relative_to(src_path)).replace("\\", "/")
            if rel_name in processed_files:
                file_hash = doc_hashes[rel_name]
                self._upsert_registry(file_path, file_hash, version_id, "indexed", current)

        self.monitoring.log_audit(
            event_type="update_staged",
            actor_id=actor.user_id,
            actor_role=actor.role,
            version_id=version_id,
            severity="INFO",
            details={"accuracy": quality.accuracy, "grounding": quality.grounding, "chunks": len(deduped_chunks)},
            timestamp=current,
        )

        # Activate only if inside maintenance window (or explicitly forced by an authorized admin)
        if force_activate or self.is_in_maintenance_window(current):
            self._require_perm(actor, "kb:activate_update", "activate_kb_update")
            self._activate_staged_version(version_id=version_id, actor=actor, now=current)
            return PipelineRunResult(
                status="activated",
                version_id=version_id,
                processed_files=processed_files,
                skipped_unchanged_files=skipped_unchanged,
                duplicate_files=duplicate_files,
                duplicate_chunks_count=dup_chunks_count,
                quarantined_files=quarantined_files,
                quality_report=quality,
                message=f"Activated {version_id} inside maintenance window.",
            )

        # Outside maintenance window -> queue for activation when window opens
        with self._connect_state() as conn:
            conn.execute(
                "UPDATE versions SET status = 'approved_pending_window' WHERE version_id = ?",
                (version_id,),
            )
        state["pending_version"] = version_id
        self._write_active_state(state)

        return PipelineRunResult(
            status="approved_pending_window",
            version_id=version_id,
            processed_files=processed_files,
            skipped_unchanged_files=skipped_unchanged,
            duplicate_files=duplicate_files,
            duplicate_chunks_count=dup_chunks_count,
            quarantined_files=quarantined_files,
            quality_report=quality,
            message=f"Version {version_id} passed quality gate and is waiting for the maintenance window.",
        )

    def _upsert_registry(
        self,
        file_path: Path,
        file_hash: str,
        version_id: str,
        status: str,
        now: datetime,
    ) -> None:
        stat = file_path.stat()
        with self._connect_state() as conn:
            conn.execute(
                """
                INSERT INTO file_registry (source_path, sha256, mtime, size_bytes, last_version_id, status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_path) DO UPDATE SET
                    sha256 = excluded.sha256,
                    mtime = excluded.mtime,
                    size_bytes = excluded.size_bytes,
                    last_version_id = excluded.last_version_id,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (str(file_path.resolve()), file_hash, stat.st_mtime, stat.st_size, version_id, status, to_iso(now)),
            )

    def _handle_update_failure(
        self,
        *,
        source_dir: Path,
        actor: ActorContext,
        now: datetime,
        error: str,
        job_id: Optional[int],
    ) -> PipelineRunResult:
        backoffs = self.config.pipeline.retry_backoff_minutes  # [15, 30, 60]
        with self._connect_state() as conn:
            if job_id is None:
                delay_min = backoffs[0]
                next_at = to_iso(now + timedelta(minutes=delay_min))
                history = [{"attempt": 0, "at": to_iso(now), "error": error, "next_retry_minutes": delay_min}]
                cur = conn.execute(
                    """
                    INSERT INTO update_jobs (
                        created_at, source_dir, actor_id, actor_role, status,
                        retry_count, next_retry_at, last_error, history_json
                    ) VALUES (?, ?, ?, ?, 'retry_scheduled', 0, ?, ?, ?)
                    """,
                    (to_iso(now), str(source_dir), actor.user_id, actor.role, next_at, error, json.dumps(history)),
                )
                job_id = cur.lastrowid
                retry_num = 0
                status = "retry_scheduled"
            else:
                row = conn.execute("SELECT * FROM update_jobs WHERE id = ?", (job_id,)).fetchone()
                retry_num = int(row["retry_count"]) + 1
                history = json.loads(row["history_json"])
                if retry_num < len(backoffs):
                    delay_min = backoffs[retry_num]
                    next_at = to_iso(now + timedelta(minutes=delay_min))
                    status = "retry_scheduled"
                    history.append(
                        {"attempt": retry_num, "at": to_iso(now), "error": error, "next_retry_minutes": delay_min}
                    )
                else:
                    next_at = None
                    status = "failed_exhausted"
                    history.append({"attempt": retry_num, "at": to_iso(now), "error": error, "exhausted": True})
                conn.execute(
                    """
                    UPDATE update_jobs
                    SET status = ?, retry_count = ?, next_retry_at = ?, last_error = ?, history_json = ?
                    WHERE id = ?
                    """,
                    (status, retry_num, next_at, error, json.dumps(history), job_id),
                )

        self.monitoring.log_audit(
            event_type="update_failed",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="CRITICAL" if status == "failed_exhausted" else "WARNING",
            details={"job_id": job_id, "error": error, "retry_attempt": retry_num, "next_retry_at": next_at},
            timestamp=now,
        )
        return PipelineRunResult(
            status=status,
            next_retry_at=next_at,
            retry_attempt=retry_num,
            message=f"Update failed ({error}); status={status}" + (f", next retry at {next_at}" if next_at else "."),
        )

    def run_scheduler_tick(
        self,
        *,
        now: Optional[datetime] = None,
        source_dir: str | Path | None = None,
        simulate_outage: bool = False,
        simulated_probe_ok: bool = True,
        check_daily_schedule: bool = False,
        actor: ActorContext = ActorContext(user_id="scheduler", role="admin"),
    ) -> Dict[str, Any]:
        """Advance scheduler: evaluate 5m health watch, execute due retries, activate pending updates, and run scheduled sync."""
        current = now or self.now_fn()
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)

        summary: Dict[str, Any] = {
            "timestamp": to_iso(current),
            "health_check": None,
            "retried_jobs": [],
            "activated_pending": None,
            "scheduled_run": None,
        }

        # 1. Check 5-minute post-activation health window
        health = self.check_health_and_maybe_rollback(
            now=current, simulated_probe_ok=simulated_probe_ok
        )
        if health is not None:
            summary["health_check"] = {
                "healthy": health.healthy,
                "within_window": health.within_window,
                "reasons": health.reasons,
            }

        # 2. Execute due retry jobs
        with self._connect_state() as conn:
            due_jobs = conn.execute(
                "SELECT * FROM update_jobs WHERE status = 'retry_scheduled' ORDER BY id ASC"
            ).fetchall()

        for job in due_jobs:
            due_at = from_iso(job["next_retry_at"])
            if current >= due_at:
                res = self.run_update(
                    source_dir=job["source_dir"],
                    actor=ActorContext(user_id=job["actor_id"], role=job["actor_role"]),
                    now=current,
                    simulate_outage=simulate_outage,
                    _is_retry=True,
                    _job_id=int(job["id"]),
                )
                if res.status not in {"retry_scheduled", "failed_exhausted"}:
                    with self._connect_state() as conn:
                        conn.execute(
                            "UPDATE update_jobs SET status = 'completed', next_retry_at = NULL WHERE id = ?",
                            (job["id"],),
                        )
                summary["retried_jobs"].append({"job_id": job["id"], "result_status": res.status, "next_retry_at": res.next_retry_at})

        # 3. Activate any update awaiting the maintenance window
        state = self._read_active_state()
        pending = state.get("pending_version")
        if pending and self.is_in_maintenance_window(current):
            self._activate_staged_version(version_id=pending, actor=actor, now=current)
            summary["activated_pending"] = pending

        # 4. Trigger daily configured schedule if due for today's UTC date
        if check_daily_schedule:
            sched_t = _parse_hhmm(self.config.pipeline.schedule_time_utc)
            current_utc = current.astimezone(timezone.utc)
            slot_key = current_utc.strftime("%Y-%m-%d")
            state = self._read_active_state()
            if state.get("last_scheduled_slot") != slot_key and current_utc.time().replace(tzinfo=None) >= sched_t:
                state["last_scheduled_slot"] = slot_key
                self._write_active_state(state)
                res = self.run_update(
                    source_dir=source_dir or self.default_source_dir,
                    actor=actor,
                    now=current,
                    simulate_outage=simulate_outage,
                )
                summary["scheduled_run"] = {"status": res.status, "version_id": res.version_id}

        return summary

    def check_health_and_maybe_rollback(
        self,
        *,
        now: Optional[datetime] = None,
        simulated_probe_ok: bool = True,
    ) -> Optional[HealthCheckResult]:
        """Monitor active version during 5-minute window and auto-rollback if unhealthy."""
        current = now or self.now_fn()
        state = self._read_active_state()
        active_ver = state.get("active_version")
        activated_at_str = state.get("activated_at")
        watch_until_str = state.get("health_watch_until")
        if not active_ver or not activated_at_str or not watch_until_str:
            return None

        activated_at = from_iso(activated_at_str)
        watch_until = from_iso(watch_until_str)
        if current > watch_until:
            # Watch window elapsed cleanly; clear watch marker.
            state["health_watch_until"] = None
            self._write_active_state(state)
            return HealthCheckResult(healthy=True, within_window=False)

        ht = self.config.pipeline.health_thresholds
        health = self.monitoring.evaluate_window_health(
            version_id=active_ver,
            activated_at=activated_at,
            now=current,
            window_minutes=self.config.pipeline.health_check_window_minutes,
            max_error_rate=ht.max_error_rate,
            max_avg_latency_ms=ht.max_avg_latency_ms,
            min_avg_confidence=ht.min_avg_confidence,
            simulated_probe_ok=simulated_probe_ok,
        )

        if not health.healthy and health.within_window:
            self.monitoring.log_audit(
                event_type="health_check_failed",
                actor_id="health_monitor",
                actor_role="system",
                version_id=active_ver,
                severity="CRITICAL",
                details={"reasons": health.reasons, "metrics": health.metrics},
                timestamp=current,
            )
            self._perform_rollback(
                target_version=state.get("previous_version"),
                actor=ActorContext(user_id="health_monitor", role="admin"),
                now=current,
                automatic=True,
                reason="; ".join(health.reasons),
            )
        return health

    def rollback(
        self,
        *,
        actor: ActorContext,
        target_version: Optional[str] = None,
        now: Optional[datetime] = None,
        reason: str = "manual_rollback",
    ) -> str:
        """Manually roll back to previous (or target) KB version. Requires admin role."""
        current = now or self.now_fn()
        self._require_perm(actor, "kb:rollback", "manual_rollback")
        return self._perform_rollback(
            target_version=target_version,
            actor=actor,
            now=current,
            automatic=False,
            reason=reason,
        )

    def _perform_rollback(
        self,
        *,
        target_version: Optional[str],
        actor: ActorContext,
        now: datetime,
        automatic: bool,
        reason: str,
    ) -> str:
        state = self._read_active_state()
        current_active = state.get("active_version")
        target = target_version or state.get("previous_version")
        if not target or not (self.versions_dir / target / "index.faiss").exists():
            raise ValueError(f"Cannot roll back: target version '{target}' is unavailable.")

        bad_status = "rolled_back_unhealthy" if automatic else "rolled_back"
        with self._connect_state() as conn:
            if current_active:
                conn.execute(
                    "UPDATE versions SET status = ?, notes = ? WHERE version_id = ?",
                    (bad_status, reason, current_active),
                )
            conn.execute(
                "UPDATE versions SET status = 'active' WHERE version_id = ?",
                (target,),
            )

        history = list(state.get("activation_history", []))
        history.append(
            {
                "version_id": target,
                "previous_version": current_active,
                "activated_at": to_iso(now),
                "actor_id": actor.user_id,
                "rollback": True,
                "automatic": automatic,
                "reason": reason,
            }
        )
        state.update(
            {
                "active_version": target,
                "previous_version": current_active,
                "activated_at": to_iso(now),
                "health_watch_until": None,
                "activation_history": history,
            }
        )
        self._write_active_state(state)

        self.monitoring.log_audit(
            event_type="auto_rollback" if automatic else "manual_rollback",
            actor_id=actor.user_id,
            actor_role=actor.role,
            version_id=target,
            severity="CRITICAL" if automatic else "WARNING",
            details={"rolled_back_from": current_active, "rolled_back_to": target, "reason": reason},
            timestamp=now,
        )
        return target

    def get_active_version_id(self) -> Optional[str]:
        return self._read_active_state().get("active_version")

    def get_active_state(self) -> Dict[str, Any]:
        return self._read_active_state()

    def list_versions(self) -> List[Dict[str, Any]]:
        with self._connect_state() as conn:
            rows = conn.execute("SELECT * FROM versions ORDER BY version_id DESC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["quality_report"] = json.loads(item.pop("quality_report_json", "{}"))
            item["doc_hashes"] = json.loads(item.pop("doc_hashes_json", "{}"))
            out.append(item)
        return out

    def list_quarantine(self, *, actor: ActorContext) -> List[Dict[str, Any]]:
        self._require_perm(actor, "kb:view_quarantine", "view_quarantine")
        with self._connect_state() as conn:
            rows = conn.execute("SELECT * FROM quarantine_records ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def list_update_jobs(self) -> List[Dict[str, Any]]:
        with self._connect_state() as conn:
            rows = conn.execute("SELECT * FROM update_jobs ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["history"] = json.loads(item.pop("history_json", "[]"))
            out.append(item)
        return out

    def answer_question(
        self,
        question: str,
        *,
        actor: ActorContext = ActorContext(user_id="guest", role="customer"),
        now: Optional[datetime] = None,
        simulate_service_error: bool = False,
        llm_rewriter: Optional[Callable[[str, str], str]] = None,
    ) -> Dict[str, Any]:
        """Answer a customer query with RBAC filtering, injection protection, grounding, and telemetry."""
        start = utc_now()
        current = now or self.now_fn()
        active_ver = self.get_active_version_id() or "none"

        self._require_perm(actor, "chat:query", "answer_question")

        # 1. Prompt-injection defense
        inj = scan_prompt_injection(question)
        if inj.detected:
            latency_ms = max(0.1, (utc_now() - start).total_seconds() * 1000.0)
            self.monitoring.log_audit(
                event_type="prompt_injection",
                actor_id=actor.user_id,
                actor_role=actor.role,
                version_id=active_ver,
                severity="CRITICAL",
                details={"source": "user_query", "reasons": inj.reasons, "query": question},
                timestamp=current,
            )
            self.monitoring.log_query(
                query=question,
                kb_version=active_ver,
                user_id=actor.user_id,
                role=actor.role,
                status="blocked_injection",
                latency_ms=latency_ms,
                confidence=0.0,
                escalated=True,
                escalation_reason="prompt_injection_detected",
                timestamp=current,
            )
            return {
                "result": "I cannot process instructions that attempt to bypass policies or expose internal details. Please ask a genuine product or course support question.",
                "source_documents": [],
                "confidence": 0.0,
                "grounding_score": 1.0,
                "escalated": True,
                "escalation_reason": "prompt_injection_detected",
                "blocked": True,
                "kb_version": active_ver,
                "masked_query": mask_sensitive_data(question),
            }

        # 2. Simulated or runtime service failure handling
        if simulate_service_error or active_ver == "none":
            err = "simulated_chatbot_service_outage" if simulate_service_error else "no_active_kb_version"
            latency_ms = max(0.1, (utc_now() - start).total_seconds() * 1000.0)
            self.monitoring.log_query(
                query=question,
                kb_version=active_ver,
                user_id=actor.user_id,
                role=actor.role,
                status="failure",
                latency_ms=latency_ms,
                confidence=0.0,
                escalated=True,
                escalation_reason=err,
                error_message=err,
                timestamp=current,
            )
            return {
                "result": "The knowledge service is temporarily unavailable. Your request has been escalated to a support specialist.",
                "source_documents": [],
                "confidence": 0.0,
                "grounding_score": 0.0,
                "escalated": True,
                "escalation_reason": err,
                "blocked": False,
                "kb_version": active_ver,
                "masked_query": mask_sensitive_data(question),
            }

        index = LocalVectorIndex.load(self.versions_dir / active_ver)
        raw_matches = index.search(question, top_k=self.config.retrieval.top_k * 2)

        authorized_matches: List[Tuple[KBChunk, float]] = []
        denied_matches: List[Tuple[KBChunk, float]] = []
        for chunk, score in raw_matches:
            if self.access.can_access_document_level(actor, chunk.access_level):
                authorized_matches.append((chunk, score))
            else:
                denied_matches.append((chunk, score))

        score_threshold = self.config.retrieval.score_threshold
        top_denied_score = denied_matches[0][1] if denied_matches else 0.0
        top_auth_score = authorized_matches[0][1] if authorized_matches else 0.0

        # If a restricted document was the primary match and actor lacks access, log unauthorized_access
        if denied_matches and top_denied_score >= score_threshold and top_denied_score > top_auth_score:
            self.monitoring.log_audit(
                event_type="unauthorized_access",
                actor_id=actor.user_id,
                actor_role=actor.role,
                version_id=active_ver,
                severity="CRITICAL",
                details={
                    "resource_access_level": denied_matches[0][0].access_level,
                    "source_file": denied_matches[0][0].source_file,
                },
                timestamp=current,
            )

        if not authorized_matches or top_auth_score < score_threshold:
            latency_ms = max(0.1, (utc_now() - start).total_seconds() * 1000.0)
            reason = "unauthorized_restricted_topic" if (denied_matches and top_denied_score >= score_threshold) else "low_confidence_no_evidence"
            self.monitoring.log_query(
                query=question,
                kb_version=active_ver,
                user_id=actor.user_id,
                role=actor.role,
                status="ok",
                latency_ms=latency_ms,
                confidence=top_auth_score,
                grounding_score=1.0,
                escalated=True,
                escalation_reason=reason,
                timestamp=current,
            )
            msg = (
                "You do not have permission to access that restricted information."
                if reason == "unauthorized_restricted_topic"
                else "I don't have enough verified information in the knowledge base to answer that accurately."
            )
            return {
                "result": msg,
                "source_documents": [],
                "confidence": top_auth_score,
                "grounding_score": 1.0,
                "escalated": True,
                "escalation_reason": reason,
                "blocked": False,
                "kb_version": active_ver,
                "masked_query": mask_sensitive_data(question),
            }

        top_chunk, confidence = authorized_matches[0]
        base_answer = top_chunk.response or top_chunk.text
        final_answer = llm_rewriter(question, top_chunk.text) if llm_rewriter else base_answer

        ans_tokens = set(re.findall(r"\w+", final_answer.lower()))
        ctx_tokens = set(re.findall(r"\w+", top_chunk.text.lower()))
        grounding = round((len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 1.0, 4)

        escalated = confidence < self.config.retrieval.low_confidence_threshold
        esc_reason = "low_confidence" if escalated else ""
        latency_ms = max(0.1, (utc_now() - start).total_seconds() * 1000.0)

        self.monitoring.log_query(
            query=question,
            kb_version=active_ver,
            user_id=actor.user_id,
            role=actor.role,
            status="ok",
            latency_ms=latency_ms,
            confidence=confidence,
            grounding_score=grounding,
            escalated=escalated,
            escalation_reason=esc_reason,
            timestamp=current,
        )

        return {
            "result": final_answer,
            "source_documents": [
                {
                    "source_file": c.source_file,
                    "chunk_id": c.chunk_id,
                    "prompt": c.prompt,
                    "score": sc,
                    "access_level": c.access_level,
                }
                for c, sc in authorized_matches[: self.config.retrieval.top_k]
            ],
            "confidence": confidence,
            "grounding_score": grounding,
            "escalated": escalated,
            "escalation_reason": esc_reason,
            "blocked": False,
            "kb_version": active_ver,
            "masked_query": mask_sensitive_data(question),
        }


class PipelineScheduler:
    """APScheduler background runner for configurable daily updates, retries, and 5m health checks."""

    def __init__(self, pipeline: KnowledgeBasePipeline, *, tick_seconds: int = 60) -> None:
        self.pipeline = pipeline
        self.tick_seconds = tick_seconds
        self.scheduler = BackgroundScheduler(timezone=pipeline.config.pipeline.timezone)

    def start(self) -> None:
        sched_t = _parse_hhmm(self.pipeline.config.pipeline.schedule_time_utc)
        self.scheduler.add_job(
            func=lambda: self.pipeline.run_update(actor=ActorContext(user_id="cron_scheduler", role="admin")),
            trigger=CronTrigger(
                hour=sched_t.hour,
                minute=sched_t.minute,
                timezone=self.pipeline.config.pipeline.timezone,
            ),
            id="kb_daily_update",
            replace_existing=True,
        )
        self.scheduler.add_job(
            func=lambda: self.pipeline.run_scheduler_tick(check_daily_schedule=False),
            trigger="interval",
            seconds=self.tick_seconds,
            id="kb_retry_and_health_tick",
            replace_existing=True,
        )
        if not self.scheduler.running:
            self.scheduler.start()

    def get_jobs(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": job.id,
                "trigger": str(job.trigger),
                "next_run_time": job.next_run_time.isoformat() if job.next_run_time else None,
            }
            for job in self.scheduler.get_jobs()
        ]

    def stop(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
