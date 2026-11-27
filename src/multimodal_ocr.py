"""Multimodal customer support analyzer: file safety, blur detection, RapidOCR/PDF extraction,
evidence cross-checking, prompt-injection defense, >30s background queue, and retention cleanup.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time as time_mod
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image
from rapidfuzz import fuzz

from src.config_loader import AppConfig, load_config
from src.monitoring import MonitoringStore, from_iso, to_iso, utc_now
from src.security import ActorContext, mask_sensitive_data, mask_structure, scan_prompt_injection

_RAPID_OCR_INSTANCE: Any = None


def _get_rapid_ocr() -> Any:
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


def default_ocr_image(image_rgb: np.ndarray) -> Tuple[str, float, List[str]]:
    """Run RapidOCR on an RGB numpy image array, returning (joined_text, avg_confidence, lines)."""
    ocr = _get_rapid_ocr()
    result, _ = ocr(image_rgb)
    if not result:
        return "", 0.0, []
    lines: List[str] = []
    confs: List[float] = []
    for entry in result:
        if len(entry) >= 3:
            text = str(entry[1]).strip()
            conf = float(entry[2])
            if text:
                lines.append(text)
                confs.append(conf)
    avg_conf = (sum(confs) / len(confs)) if confs else 0.0
    return "\n".join(lines), round(avg_conf, 4), lines


@dataclass
class ExtractedEvidence:
    order_ids: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    amounts: List[str] = field(default_factory=list)
    product_info: List[str] = field(default_factory=list)
    error_codes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, List[str]]:
        return {
            "order_ids": self.order_ids,
            "dates": self.dates,
            "amounts": self.amounts,
            "product_info": self.product_info,
            "error_codes": self.error_codes,
        }


@dataclass
class EvidenceConflict:
    field: str
    customer_value: str
    document_value: str
    detail: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "field": self.field,
            "customer_value": self.customer_value,
            "document_value": self.document_value,
            "detail": self.detail,
        }


@dataclass
class MultimodalAnalysisResult:
    status: str
    file_id: Optional[str]
    file_type: str
    extracted: Optional[ExtractedEvidence]
    message_claims: ExtractedEvidence
    conflicts: List[EvidenceConflict] = field(default_factory=list)
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    ocr_text_preview: str = ""
    response_text: str = ""
    job_id: Optional[str] = None
    notification: Optional[str] = None
    masked_log_entry: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "file_id": self.file_id,
            "file_type": self.file_type,
            "extracted": self.extracted.to_dict() if self.extracted else None,
            "message_claims": self.message_claims.to_dict(),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "quality_metrics": self.quality_metrics,
            "ocr_text_preview": self.ocr_text_preview,
            "response_text": self.response_text,
            "job_id": self.job_id,
            "notification": self.notification,
            "masked_log_entry": self.masked_log_entry,
        }


_ORDER_PATTERNS = [
    re.compile(r"\b(?:ORD|INV|TXN)[-_]?\d{3,12}\b", re.IGNORECASE),
    re.compile(r"(?:order|invoice)\s*(?:id|no|number|#)?\s*[:#-]?\s*([A-Z0-9]{2,6}[-_]?\d{3,10}|\d{5,12})\b", re.IGNORECASE),
]
_ISO_DATE_RE = re.compile(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b")
_TEXT_DATE_RE = re.compile(
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?:(?:USD|INR|EUR|GBP|Rs\.?)\s*[\d,]+(?:\.\d{1,2})?|[₹$€£]\s*[\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_ERROR_CODE_PATTERNS = [
    re.compile(r"\b(?:ERR(?:OR)?[-_ ]?\d{2,6}|E_[A-Z0-9_]{3,25}|SQL_[A-Z0-9_]{3,25})\b", re.IGNORECASE),
    re.compile(r"\bHTTP\s*([45]\d{2})\b", re.IGNORECASE),
    re.compile(r"error\s*(?:code)?\s*[:#-]\s*([A-Z0-9_-]{3,20})", re.IGNORECASE),
]
_PRODUCT_LINE_RE = re.compile(
    r"(?:product|course|item|plan)\s*[:=-]\s*([^\n\r,;]{2,60})",
    re.IGNORECASE,
)
_SKU_RE = re.compile(r"\bSKU[-_ ]?[A-Z0-9]{2,12}\b", re.IGNORECASE)
_KNOWN_PRODUCTS = [
    "Power BI",
    "Tableau",
    "Excel",
    "Python",
    "SQL",
    "AI Bootcamp",
    "Gen AI Bootcamp",
    "Data Science Bootcamp",
    "Nullclass",
    "AtliQ Hardware",
    "Power Pivot",
]

_UNSAFE_MAGIC_PREFIXES = (
    b"MZ",        # Windows PE/EXE/DLL
    b"\x7fELF",   # Linux ELF binary
    b"#!",        # Shell script
    b"PK\x03\x04",
    b"<!DOCTYPE",
    b"<html",
    b"<script",
    b"<?php",
)
_UNSAFE_PDF_TOKENS = (b"/JavaScript", b"/JS", b"/Launch", b"/OpenAction", b"/RichMedia", b"/EmbeddedFile")


def _normalize_date(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip()).replace(",", "")
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y", "%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return cleaned


def _parse_amount(raw: str) -> Tuple[str, Optional[float]]:
    txt = raw.strip()
    upper = txt.upper()
    currency = "AMT"
    if "$" in txt or "USD" in upper:
        currency = "USD"
    elif "₹" in txt or "RS" in upper or "INR" in upper:
        currency = "INR"
    elif "€" in txt or "EUR" in upper:
        currency = "EUR"
    elif "£" in txt or "GBP" in upper:
        currency = "GBP"
    num_match = re.search(r"[\d,]+(?:\.\d{1,2})?", txt)
    val = float(num_match.group(0).replace(",", "")) if num_match else None
    return currency, val


def _dedupe_preserve(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        key = item.strip().upper()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def extract_structured_fields(text: str) -> ExtractedEvidence:
    """Extract order IDs, dates, amounts, product info, and error codes without inventing missing values."""
    if not text or not text.strip():
        return ExtractedEvidence()

    order_ids: List[str] = []
    for pat in _ORDER_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(1) if m.lastindex else m.group(0)
            if val and any(ch.isdigit() for ch in val):
                order_ids.append(val.upper())

    dates: List[str] = []
    for pat in (_ISO_DATE_RE, _DMY_DATE_RE, _TEXT_DATE_RE):
        for m in pat.finditer(text):
            dates.append(_normalize_date(m.group(1)))

    amounts: List[str] = []
    for m in _AMOUNT_RE.finditer(text):
        amounts.append(re.sub(r"\s+", " ", m.group(0).strip()))

    error_codes: List[str] = []
    for pat in _ERROR_CODE_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(1) if m.lastindex else m.group(0)
            if pat is _ERROR_CODE_PATTERNS[1]:
                val = f"HTTP-{val}"
            error_codes.append(val.strip().upper())

    products: List[str] = []
    for m in _PRODUCT_LINE_RE.finditer(text):
        candidate = m.group(1).strip()
        # Strip trailing OCR labels that may have merged onto the same line
        candidate = re.split(r"\b(?:order|invoice|date|amount|total|error)\b", candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip(" :,-")
        if candidate:
            products.append(candidate)
    for m in _SKU_RE.finditer(text):
        products.append(m.group(0).upper())
    lower_txt = text.lower()
    for known in _KNOWN_PRODUCTS:
        if known.lower() in lower_txt:
            products.append(known)

    return ExtractedEvidence(
        order_ids=_dedupe_preserve(order_ids),
        dates=_dedupe_preserve(dates),
        amounts=_dedupe_preserve(amounts),
        product_info=_dedupe_preserve(products),
        error_codes=_dedupe_preserve(error_codes),
    )


def compare_evidence(
    message_claims: ExtractedEvidence,
    doc_evidence: ExtractedEvidence,
) -> List[EvidenceConflict]:
    """Compare customer message claims against OCR/PDF extracted fields."""
    conflicts: List[EvidenceConflict] = []

    if message_claims.order_ids and doc_evidence.order_ids:
        doc_set = {x.upper() for x in doc_evidence.order_ids}
        if not (set(x.upper() for x in message_claims.order_ids) & doc_set):
            conflicts.append(
                EvidenceConflict(
                    field="order_id",
                    customer_value=", ".join(message_claims.order_ids),
                    document_value=", ".join(doc_evidence.order_ids),
                    detail=f"Customer mentioned order ID {', '.join(message_claims.order_ids)}, but file shows {', '.join(doc_evidence.order_ids)}.",
                )
            )

    if message_claims.dates and doc_evidence.dates:
        if not (set(message_claims.dates) & set(doc_evidence.dates)):
            conflicts.append(
                EvidenceConflict(
                    field="date",
                    customer_value=", ".join(message_claims.dates),
                    document_value=", ".join(doc_evidence.dates),
                    detail=f"Customer mentioned date {', '.join(message_claims.dates)}, but file shows {', '.join(doc_evidence.dates)}.",
                )
            )

    if message_claims.amounts and doc_evidence.amounts:
        msg_parsed = [_parse_amount(a) for a in message_claims.amounts]
        doc_parsed = [_parse_amount(a) for a in doc_evidence.amounts]
        matched = False
        for mc, mv in msg_parsed:
            for dc, dv in doc_parsed:
                if mv is not None and dv is not None and abs(mv - dv) < 0.01 and (mc == dc or mc == "AMT" or dc == "AMT"):
                    matched = True
        if not matched:
            conflicts.append(
                EvidenceConflict(
                    field="amount",
                    customer_value=", ".join(message_claims.amounts),
                    document_value=", ".join(doc_evidence.amounts),
                    detail=f"Customer stated amount {', '.join(message_claims.amounts)}, but file shows {', '.join(doc_evidence.amounts)}.",
                )
            )

    if message_claims.error_codes and doc_evidence.error_codes:
        if not (set(message_claims.error_codes) & set(doc_evidence.error_codes)):
            conflicts.append(
                EvidenceConflict(
                    field="error_code",
                    customer_value=", ".join(message_claims.error_codes),
                    document_value=", ".join(doc_evidence.error_codes),
                    detail=f"Customer reported error {', '.join(message_claims.error_codes)}, but file shows {', '.join(doc_evidence.error_codes)}.",
                )
            )

    if message_claims.product_info and doc_evidence.product_info:
        best_sim = max(
            max(
                fuzz.token_set_ratio(mp.lower(), dp.lower()),
                fuzz.ratio(mp.lower().replace(" ", ""), dp.lower().replace(" ", "")),
            )
            for mp in message_claims.product_info
            for dp in doc_evidence.product_info
        )
        if best_sim < 55:
            conflicts.append(
                EvidenceConflict(
                    field="product_info",
                    customer_value=", ".join(message_claims.product_info),
                    document_value=", ".join(doc_evidence.product_info),
                    detail=f"Customer mentioned product {', '.join(message_claims.product_info)}, but file shows {', '.join(doc_evidence.product_info)}.",
                )
            )

    return conflicts


class MultimodalProcessor:
    """Handles multimodal validation, OCR, evidence comparison, async >30s queue, and file retention."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        now_fn: Callable[[], datetime] = utc_now,
        ocr_fn: Callable[[np.ndarray], Tuple[str, float, List[str]]] = default_ocr_image,
        monitoring: Optional[MonitoringStore] = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        self.config: AppConfig = load_config(config_path or (self.project_root / "config" / "pipeline_config.yaml"))
        self.now_fn = now_fn
        self.ocr_fn = ocr_fn

        self.store_dir = self.project_root / "kb_store"
        self.uploads_dir = self.store_dir / "uploads"
        self.db_path = self.store_dir / "multimodal.db"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.monitoring = monitoring or MonitoringStore(self.store_dir / "monitoring.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploaded_files (
                    file_id TEXT PRIMARY KEY,
                    original_name TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    deleted_at TEXT,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS multimodal_jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    file_id TEXT,
                    stored_path TEXT,
                    masked_message TEXT NOT NULL,
                    raw_message_for_worker TEXT NOT NULL,
                    status TEXT NOT NULL,
                    notification TEXT NOT NULL,
                    result_json TEXT,
                    completed_at TEXT
                )
                """
            )

    def validate_file_safety(self, filename: str, raw_bytes: bytes) -> Tuple[bool, str]:
        """Verify extension, size, magic bytes, and absence of unsafe active payloads."""
        mm = self.config.multimodal
        if not raw_bytes:
            return False, "empty_file"
        if len(raw_bytes) > mm.max_file_size_mb * 1024 * 1024:
            return False, "file_exceeds_max_size"

        ext = Path(filename).suffix.lower()
        if ext not in [e.lower() for e in mm.allowed_extensions]:
            return False, f"disallowed_extension:{ext or 'none'}"

        head = raw_bytes[:64]
        head_lower = head.lstrip().lower()
        for prefix in _UNSAFE_MAGIC_PREFIXES:
            if head.startswith(prefix) or head_lower.startswith(prefix.lower()):
                return False, "unsafe_magic_header_detected"

        if ext == ".png" and not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return False, "invalid_png_magic_bytes"
        if ext in {".jpg", ".jpeg"} and not raw_bytes.startswith(b"\xff\xd8\xff"):
            return False, "invalid_jpeg_magic_bytes"
        if ext == ".webp" and not (raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP"):
            return False, "invalid_webp_magic_bytes"
        if ext == ".pdf":
            if not raw_bytes.startswith(b"%PDF-"):
                return False, "invalid_pdf_magic_bytes"
            for tok in _UNSAFE_PDF_TOKENS:
                if tok in raw_bytes:
                    return False, f"unsafe_pdf_active_content:{tok.decode('ascii', errors='ignore')}"
            try:
                doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
                doc.close()
            except Exception as exc:
                return False, f"corrupted_pdf:{exc}"
            return True, "ok"

        # Verify image container integrity cleanly
        try:
            from io import BytesIO

            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except Exception as exc:
            return False, f"corrupted_image:{exc}"

        return True, "ok"

    def _inspect_image_bytes(self, raw_bytes: bytes) -> Dict[str, Any]:
        from io import BytesIO

        with Image.open(BytesIO(raw_bytes)) as img:
            metadata_parts = [f"{k}:{v}" for k, v in (img.info or {}).items() if isinstance(v, (str, bytes))]
            try:
                exif = img.getexif()
                for tag_id, val in exif.items():
                    if isinstance(val, (str, bytes)):
                        metadata_parts.append(f"exif_{tag_id}:{val}")
            except Exception:
                pass
            rgb = img.convert("RGB")
            arr = np.array(rgb)

        height, width = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness_std = float(np.std(gray))
        ocr_text, avg_conf, lines = self.ocr_fn(arr)

        return {
            "width": width,
            "height": height,
            "laplacian_variance": round(lap_var, 2),
            "brightness_std": round(brightness_std, 2),
            "ocr_text": ocr_text,
            "avg_ocr_confidence": avg_conf,
            "lines": lines,
            "metadata_text": "\n".join(str(x) for x in metadata_parts),
        }

    def _inspect_pdf_bytes(self, raw_bytes: bytes) -> Dict[str, Any]:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        meta_text = "\n".join(f"{k}:{v}" for k, v in (doc.metadata or {}).items() if v)
        native_texts: List[str] = []
        ocr_texts: List[str] = []
        lap_vars: List[float] = []
        confs: List[float] = []
        width, height = 0, 0

        for page in doc:
            page_txt = page.get_text("text").strip()
            if page_txt:
                native_texts.append(page_txt)
            # Run OCR if page has little/no digital text (e.g., scanned invoice PDF)
            if len(page_txt) < 25:
                pix = page.get_pixmap(dpi=180)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                arr = np.array(img)
                width, height = max(width, pix.width), max(height, pix.height)
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                lap_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                o_txt, o_conf, _ = self.ocr_fn(arr)
                if o_txt:
                    ocr_texts.append(o_txt)
                    confs.append(o_conf)
        doc.close()

        combined = "\n".join(native_texts + ocr_texts).strip()
        return {
            "width": width,
            "height": height,
            "laplacian_variance": round(min(lap_vars), 2) if lap_vars else None,
            "brightness_std": None,
            "ocr_text": combined,
            "avg_ocr_confidence": round(sum(confs) / len(confs), 4) if confs else (1.0 if native_texts else 0.0),
            "used_ocr": bool(ocr_texts or not native_texts),
            "metadata_text": meta_text,
        }

    def _save_upload_record(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        now: datetime,
    ) -> Tuple[str, Path, datetime]:
        file_id = uuid.uuid4().hex[:12]
        safe_name = Path(filename).name
        stored_path = self.uploads_dir / f"{file_id}_{safe_name}"
        stored_path.write_bytes(raw_bytes)
        expires_at = now + timedelta(hours=self.config.multimodal.retention_hours)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO uploaded_files (
                    file_id, original_name, stored_path, sha256, uploaded_at, expires_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'active')
                """,
                (file_id, safe_name, str(stored_path), sha256, to_iso(now), to_iso(expires_at)),
            )
        return file_id, stored_path, expires_at

    def purge_expired_uploads(self, *, now: Optional[datetime] = None) -> List[str]:
        """Delete uploaded files past their configured retention period."""
        current = now or self.now_fn()
        deleted_ids: List[str] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_id, original_name, stored_path, expires_at FROM uploaded_files WHERE status = 'active'"
            ).fetchall()

            for row in rows:
                exp = from_iso(row["expires_at"])
                if current >= exp:
                    p = Path(row["stored_path"])
                    if p.exists():
                        p.unlink(missing_ok=True)
                    conn.execute(
                        "UPDATE uploaded_files SET status = 'deleted_expired', deleted_at = ? WHERE file_id = ?",
                        (to_iso(current), row["file_id"]),
                    )
                    deleted_ids.append(row["file_id"])
                    self.monitoring.log_audit(
                        event_type="retention_cleanup",
                        actor_id="retention_sweeper",
                        actor_role="system",
                        severity="INFO",
                        details={"file_id": row["file_id"], "file": row["original_name"]},
                        timestamp=current,
                    )
        return deleted_ids

    def get_uploaded_file_status(self, file_id: str, *, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        self.purge_expired_uploads(now=now)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM uploaded_files WHERE file_id = ?", (file_id,)).fetchone()
        return dict(row) if row else None

    def _enqueue_background_job(
        self,
        *,
        actor: ActorContext,
        file_id: Optional[str],
        stored_path: Optional[Path],
        message: str,
        now: datetime,
    ) -> MultimodalAnalysisResult:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        masked_msg = mask_sensitive_data(message)
        notification = (
            f"Processing exceeded {int(self.config.multimodal.processing_timeout_seconds)} seconds, "
            f"so request {job_id} was moved to the background queue. We will notify you once analysis is ready."
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO multimodal_jobs (
                    job_id, created_at, actor_id, actor_role, file_id, stored_path,
                    masked_message, raw_message_for_worker, status, notification
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    job_id,
                    to_iso(now),
                    actor.user_id,
                    actor.role,
                    file_id,
                    str(stored_path) if stored_path else None,
                    masked_msg,
                    message,
                    notification,
                ),
            )

        self.monitoring.log_audit(
            event_type="multimodal_queued",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="INFO",
            details={"job_id": job_id, "file_id": file_id, "message": masked_msg},
            timestamp=now,
        )
        return MultimodalAnalysisResult(
            status="queued_background",
            file_id=file_id,
            file_type="queued",
            extracted=None,
            message_claims=extract_structured_fields(message),
            response_text=notification,
            job_id=job_id,
            notification=notification,
            masked_log_entry={"actor": actor.user_id, "masked_message": masked_msg, "job_id": job_id},
        )

    def process_queued_job(self, job_id: str, *, now: Optional[datetime] = None) -> MultimodalAnalysisResult:
        """Execute a background-queued multimodal request and store completion notification."""
        current = now or self.now_fn()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM multimodal_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            raise ValueError(f"Unknown multimodal job '{job_id}'.")

        stored = Path(row["stored_path"]) if row["stored_path"] else None
        raw_bytes = stored.read_bytes() if (stored and stored.exists()) else None
        filename = stored.name if stored else ""

        result = self.analyze_submission(
            message=row["raw_message_for_worker"],
            filename=filename if raw_bytes is not None else None,
            raw_bytes=raw_bytes,
            actor=ActorContext(user_id=row["actor_id"], role=row["actor_role"]),
            now=current,
            _from_worker=True,
        )
        done_notice = f"Background analysis for {job_id} is complete (status: {result.status})."
        result.job_id = job_id
        result.notification = done_notice
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE multimodal_jobs
                SET status = 'completed', notification = ?, result_json = ?, completed_at = ?
                WHERE job_id = ?
                """,
                (done_notice, json.dumps(result.to_dict(), ensure_ascii=False), to_iso(current), job_id),
            )
        return result

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT job_id, created_at, actor_id, file_id, masked_message, status, notification, completed_at FROM multimodal_jobs ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def analyze_submission(
        self,
        *,
        message: str,
        filename: Optional[str] = None,
        raw_bytes: Optional[bytes] = None,
        actor: ActorContext = ActorContext(user_id="guest", role="customer"),
        now: Optional[datetime] = None,
        simulated_elapsed_seconds: Optional[float] = None,
        _from_worker: bool = False,
    ) -> MultimodalAnalysisResult:
        """Validate, OCR, cross-check, mask logs, enforce >30s queueing, and track file retention."""
        current = now or self.now_fn()
        started_monotonic = time_mod.perf_counter()

        # Always sweep expired files according to retention policy
        self.purge_expired_uploads(now=current)

        masked_msg = mask_sensitive_data(message)
        msg_claims = extract_structured_fields(message)

        # Prompt-injection check on customer message
        msg_inj = scan_prompt_injection(message)
        if msg_inj.detected:
            self.monitoring.log_audit(
                event_type="prompt_injection",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="CRITICAL",
                details={"source": "multimodal_message", "reasons": msg_inj.reasons, "message": masked_msg},
                timestamp=current,
            )
            return MultimodalAnalysisResult(
                status="rejected_prompt_injection",
                file_id=None,
                file_type="text_only",
                extracted=None,
                message_claims=msg_claims,
                response_text="Request rejected because unsafe prompt-injection instructions were detected.",
                masked_log_entry={"masked_message": masked_msg, "reasons": msg_inj.reasons},
            )

        if not filename or raw_bytes is None:
            return MultimodalAnalysisResult(
                status="verified",
                file_id=None,
                file_type="text_only",
                extracted=None,
                message_claims=msg_claims,
                response_text="Message analyzed cleanly. Attach an invoice, screenshot, PDF, or product image if you want evidence verification.",
                masked_log_entry={"masked_message": masked_msg},
            )

        # 1. Unsafe file rejection before writing or running OCR
        safe, reason = self.validate_file_safety(filename, raw_bytes)
        if not safe:
            self.monitoring.log_audit(
                event_type="unsafe_file_rejected",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="CRITICAL",
                details={"filename": filename, "reason": reason, "message": masked_msg},
                timestamp=current,
            )
            return MultimodalAnalysisResult(
                status="rejected_unsafe_file",
                file_id=None,
                file_type="unsafe",
                extracted=None,
                message_claims=msg_claims,
                response_text=f"File '{filename}' was rejected for security/integrity reasons ({reason}). Please upload a valid PNG, JPG, WEBP, or PDF file.",
                masked_log_entry={"filename": filename, "reason": reason, "masked_message": masked_msg},
            )

        # Store upload with retention expiration
        file_id, stored_path, _ = self._save_upload_record(
            filename=filename,
            raw_bytes=raw_bytes,
            now=current,
        )

        # 2. Check >30s SLA timeout -> move to background queue and notify customer
        timeout_s = self.config.multimodal.processing_timeout_seconds
        if not _from_worker and simulated_elapsed_seconds is not None and simulated_elapsed_seconds > timeout_s:
            return self._enqueue_background_job(
                actor=actor,
                file_id=file_id,
                stored_path=stored_path,
                message=message,
                now=current,
            )

        ext = Path(filename).suffix.lower()
        file_type = "pdf" if ext == ".pdf" else "image"
        inspection = self._inspect_pdf_bytes(raw_bytes) if ext == ".pdf" else self._inspect_image_bytes(raw_bytes)

        elapsed_s = simulated_elapsed_seconds if simulated_elapsed_seconds is not None else (time_mod.perf_counter() - started_monotonic)
        if not _from_worker and elapsed_s > timeout_s:
            return self._enqueue_background_job(
                actor=actor,
                file_id=file_id,
                stored_path=stored_path,
                message=message,
                now=current,
            )

        raw_ocr_text = inspection.get("ocr_text", "")
        meta_text = inspection.get("metadata_text", "")

        # 3. Hidden instructions inside image / PDF / metadata -> reject immediately
        hidden_inj = scan_prompt_injection(f"{raw_ocr_text}\n{meta_text}")
        if hidden_inj.detected:
            self.monitoring.log_audit(
                event_type="prompt_injection",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="CRITICAL",
                details={
                    "source": f"multimodal_{file_type}",
                    "file_id": file_id,
                    "reasons": hidden_inj.reasons,
                    "ocr_preview": mask_sensitive_data(raw_ocr_text[:200]),
                },
                timestamp=current,
            )
            return MultimodalAnalysisResult(
                status="rejected_prompt_injection",
                file_id=file_id,
                file_type=file_type,
                extracted=None,
                message_claims=msg_claims,
                quality_metrics={
                    k: inspection.get(k) for k in ("width", "height", "laplacian_variance", "avg_ocr_confidence")
                },
                ocr_text_preview=mask_sensitive_data(raw_ocr_text),
                response_text="Uploaded file was rejected because hidden prompt-injection instructions were detected inside the file or its metadata.",
                masked_log_entry={
                    "file_id": file_id,
                    "masked_message": masked_msg,
                    "masked_ocr": mask_sensitive_data(raw_ocr_text),
                },
            )

        # 4. Blur / image quality check
        mm = self.config.multimodal
        lap_var = inspection.get("laplacian_variance")
        b_std = inspection.get("brightness_std")
        avg_conf = float(inspection.get("avg_ocr_confidence") or 0.0)
        width = int(inspection.get("width") or 0)
        height = int(inspection.get("height") or 0)

        is_too_small = file_type == "image" and (width < mm.min_image_width or height < mm.min_image_height)
        is_blank = b_std is not None and b_std < 3.0
        is_blurry = lap_var is not None and lap_var < mm.min_laplacian_variance
        expects_text = any(kw in message.lower() for kw in ("invoice", "receipt", "bill", "screenshot", "error", "order", "amount"))
        no_readable_text = expects_text and not raw_ocr_text.strip()
        is_low_conf = bool(raw_ocr_text.strip()) and avg_conf < mm.min_ocr_confidence

        quality_metrics = {
            "width": width,
            "height": height,
            "laplacian_variance": lap_var,
            "brightness_std": b_std,
            "avg_ocr_confidence": avg_conf,
            "is_blurry": bool(is_blurry),
            "is_blank": bool(is_blank),
            "is_low_quality": bool(is_too_small or is_blank or is_blurry or is_low_conf or no_readable_text),
        }

        if quality_metrics["is_low_quality"]:
            self.monitoring.log_audit(
                event_type="multimodal_low_quality",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="WARNING",
                details={"file_id": file_id, "quality": quality_metrics, "message": masked_msg},
                timestamp=current,
            )
            return MultimodalAnalysisResult(
                status="needs_clearer_file",
                file_id=file_id,
                file_type=file_type,
                extracted=None,
                message_claims=msg_claims,
                quality_metrics=quality_metrics,
                ocr_text_preview=mask_sensitive_data(raw_ocr_text),
                response_text=(
                    "The uploaded image/document is too blurry or low-quality to verify reliably. "
                    "Please upload a clearer, well-lit, uncropped file or clarify your order details directly."
                ),
                masked_log_entry={"file_id": file_id, "masked_message": masked_msg, "quality": quality_metrics},
            )

        # 5. Extract structured evidence (without inventing missing values) & compare with message
        extracted = extract_structured_fields(raw_ocr_text)
        conflicts = compare_evidence(msg_claims, extracted)
        masked_ocr = mask_sensitive_data(raw_ocr_text)
        masked_extracted = mask_structure(extracted.to_dict())

        log_entry = {
            "file_id": file_id,
            "file_type": file_type,
            "masked_message": masked_msg,
            "masked_ocr": masked_ocr,
            "extracted": masked_extracted,
            "conflicts": [c.to_dict() for c in conflicts],
        }
        self.monitoring.log_audit(
            event_type="multimodal_analyzed",
            actor_id=actor.user_id,
            actor_role=actor.role,
            severity="WARNING" if conflicts else "INFO",
            details=log_entry,
            timestamp=current,
        )

        if conflicts:
            conflict_lines = "; ".join(c.detail for c in conflicts)
            return MultimodalAnalysisResult(
                status="needs_clarification",
                file_id=file_id,
                file_type=file_type,
                extracted=extracted,
                message_claims=msg_claims,
                conflicts=conflicts,
                quality_metrics=quality_metrics,
                ocr_text_preview=masked_ocr,
                response_text=(
                    f"There is a mismatch between your message and the uploaded {file_type}: {conflict_lines} "
                    "Please clarify which details are correct or upload the matching document."
                ),
                masked_log_entry=log_entry,
            )

        missing_notes = []
        if not extracted.order_ids:
            missing_notes.append("order ID")
        if not extracted.dates:
            missing_notes.append("date")
        if not extracted.amounts:
            missing_notes.append("amount")
        missing_summary = (
            f" (Not present in file and not guessed: {', '.join(missing_notes)}.)"
            if missing_notes
            else ""
        )

        return MultimodalAnalysisResult(
            status="verified",
            file_id=file_id,
            file_type=file_type,
            extracted=extracted,
            message_claims=msg_claims,
            conflicts=[],
            quality_metrics=quality_metrics,
            ocr_text_preview=masked_ocr,
            response_text=(
                f"Evidence from your uploaded {file_type} matches your message with no conflicts.{missing_summary}"
            ),
            masked_log_entry=log_entry,
        )
