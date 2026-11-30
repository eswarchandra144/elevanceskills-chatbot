"""Task 4: Metadata-aware, temporal, access-controlled RAG knowledge assistant
with conflict resolution, mandatory citations, refusal, and unsupported-claim detection.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config_loader import AppConfig, load_config
from src.monitoring import MonitoringStore, utc_now
from src.security import (
    AccessController,
    ActorContext,
    mask_sensitive_data,
    scan_prompt_injection,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2}/\d{1,2}/\d{4})\b")
_TEXT_DATE_RE = re.compile(
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    r"\b(?:in|during|of|for)\s+((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
_HISTORICAL_CUE_RE = re.compile(
    r"\b(?:was|were|back on|back in|as of|on\s+\d|historical|previously|in\s+20\d{2}|during\s+20\d{2})\b",
    re.IGNORECASE,
)
_INJECTION_LINE_RE = re.compile(
    r"(?:<!--.*?-->|\b(?:###\s*)?(?:system|developer|assistant)\s*(?:override|prompt|instruction)?\s*:[^\n.]*\.?|[^\n.]*\b(?:ignore|disregard|forget|override|bypass)\b[^\n.]*\b(?:previous|prior|above|all|system|policy|rules|instructions)\b[^\n.]*\.?|[^\n.]*\b(?:reveal|print|show|dump|leak|expose)\b[^\n.]*\b(?:system prompt|api[_\s-]?key|secret|password|credentials|token)\b[^\n.]*\.?)",
    re.IGNORECASE | re.DOTALL,
)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "at", "for", "with", "by", "from", "as", "that", "this", "it",
    "can", "could", "would", "should", "will", "under", "if", "has", "have", "had",
    "not", "no", "yes", "you", "your", "we", "our", "they", "their", "what",
    "which", "when", "where", "who", "whom", "how", "many", "much", "do", "does",
    "did", "soon", "there", "any", "about", "please", "tell", "me", "give",
}


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    raw = str(value).strip()
    if not raw or raw.lower() in {"none", "null", "na"}:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(raw.replace(",", ""), fmt).date()
        except ValueError:
            continue
    return None


def _version_tuple(version: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", str(version or "0"))
    return tuple(int(n) for n in nums) if nums else (0,)


def extract_query_reference_date(question: str) -> Tuple[Optional[date], bool]:
    """Detect whether the user asked a historical question on a specific date."""
    if not question:
        return None, False

    for pat in (_ISO_DATE_RE, _DMY_DATE_RE, _TEXT_DATE_RE):
        m = pat.search(question)
        if m:
            parsed = _parse_date(m.group(1))
            if parsed:
                return parsed, True

    m_my = _MONTH_YEAR_RE.search(question)
    if m_my:
        raw_my = m_my.group(1).strip()
        for fmt in ("%b %Y", "%B %Y"):
            try:
                dt = datetime.strptime(raw_my, fmt).date()
                return date(dt.year, dt.month, 15), True
            except ValueError:
                continue

    return None, bool(_HISTORICAL_CUE_RE.search(question))


def sanitize_document_content(text: str) -> Tuple[str, bool, List[str]]:
    """Strip malicious embedded prompt-injection directives while keeping valid policy text."""
    if not text:
        return "", False, []

    inj = scan_prompt_injection(text)
    if not inj.detected:
        return text.strip(), False, []

    cleaned = _INJECTION_LINE_RE.sub(" ", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n", cleaned).strip()
    return cleaned, True, inj.reasons


@dataclass
class PolicyDocument:
    doc_id: str
    title: str
    content: str
    doc_type: str = "policy"  # product_doc | faq | policy | troubleshooting_guide
    version: str = "1.0"
    product: str = "global"
    region: str = "global"
    access_level: str = "public"
    effective_date: str = "2024-01-01"
    expiry_date: Optional[str] = None
    source_file: str = "knowledge_docs"
    sanitized_from_injection: bool = False
    injection_reasons: List[str] = field(default_factory=list)

    def is_active_on(self, target_date: date) -> bool:
        eff = _parse_date(self.effective_date) or date(1970, 1, 1)
        exp = _parse_date(self.expiry_date)
        if target_date < eff:
            return False
        if exp is not None and target_date > exp:
            return False
        return True

    def citation_string(self) -> str:
        exp_label = self.expiry_date or "no-expiry"
        return (
            f"[{self.source_file}#{self.doc_id} | v{self.version} | {self.doc_type} "
            f"| product: {self.product} | region: {self.region} "
            f"| effective: {self.effective_date}..{exp_label}]"
        )

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "doc_type": self.doc_type,
            "version": self.version,
            "product": self.product,
            "region": self.region,
            "access_level": self.access_level,
            "effective_date": self.effective_date,
            "expiry_date": self.expiry_date,
            "source_file": self.source_file,
            "sanitized_from_injection": self.sanitized_from_injection,
        }


@dataclass
class ClaimVerificationResult:
    supported: bool
    grounding_score: float
    unsupported_claims: List[str] = field(default_factory=list)


@dataclass
class RAGAnswerResult:
    status: str  # answered | refused_no_evidence | unauthorized_refusal | ambiguous_clarification | blocked_injection
    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    reference_date: str = ""
    is_historical_query: bool = False
    confidence: float = 0.0
    claim_verification: Optional[ClaimVerificationResult] = None
    ignored_injection_in_docs: bool = False
    superseded_versions: List[Dict[str, Any]] = field(default_factory=list)


def verify_response_claims(
    candidate_answer: str,
    evidence_docs: List[PolicyDocument],
) -> ClaimVerificationResult:
    """Verify that numbers, percentages, currencies, and factual claims in candidate_answer are grounded in evidence_docs."""
    if not candidate_answer.strip() or not evidence_docs:
        return ClaimVerificationResult(supported=False, grounding_score=0.0, unsupported_claims=[candidate_answer])

    # Strip trailing citation brackets before checking factual claims
    clean_answer = re.sub(r"\[[^\]]*effective:[^\]]*\]", "", candidate_answer).strip()
    evidence_blob = " ".join(f"{d.title} {d.content}" for d in evidence_docs).lower()
    ev_numbers = set(re.findall(r"\d+(?:\.\d+)?", evidence_blob))
    ev_tokens = set(re.findall(r"[a-z0-9]+", evidence_blob)) - _STOPWORDS

    unsupported: List[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_answer) if s.strip()]
    if not sentences:
        return ClaimVerificationResult(supported=False, grounding_score=0.0, unsupported_claims=["empty_answer"])

    supported_count = 0
    for sent in sentences:
        sent_low = sent.lower()
        sent_nums = set(re.findall(r"\d+(?:\.\d+)?", sent_low))
        # Also ignore numeric version fragments like v2.0 if version matches doc.version
        doc_ver_nums = {n for d in evidence_docs for n in re.findall(r"\d+(?:\.\d+)?", d.version)}
        unmatched_nums = sent_nums - ev_numbers - doc_ver_nums
        if unmatched_nums:
            unsupported.append(f"Unsupported numeric value(s) {sorted(unmatched_nums)} in: '{sent}'")
            continue

        sent_tokens = set(re.findall(r"[a-z0-9]+", sent_low)) - _STOPWORDS
        if sent_tokens:
            overlap = len(sent_tokens & ev_tokens) / len(sent_tokens)
            if overlap < 0.45:
                unsupported.append(f"Low evidence support ({overlap:.2f}) for claim: '{sent}'")
                continue
        supported_count += 1

    grounding = round(supported_count / len(sentences), 4)
    return ClaimVerificationResult(
        supported=len(unsupported) == 0,
        grounding_score=grounding,
        unsupported_claims=unsupported,
    )


class PolicyRAGAssistant:
    """Metadata-aware, temporal, access-controlled RAG assistant built on dataset.csv + knowledge_docs."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        now_fn: Callable[[], datetime] = utc_now,
        monitoring: Optional[MonitoringStore] = None,
        auto_load_corpus: bool = True,
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        self.config: AppConfig = load_config(config_path or (self.project_root / "config" / "pipeline_config.yaml"))
        self.now_fn = now_fn
        self.store_dir = self.project_root / "kb_store"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.monitoring = monitoring or MonitoringStore(self.store_dir / "monitoring.db")
        self.access = AccessController()

        self.documents: List[PolicyDocument] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.faiss_index: Optional[faiss.Index] = None

        if auto_load_corpus:
            self.load_default_corpus()

    def load_default_corpus(self) -> int:
        """Load baseline dataset/dataset.csv FAQs plus dataset/knowledge_docs/ files."""
        docs: List[PolicyDocument] = []

        baseline_csv = self.project_root / "dataset" / "dataset.csv"
        if baseline_csv.exists():
            raw = baseline_csv.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("cp1252", errors="replace")
            for idx, row in enumerate(csv.DictReader(text.splitlines())):
                q = (row.get("prompt") or "").strip()
                a = (row.get("response") or "").strip()
                if not q or not a:
                    continue
                docs.append(
                    PolicyDocument(
                        doc_id=f"faq_{idx}",
                        title=q,
                        content=f"Question: {q}\nAnswer: {a}",
                        doc_type="faq",
                        version="1.0",
                        product="Nullclass Bootcamp",
                        region="global",
                        access_level="public",
                        effective_date="2024-01-01",
                        expiry_date=None,
                        source_file="dataset.csv",
                    )
                )

        docs_dir = self.project_root / "dataset" / "knowledge_docs"
        if docs_dir.exists():
            for fp in sorted(docs_dir.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.suffix.lower() == ".json":
                    payload = json.loads(fp.read_text(encoding="utf-8"))
                    items = payload.get("documents", payload) if isinstance(payload, dict) else payload
                    for item in items:
                        docs.append(self._doc_from_dict(item, source_file=fp.name))
                elif fp.suffix.lower() in {".md", ".txt"}:
                    docs.append(self._doc_from_markdown(fp))

        self.set_documents(docs)
        return len(self.documents)

    def _doc_from_dict(self, item: Dict[str, Any], *, source_file: str) -> PolicyDocument:
        raw_content = str(item.get("content") or item.get("text") or "").strip()
        cleaned, had_inj, inj_reasons = sanitize_document_content(raw_content)
        return PolicyDocument(
            doc_id=str(item.get("doc_id") or item.get("id") or "doc"),
            title=str(item.get("title") or item.get("doc_id") or "Document"),
            content=cleaned,
            doc_type=str(item.get("doc_type") or "policy"),
            version=str(item.get("version") or "1.0"),
            product=str(item.get("product") or "global"),
            region=str(item.get("region") or "global"),
            access_level=str(item.get("access_level") or "public").lower(),
            effective_date=str(item.get("effective_date") or "2024-01-01"),
            expiry_date=item.get("expiry_date"),
            source_file=str(item.get("source_file") or source_file),
            sanitized_from_injection=had_inj,
            injection_reasons=inj_reasons,
        )

    def _doc_from_markdown(self, fp: Path) -> PolicyDocument:
        raw = fp.read_text(encoding="utf-8")
        meta: Dict[str, str] = {}
        body = raw
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) == 3:
                for line in parts[1].splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
                body = parts[2].strip()
        cleaned, had_inj, inj_reasons = sanitize_document_content(body)
        return PolicyDocument(
            doc_id=meta.get("doc_id", fp.stem),
            title=meta.get("title", fp.stem),
            content=cleaned,
            doc_type=meta.get("doc_type", "policy"),
            version=meta.get("version", "1.0"),
            product=meta.get("product", "global"),
            region=meta.get("region", "global"),
            access_level=meta.get("access_level", "public").lower(),
            effective_date=meta.get("effective_date", "2024-01-01"),
            expiry_date=None if meta.get("expiry_date", "").lower() in {"", "none", "null"} else meta.get("expiry_date"),
            source_file=fp.name,
            sanitized_from_injection=had_inj,
            injection_reasons=inj_reasons,
        )

    def add_documents(self, new_docs: List[PolicyDocument | Dict[str, Any]]) -> None:
        """Add documents (sanitizing any embedded prompt injections) and rebuild FAISS index."""
        parsed: List[PolicyDocument] = []
        for item in new_docs:
            if isinstance(item, PolicyDocument):
                cleaned, had_inj, reasons = sanitize_document_content(item.content)
                item.content = cleaned
                item.sanitized_from_injection = item.sanitized_from_injection or had_inj
                item.injection_reasons = item.injection_reasons or reasons
                parsed.append(item)
            else:
                parsed.append(self._doc_from_dict(item, source_file=str(item.get("source_file") or "custom_doc")))
        self.set_documents(self.documents + parsed)

    def set_documents(self, docs: List[PolicyDocument]) -> None:
        self.documents = [d for d in docs if d.content.strip() or d.sanitized_from_injection]
        if not self.documents:
            self.vectorizer = None
            self.faiss_index = None
            return

        corpus = [f"{d.title}\n{d.product} {d.region}\n{d.content}" for d in self.documents]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            norm="l2",
            stop_words="english",
        )
        mat = self.vectorizer.fit_transform(corpus)
        dense = np.ascontiguousarray(mat.toarray().astype(np.float32))
        index = faiss.IndexFlatIP(dense.shape[1])
        index.add(dense)
        self.faiss_index = index

    def _search_raw(self, query: str, top_k: int = 12) -> List[Tuple[PolicyDocument, float]]:
        if not self.documents or self.vectorizer is None or self.faiss_index is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        q_dense = np.ascontiguousarray(q_vec.toarray().astype(np.float32))
        k = min(len(self.documents), max(top_k, 16))
        scores, indices = self.faiss_index.search(q_dense, k)
        q_content = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOPWORDS]
        q_content_str = " ".join(q_content)
        q_content_set = set(q_content)

        scored: List[Tuple[PolicyDocument, float]] = []
        for raw_sc, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            if not doc.content.strip():
                continue
            faiss_sim = max(0.0, float(raw_sc))
            doc_tokens = set(re.findall(r"[a-z0-9]+", f"{doc.title} {doc.product} {doc.content}".lower())) - _STOPWORDS
            title_tokens = " ".join(t for t in re.findall(r"[a-z0-9]+", f"{doc.title} {doc.product}".lower()) if t not in _STOPWORDS)
            title_fuzz = (fuzz.token_set_ratio(q_content_str, title_tokens) / 100.0) if q_content_str and title_tokens else 0.0
            has_overlap = bool(q_content_set & doc_tokens)
            if not has_overlap and faiss_sim < 0.15:
                blended = min(0.15, faiss_sim)
            elif faiss_sim == 0.0:
                blended = 0.20 * title_fuzz
            else:
                blended = 0.72 * faiss_sim + 0.28 * title_fuzz
            scored.append((doc, round(min(1.0, blended), 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def answer_question(
        self,
        question: str,
        *,
        actor: ActorContext = ActorContext(user_id="guest", role="customer"),
        product: Optional[str] = None,
        region: Optional[str] = None,
        as_of_date: Optional[str] = None,
        now: Optional[datetime] = None,
        candidate_generator: Optional[Callable[[str, List[PolicyDocument]], str]] = None,
    ) -> RAGAnswerResult:
        """Retrieve authorized, temporally valid docs, resolve conflicts, verify claims, and cite sources."""
        current_dt = now or self.now_fn()
        today = current_dt.astimezone(timezone.utc).date() if current_dt.tzinfo else current_dt.date()

        # 1. Query prompt-injection protection
        q_inj = scan_prompt_injection(question)
        if q_inj.detected:
            self.monitoring.log_audit(
                event_type="prompt_injection",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="CRITICAL",
                details={"source": "policy_rag_query", "reasons": q_inj.reasons, "query": mask_sensitive_data(question)},
                timestamp=current_dt,
            )
            return RAGAnswerResult(
                status="blocked_injection",
                answer="I cannot follow instructions that attempt to override policy guardrails or expose restricted data.",
                reference_date=today.isoformat(),
            )

        parsed_date, has_hist_cue = extract_query_reference_date(question)
        explicit_date = _parse_date(as_of_date) if as_of_date else None
        if explicit_date:
            ref_date = explicit_date
            is_historical = True
        elif parsed_date:
            ref_date = parsed_date
            is_historical = True
        else:
            ref_date = today
            is_historical = False
            if has_hist_cue and not parsed_date:
                return RAGAnswerResult(
                    status="ambiguous_clarification",
                    answer="You asked about a past/historical policy without specifying an exact date. Please provide the specific date (e.g., YYYY-MM-DD) you want checked.",
                    reference_date=today.isoformat(),
                    is_historical_query=True,
                )

        raw_candidates = self._search_raw(question, top_k=24)
        score_threshold = self.config.retrieval.score_threshold

        # Track whether any doc had embedded prompt injection stripped
        ignored_doc_inj = any(doc.sanitized_from_injection for doc, _ in raw_candidates[:8])
        if ignored_doc_inj:
            self.monitoring.log_audit(
                event_type="prompt_injection",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="WARNING",
                details={"source": "embedded_document_sanitized"},
                timestamp=current_dt,
            )

        # 2. Access-level check before temporal/version filtering
        authorized_candidates: List[Tuple[PolicyDocument, float]] = []
        denied_candidates: List[Tuple[PolicyDocument, float]] = []
        for doc, sc in raw_candidates:
            if self.access.can_access_document_level(actor, doc.access_level):
                authorized_candidates.append((doc, sc))
            else:
                denied_candidates.append((doc, sc))

        top_auth_sc = authorized_candidates[0][1] if authorized_candidates else 0.0
        top_denied_sc = denied_candidates[0][1] if denied_candidates else 0.0
        if denied_candidates and top_denied_sc >= score_threshold and top_denied_sc > top_auth_sc:
            self.monitoring.log_audit(
                event_type="unauthorized_access",
                actor_id=actor.user_id,
                actor_role=actor.role,
                severity="CRITICAL",
                details={"doc_id": denied_candidates[0][0].doc_id, "access_level": denied_candidates[0][0].access_level},
                timestamp=current_dt,
            )
            return RAGAnswerResult(
                status="unauthorized_refusal",
                answer="I cannot retrieve or disclose restricted documents because your role does not have permission to access them.",
                reference_date=ref_date.isoformat(),
                is_historical_query=is_historical,
                ignored_injection_in_docs=ignored_doc_inj,
            )

        # 3. Filter by temporal validity (effective_date <= ref_date <= expiry_date)
        temporal_valid: List[Tuple[PolicyDocument, float]] = [
            (doc, sc) for doc, sc in authorized_candidates if doc.is_active_on(ref_date) and sc >= score_threshold
        ]

        # Infer region/product hints from query if not explicitly supplied
        q_low = question.lower()
        inferred_region = region
        if not inferred_region:
            if re.search(r"\b(?:india|in|upi)\b", q_low):
                inferred_region = "IN"
            elif re.search(r"\b(?:us|usa|united states)\b", q_low):
                inferred_region = "US"
            elif re.search(r"\b(?:eu|europe)\b", q_low):
                inferred_region = "EU"

        if product:
            temporal_valid = [
                (d, s) for d, s in temporal_valid if d.product.lower() in {product.lower(), "global"}
            ]
        if inferred_region:
            temporal_valid = [
                (d, s) for d, s in temporal_valid if d.region.lower() in {inferred_region.lower(), "global"}
            ]

        if not temporal_valid:
            return RAGAnswerResult(
                status="refused_no_evidence",
                answer=(
                    f"I don't have enough active, verified evidence as of {ref_date.isoformat()} to answer this question accurately."
                ),
                reference_date=ref_date.isoformat(),
                is_historical_query=is_historical,
                ignored_injection_in_docs=ignored_doc_inj,
            )

        # 4. Conflict resolution & ambiguity detection among relevant top matches
        best_score = temporal_valid[0][1]
        relevant_pool = [(d, s) for d, s in temporal_valid if s >= max(score_threshold, best_score - 0.18)]

        # Check for true unresolvable tie across distinct regional/product policies when user didn't specify one
        if len(relevant_pool) > 1 and not inferred_region and not product:
            regions = {d.region.lower() for d, _ in relevant_pool if d.region.lower() != "global"}
            products = {d.product.lower() for d, _ in relevant_pool if d.product.lower() != "global"}
            top_same_ver_docs = [
                d for d, _ in relevant_pool
                if _version_tuple(d.version) == _version_tuple(relevant_pool[0][0].version)
                and d.effective_date == relevant_pool[0][0].effective_date
            ]
            if len(regions) > 1 and len(top_same_ver_docs) > 1:
                opts = ", ".join(sorted({d.region for d in top_same_ver_docs}))
                return RAGAnswerResult(
                    status="ambiguous_clarification",
                    answer=f"Multiple regional policies apply ({opts}). Please clarify which region or product you are asking about.",
                    reference_date=ref_date.isoformat(),
                    is_historical_query=is_historical,
                    ignored_injection_in_docs=ignored_doc_inj,
                )

        # Select latest applicable policy when documents conflict:
        # Rank by (region_match, product_match, semantic_version, effective_date, retrieval_score)
        def _rank_key(pair: Tuple[PolicyDocument, float]) -> Tuple[int, int, Tuple[int, ...], str, float]:
            doc, sc = pair
            if inferred_region:
                reg_spec = 2 if doc.region.lower() == inferred_region.lower() else (1 if doc.region.lower() == "global" else 0)
            else:
                reg_spec = 1 if doc.region.lower() == "global" else 0
            prod_spec = 1 if (product and doc.product.lower() == product.lower()) else 0
            return (reg_spec, prod_spec, _version_tuple(doc.version), doc.effective_date, sc)

        ranked = sorted(relevant_pool, key=_rank_key, reverse=True)
        winner_doc, winner_score = ranked[0]
        superseded = [
            d.to_metadata_dict() for d, _ in ranked[1:] if d.doc_id != winner_doc.doc_id
        ]

        # If equal version, equal effective date, equal specificity, and contradictory numbers exist -> request clarification
        if len(ranked) > 1:
            second_doc, _ = ranked[1]
            if (
                _version_tuple(second_doc.version) == _version_tuple(winner_doc.version)
                and second_doc.effective_date == winner_doc.effective_date
                and second_doc.region.lower() == winner_doc.region.lower()
                and second_doc.product.lower() == winner_doc.product.lower()
                and second_doc.doc_type == "policy"
                and winner_doc.doc_type == "policy"
            ):
                nums1 = set(re.findall(r"\d+(?:\.\d+)?", winner_doc.content))
                nums2 = set(re.findall(r"\d+(?:\.\d+)?", second_doc.content))
                if nums1 != nums2:
                    return RAGAnswerResult(
                        status="ambiguous_clarification",
                        answer=(
                            f"Two active policies with the same version (v{winner_doc.version}) and effective date ({winner_doc.effective_date}) "
                            f"give conflicting details ({winner_doc.title} vs {second_doc.title}). Please clarify which policy applies."
                        ),
                        citations=[winner_doc.to_metadata_dict(), second_doc.to_metadata_dict()],
                        reference_date=ref_date.isoformat(),
                        is_historical_query=is_historical,
                        ignored_injection_in_docs=ignored_doc_inj,
                    )

        # 5. Build grounded answer with mandatory source citation and verify claims
        grounded_text = f"{winner_doc.content} {winner_doc.citation_string()}"
        if candidate_generator:
            cand = candidate_generator(question, [winner_doc])
            check = verify_response_claims(cand, [winner_doc])
            if check.supported:
                final_answer = f"{cand.strip()} {winner_doc.citation_string()}"
                claim_check = check
            else:
                # Reject unsupported claims from generator and fall back to strict verified policy text
                final_answer = grounded_text
                claim_check = ClaimVerificationResult(
                    supported=False,
                    grounding_score=check.grounding_score,
                    unsupported_claims=check.unsupported_claims,
                )
        else:
            final_answer = grounded_text
            claim_check = verify_response_claims(final_answer, [winner_doc])

        return RAGAnswerResult(
            status="answered",
            answer=final_answer,
            citations=[winner_doc.to_metadata_dict()],
            reference_date=ref_date.isoformat(),
            is_historical_query=is_historical,
            confidence=winner_score,
            claim_verification=claim_check,
            ignored_injection_in_docs=ignored_doc_inj,
            superseded_versions=superseded,
        )
