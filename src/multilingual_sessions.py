"""Task 6: Multilingual conversational chatbot (3+ additional languages), code-switching,
typo/transliteration normalization, entity preservation, >=10-message context isolation,
30-minute inactivity expiry, and 24-hour summary restoration.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from src.config_loader import AppConfig, MultilingualSettings, load_config
from src.monitoring import MonitoringStore, from_iso, to_iso, utc_now
from src.multimodal_ocr import extract_structured_fields
from src.policy_rag import PolicyRAGAssistant
from src.security import ActorContext, mask_sensitive_data
from src.sentiment_escalation import SentimentEscalationEngine

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_PRODUCT_CODE_RE = re.compile(r"\b(?:SKU|PRD|PROD|CS|PY|PBI|DS|AI)[-_][A-Z0-9-]{2,14}\b", re.IGNORECASE)
_NAME_PATTERNS = [
    re.compile(r"(?i:my name is|i am|this is|name\s*[:=-])\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"),
    re.compile(r"(?i:mi nombre es|me llamo|soy)\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,2})"),
    re.compile(r"(?i:mera naam|naam)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})(?:\s+(?i:hai))?"),
    re.compile(r"(?i:je m'appelle|mon nom est)\s+([A-ZÀÂÇÉÈÊËÎÏÔÛÙÜŸ][a-zàâçéèêëîïôûùüÿ]+(?:\s+[A-ZÀÂÇÉÈÊËÎÏÔÛÙÜŸ][a-zàâçéèêëîïôûùüÿ]+){0,2})"),
]
_NON_NAME_WORDS = {"power", "python", "sql", "excel", "bootcamp", "nullclass", "unable", "checking", "sorry", "asking", "calling", "writing"}
_CORRECTION_RE = re.compile(
    r"\b(?:sorry,?\s*i meant|correction\s*:|actually(?:,?\s*it'?s| it is| my)?|not\s+\S+,?\s*(?:it'?s|use|is)|perdón,?\s*quise decir|en realidad es|nahi,?\s*galat|asli|pardon,?\s*je voulais dire|en fait c'est)\b",
    re.IGNORECASE,
)
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(?:it|its|that|this|those|them|the same|that one|that course|eso|esto|ese|esa|el mismo|iska|uska|ispe|uske|yeh|woh|ça|cela|ce cours)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_VAGUE_RE = re.compile(
    r"^(?:what about (?:that|it|the other one)|and that|how about (?:it|that)|y eso|qué pasa con eso|aur uska kya|et pour ça)\??$",
    re.IGNORECASE,
)
_MULTI_REQ_SPLIT_RE = re.compile(
    r"(?:(?:\s|^)\d+\)\s+|\s*;\s*(?:also|y también|et aussi|aur)\s+|\s+\b(?:also|and also|y también|et aussi|aur batao)\b\s*[:,]?|\s+\band\s+(?=(?:do\s+you|what|how|is|are|can|could|will)\b)|\s+\b(?:y|et)\s+(?=(?:tienen|cuál|qué|cómo|avez|quel|quelle|comment)\b))",
    re.IGNORECASE,
)

_LANG_MARKERS: Dict[str, set[str]] = {
    "en": {
        "hello", "hi", "hey", "please", "order", "refund", "invoice", "course", "bootcamp",
        "emi", "internship", "virtual", "certificate", "support", "error", "help", "how",
        "what", "when", "where", "does", "can", "my", "the", "is", "are", "have", "with",
        "for", "about", "install", "mac", "access", "sorry", "meant", "lifetime", "duration",
        "prerequisite", "laptop", "job", "resume", "power", "python", "sql", "thank", "thanks",
    },
    "es": {
        "hola", "gracias", "por", "favor", "pedido", "reembolso", "factura", "curso",
        "funciona", "ayuda", "quiero", "necesito", "cuando", "cuánto", "cuanto", "mi",
        "para", "tiene", "tienen", "opción", "opcion", "cómo", "como", "puedo", "perdón",
        "perdon", "quise", "decir", "duración", "duracion", "certificado", "pasantía",
        "pasantia", "acceso", "soporte", "descuento", "precio", "garantía", "garantia",
        "requisito", "requisitos", "vida", "ordenador", "portátil", "empleo", "trabajo",
        "también", "tambien", "sobre", "cuál", "cual", "es", "el", "la", "los", "en",
    },
    "hi": {
        "namaste", "mera", "meri", "mere", "mujhe", "aapka", "kya", "hai", "hain", "nahi",
        "paisa", "paise", "wapas", "kab", "kaise", "karna", "chahiye", "milega", "milegi",
        "madad", "samasya", "dikkat", "galat", "batao", "btao", "hoga", "khul", "chalu",
        "shukriya", "dhanyavaad", "kripya", "aur", "liye", "ka", "ki", "ke", "mein", "me",
        "se", "ko", "kitna", "samay", "pramanpatra", "naukri", "suvidha", "kahan", "kyun",
        "ho", "raha", "rahi", "tha", "thi", "asli", "naam", "tarikh", "madhyam",
    },
    "fr": {
        "bonjour", "salut", "merci", "commande", "remboursement", "facture", "cours",
        "problème", "probleme", "aide", "quand", "comment", "puis", "voudrais", "besoin",
        "accès", "acces", "erreur", "fonctionne", "pour", "mon", "ma", "mes", "avec", "pas",
        "durée", "duree", "certificat", "stage", "virtuel", "prix", "tarif", "emploi",
        "prérequis", "prerequis", "ordinateur", "vie", "soutien", "pardon", "voulais",
        "dire", "aussi", "quel", "quelle", "est", "dans", "sur", "une", "les",
    },
}

_ACCENT_HINTS: Dict[str, str] = {
    "es": "áéíóúñ¿¡",
    "fr": "àâçèéêëîïôùûüÿœ",
}

_TRANSLATION_MAP: Dict[str, str] = {
    # Spanish -> English canonical retrieval tokens
    "política": "policy",
    "politica": "policy",
    "reembolso": "refund",
    "reembolsar": "refund",
    "devolución": "refund",
    "devolucion": "refund",
    "pedido": "order",
    "factura": "invoice",
    "curso": "course bootcamp",
    "cursos": "course bootcamp",
    "duración": "duration months",
    "duracion": "duration months",
    "dura": "duration months",
    "certificado": "certificate",
    "pasantía": "virtual internship",
    "pasantia": "virtual internship",
    "prácticas": "virtual internship",
    "practicas": "virtual internship",
    "opción": "option",
    "opcion": "option",
    "cuotas": "emi",
    "acceso": "access lifetime",
    "vida": "lifetime",
    "requisito": "prerequisite",
    "requisitos": "prerequisite",
    "soporte": "support discord",
    "ayuda": "help support",
    "trabajo": "job assistance",
    "empleo": "job assistance",
    "currículum": "resume",
    "curriculum": "resume",
    "instalar": "install",
    "error": "error",
    "funciona": "working",
    "portátil": "laptop",
    "portatil": "laptop",
    # Hindi/Hinglish -> English canonical retrieval tokens
    "paisa": "payment refund",
    "paise": "payment refund",
    "wapas": "refund",
    "रिफंड": "refund",
    "ऑर्डर": "order",
    "कोर्स": "course bootcamp",
    "सर्टिफिकेट": "certificate",
    "इंटर्नशिप": "virtual internship",
    "मदद": "help support",
    "कितने": "duration",
    "समय": "duration months",
    "अवधि": "duration months",
    "पैसे": "payment refund",
    "वापस": "refund",
    "लैपटॉप": "laptop",
    "नौकरी": "job assistance",
    "कब": "when",
    "कैसे": "how",
    "samasya": "issue error",
    "dikkat": "issue error",
    "pramanpatra": "certificate",
    "kitna": "duration",
    "samay": "duration months",
    "khul": "open access",
    "chalu": "working open",
    "madad": "help support",
    "naukri": "job assistance",
    "suvidha": "option",
    "niti": "policy",
    "asli": "actual",
    # French -> English canonical retrieval tokens
    "politique": "policy",
    "remboursement": "refund",
    "rembourser": "refund",
    "commande": "order",
    "facture": "invoice",
    "cours": "course bootcamp",
    "durée": "duration months",
    "duree": "duration months",
    "certificat": "certificate",
    "stage": "virtual internship",
    "accès": "access lifetime",
    "acces": "access lifetime",
    "vie": "lifetime",
    "prérequis": "prerequisite",
    "prerequis": "prerequisite",
    "soutien": "support discord",
    "aide": "help support",
    "emploi": "job assistance",
    "travail": "job assistance",
    "problème": "issue problem",
    "probleme": "issue problem",
    "erreur": "error",
    "ordinateur": "laptop",
    "installer": "install",
    "paiement": "payment emi",
    "mensualités": "emi",
    "mensualites": "emi",
}

_NON_EN_FILLER = {
    "hola", "cuál", "cual", "para", "mi", "es", "la", "el", "de", "los", "las", "en",
    "bonjour", "salut", "quelle", "quel", "mon", "ma", "mes", "pour", "du", "un", "une", "les", "est", "avez", "vous",
    "namaste", "mera", "meri", "mere", "ka", "ki", "ke", "kya", "hai", "hain", "aur", "liye", "se", "ko", "mein", "me",
}

_DOMAIN_VOCAB = sorted(
    {
        "bootcamp", "internship", "virtual", "certificate", "refund", "duration",
        "prerequisite", "discord", "support", "powerbi", "python", "mysql",
        "excel", "vlookup", "tableau", "lifetime", "access", "laptop", "install",
        "syllabus", "placement", "resume", "invoice", "payment", "months", "policy",
        "hours", "evaluation", "stipend", "discount", "instructor", "connector",
    }
)

_LOCALIZED_MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "clarify_lang": "I'm not fully sure which language or request you intended. Could you clarify your question in English, Spanish, Hindi, or French?",
        "clarify_intent": "Could you clarify which course, order ID, or topic you are referring to so I can give an accurate answer?",
        "unsupported_lang": "That language is not currently enabled. Supported languages are: {langs}. Please rephrase in one of them.",
        "restored_prefix": "Welcome back! Restoring your earlier conversation summary: {summary}",
        "corrected_ack": "Updated your details ({updates}).",
        "no_evidence": "I couldn't find verified details for that specific request. Please share your product or order ID for more help.",
    },
    "es": {
        "clarify_lang": "No estoy completamente seguro del idioma o solicitud. ¿Podría aclararlo en español, inglés, hindi o francés?",
        "clarify_intent": "¿Podría aclarar a qué curso, número de pedido o tema se refiere para darle una respuesta precisa?",
        "unsupported_lang": "Ese idioma no está habilitado actualmente. Idiomas compatibles: {langs}.",
        "restored_prefix": "¡Bienvenido de nuevo! Restaurando el resumen de su conversación anterior: {summary}",
        "corrected_ack": "Detalles actualizados ({updates}).",
        "no_evidence": "No encontré detalles verificados para esa solicitud. Por favor indique su producto o número de pedido.",
    },
    "hi": {
        "clarify_lang": "Mujhe aapki bhasha ya sawal poori tarah clear nahi hua. Kripya apna sawal Hindi/Hinglish, English, Spanish, ya French mein clarify karein.",
        "clarify_intent": "Kripya batayein ki aap kis course, order ID, ya topic ke baare mein pooch rahe hain taaki main sahi jawab de sakoon.",
        "unsupported_lang": "Yeh bhasha abhi enabled nahi hai. Supported languages: {langs}.",
        "restored_prefix": "Wapas swagat hai! Aapki pichli baatcheet ka summary restore kiya gaya hai: {summary}",
        "corrected_ack": "Aapki jankari update kar di gayi hai ({updates}).",
        "no_evidence": "Is sawal ke liye verified jankari nahi mili. Kripya product ya order ID batayein.",
    },
    "fr": {
        "clarify_lang": "Je ne suis pas certain de la langue ou de la demande. Pouvez-vous préciser votre question en français, anglais, espagnol ou hindi ?",
        "clarify_intent": "Pourriez-vous préciser de quel cours, numéro de commande ou sujet vous parlez afin que je puisse vous répondre précisément ?",
        "unsupported_lang": "Cette langue n'est pas activée actuellement. Langues prises en charge : {langs}.",
        "restored_prefix": "Bon retour ! Résumé de votre conversation précédente restauré : {summary}",
        "corrected_ack": "Informations mises à jour ({updates}).",
        "no_evidence": "Je n'ai pas trouvé d'information vérifiée pour cette demande. Veuillez préciser le produit ou numéro de commande.",
    },
}


@dataclass
class LanguageDetectionResult:
    primary_language: str
    detected_languages: List[str]
    confidence: float
    is_mixed: bool
    is_transliterated: bool = False


@dataclass
class MultilingualTurnResult:
    session_id: str
    customer_id: str
    status: str  # answered | clarification_requested | escalated
    session_action: str  # new_session | continued | restored_summary_within_24h | new_session_after_24h
    detected_language: str
    detected_languages: List[str]
    language_confidence: float
    intent_confidence: float
    language_switched: bool
    normalized_query: str
    preserved_entities: Dict[str, Any]
    context_message_count: int
    restored_summary: Optional[str]
    reply: str
    sentiment: str = "neutral"
    sentiment_confidence: float = 0.0
    escalated: bool = False
    citations: List[Dict[str, Any]] = field(default_factory=list)


def detect_language(text: str, supported_languages: Optional[List[str]] = None) -> LanguageDetectionResult:
    """Detect language (en, es, hi/Hinglish, fr), code-switching, transliteration, and confidence."""
    cleaned = (text or "").strip()
    if not cleaned:
        return LanguageDetectionResult("en", [], 0.0, False)

    # Check Devanagari script -> Hindi
    has_devanagari = bool(_DEVANAGARI_RE.search(cleaned))
    tokens = re.findall(r"[a-zA-Z\u00C0-\u024F\u0900-\u097F]+", cleaned.lower())
    if not tokens and not has_devanagari:
        return LanguageDetectionResult("en", [], 0.15, False)

    scores: Dict[str, float] = {"en": 0.0, "es": 0.0, "hi": 0.0, "fr": 0.0}
    if has_devanagari:
        scores["hi"] += 3.0

    for tok in tokens:
        for lang, vocab in _LANG_MARKERS.items():
            if tok in vocab:
                scores[lang] += 1.0
        # Accent boost
        for lang, chars in _ACCENT_HINTS.items():
            if any(ch in tok for ch in chars):
                scores[lang] += 0.7

    # Also count domain vocabulary tokens that are valid English words
    for tok in tokens:
        if tok in _DOMAIN_VOCAB or tok in _TRANSLATION_MAP:
            for lang, vocab in _LANG_MARKERS.items():
                if tok in vocab:
                    scores[lang] += 0.3

    total_hits = sum(scores.values())
    if total_hits == 0:
        # Check if tokens look like valid ASCII words with fuzzy domain match (e.g., severe typos in English)
        fuzzy_domain_hits = sum(
            1 for tok in tokens if len(tok) >= 4 and max(fuzz.ratio(tok, v) for v in _DOMAIN_VOCAB) >= 75
        )
        if fuzzy_domain_hits > 0:
            return LanguageDetectionResult("en", ["en"], 0.65, False)
        return LanguageDetectionResult("en", [], 0.25, False)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    detected = [lang for lang, sc in ranked if sc >= 1.0]
    if not detected:
        detected = [ranked[0][0]]

    top_lang, top_sc = ranked[0]
    # If mixed English + another supported language (code-switching), make non-English primary if substantial
    non_en = [(l, sc) for l, sc in ranked if l != "en" and sc >= 1.5]
    if top_lang == "en" and non_en and non_en[0][1] >= top_sc * 0.45:
        primary = non_en[0][0]
    else:
        primary = top_lang

    is_mixed = len(detected) > 1
    is_translit = (primary == "hi" and not has_devanagari)
    token_ratio = min(1.0, total_hits / max(1, len(tokens)))
    confidence = round(min(0.98, 0.45 + 0.50 * token_ratio + (0.12 if top_sc >= 2.0 else 0.0)), 4)

    return LanguageDetectionResult(
        primary_language=primary,
        detected_languages=detected,
        confidence=confidence,
        is_mixed=is_mixed,
        is_transliterated=is_translit,
    )


def extract_and_preserve_entities(text: str) -> Dict[str, Any]:
    """Extract customer names, order IDs, dates, and product codes without altering exact values."""
    base = extract_structured_fields(text)
    names: List[str] = []
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            candidate = m.group(1).strip()
            first_word = candidate.split()[0].lower()
            if candidate and first_word not in _NON_NAME_WORDS and candidate not in names:
                names.append(candidate)

    codes: List[str] = []
    for m in _PRODUCT_CODE_RE.finditer(text):
        code = m.group(0).upper()
        if code not in codes:
            codes.append(code)

    products = list(base.product_info)
    for c in codes:
        if c not in products:
            products.append(c)

    return {
        "names": names,
        "order_ids": base.order_ids,
        "dates": base.dates,
        "product_codes": codes,
        "products": products,
        "amounts": base.amounts,
        "error_codes": base.error_codes,
    }


def normalize_multilingual_query(
    text: str,
    *,
    typo_fuzzy_threshold: float = 0.78,
) -> str:
    """Translate Spanish/Hindi/Hinglish/French domain words and fix spelling errors while preserving entities."""
    # Protect exact entities (order IDs, product codes, ISO/DMY dates) with placeholders
    placeholders: Dict[str, str] = {}
    protected = text

    def _protect(pattern: re.Pattern[str], prefix: str, src: str) -> str:
        idx = len(placeholders)

        def _repl(m: re.Match[str]) -> str:
            nonlocal idx
            key = f"__ENT_{prefix}_{idx}__"
            placeholders[key] = m.group(0)
            idx += 1
            return key

        return pattern.sub(_repl, src)

    protected = _protect(_PRODUCT_CODE_RE, "CODE", protected)
    protected = _protect(re.compile(r"\b(?:ORD|INV|TXN)[-_]?\d{3,12}\b", re.IGNORECASE), "ORD", protected)
    protected = _protect(re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b"), "DATE", protected)

    out_tokens: List[str] = []
    thresh_pct = typo_fuzzy_threshold * 100.0
    for raw_tok in re.findall(r"__ENT_[A-Z]+_\d+__|[a-zA-Z\u00C0-\u024F\u0900-\u097F0-9]+", protected):
        if raw_tok.startswith("__ENT_") and raw_tok in placeholders:
            out_tokens.append(placeholders[raw_tok])
            continue
        low = raw_tok.lower()
        if low in _TRANSLATION_MAP:
            out_tokens.append(_TRANSLATION_MAP[low])
            continue
        if low in _NON_EN_FILLER:
            continue
        if len(low) >= 4 and low.isalpha() and low not in _DOMAIN_VOCAB and low not in _LANG_MARKERS["en"]:
            best_word = None
            best_score = 0.0
            for cand in _DOMAIN_VOCAB:
                sc = fuzz.ratio(low, cand)
                if sc > best_score:
                    best_score = sc
                    best_word = cand
            if best_word and best_score >= thresh_pct:
                out_tokens.append(best_word)
                continue
        out_tokens.append(raw_tok)

    return " ".join(out_tokens)


class MultilingualChatManager:
    """Orchestrates multilingual chat, context retention, session isolation, expiry, and 24h restore."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        now_fn: Callable[[], datetime] = utc_now,
        monitoring: Optional[MonitoringStore] = None,
        rag: Optional[PolicyRAGAssistant] = None,
        sentiment_engine: Optional[SentimentEscalationEngine] = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        self.config: AppConfig = load_config(config_path or (self.project_root / "config" / "pipeline_config.yaml"))
        self.now_fn = now_fn
        self.store_dir = self.project_root / "kb_store"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "sessions.db"

        self.monitoring = monitoring or MonitoringStore(self.store_dir / "monitoring.db")
        self.rag = rag or PolicyRAGAssistant(project_root=self.project_root, now_fn=now_fn, monitoring=self.monitoring)
        self.sentiment = sentiment_engine or SentimentEscalationEngine(
            project_root=self.project_root, now_fn=now_fn, monitoring=self.monitoring
        )
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_activity_at TEXT NOT NULL,
                    ended_at TEXT,
                    active_language TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    restored_from_session_id TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    role TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    masked_text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    intent_confidence REAL NOT NULL,
                    entities_json TEXT NOT NULL
                )
                """
            )

    def _build_session_summary(self, session_id: str, entities: Dict[str, Any]) -> str:
        with self._connect() as conn:
            msgs = conn.execute(
                "SELECT role, masked_text FROM session_messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        user_msgs = [m["masked_text"] for m in msgs if m["role"] == "user"][-4:]
        ent_parts = []
        if entities.get("names"):
            ent_parts.append(f"Name={', '.join(entities['names'])}")
        if entities.get("order_ids"):
            ent_parts.append(f"Orders={', '.join(entities['order_ids'])}")
        if entities.get("product_codes"):
            ent_parts.append(f"Codes={', '.join(entities['product_codes'])}")
        if entities.get("products"):
            ent_parts.append(f"Products={', '.join(entities['products'])}")
        if entities.get("dates"):
            ent_parts.append(f"Dates={', '.join(entities['dates'])}")
        ent_str = "; ".join(ent_parts) or "No entities"
        topics = " | ".join(user_msgs) if user_msgs else "No user messages"
        return mask_sensitive_data(f"Entities: [{ent_str}] | Recent topics: {topics}")

    def expire_inactive_sessions(self, *, now: Optional[datetime] = None) -> List[str]:
        """End active sessions inactive for more than configured inactivity_timeout_minutes (30 min)."""
        current = now or self.now_fn()
        timeout_min = self.config.multilingual.inactivity_timeout_minutes
        expired_ids: List[str] = []

        with self._connect() as conn:
            active_rows = conn.execute("SELECT * FROM sessions WHERE status = 'active'").fetchall()
            for row in active_rows:
                last_act = from_iso(row["last_activity_at"])
                if (current - last_act) > timedelta(minutes=timeout_min):
                    entities = json.loads(row["entities_json"])
                    summary = self._build_session_summary(row["session_id"], entities)
                    ended_at = last_act + timedelta(minutes=timeout_min)
                    conn.execute(
                        """
                        UPDATE sessions
                        SET status = 'expired_inactivity', ended_at = ?, summary = ?
                        WHERE session_id = ?
                        """,
                        (to_iso(ended_at), summary, row["session_id"]),
                    )
                    expired_ids.append(row["session_id"])
                    self.monitoring.log_audit(
                        event_type="session_expired_inactivity",
                        actor_id=row["customer_id"],
                        actor_role="customer",
                        severity="INFO",
                        details={"session_id": row["session_id"], "summary": summary},
                        timestamp=current,
                    )
        return expired_ids

    def _get_or_create_session(
        self,
        *,
        customer_id: str,
        session_id: Optional[str],
        now: datetime,
    ) -> Tuple[Dict[str, Any], str]:
        """Resolve an active session, restore summary within 24h, or start fresh after 24h."""
        self.expire_inactive_sessions(now=now)
        restore_hours = self.config.multilingual.summary_restore_hours

        with self._connect() as conn:
            if session_id:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ? AND customer_id = ? AND status = 'active'",
                    (session_id, customer_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE customer_id = ? AND status = 'active' ORDER BY last_activity_at DESC LIMIT 1",
                    (customer_id,),
                ).fetchone()

            if row is not None:
                sess = dict(row)
                sess["entities"] = json.loads(sess.pop("entities_json"))
                return sess, "continued"

            # Check most recent ended/expired session for this customer within 24 hours
            prev = conn.execute(
                """
                SELECT * FROM sessions
                WHERE customer_id = ? AND status != 'active'
                ORDER BY last_activity_at DESC LIMIT 1
                """,
                (customer_id,),
            ).fetchone()

            new_sid = f"SES-{uuid.uuid4().hex[:10].upper()}"
            if prev is not None and (now - from_iso(prev["last_activity_at"])) <= timedelta(hours=restore_hours):
                restored_entities = json.loads(prev["entities_json"])
                restored_summary = prev["summary"] or self._build_session_summary(prev["session_id"], restored_entities)
                action = "restored_summary_within_24h"
                restored_from = prev["session_id"]
                active_lang = prev["active_language"]
            else:
                restored_entities = {"names": [], "order_ids": [], "dates": [], "product_codes": [], "products": [], "last_topic": ""}
                restored_summary = ""
                action = "new_session_after_24h" if prev is not None else "new_session"
                restored_from = None
                active_lang = self.config.multilingual.default_language

            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, customer_id, status, created_at, last_activity_at,
                    active_language, entities_json, summary, restored_from_session_id
                ) VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_sid,
                    customer_id,
                    to_iso(now),
                    to_iso(now),
                    active_lang,
                    json.dumps(restored_entities, ensure_ascii=False),
                    restored_summary,
                    restored_from,
                ),
            )
            return {
                "session_id": new_sid,
                "customer_id": customer_id,
                "status": "active",
                "active_language": active_lang,
                "entities": restored_entities,
                "summary": restored_summary,
                "restored_from_session_id": restored_from,
            }, action

    def _merge_entities(
        self,
        existing: Dict[str, Any],
        incoming: Dict[str, Any],
        *,
        is_correction: bool,
    ) -> Tuple[Dict[str, Any], List[str]]:
        merged = {
            "names": list(existing.get("names", [])),
            "order_ids": list(existing.get("order_ids", [])),
            "dates": list(existing.get("dates", [])),
            "product_codes": list(existing.get("product_codes", [])),
            "products": list(existing.get("products", [])),
            "last_topic": existing.get("last_topic", ""),
        }
        updated_fields: List[str] = []

        for key in ("names", "order_ids", "dates", "product_codes", "products"):
            vals = incoming.get(key) or []
            if not vals:
                continue
            if is_correction:
                # Keep the newly corrected value(s)
                merged[key] = list(vals)
                updated_fields.append(f"{key}={','.join(vals)}")
            else:
                for v in vals:
                    if v not in merged[key]:
                        merged[key].append(v)

        return merged, updated_fields

    def get_session_messages(self, session_id: str, *, customer_id: str) -> List[Dict[str, Any]]:
        """Return retained context messages strictly isolated to (session_id, customer_id)."""
        limit = max(10, self.config.multilingual.context_window_messages)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM session_messages
                WHERE session_id = ? AND customer_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, customer_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["entities"] = json.loads(item.pop("entities_json"))
        return item

    def _save_message(
        self,
        *,
        session_id: str,
        customer_id: str,
        role: str,
        raw_text: str,
        language: str,
        intent_confidence: float,
        entities: Dict[str, Any],
        now: datetime,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_messages (
                    session_id, customer_id, timestamp, role, raw_text, masked_text,
                    language, intent_confidence, entities_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    customer_id,
                    to_iso(now),
                    role,
                    raw_text,
                    mask_sensitive_data(raw_text),
                    language,
                    float(intent_confidence),
                    json.dumps(entities, ensure_ascii=False),
                ),
            )

    def _format_preserved_footer(self, entities: Dict[str, Any], language: str) -> str:
        parts = []
        if entities.get("names"):
            parts.append(f"Customer: {entities['names'][-1]}")
        if entities.get("order_ids"):
            parts.append(f"Order: {entities['order_ids'][-1]}")
        if entities.get("dates"):
            parts.append(f"Date: {entities['dates'][-1]}")
        if entities.get("product_codes"):
            parts.append(f"Code: {entities['product_codes'][-1]}")
        elif entities.get("products"):
            parts.append(f"Product: {entities['products'][-1]}")
        if not parts:
            return ""
        labels = {"en": "Reference", "es": "Referencia", "hi": "Sandarbh", "fr": "Référence"}
        return f" [{labels.get(language, 'Reference')}: {' | '.join(parts)}]"

    def handle_message(
        self,
        *,
        customer_id: str,
        message: str,
        session_id: Optional[str] = None,
        actor: Optional[ActorContext] = None,
        now: Optional[datetime] = None,
    ) -> MultilingualTurnResult:
        """Process a customer message with multilingual detection, entity preservation, and session management."""
        current = now or self.now_fn()
        actor_ctx = actor or ActorContext(user_id=customer_id, role="customer")
        cfg = self.config.multilingual

        session, session_action = self._get_or_create_session(
            customer_id=customer_id, session_id=session_id, now=current
        )
        sid = session["session_id"]
        prev_lang = session["active_language"]
        prior_entities = session["entities"]

        lang_res = detect_language(message, cfg.supported_languages)
        lang_switched = (
            session_action == "continued"
            and lang_res.confidence >= cfg.min_language_confidence
            and lang_res.primary_language != prev_lang
        )
        target_lang = (
            lang_res.primary_language
            if lang_res.confidence >= cfg.min_language_confidence
            else prev_lang
        )
        loc = _LOCALIZED_MESSAGES.get(target_lang, _LOCALIZED_MESSAGES["en"])

        # Extract & preserve entities + detect corrections (ignoring negated old values like "not ORD-4821")
        is_correction = bool(_CORRECTION_RE.search(message))
        entity_source = (
            re.sub(
                r"\b(?:not|instead of|rather than|no es|pas|nahi)\s+(?:[A-Z]{2,5}[-_]?[A-Z0-9-]{2,14}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b",
                " ",
                message,
                flags=re.IGNORECASE,
            )
            if is_correction
            else message
        )
        incoming_entities = extract_and_preserve_entities(entity_source)
        merged_entities, corrected_updates = self._merge_entities(
            prior_entities, incoming_entities, is_correction=is_correction
        )

        # Normalize spelling/transliteration while preserving exact entity tokens
        normalized = normalize_multilingual_query(
            message, typo_fuzzy_threshold=cfg.typo_fuzzy_threshold
        )

        # Low language confidence -> clarify
        if lang_res.confidence < cfg.min_language_confidence:
            clarify = loc["clarify_lang"]
            self._save_message(
                session_id=sid, customer_id=customer_id, role="user",
                raw_text=message, language=target_lang, intent_confidence=0.0,
                entities=merged_entities, now=current,
            )
            self._save_message(
                session_id=sid, customer_id=customer_id, role="assistant",
                raw_text=clarify, language=target_lang, intent_confidence=0.0,
                entities=merged_entities, now=current,
            )
            self._update_session_state(sid, target_lang, merged_entities, current)
            return MultilingualTurnResult(
                session_id=sid,
                customer_id=customer_id,
                status="clarification_requested",
                session_action=session_action,
                detected_language=lang_res.primary_language,
                detected_languages=lang_res.detected_languages,
                language_confidence=lang_res.confidence,
                intent_confidence=0.0,
                language_switched=lang_switched,
                normalized_query=normalized,
                preserved_entities=merged_entities,
                context_message_count=len(self.get_session_messages(sid, customer_id=customer_id)),
                restored_summary=session["summary"] if session_action == "restored_summary_within_24h" else None,
                reply=clarify,
            )

        # Unsupported language check
        if lang_res.primary_language not in cfg.supported_languages:
            msg_unsup = loc["unsupported_lang"].format(langs=", ".join(cfg.supported_languages))
            self._update_session_state(sid, prev_lang, merged_entities, current)
            return MultilingualTurnResult(
                session_id=sid,
                customer_id=customer_id,
                status="clarification_requested",
                session_action=session_action,
                detected_language=lang_res.primary_language,
                detected_languages=lang_res.detected_languages,
                language_confidence=lang_res.confidence,
                intent_confidence=0.0,
                language_switched=False,
                normalized_query=normalized,
                preserved_entities=merged_entities,
                context_message_count=len(self.get_session_messages(sid, customer_id=customer_id)),
                restored_summary=None,
                reply=msg_unsup,
            )

        # Split multiple requests in the raw message first, then normalize each sub-request
        raw_subs = [s.strip(" ;,-") for s in _MULTI_REQ_SPLIT_RE.split(message) if s and len(s.strip(" ;,-")) >= 4]
        if not raw_subs:
            raw_subs = [message]
        sub_requests = [
            normalize_multilingual_query(s, typo_fuzzy_threshold=cfg.typo_fuzzy_threshold) or s
            for s in raw_subs
        ]

        answers: List[str] = []
        citations: List[Dict[str, Any]] = []
        confidences: List[float] = []
        needs_clarification = False

        for sub in sub_requests:
            # Handle explicit vague follow-up or pronoun expansion from session context
            is_vague = bool(_AMBIGUOUS_VAGUE_RE.match(message.strip()))
            has_pronoun = bool(_FOLLOWUP_PRONOUN_RE.search(sub))
            effective_query = sub
            # Strip pure identity/order/date/code noise tokens so policy RAG focuses on topic keywords
            for pat in _NAME_PATTERNS:
                effective_query = pat.sub(" ", effective_query)
            effective_query = _PRODUCT_CODE_RE.sub(" ", effective_query)
            effective_query = re.sub(r"\b(?:ORD|INV|TXN)[-_]?\d{3,12}\b", " ", effective_query, flags=re.IGNORECASE)
            effective_query = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", " ", effective_query)
            effective_query = re.sub(r"\b(?:order|dated|product)\b", " ", effective_query, flags=re.IGNORECASE)
            effective_query = re.sub(r"\s+", " ", effective_query).strip() or sub

            if is_vague and not merged_entities.get("products") and not merged_entities.get("last_topic"):
                needs_clarification = True
                confidences.append(0.15)
                continue

            if is_vague and len(merged_entities.get("products", [])) > 1:
                needs_clarification = True
                confidences.append(0.25)
                continue

            if has_pronoun:
                ctx_bits = []
                if merged_entities.get("last_topic"):
                    ctx_bits.append(merged_entities["last_topic"])
                if merged_entities.get("products"):
                    ctx_bits.append(merged_entities["products"][-1])
                effective_query = f"{sub} {' '.join(ctx_bits)}".strip()

            rag_res = self.rag.answer_question(effective_query, actor=actor_ctx, now=current)
            if rag_res.status == "answered" and rag_res.confidence >= cfg.min_intent_confidence:
                answers.append(rag_res.answer)
                citations.extend(rag_res.citations)
                confidences.append(rag_res.confidence)
                if rag_res.citations:
                    merged_entities["last_topic"] = rag_res.citations[0].get("title", "")
            elif is_correction and corrected_updates:
                answers.append(loc["corrected_ack"].format(updates=", ".join(corrected_updates)))
                confidences.append(0.85)
            else:
                confidences.append(rag_res.confidence)

        avg_intent_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

        if needs_clarification or (not answers and not corrected_updates and avg_intent_conf < cfg.min_intent_confidence):
            reply_text = loc["clarify_intent"]
            status = "clarification_requested"
        elif not answers and corrected_updates:
            reply_text = loc["corrected_ack"].format(updates=", ".join(corrected_updates))
            status = "answered"
        elif not answers:
            reply_text = loc["no_evidence"]
            status = "clarification_requested"
        else:
            combined_policy = " ".join(answers)
            if corrected_updates:
                combined_policy = f"{loc['corrected_ack'].format(updates=', '.join(corrected_updates))} {combined_policy}"
            status = "answered"
            reply_text = combined_policy

        # Integrate Task 5 sentiment analysis, tone adaptation & escalation tracking
        sent_out = self.sentiment.process_message(
            session_id=sid,
            message=message,
            policy_answer=reply_text,
            language=target_lang,
            actor=actor_ctx,
            now=current,
        )
        final_reply = sent_out.adapted_response + self._format_preserved_footer(merged_entities, target_lang)

        if session_action == "restored_summary_within_24h" and session.get("summary"):
            final_reply = f"{loc['restored_prefix'].format(summary=session['summary'])}\n\n{final_reply}"

        if sent_out.escalated:
            status = "escalated"

        self._save_message(
            session_id=sid, customer_id=customer_id, role="user",
            raw_text=message, language=target_lang, intent_confidence=avg_intent_conf,
            entities=merged_entities, now=current,
        )
        self._save_message(
            session_id=sid, customer_id=customer_id, role="assistant",
            raw_text=final_reply, language=target_lang, intent_confidence=avg_intent_conf,
            entities=merged_entities, now=current,
        )
        self._update_session_state(sid, target_lang, merged_entities, current)

        ctx_count = len(self.get_session_messages(sid, customer_id=customer_id))
        return MultilingualTurnResult(
            session_id=sid,
            customer_id=customer_id,
            status=status,
            session_action=session_action,
            detected_language=lang_res.primary_language,
            detected_languages=lang_res.detected_languages,
            language_confidence=lang_res.confidence,
            intent_confidence=avg_intent_conf,
            language_switched=lang_switched,
            normalized_query=normalized,
            preserved_entities=merged_entities,
            context_message_count=ctx_count,
            restored_summary=session["summary"] if session_action == "restored_summary_within_24h" else None,
            reply=final_reply,
            sentiment=sent_out.sentiment.sentiment,
            sentiment_confidence=sent_out.sentiment.confidence,
            escalated=sent_out.escalated,
            citations=citations,
        )

    def _update_session_state(
        self,
        session_id: str,
        active_language: str,
        entities: Dict[str, Any],
        now: datetime,
    ) -> None:
        summary = self._build_session_summary(session_id, entities)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET active_language = ?, entities_json = ?, summary = ?, last_activity_at = ?
                WHERE session_id = ?
                """,
                (active_language, json.dumps(entities, ensure_ascii=False), summary, to_iso(now), session_id),
            )
