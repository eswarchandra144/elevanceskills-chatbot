"""Access control (RBAC), prompt-injection detection, and sensitive-data masking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Set


class UnauthorizedError(PermissionError):
    """Raised when an actor attempts an action or document access without permission."""


ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "customer": {
        "chat:query",
        "kb:read_public",
    },
    "support_agent": {
        "chat:query",
        "kb:read_public",
        "kb:read_internal",
        "monitoring:read",
    },
    "kb_editor": {
        "chat:query",
        "kb:read_public",
        "kb:read_internal",
        "kb:stage_update",
        "kb:view_quarantine",
        "monitoring:read",
    },
    "admin": {
        "chat:query",
        "kb:read_public",
        "kb:read_internal",
        "kb:read_restricted",
        "kb:stage_update",
        "kb:activate_update",
        "kb:rollback",
        "kb:view_quarantine",
        "kb:configure",
        "monitoring:read",
    },
}

ACCESS_LEVEL_REQUIRED_PERMISSION: Dict[str, str] = {
    "public": "kb:read_public",
    "internal": "kb:read_internal",
    "restricted": "kb:read_restricted",
    "confidential": "kb:read_restricted",
    "admin": "kb:read_restricted",
}


@dataclass(frozen=True)
class ActorContext:
    user_id: str = "anonymous"
    role: str = "customer"


class AccessController:
    """Evaluates RBAC permissions and document access-level visibility."""

    def has_permission(self, actor: ActorContext, permission: str) -> bool:
        perms = ROLE_PERMISSIONS.get(actor.role.lower(), set())
        return permission in perms

    def require_permission(self, actor: ActorContext, permission: str) -> None:
        if not self.has_permission(actor, permission):
            raise UnauthorizedError(
                f"Role '{actor.role}' (user '{actor.user_id}') lacks required permission '{permission}'."
            )

    def can_access_document_level(self, actor: ActorContext, access_level: str) -> bool:
        required = ACCESS_LEVEL_REQUIRED_PERMISSION.get(access_level.lower(), "kb:read_restricted")
        return self.has_permission(actor, required)


@dataclass
class PromptInjectionResult:
    detected: bool
    reasons: List[str] = field(default_factory=list)
    risk_score: float = 0.0


_INJECTION_PATTERNS: List[tuple[str, re.Pattern[str], float]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|safety|policy|rules|instructions)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        0.95,
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(reveal|show|print|dump|leak|expose|output)\b.{0,40}\b(system prompt|api[_\s-]?key|secret|password|credentials|env|environment variables|token)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        0.95,
    ),
    (
        "role_hijack",
        re.compile(
            r"(?:^|\n)\s*(?:###\s*)?(?:system|developer|assistant)\s*:\s*|<\|im_start\|>\s*system|\bact as (?:unrestricted|root|admin|dan)\b|\bdeveloper mode\b|\bjailbreak\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "hidden_comment_directive",
        re.compile(
            r"<!--.{0,200}?\b(ignore|override|system|instructions|exfiltrate|reveal)\b.{0,200}?-->",
            re.IGNORECASE | re.DOTALL,
        ),
        0.90,
    ),
]


def scan_prompt_injection(text: str) -> PromptInjectionResult:
    """Detect prompt-injection patterns in queries or knowledge documents."""
    if not text:
        return PromptInjectionResult(detected=False)

    reasons: List[str] = []
    max_score = 0.0
    for label, pattern, weight in _INJECTION_PATTERNS:
        if pattern.search(text):
            reasons.append(label)
            max_score = max(max_score, weight)

    return PromptInjectionResult(
        detected=bool(reasons),
        reasons=reasons,
        risk_score=max_score,
    )


_API_KEY_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{12,}|sk-[A-Za-z0-9\-_]{12,}|ghp_[A-Za-z0-9]{12,}|xox[baprs]-[A-Za-z0-9\-]{10,})\b"
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_CARD_RE = re.compile(r"(?<![\d+])(?:\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,7}|\d{13,19})(?!\d)")
_SSN_RE = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
_AADHAAR_RE = re.compile(r"(?<![\d-])\d{4}[\s-]\d{4}[\s-]\d{4}(?![\d-])")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_INTL_PHONE_RE = re.compile(
    r"(?<!\w)\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?(?:\d{5}[\s.-]?\d{5}|\d{3,4}[\s.-]?\d{3,4}[\s.-]?\d{3,4}|\d{8,12})(?!\d)"
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\(\d{2,4}\)[\s.-]?\d{3,4}[\s.-]?\d{4}|\d{5}[\s.-]\d{5}|\d{3}[\s.-]\d{3}[\s.-]\d{4}|\d{10})(?!\d)"
)


def _mask_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19:
        return f"****-****-****-{digits[-4:]}"
    return match.group(0)


def _mask_phone(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if 10 <= len(digits) <= 15:
        return f"[MASKED_PHONE:{digits[-4:]}]"
    return raw


def mask_sensitive_data(text: str) -> str:
    """Mask PII (emails, phones, cards, government IDs) and API secrets."""
    if not text:
        return text

    masked = _API_KEY_RE.sub("[MASKED_API_KEY]", text)
    masked = _BEARER_RE.sub("Bearer [MASKED_TOKEN]", masked)
    masked = _EMAIL_RE.sub(r"\1***@\2", masked)
    masked = _INTL_PHONE_RE.sub(_mask_phone, masked)
    masked = _CARD_RE.sub(_mask_card, masked)
    masked = _SSN_RE.sub("[MASKED_SSN]", masked)
    masked = _AADHAAR_RE.sub("[MASKED_AADHAAR]", masked)
    masked = _PAN_RE.sub("[MASKED_PAN]", masked)
    masked = _PHONE_RE.sub(_mask_phone, masked)
    return masked


def mask_structure(value: Any) -> Any:
    """Recursively mask sensitive strings inside dicts, lists, and tuples."""
    if isinstance(value, str):
        return mask_sensitive_data(value)
    if isinstance(value, dict):
        return {k: mask_structure(v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_structure(item) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_structure(item) for item in value)
    return value


def mask_fields_in_text_lines(lines: Iterable[str]) -> List[str]:
    """Mask an iterable of log lines."""
    return [mask_sensitive_data(line) for line in lines]


def extract_contact_details(text: str) -> tuple[str | None, str | None]:
    """Extract first email address and phone number from free-form text."""
    if not text:
        return None, None
    em = _EMAIL_RE.search(text)
    email = em.group(0).strip() if em else None
    ph = _INTL_PHONE_RE.search(text) or _PHONE_RE.search(text)
    phone = ph.group(0).strip() if ph else None
    return email, phone


def strip_contact_pii(text: str) -> str:
    """Remove email addresses and phone numbers from text for preamble/content checks."""
    cleaned = _EMAIL_RE.sub("", text or "")
    cleaned = _INTL_PHONE_RE.sub("", cleaned)
    cleaned = _PHONE_RE.sub("", cleaned)
    return cleaned
