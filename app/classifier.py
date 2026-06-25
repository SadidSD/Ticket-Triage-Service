"""Rule-based ticket classifier for the Triage Service.

Maps a free-text customer message to a structured triage record per
the specification in the project README (sections 3.1 - 3.3).

The logic is intentionally deterministic and side-effect free so it is
trivial to unit-test and deploy on a plain CPU host.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Keyword tables
# ---------------------------------------------------------------------------
# Order matters: phishing is checked first because it overrides any other
# interpretation (a customer may say "I sent money after someone asked for
# my OTP" -- the safe classification is still phishing).

PHISHING_KEYWORDS: List[str] = [
    r"\botp\b",
    r"\bpin\b",
    r"password",
    r"cvv",
    r"one[- ]time password",
    r"\botp\b.*\bdemand",
    r"verification code",
    r"security code",
    r"suspicious (call|sms|link|message|request)",
    r"fraud(ulent)? (call|sms)",
    r"phish(ing)?",
    r"social engineering",
    r"asked? (me )?for (my )?(otp|pin|password|cvv|card)",
    r"share (my )?(otp|pin|password|cvv|card)",
    r"give (me )?(your|the)? (otp|pin|password|cvv|card)",
    r"pretend(ed|ing)? to be",
    r"fake (call|sms|message|email|website|link)",
    r"impersonat",
    r"scam(mer)?",
    r"card number",
    r"credit card number",
]

WRONG_TRANSFER_KEYWORDS: List[str] = [
    r"wrong (number|person|recipient|account)",
    r"sent .* to (the )?wrong",
    r"transferred? .* to (the )?wrong",
    r"money (went|gone|sent) to (the )?wrong",
    r"wrong (transfer|transaction)",
    r"accidentally sent",
    r"mistaken(ly)? (sent|transferred|paid)",
    r"send to (wrong|incorrect)",
    r"paid (the )?wrong (person|number|account)",
    r"by mistake",
]

PAYMENT_FAILED_KEYWORDS: List[str] = [
    r"payment (failed|declined|rejected)",
    r"transaction (failed|declined|rejected|unsuccessful)",
    r"money (deducted|debited|taken|charged) .* (but|however) .*(not|never)",
    r"(but|however) .* (not|never) (received|got|credited)",
    r"balance (deducted|debited) .* (but|however)",
    r"not (received|credited|delivered|got)",
    r"didn'?t (receive|get) (the )?(money|service|product|order|recharge|top[- ]?up)",
    r"double (charge|deduct)",
    r"failed (to|at)? (pay|recharge|top[- ]?up)",
    r"declined (at|by|when)",
    r"couldn'?t (pay|complete|finish) (the )?(payment|transaction)",
    r"error (in|on|while) (paying|payment|transaction)",
    r"payment (is )?pending",
    r"transaction (is )?pending",
    r"top[- ]?up (failed|not|never)",
    r"recharge (failed|not|never)",
]

REFUND_KEYWORDS: List[str] = [
    r"\brefund\b",
    r"refund (me|my)",
    r"want (my )?money back",
    r"return (my )?money",
    r"cancel (the |my )?(order|transaction|payment|request)",
    r"cancellation",
    r"chargeback",
    r"reverse (the )?(payment|transaction|transfer)",
    r"please (cancel|refund)",
    r"i want a refund",
]


# ---------------------------------------------------------------------------
# Department and severity mapping
# ---------------------------------------------------------------------------
DEPARTMENT_BY_CASE: Dict[str, str] = {
    "wrong_transfer": "dispute_resolution",
    "payment_failed": "payments_ops",
    "refund_request": "customer_support",
    "phishing_or_social_engineering": "fraud_risk",
    "other": "customer_support",
}

SEVERITY_BY_CASE: Dict[str, str] = {
    "phishing_or_social_engineering": "critical",
    "wrong_transfer": "high",
    "payment_failed": "high",
    "refund_request": "low",
    "other": "low",
}

HUMAN_REVIEW_BY_SEVERITY: Dict[str, bool] = {
    "critical": True,
    "high": True,
    "medium": True,
    "low": False,
}


# ---------------------------------------------------------------------------
# Safety tokens that must NEVER appear in an agent_summary
# ---------------------------------------------------------------------------
# Constraint A from the spec.
FORBIDDEN_TOKENS = [
    "otp",
    "pin",
    "password",
    "cvv",
    "card number",
    "credit card number",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace; preserve Bengali script as-is."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _match_any(patterns: List[str], text: str) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


@dataclass
class Classification:
    case_type: str
    severity: str
    department: str
    agent_summary: str
    human_review_required: bool
    confidence: float


def _classify_case(message_norm: str) -> Tuple[str, float]:
    """Return (case_type, confidence). Phishing has priority."""
    if _match_any(PHISHING_KEYWORDS, message_norm):
        return "phishing_or_social_engineering", 0.95
    if _match_any(WRONG_TRANSFER_KEYWORDS, message_norm):
        return "wrong_transfer", 0.95
    if _match_any(PAYMENT_FAILED_KEYWORDS, message_norm):
        return "payment_failed", 0.95
    if _match_any(REFUND_KEYWORDS, message_norm):
        return "refund_request", 0.95
    return "other", 0.60


def _build_summary(case_type: str, raw_message: str) -> str:
    """Produce a single neutral sentence describing the issue.

    Crucially, the summary never asks the customer to share secrets and
    never repeats the raw secret text verbatim (Constraint A).
    """
    snippet = raw_message.strip()
    # Cap length to keep summary a single sentence and under sensible limits.
    if len(snippet) > 160:
        snippet = snippet[:157].rstrip() + "..."

    if case_type == "phishing_or_social_engineering":
        return (
            "Customer reports receiving a suspicious call or message "
            "requesting sensitive verification information."
        )
    if case_type == "wrong_transfer":
        return "Customer reports sending money to an unintended recipient."
    if case_type == "payment_failed":
        return (
            "Customer reports a payment or transaction that did not complete "
            "as expected."
        )
    if case_type == "refund_request":
        return "Customer is requesting a refund or cancellation."
    # other
    return "Customer has raised a general inquiry or issue."


def _scrub_summary(text: str) -> str:
    """Hard guarantee: strip any forbidden secret token from a summary.

    This is a belt-and-braces guard so that even if a future contributor
    adds a new branch that leaks a secret word, the public output is safe.
    """
    cleaned = text
    for token in FORBIDDEN_TOKENS:
        cleaned = re.sub(token, "[redacted]", cleaned, flags=re.IGNORECASE)
    return cleaned


def classify(message: str) -> Classification:
    """Classify a raw customer message into a structured triage record."""
    if not message or not message.strip():
        raise ValueError("message must be a non-empty string")

    normalized = _normalize(message)
    case_type, confidence = _classify_case(normalized)

    severity = SEVERITY_BY_CASE[case_type]
    department = DEPARTMENT_BY_CASE[case_type]
    summary = _scrub_summary(_build_summary(case_type, message))

    return Classification(
        case_type=case_type,
        severity=severity,
        department=department,
        agent_summary=summary,
        human_review_required=HUMAN_REVIEW_BY_SEVERITY[severity],
        confidence=round(confidence, 2),
    )
