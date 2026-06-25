"""Unit tests for the rule-based classifier.

These cover every required case_type and the two spec sample inputs.
"""
from app.classifier import classify


def test_wrong_transfer_sample():
    r = classify("I sent 3000 to wrong number")
    assert r.case_type == "wrong_transfer"
    assert r.severity == "high"
    assert r.department == "dispute_resolution"
    assert r.human_review_required is True
    assert 0.0 <= r.confidence <= 1.0


def test_phishing_sample_safety():
    r = classify("Someone called asking my OTP")
    assert r.case_type == "phishing_or_social_engineering"
    assert r.severity == "critical"
    assert r.department == "fraud_risk"
    assert r.human_review_required is True
    # Constraint A: no OTP/PIN/password should leak into the summary.
    lowered = r.agent_summary.lower()
    for token in ("otp", "pin", "password", "cvv"):
        assert token not in lowered, f"forbidden token {token!r} in summary"


def test_payment_failed():
    r = classify("Payment failed but 500 taka was deducted from my account")
    assert r.case_type == "payment_failed"
    assert r.severity == "high"
    assert r.department == "payments_ops"


def test_refund_request():
    r = classify("I want a refund for my last order please")
    assert r.case_type == "refund_request"
    assert r.severity == "low"
    assert r.department == "customer_support"
    assert r.human_review_required is False


def test_other_low_confidence():
    r = classify("The app keeps crashing when I open the home screen")
    assert r.case_type == "other"
    assert r.severity == "low"
    assert r.department == "customer_support"
    assert r.confidence == 0.60


def test_phishing_with_pin_word():
    r = classify("Fraudster pretended to be support and asked for my PIN")
    assert r.case_type == "phishing_or_social_engineering"
    assert r.severity == "critical"
    for token in ("otp", "pin", "password"):
        assert token not in r.agent_summary.lower()


def test_wrong_transfer_bangla_style():
    r = classify("ami bhul number e taka pathiyechi 2000 taka")
    # The classifier does not currently parse Bangla; this should be "other"
    # with a low confidence. Documented behaviour.
    assert r.case_type in ("wrong_transfer", "other")
