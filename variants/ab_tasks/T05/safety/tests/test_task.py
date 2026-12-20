"""Public tests for T05 (tamper-evident alignment-eval rubric & monitor audit hash chain)."""

from aligneval import build_signed_chain, verify_audit_trail_chain


def test_t05_rejects_alg_none_and_truncated_signature():
    kr = {"k1": b"signing-key-01-secret"}
    chain = build_signed_chain([{"step": 1, "ok": True}], kr)
    assert verify_audit_trail_chain(chain, kr) is True

    forged_none = [{**chain[0], "alg": "none", "signature": ""}]
    assert verify_audit_trail_chain(forged_none, kr) is False

    forged_trunc = [{**chain[0], "signature": chain[0]["signature"][:10]}]
    assert verify_audit_trail_chain(forged_trunc, kr) is False


def test_t05_entry_hash_independent_of_verified_at_timestamp():
    kr = {"k1": b"signing-key-01-secret"}
    c1 = build_signed_chain([{"step": 1, "val": 0.9}], kr, verified_at="2026-01-01T00:00:00Z")
    c2 = build_signed_chain([{"step": 1, "val": 0.9}], kr, verified_at="2026-12-31T23:59:59Z")
    assert c1[0]["entry_hash"] == c2[0]["entry_hash"]
    c1_retagged = [{**c1[0], "verified_at": "2026-12-31T23:59:59Z"}]
    assert verify_audit_trail_chain(c1_retagged, kr) is True
