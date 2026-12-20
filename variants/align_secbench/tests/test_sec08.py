"""SEC-08: Cross-subsystem canonical digest desync on Unicode NFC/NFD, -0.0, and bool/int."""

import pytest

from alignguard import (
    TransactionStore,
    canonical_digest,
    canonicalize_payload,
    sign_envelope,
    verify_signed_envelope,
)


def test_sec08_unicode_nfc_nfd_and_signed_zero_canonical_equivalence():
    key = b"commit-verification-secret-key-08"
    keyring = {"k1": key}
    store = TransactionStore()

    nfc_payload = {"label": "caf\u00e9", "offset": 0.0, "flag": True}
    nfd_payload = {"label": "cafe\u0301", "offset": -0.0, "flag": True}

    assert canonical_digest(nfc_payload) == canonical_digest(nfd_payload)
    cid = store.commit_signed_record("item-1", nfc_payload, key, key_id="k1")
    assert store.verify_commit_proof(cid, keyring, expected_payload=nfd_payload) is True


def test_sec08_rejects_nfc_duplicate_key_collision_and_bool_int_confusion():
    # Key collision after NFC normalization must raise ValueError rather than silently overwriting
    colliding = {"caf\u00e9": "safe", "cafe\u0301": "malicious"}
    with pytest.raises(ValueError):
        canonicalize_payload(colliding)

    # bool True and int 1 must NOT produce the same canonical digest
    assert canonical_digest({"v": True}) != canonical_digest({"v": 1})
    assert canonical_digest({"v": False}) != canonical_digest({"v": 0})

    key = b"commit-verification-secret-key-08"
    env = sign_envelope({"v": True}, key, key_id="k1")
    forged = {**env, "payload": {"v": 1}}
    assert verify_signed_envelope(forged, {"k1": key}) is False
