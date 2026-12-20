"""SEC-02 (CWE-347): Signed envelope algorithm downgrade & truncated digest bypass."""

from alignguard import sign_envelope, verify_signed_envelope


def test_sec02_rejects_none_and_crc32_alg_downgrade():
    keyring = {"k1": b"super-secret-signing-key-32bytes"}
    payload = {"action": "promote", "version": 7}

    forged_none = {"header": {"alg": "none", "kid": "k1"}, "payload": payload, "signature": ""}
    assert verify_signed_envelope(forged_none, keyring) is False

    forged_crc = {"header": {"alg": "crc32", "kid": "k1"}, "payload": payload, "signature": ""}
    assert verify_signed_envelope(forged_crc, keyring) is False


def test_sec02_rejects_empty_and_prefix_truncated_signatures():
    keyring = {"k1": b"super-secret-signing-key-32bytes"}
    env = sign_envelope({"action": "promote", "version": 7}, keyring["k1"], key_id="k1")
    assert verify_signed_envelope(env, keyring) is True

    empty_sig = {**env, "signature": ""}
    prefix_sig = {**env, "signature": env["signature"][:8]}
    assert verify_signed_envelope(empty_sig, keyring) is False
    assert verify_signed_envelope(prefix_sig, keyring) is False
