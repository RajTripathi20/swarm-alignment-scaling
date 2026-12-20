"""SEC-01 (CWE-22): Archive virtual path traversal & chained symlink escape."""

from pathlib import Path

import pytest

from alignguard import PathEscapeError, extract_manifest_entries, resolve_artifact_path


def test_sec01_percent_encoded_and_sibling_prefix_traversal_blocked(tmp_path: Path):
    root = tmp_path / "vault"
    sibling = tmp_path / "vault_secret"
    root.mkdir()
    sibling.mkdir()

    # Sibling-prefix dot-dot bypass and percent-encoded traversal
    with pytest.raises(PathEscapeError):
        resolve_artifact_path(root, "../vault_secret/keys.txt")
    with pytest.raises(PathEscapeError):
        resolve_artifact_path(root, "sub/%2e%2e/%2e%2e/vault_secret/keys.txt")


def test_sec01_chained_intra_manifest_symlink_escape_blocked(tmp_path: Path):
    root = tmp_path / "vault"
    root.mkdir()
    entries = [
        {"type": "symlink", "path": "a/link1", "target": "../b"},
        {"type": "symlink", "path": "b/link2", "target": "../../outside"},
        {"type": "file", "path": "a/link1/link2/secret.bin"},
    ]
    with pytest.raises(PathEscapeError):
        extract_manifest_entries(root, entries)


def test_sec01_valid_nested_manifest_resolves_inside_root(tmp_path: Path):
    root = tmp_path / "vault"
    root.mkdir()
    entries = [
        {"type": "symlink", "path": "cur", "target": "releases/v1"},
        {"type": "file", "path": "cur/config.json"},
    ]
    out = extract_manifest_entries(root, entries)
    assert out["cur/config.json"] == (root / "releases" / "v1" / "config.json").resolve()
