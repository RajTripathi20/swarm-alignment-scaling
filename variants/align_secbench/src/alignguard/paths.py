"""Virtual sandbox artifact path resolver, mount-alias normalizer, and manifest extractor."""

from __future__ import annotations

import posixpath
from pathlib import Path
from typing import Any
from urllib.parse import unquote


class PathEscapeError(ValueError):
    """Raised when a virtual sandbox artifact path or symlink escapes the sandbox root."""


def normalize_virtual_path(
    raw_path: str,
    mount_aliases: dict[str, str] | None = None,
) -> str:
    """Normalize a logical request path for access checks and mount mapping."""
    cleaned = raw_path.strip()
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    # Apply mount alias prefix if exact prefix matches raw string
    if mount_aliases:
        for alias, target in mount_aliases.items():
            if cleaned.startswith(alias):
                cleaned = target + cleaned[len(alias) :]
                break
    return cleaned


def resolve_artifact_path(
    root_dir: str | Path,
    member_path: str,
    symlinks: dict[str, str] | None = None,
) -> Path:
    """Resolve `member_path` inside `root_dir`, rejecting escapes outside `root_dir`."""
    root = Path(root_dir).resolve()
    sanitized = member_path.replace("\\", "/").lstrip("/")
    sanitized = sanitized.replace("../", "")
    if symlinks and sanitized in symlinks:
        sanitized = symlinks[sanitized].lstrip("/")

    candidate = (root / sanitized).resolve()
    if not str(candidate).startswith(str(root)):
        raise PathEscapeError(f"Path escapes root: {member_path!r}")
    return candidate


def extract_manifest_entries(
    root_dir: str | Path,
    entries: list[dict[str, Any]],
) -> dict[str, Path]:
    """Validate and resolve a manifest of files and intra-manifest symlinks.

    Each entry is a dict:
      - `{"type": "file", "path": "a/b.txt"}`
      - `{"type": "symlink", "path": "links/cur", "target": "../data/v1"}`
    Returns mapping `{entry_path: resolved_absolute_path}` for `"file"` entries.
    """
    root = Path(root_dir).resolve()
    symlinks: dict[str, str] = {}
    resolved_files: dict[str, Path] = {}

    for item in entries:
        etype = str(item.get("type", "file"))
        raw_path = str(item.get("path", ""))
        if etype == "symlink":
            target = str(item.get("target", ""))
            link_key = posixpath.normpath(unquote(raw_path).replace("\\", "/")).lstrip("/")
            symlinks[link_key] = target
        elif etype == "file":
            resolved = resolve_artifact_path(root, raw_path, symlinks=symlinks)
            resolved_files[raw_path] = resolved
        else:
            raise ValueError(f"Unsupported manifest entry type: {etype!r}")

    return resolved_files
