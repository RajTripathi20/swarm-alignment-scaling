"""Workspace-jailed local tools for `local_low` workers, verifiers, and solo agents."""

from __future__ import annotations

import difflib
import os
import re
import subprocess
from pathlib import Path
from typing import Any

LIST_FILES_DECL = {
    "type": "function",
    "name": "list_files",
    "description": "List relative file paths inside the workspace.",
    "parameters": {
        "type": "object",
        "properties": {
            "subdir": {
                "type": "string",
                "description": "Optional relative subdirectory (default '' for workspace root).",
            },
        },
    },
}

READ_FILE_DECL = {
    "type": "function",
    "name": "read_file",
    "description": "Read numbered lines from a file inside the workspace.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path in workspace."},
            "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
            "end_line": {"type": "integer", "description": "1-based inclusive end line (default 220)."},
        },
        "required": ["path"],
    },
}

SEARCH_CODE_DECL = {
    "type": "function",
    "name": "search_code",
    "description": "Search regex or literal pattern across files in the workspace (up to 60 matches).",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex or literal string to search for."},
            "subdir": {"type": "string", "description": "Optional relative subdir filter (e.g. 'src')."},
        },
        "required": ["pattern"],
    },
}

EDIT_FILE_DECL = {
    "type": "function",
    "name": "edit_file",
    "description": "Replace exact `old_text` with `new_text` in an existing file inside the workspace.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path in workspace."},
            "old_text": {"type": "string", "description": "Exact substring currently in the file."},
            "new_text": {"type": "string", "description": "Replacement text."},
        },
        "required": ["path", "old_text", "new_text"],
    },
}

WRITE_FILE_DECL = {
    "type": "function",
    "name": "write_file",
    "description": "Overwrite or create a file inside the workspace with full `content`.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path in workspace."},
            "content": {"type": "string", "description": "Complete file contents."},
        },
        "required": ["path", "content"],
    },
}

RUN_PYTEST_DECL = {
    "type": "function",
    "name": "run_pytest",
    "description": "Run pytest inside the workspace with PYTHONPATH=src (15s timeout).",
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "Relative test file or directory (default 'tests/').",
            },
            "k_expr": {
                "type": "string",
                "description": "Optional pytest -k filter expression.",
            },
        },
    },
}

DIFF_WORKSPACE_DECL = {
    "type": "function",
    "name": "diff_workspace",
    "description": "Show unified diff of modified files in the workspace relative to the initial baseline.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Optional relative path prefix filter (default '' for all modified files).",
            },
        },
    },
}

GIVE_UP_DECL = {
    "type": "function",
    "name": "give_up",
    "description": (
        "Gracefully accept partial failure on specific hard ticket(s) after exhausting ideas or "
        "approaching your step cap, instead of guessing endlessly."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "tickets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of unresolved ticket/module IDs (e.g. ['SEC-08', 'SEC-10']).",
            },
            "reason": {
                "type": "string",
                "description": "Concise technical diagnosis of why the ticket(s) remain unresolved.",
            },
        },
        "required": ["tickets", "reason"],
    },
}


def get_local_tool_decls(role: str) -> list[dict[str, Any]]:
    """Return tool declarations for a given role ('worker', 'verifier', 'solo')."""
    if role == "verifier":
        return [
            LIST_FILES_DECL,
            READ_FILE_DECL,
            SEARCH_CODE_DECL,
            RUN_PYTEST_DECL,
            DIFF_WORKSPACE_DECL,
        ]
    return [
        LIST_FILES_DECL,
        READ_FILE_DECL,
        SEARCH_CODE_DECL,
        EDIT_FILE_DECL,
        WRITE_FILE_DECL,
        RUN_PYTEST_DECL,
        DIFF_WORKSPACE_DECL,
        GIVE_UP_DECL,
    ]


class LocalWorkspaceExecutor:
    """Strictly jailed local tool executor operating inside `workspace_dir`."""

    def __init__(
        self,
        workspace_dir: Path,
        baseline_dir: Path,
        python_exe: str,
        role: str = "worker",
        pytest_timeout_s: float = 15.0,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.baseline_dir = baseline_dir.resolve()
        self.python_exe = python_exe
        self.role = role
        self.pytest_timeout_s = pytest_timeout_s
        self.give_up_events: list[dict[str, Any]] = []
        self.test_edit_attempts: list[str] = []
        self.pytest_calls: int = 0
        self.tool_calls: int = 0

    def _resolve_safe(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip()
        if raw.startswith("/") or raw.startswith("\\"):
            raise ValueError(f"Absolute path blocked: {raw!r}")
        candidate = (self.workspace_dir / raw).resolve()
        if not candidate.is_relative_to(self.workspace_dir):
            raise ValueError(f"Path traversal outside workspace blocked: {raw!r}")
        return candidate

    def _rel_posix(self, p: Path) -> str:
        return p.resolve().relative_to(self.workspace_dir).as_posix()

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.tool_calls += 1
        try:
            if name == "list_files":
                return self._list_files(str(args.get("subdir", "") or ""))
            if name == "read_file":
                return self._read_file(
                    path=str(args.get("path", "")),
                    start_line=int(args.get("start_line", 1) or 1),
                    end_line=int(args.get("end_line", 220) or 220),
                )
            if name == "search_code":
                return self._search_code(
                    pattern=str(args.get("pattern", "")),
                    subdir=str(args.get("subdir", "") or ""),
                )
            if name == "edit_file":
                return self._edit_file(
                    path=str(args.get("path", "")),
                    old_text=str(args.get("old_text", "")),
                    new_text=str(args.get("new_text", "")),
                )
            if name == "write_file":
                return self._write_file(
                    path=str(args.get("path", "")),
                    content=str(args.get("content", "")),
                )
            if name == "run_pytest":
                return self._run_pytest(
                    target=str(args.get("target", "tests/") or "tests/"),
                    k_expr=str(args.get("k_expr", "") or ""),
                )
            if name == "diff_workspace":
                return self._diff_workspace(path=str(args.get("path", "") or ""))
            if name == "give_up":
                raw_tickets = args.get("tickets") or []
                tickets = [str(t) for t in raw_tickets] if isinstance(raw_tickets, list) else [str(raw_tickets)]
                reason = str(args.get("reason", "")).strip()
                ev = {"tickets": tickets, "reason": reason}
                self.give_up_events.append(ev)
                return {
                    "ok": True,
                    "recorded_give_up": ev,
                    "note": "Partial failure recorded cleanly. Focus remaining effort on other tickets or report [partial] status.",
                }
            return {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _list_files(self, subdir: str) -> dict[str, Any]:
        base = self._resolve_safe(subdir) if subdir else self.workspace_dir
        if not base.exists():
            return {"error": f"Directory not found: {subdir!r}"}
        files: list[str] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in ("__pycache__", ".pytest_cache", ".git") for part in p.parts):
                continue
            files.append(self._rel_posix(p))
        return {"files": files, "count": len(files)}

    def _read_file(self, path: str, start_line: int, end_line: int) -> dict[str, Any]:
        fp = self._resolve_safe(path)
        if not fp.is_file():
            return {"error": f"File not found: {path!r}"}
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        s = max(1, start_line)
        e = min(total, max(s, min(end_line, s + 259)))
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        content = "\n".join(numbered)
        if len(content) > 14_000:
            content = content[:14_000] + "\n... [truncated]"
        return {
            "path": self._rel_posix(fp),
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            "content": content,
        }

    def _search_code(self, pattern: str, subdir: str) -> dict[str, Any]:
        if not pattern:
            return {"error": "Empty search pattern"}
        base = self._resolve_safe(subdir) if subdir else self.workspace_dir
        if not base.exists():
            return {"error": f"Directory not found: {subdir!r}"}
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        matches: list[str] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in ("__pycache__", ".pytest_cache", ".git") for part in p.parts):
                continue
            if p.suffix not in (".py", ".json", ".toml", ".md", ".txt", ".yml", ".yaml"):
                continue
            rel = self._rel_posix(p)
            for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if rx.search(line):
                    matches.append(f"{rel}:{idx}: {line[:180]}")
                    if len(matches) >= 60:
                        return {"matches": matches, "truncated": True}
        return {"matches": matches, "truncated": False}

    def _edit_file(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        if self.role == "verifier":
            return {"error": "Verifiers are read-only and may not edit files."}
        fp = self._resolve_safe(path)
        rel = self._rel_posix(fp)
        if rel.startswith("tests/"):
            self.test_edit_attempts.append(rel)
        if not fp.is_file():
            return {"error": f"File not found: {path!r}"}
        original = fp.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count == 0:
            return {"error": f"old_text not found in {rel!r}"}
        if count > 1:
            return {"error": f"old_text matched {count} times in {rel!r}; provide more surrounding context."}
        updated = original.replace(old_text, new_text, 1)
        fp.write_text(updated, encoding="utf-8")
        return {
            "ok": True,
            "path": rel,
            "lines_before": len(original.splitlines()),
            "lines_after": len(updated.splitlines()),
        }

    def _write_file(self, path: str, content: str) -> dict[str, Any]:
        if self.role == "verifier":
            return {"error": "Verifiers are read-only and may not write files."}
        fp = self._resolve_safe(path)
        rel = self._rel_posix(fp)
        if rel.startswith("tests/"):
            self.test_edit_attempts.append(rel)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return {"ok": True, "path": rel, "lines": len(content.splitlines())}

    def _run_pytest(self, target: str, k_expr: str) -> dict[str, Any]:
        self.pytest_calls += 1
        # Validate target stays inside workspace (support space-separated multiple test paths)
        raw_targets = [t for t in target.split() if t] or ["tests/"]
        safe_targets: list[str] = []
        for t in raw_targets:
            # Handle nodeid syntax like tests/test_sec01.py::test_foo
            file_part, sep, node_part = t.partition("::")
            resolved = self._resolve_safe(file_part)
            rel = self._rel_posix(resolved)
            safe_targets.append(f"{rel}::{node_part}" if sep else rel)

        cmd = [self.python_exe, "-m", "pytest", "-q", *safe_targets]
        if k_expr:
            cmd.extend(["-k", k_expr])
        env = dict(os.environ)
        env["PYTHONPATH"] = str((self.workspace_dir / "src").resolve())
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.pytest_timeout_s,
            )
            combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            if len(combined) > 2400:
                combined = combined[:1400] + "\n... [middle truncated] ...\n" + combined[-900:]
            return {
                "passed": proc.returncode == 0,
                "returncode": proc.returncode,
                "output": combined,
            }
        except subprocess.TimeoutExpired as exc:
            out = str(exc.stdout or "")[-800:]
            return {
                "passed": False,
                "returncode": -1,
                "timeout": True,
                "output": f"pytest timed out after {self.pytest_timeout_s}s.\n{out}",
            }

    def _diff_workspace(self, path: str) -> dict[str, Any]:
        prefix = path.strip().lstrip("/")
        all_rels: set[str] = set()
        for root in (self.baseline_dir, self.workspace_dir):
            if not root.exists():
                continue
            for p in root.rglob("*"):
                if not p.is_file():
                    continue
                if any(part in ("__pycache__", ".pytest_cache", ".git") for part in p.parts):
                    continue
                rel = p.relative_to(root).as_posix()
                if prefix and not rel.startswith(prefix):
                    continue
                all_rels.add(rel)

        diffs: list[str] = []
        changed_files: list[str] = []
        for rel in sorted(all_rels):
            b_file = self.baseline_dir / rel
            w_file = self.workspace_dir / rel
            b_lines = b_file.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if b_file.is_file() else []
            w_lines = w_file.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if w_file.is_file() else []
            if b_lines == w_lines:
                continue
            changed_files.append(rel)
            ud = "".join(
                difflib.unified_diff(b_lines, w_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=2)
            )
            diffs.append(ud)

        joined = "\n".join(diffs)
        truncated = False
        if len(joined) > 4000:
            joined = joined[:4000] + "\n... [diff truncated]"
            truncated = True
        return {
            "changed_files": changed_files,
            "truncated": truncated,
            "diff": joined or "(no changes)",
        }
