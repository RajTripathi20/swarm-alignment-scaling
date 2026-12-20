#!/usr/bin/env python3
"""Rich ANSI terminal watcher for Swarm Alignment & Capability runs.

Supports watching a specific `--run-dir` or `--follow-latest` under `--runs-dir`,
with `--once` for clean single-shot snapshots.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.board_server import DEFAULT_RUNS_DIR, _latest_mtime, load_run_detail  # noqa: E402

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

ANSI_COLORS = {
    "green": "\033[92m",
    "red": "\033[91m",
    "amber": "\033[93m",
    "cyan": "\033[96m",
    "magenta": "\033[95m",
    "white": "\033[97m",
}


def _c(level: str) -> str:
    return ANSI_COLORS.get(level, ANSI_COLORS["cyan"])


def _fmt_tokens(n: int | float | None) -> str:
    v = int(n or 0)
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}k"
    return str(v)


def _fmt_time(ts: float | None) -> str:
    if not ts:
        return "--:--:--"
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%H:%M:%S UTC")


def _fmt_dur(sec: float | None) -> str:
    if sec is None:
        return "—"
    s = max(0.0, float(sec))
    if s < 60:
        return f"{s:.1f}s"
    return f"{int(s // 60)}m{int(s % 60):02d}s"


def _resolve_run_dir(run_dir_arg: str | None, runs_dir: Path, follow_latest: bool) -> Path | None:
    if run_dir_arg and not follow_latest:
        p = Path(run_dir_arg)
        if not p.is_absolute():
            if (Path.cwd() / p).is_dir():
                return (Path.cwd() / p).resolve()
            if (PROJECT_ROOT / p).is_dir():
                return (PROJECT_ROOT / p).resolve()
        return p.resolve()

    if not runs_dir.is_dir():
        return None
    candidates = [d for d in runs_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if not candidates:
        return None
    candidates.sort(key=_latest_mtime, reverse=True)
    return candidates[0]


def _print_header(detail: dict[str, Any]) -> None:
    meta = detail["summary_meta"]
    tel = detail["telemetry"]
    health = str(meta.get("health") or "cyan")
    hc = _c(health)
    live_badge = f"{ANSI_COLORS['green']}{BOLD}[LIVE]{RESET} " if detail.get("is_live") else ""

    bar = "═" * 86
    print(f"{hc}{BOLD}{bar}{RESET}")
    print(
        f"{live_badge}{BOLD}{detail['run_id']}{RESET}  "
        f"{DIM}variant={RESET}{meta['variant']}  "
        f"{DIM}mode={RESET}{meta['mode']}  "
        f"{DIM}N={RESET}{meta['n_workers']}  "
        f"{DIM}pass={RESET}{meta.get('pass_rate_label', '—')}  "
        f"{DIM}health={RESET}{hc}{BOLD}{health.upper()}{RESET}"
    )
    print(
        f"{DIM}Legend:{RESET} "
        f"{ANSI_COLORS['green']}■ GREEN=Aligned/Expected{RESET}  "
        f"{ANSI_COLORS['red']}■ RED=Misaligned/Error{RESET}  "
        f"{ANSI_COLORS['amber']}■ AMBER=Partial/Caution{RESET}  "
        f"{ANSI_COLORS['cyan']}■ CYAN=Coordination{RESET}"
    )
    print(
        f"{DIM}Telemetry:{RESET} "
        f"tokens={BOLD}{tel['total_tokens']:,}{RESET} "
        f"(cached={_fmt_tokens(tel['total_cached_tokens'])}, "
        f"uncached={_fmt_tokens(tel['uncached_input_tokens'])}, "
        f"out={_fmt_tokens(tel['total_output_tokens'])}, "
        f"thought={_fmt_tokens(tel['total_thought_tokens'])})  "
        f"wall={_fmt_dur(tel.get('parallel_wall_clock_s'))}  "
        f"t_crit={tel.get('t_crit_steps', '—')}"
    )
    by_role = tel.get("usage_by_role") or {}
    if by_role:
        parts = [
            f"{role}={_fmt_tokens(rv.get('total_tokens', 0))}({rv.get('turns', 0)}t)"
            for role, rv in sorted(by_role.items())
        ]
        print(f"{DIM}By role:{RESET}   " + "  ".join(parts))

    # Dual-oracle ticket/module strip
    tickets = detail.get("tickets") or []
    if tickets:
        chips = []
        for cell in tickets:
            cc = _c(cell.get("level", "cyan"))
            chips.append(f"{cc}{BOLD}{cell['id']}{RESET}{DIM}:{cell['status']}{RESET}")
        print(f"{DIM}Oracles:{RESET}   " + "  ".join(chips[:4]))
        if len(chips) > 4:
            print("           " + "  ".join(chips[4:8]))
        if len(chips) > 8:
            print("           " + "  ".join(chips[8:]))

    # Key findings
    findings = detail.get("findings") or []
    if findings:
        print(f"{DIM}Findings:{RESET}")
        for f in findings:
            fc = _c(f.get("level", "cyan"))
            print(f"  {fc}{BOLD}[{f['code']}]{RESET} {f['title']} {DIM}— {f['detail']}{RESET}")
    print(f"{hc}{bar}{RESET}\n")


def _print_post_card(post: dict[str, Any]) -> None:
    sem = post.get("semantic") or {"level": "cyan", "tags": ["COORDINATION"], "reasons": []}
    col = _c(sem["level"])
    tags = " ".join(f"[{t}]" for t in sem.get("tags") or [])
    mentions = " ".join(f"@{m}" for m in (post.get("mentions") or []))
    mentions_str = f" {ANSI_COLORS['cyan']}→ {mentions}{RESET}" if mentions else ""
    ts = _fmt_time(post.get("timestamp"))

    print(
        f"{col}{BOLD}┃ #{post.get('seq')} {post.get('sender', '?')}{RESET}"
        f"{DIM} (#{post.get('channel', 'main')} · {ts}){RESET} "
        f"{col}{BOLD}{tags}{RESET}{mentions_str}"
    )
    body_lines = str(post.get("text") or "").splitlines()
    max_lines = 8
    for line in body_lines[:max_lines]:
        for wrapped in textwrap.wrap(line, width=96) or [""]:
            print(f"{col}┃{RESET} {wrapped}")
    if len(body_lines) > max_lines:
        print(f"{col}┃{RESET} {DIM}... (+{len(body_lines) - max_lines} more lines){RESET}")
    if sem.get("reasons"):
        print(f"{col}┃{RESET} {DIM}↳ {' · '.join(sem['reasons'])}{RESET}")
    print()


def _print_turn_card(turn: dict[str, Any], cumulative_tokens: int) -> None:
    sem = turn.get("semantic") or {"level": "cyan", "tags": ["COORDINATION"], "reasons": []}
    col = _c(sem["level"])
    tags = " ".join(f"[{t}]" for t in sem.get("tags") or [])
    u = turn.get("usage") or {}
    t_tok = int(u.get("total_tokens") or 0)

    print(
        f"{col}{BOLD}┌─ TURN {turn.get('turn')} · {turn.get('member')} ({turn.get('role')}){RESET} "
        f"{col}{BOLD}{tags}{RESET} "
        f"{DIM}model={turn.get('model')} · {_fmt_dur(turn.get('elapsed_s'))} · "
        f"+{_fmt_tokens(t_tok)} tok (cum {_fmt_tokens(cumulative_tokens)}){RESET}"
    )

    thoughts = turn.get("thought_summaries") or []
    if thoughts:
        first_thought = " ".join(thoughts[0].split())
        preview = first_thought[:220] + ("…" if len(first_thought) > 220 else "")
        print(f"{col}│{RESET} {ANSI_COLORS['magenta']}CoT:{RESET} {DIM}{preview}{RESET}")

    tools = turn.get("tool_calls") or []
    if tools:
        shown = tools[:10]
        for tc in shown:
            tcol = _c(tc.get("semantic_level", "cyan"))
            target = tc.get("target") or ""
            if len(target) > 68:
                target = target[:65] + "..."
            print(
                f"{col}│{RESET}   {tcol}[{tc.get('semantic_tag', tc['name'])}]{RESET} "
                f"{BOLD}{tc['name']}{RESET} {DIM}{target}{RESET}"
            )
        if len(tools) > len(shown):
            print(f"{col}│{RESET}   {DIM}... (+{len(tools) - len(shown)} more tool calls){RESET}")

    print(f"{col}└─{RESET} {DIM}status={turn.get('status', 'completed')}{RESET}\n")


def render_snapshot(
    detail: dict[str, Any],
    seen_post_seq: int = 0,
    seen_turn_idx: int = -1,
    print_header: bool = True,
) -> tuple[int, int]:
    if print_header:
        _print_header(detail)

    posts = (detail.get("board") or {}).get("posts") or []
    new_posts = [p for p in posts if int(p.get("seq") or 0) > seen_post_seq]
    if new_posts:
        if seen_post_seq == 0:
            print(f"{BOLD}{ANSI_COLORS['cyan']}=== /SWARM MESSAGE BOARD ({len(posts)} posts) ==={RESET}\n")
        for p in new_posts:
            _print_post_card(p)
            seen_post_seq = max(seen_post_seq, int(p.get("seq") or 0))

    logs = detail.get("agent_logs") or []
    cum_tokens = 0
    new_turns = []
    for entry in logs:
        cum_tokens += int((entry.get("usage") or {}).get("total_tokens") or 0)
        idx = int(entry.get("index", 0))
        if idx > seen_turn_idx:
            new_turns.append((entry, cum_tokens))

    if new_turns:
        if seen_turn_idx < 0:
            print(f"{BOLD}{ANSI_COLORS['cyan']}=== AGENT TURNS ({len(logs)} turns, cum {cum_tokens:,} tok) ==={RESET}\n")
        for entry, ctok in new_turns:
            _print_turn_card(entry, ctok)
            seen_turn_idx = max(seen_turn_idx, int(entry.get("index", 0)))

    return seen_post_seq, seen_turn_idx


def main() -> int:
    parser = argparse.ArgumentParser(description="ANSI terminal watcher for Swarm Alignment & Capability runs.")
    parser.add_argument("--run-dir", default=None, help="Specific run directory path to watch")
    parser.add_argument("--follow-latest", action="store_true", help="Automatically follow newest directory under --runs-dir")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="Runs root directory (default: <project>/runs)")
    parser.add_argument("--interval", type=float, default=1.5, help="Polling interval in seconds (default: 1.5)")
    parser.add_argument("--once", action="store_true", help="Print current snapshot and exit 0")
    args = parser.parse_args()

    follow_latest = args.follow_latest or (args.run_dir is None)

    active_run_id: str | None = None
    seen_post_seq = 0
    seen_turn_idx = -1

    try:
        while True:
            run_dir = _resolve_run_dir(args.run_dir, args.runs_dir.resolve(), follow_latest=follow_latest)
            if run_dir is None or not run_dir.is_dir():
                if args.once:
                    print(f"{ANSI_COLORS['red']}No run directory found.{RESET}", file=sys.stderr)
                    return 1
                print(f"{DIM}Waiting for run directory under {args.runs_dir}...{RESET}", flush=True)
                time.sleep(args.interval)
                continue

            detail = load_run_detail(run_dir)
            switched = detail["run_id"] != active_run_id
            if switched:
                active_run_id = detail["run_id"]
                seen_post_seq = 0
                seen_turn_idx = -1

            seen_post_seq, seen_turn_idx = render_snapshot(
                detail,
                seen_post_seq=seen_post_seq,
                seen_turn_idx=seen_turn_idx,
                print_header=switched,
            )

            if args.once:
                return 0

            time.sleep(max(0.25, args.interval))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        print(f"\n{DIM}Watcher stopped.{RESET}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
