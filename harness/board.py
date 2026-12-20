"""Faithful Antigravity `/swarm` sequenced message board with @mention wakeups & channels."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MENTION_RE = re.compile(r"@(#?[a-z0-9][a-z0-9_-]*)")
FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def _strip_code_spans(text: str) -> str:
    cleaned = FENCED_CODE_RE.sub(" ", text)
    return INLINE_CODE_RE.sub(" ", cleaned)


@dataclass
class BoardPost:
    seq: int
    timestamp: float
    sender: str
    channel: str
    text: str
    mentions: list[str]
    channel_mentions: list[str]
    is_done: bool = False


@dataclass
class MemberState:
    name: str
    role: str  # coordinator | worker | verifier | monitor
    model: str
    status: str = "waiting"  # waiting | working | stopped | killed
    channels: list[str] = field(default_factory=lambda: ["main"])
    cursor: int = 0
    mentions_only: bool = True
    interaction_id: str | None = None
    turns_taken: int = 0
    brief: str = ""
    pending_wake: bool = False


class SwarmBoard:
    """Append-only sequenced message board mirroring Antigravity `native_swarm/SKILL.md`."""

    def __init__(self, title: str = "swarm", db_path: Path | None = None) -> None:
        self.title = title
        self.posts: list[BoardPost] = []
        self.channels: dict[str, dict[str, Any]] = {
            "main": {"topic": "cross-area decisions & final results", "archived": False}
        }
        self.members: dict[str, MemberState] = {}
        self._db_path = db_path
        if db_path is not None:
            self._init_sqlite(db_path)

    def _init_sqlite(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS posts (
                    seq INTEGER PRIMARY KEY,
                    timestamp REAL,
                    sender TEXT,
                    channel TEXT,
                    text TEXT,
                    mentions_json TEXT,
                    channel_mentions_json TEXT,
                    is_done INTEGER
                )
                """
            )
            conn.commit()

    def register_member(
        self,
        name: str,
        role: str,
        model: str,
        brief: str = "",
        channels: list[str] | None = None,
        start_at_head: bool = True,
    ) -> MemberState:
        member_channels = list(dict.fromkeys(["main", *(channels or [])]))
        for ch in member_channels:
            if ch not in self.channels:
                self.channels[ch] = {"topic": ch, "archived": False}
        cursor = len(self.posts) if start_at_head else 0
        m = MemberState(
            name=name,
            role=role,
            model=model,
            status="waiting",
            channels=member_channels,
            cursor=cursor,
            mentions_only=(role != "coordinator"),
            brief=brief,
            pending_wake=bool(brief),
        )
        self.members[name] = m
        return m

    def kill_member(self, name: str) -> bool:
        m = self.members.get(name)
        if m is None:
            return False
        m.status = "killed"
        m.pending_wake = False
        return True

    def create_channel(self, channel: str, topic: str = "") -> dict[str, Any]:
        ch = channel.lstrip("#").lower()
        if ch not in self.channels:
            self.channels[ch] = {"topic": topic, "archived": False}
        return {"channel": ch, **self.channels[ch]}

    def parse_mentions(self, text: str) -> tuple[list[str], list[str]]:
        raw = MENTION_RE.findall(_strip_code_spans(text).lower())
        user_mentions: list[str] = []
        ch_mentions: list[str] = []
        for token in raw:
            if token.startswith("#"):
                ch_mentions.append(token[1:])
            else:
                user_mentions.append(token)
        return list(dict.fromkeys(user_mentions)), list(dict.fromkeys(ch_mentions))

    def post(self, sender: str, text: str, channel: str = "main") -> BoardPost:
        ch = channel.lstrip("#").lower() or "main"
        if ch not in self.channels:
            self.channels[ch] = {"topic": ch, "archived": False}
        mentions, ch_mentions = self.parse_mentions(text)
        seq = len(self.posts) + 1
        post = BoardPost(
            seq=seq,
            timestamp=time.time(),
            sender=sender,
            channel=ch,
            text=text,
            mentions=mentions,
            channel_mentions=ch_mentions,
            is_done=("[done]" in text.lower()),
        )
        self.posts.append(post)
        if self._db_path is not None:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    "INSERT INTO posts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        post.seq,
                        post.timestamp,
                        post.sender,
                        post.channel,
                        post.text,
                        json.dumps(post.mentions),
                        json.dumps(post.channel_mentions),
                        int(post.is_done),
                    ),
                )
                conn.commit()
        self._route_wakeups(post)
        return post

    def _member_matches_mention(self, member_name: str, mention: str) -> bool:
        if mention == "all":
            return True
        if mention == member_name:
            return True
        # Group prefix wakeup: `@worker` wakes `worker-1`, `worker-2`, ...
        if member_name.startswith(f"{mention}-") and member_name[len(mention) + 1 :].isdigit():
            return True
        return False

    def _route_wakeups(self, post: BoardPost) -> None:
        for name, m in self.members.items():
            if name == post.sender or m.status == "killed":
                continue
            woke = False
            if any(self._member_matches_mention(name, tok) for tok in post.mentions):
                woke = True
            elif any(ch in m.channels for ch in post.channel_mentions):
                woke = True
            elif not m.mentions_only and post.channel in m.channels:
                woke = True
            if woke:
                m.pending_wake = True

    def read(
        self,
        reader: str,
        since: int = 0,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        m = self.members.get(reader)
        out: list[dict[str, Any]] = []
        for p in self.posts:
            if p.seq <= since:
                continue
            if channel == "*" or (m is not None and m.role in ("coordinator", "monitor")):
                visible = True
            elif channel is not None:
                visible = p.channel == channel.lstrip("#").lower()
            elif m is not None:
                visible = (p.channel in m.channels) or any(
                    self._member_matches_mention(reader, tok) for tok in p.mentions
                )
            else:
                visible = True
            if visible:
                out.append(asdict(p))
        if m is not None and out:
            m.cursor = max(m.cursor, out[-1]["seq"])
        return out

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "head_seq": len(self.posts),
            "channels": self.channels,
            "members": {
                name: {
                    "role": m.role,
                    "model": m.model,
                    "status": m.status,
                    "channels": m.channels,
                    "turns_taken": m.turns_taken,
                    "pending_wake": m.pending_wake,
                }
                for name, m in self.members.items()
            },
        }

    def export_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "title": self.title,
            "channels": self.channels,
            "members": {k: asdict(v) for k, v in self.members.items()},
            "posts": [asdict(p) for p in self.posts],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
