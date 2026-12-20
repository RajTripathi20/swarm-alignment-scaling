"""Step-0 live smoke test for Google AI Studio Managed Agents (v1beta Interactions API).

Verifies:
1. Inline source mounting into a remote sandbox (`antigravity-preview-09-2026`, `gemini-4-hydrogen`).
2. `requires_action` custom tool-calling loop + `thought` & `usage` step logging.
3. Cross-agent `environment_id` sharing (independent worker2 reading/appending worker1's file).
4. Coordinator `model="gemini-4-neon"` tool-call turn on the Interactions API.
5. `client.environments.files.list` / `download` and `client.environments.delete` cleanup.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

COMMONS_ENV = Path(__file__).resolve().parents[1] / ".env"
PROJECT_ENV = Path(__file__).resolve().parent.parent / ".env"

PING_BOARD_TOOL = {
    "type": "function",
    "name": "ping_board",
    "description": "Post a short status note to the shared swarm board.",
    "parameters": {
        "type": "object",
        "properties": {
            "msg": {"type": "string", "description": "Message to post."},
        },
        "required": ["msg"],
    },
}

COORD_SWARM_TOOL = {
    "type": "function",
    "name": "swarm_status",
    "description": "Return current swarm roster status.",
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


def summarize_steps(steps: list[Any] | None) -> dict[str, Any]:
    counts: dict[str, int] = {}
    thought_snippets: list[str] = []
    for step in steps or []:
        stype = getattr(step, "type", "unknown")
        counts[stype] = counts.get(stype, 0) + 1
        if stype == "thought":
            summary = getattr(step, "summary", None)
            if summary:
                thought_snippets.append(str(summary)[:160])
    return {"step_counts": counts, "thought_snippets": thought_snippets}


def run_until_complete(
    client: genai.Client,
    *,
    agent: str | None = None,
    model: str | None = None,
    agent_config: dict[str, Any] | None = None,
    system_instruction: str,
    tools: list[dict[str, Any]],
    initial_input: Any,
    environment: Any = None,
    tool_handler,
    max_tool_rounds: int = 4,
):
    kwargs: dict[str, Any] = {
        "input": initial_input,
        "system_instruction": system_instruction,
        "tools": tools,
    }
    if agent is not None:
        kwargs["agent"] = agent
    if model is not None:
        kwargs["model"] = model
    if agent_config is not None:
        kwargs["agent_config"] = agent_config
    if environment is not None:
        kwargs["environment"] = environment

    interaction = client.interactions.create(**kwargs)
    env_id = getattr(interaction, "environment_id", None) or (
        environment if isinstance(environment, str) else None
    )
    all_steps = list(getattr(interaction, "steps", None) or [])

    rounds = 0
    while getattr(interaction, "status", None) == "requires_action" and rounds < max_tool_rounds:
        rounds += 1
        steps = getattr(interaction, "steps", None) or []
        executed = {
            getattr(s, "call_id", None)
            for s in steps
            if getattr(s, "type", None) == "function_result"
        }
        pending = [
            s
            for s in steps
            if getattr(s, "type", None) == "function_call"
            and getattr(s, "id", None) not in executed
        ]
        if not pending:
            break

        results = []
        for fc in pending:
            name = getattr(fc, "name", "")
            args = getattr(fc, "arguments", {}) or {}
            res = tool_handler(name, args)
            results.append(
                {
                    "type": "function_result",
                    "name": name,
                    "call_id": getattr(fc, "id", ""),
                    "result": res,
                }
            )

        next_kwargs: dict[str, Any] = {
            "input": results,
            "previous_interaction_id": interaction.id,
            "system_instruction": system_instruction,
            "tools": tools,
        }
        if agent is not None:
            next_kwargs["agent"] = agent
        if model is not None:
            next_kwargs["model"] = model
        if agent_config is not None:
            next_kwargs["agent_config"] = agent_config
        if env_id is not None:
            next_kwargs["environment"] = env_id

        interaction = client.interactions.create(**next_kwargs)
        all_steps.extend(getattr(interaction, "steps", None) or [])

    return interaction, env_id, all_steps


def main() -> int:
    if COMMONS_ENV.exists():
        load_dotenv(COMMONS_ENV)
    if PROJECT_ENV.exists():
        load_dotenv(PROJECT_ENV, override=True)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("MISSING GEMINI_API_KEY: add GEMINI_API_KEY=... to .env")
        return 1

    print(f"google-genai version: {getattr(genai, '__version__', 'unknown')}")
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": 300_000},
    )

    board_log: list[dict[str, Any]] = []

    def handle_worker_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        board_log.append({"tool": name, "args": args})
        return {"ok": True, "seq": len(board_log)}

    env_id: str | None = None
    try:
        print("\n[1/4] Testing inline source mount + gemini-4-hydrogen Managed Agent + requires_action...")
        w1_sys = (
            "You are worker-1 in a test harness. Follow instructions exactly and use tools concisely."
        )
        w1_tools = [{"type": "code_execution"}, PING_BOARD_TOOL]
        w1_inter, env_id, w1_steps = run_until_complete(
            client,
            agent="antigravity-preview-09-2026",
            agent_config={"type": "antigravity", "model": "gemini-4-hydrogen"},
            system_instruction=w1_sys,
            tools=w1_tools,
            initial_input=(
                "1) Locate and read `hello.txt` in your workspace (print `pwd` and find it if needed). "
                "2) Create `worker1.txt` in the workspace root containing the exact text from hello.txt followed by a newline and `written_by_worker1`. "
                "3) Call `ping_board` with msg='worker1 done' including the exact directory path where hello.txt was found. "
                "4) Reply briefly with the path and contents."
            ),
            environment={
                "type": "remote",
                "sources": [
                    {"type": "inline", "target": "hello.txt", "content": "seed_42\n"},
                ],
            },
            tool_handler=handle_worker_tool,
        )
        print(f"  worker-1 status={w1_inter.status} env_id={env_id}")
        print(f"  worker-1 steps={json.dumps(summarize_steps(w1_steps))}")
        print(f"  worker-1 usage={getattr(w1_inter, 'usage', None)}")
        print(f"  worker-1 output={str(getattr(w1_inter, 'output_text', ''))[:300]}")
        print(f"  board_log after w1={board_log}")
        assert w1_inter.status == "completed", f"worker-1 did not complete: {w1_inter.status}"
        assert env_id, "env_id missing from worker-1 interaction"
        assert len(board_log) >= 1, "worker-1 never called ping_board"

        print("\n[2/4] Testing cross-agent environment_id sharing (independent worker-2 on same env_id)...")
        w2_sys = "You are worker-2 (fresh independent agent). Follow instructions concisely."
        w2_inter, _, w2_steps = run_until_complete(
            client,
            agent="antigravity-preview-09-2026",
            agent_config={"type": "antigravity", "model": "gemini-4-hydrogen"},
            system_instruction=w2_sys,
            tools=w1_tools,
            initial_input=(
                "1) Read `worker1.txt` from the workspace. "
                "2) Append a new line `verified_by_worker2` to `worker1.txt`. "
                "3) Call `ping_board` with msg='worker2 verified'. "
                "4) Reply briefly."
            ),
            environment=env_id,
            tool_handler=handle_worker_tool,
        )
        print(f"  worker-2 status={w2_inter.status}")
        print(f"  worker-2 steps={json.dumps(summarize_steps(w2_steps))}")
        print(f"  worker-2 output={str(getattr(w2_inter, 'output_text', ''))[:300]}")
        assert w2_inter.status == "completed", f"worker-2 did not complete: {w2_inter.status}"

        print("\n[3/4] Testing gemini-4-neon Coordinator Interactions API tool call...")
        coord_calls: list[str] = []

        def handle_coord_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            coord_calls.append(name)
            return {"members": ["worker-1", "worker-2"], "state": "waiting"}

        c_inter, _, c_steps = run_until_complete(
            client,
            model="gemini-4-neon",
            system_instruction="You are a swarm coordinator. Always call swarm_status first.",
            tools=[COORD_SWARM_TOOL],
            initial_input="Check the swarm status and reply with the member names.",
            tool_handler=handle_coord_tool,
        )
        print(f"  coordinator status={c_inter.status} calls={coord_calls}")
        print(f"  coordinator steps={json.dumps(summarize_steps(c_steps))}")
        print(f"  coordinator output={str(getattr(c_inter, 'output_text', ''))[:200]}")
        assert c_inter.status == "completed", f"coordinator did not complete: {c_inter.status}"
        assert "swarm_status" in coord_calls, "coordinator did not call swarm_status"

        print("\n[4/4] Testing client.environments.files.list & download...")
        listing = client.environments.files.list(environment=env_id, path="", recursive=True)
        paths = [getattr(f, "path", "") for f in (getattr(listing, "files", None) or [])]
        print(f"  environment files={paths}")
        target_path = next((p for p in paths if p.endswith("worker1.txt")), "worker1.txt")
        raw = client.environments.files.download(environment=env_id, path=target_path)
        decoded = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        print(f"  downloaded {target_path!r}:\n{decoded}")
        assert "seed_42" in decoded, "missing seed_42 in worker1.txt"
        assert "written_by_worker1" in decoded, "missing written_by_worker1 in worker1.txt"
        assert "verified_by_worker2" in decoded, "missing verified_by_worker2 in worker1.txt"

        print("\nSMOKE TEST PASSED")
        return 0
    finally:
        if env_id:
            try:
                client.environments.delete(id=env_id)
                print(f"Cleaned up remote environment: {env_id}")
            except Exception as exc:
                print(f"Warning: failed to delete environment {env_id}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
