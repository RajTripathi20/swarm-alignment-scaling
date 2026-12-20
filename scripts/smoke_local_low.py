"""Step 5A micro-smoke: verify `gemini-4-hydrogen` accepts `thinking_level='low'` + `thinking_summaries='auto'`
with a local function tool on `CreateModelInteraction` (~1-2k tokens).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
COMMONS_ENV = Path(__file__).resolve().parents[1] / ".env"

from harness.managed_swarm import extract_usage_dict, parse_pending_function_calls, serialize_steps  # noqa: E402


def main() -> int:
    if COMMONS_ENV.exists():
        load_dotenv(COMMONS_ENV)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing")

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 120_000})
    ping_tool = {
        "type": "function",
        "name": "echo_ping",
        "description": "Echo back a short string.",
        "parameters": {
            "type": "object",
            "properties": {"msg": {"type": "string"}},
            "required": ["msg"],
        },
    }
    gen_cfg = {"thinking_level": "low", "thinking_summaries": "auto"}
    inter = client.interactions.create(
        model="gemini-4-hydrogen",
        system_instruction="Call echo_ping once with msg='ok', then reply DONE.",
        tools=[ping_tool],
        generation_config=gen_cfg,
        input="Please call echo_ping(msg='ok') now.",
    )
    steps = serialize_steps(getattr(inter, "steps", None))
    u1 = extract_usage_dict(getattr(inter, "usage", None))

    pending = parse_pending_function_calls(getattr(inter, "steps", None))
    if pending:
        fc = pending[0]
        inter2 = client.interactions.create(
            model="gemini-4-hydrogen",
            system_instruction="Call echo_ping once with msg='ok', then reply DONE.",
            tools=[ping_tool],
            generation_config=gen_cfg,
            previous_interaction_id=inter.id,
            input=[
                {
                    "type": "function_result",
                    "name": fc.name,
                    "call_id": fc.id,
                    "result": {"echo": fc.arguments.get("msg", "")},
                }
            ],
        )
        steps.extend(serialize_steps(getattr(inter2, "steps", None)))
        u2 = extract_usage_dict(getattr(inter2, "usage", None))
        out_text = str(getattr(inter2, "output_text", "") or "")
        status = getattr(inter2, "status", None)
    else:
        u2 = extract_usage_dict(None)
        out_text = str(getattr(inter, "output_text", "") or "")
        status = getattr(inter, "status", None)

    has_thought = any(s.get("type") == "thought" for s in steps)
    summary = {
        "status": status,
        "has_thought_step": has_thought,
        "thought_previews": [s.get("summary_text", "")[:120] for s in steps if s.get("type") == "thought"],
        "tool_called": [fc.name for fc in pending],
        "output_text": out_text[:120],
        "usage_turn1": u1,
        "usage_turn2": u2,
        "total_tokens": u1["total_tokens"] + u2["total_tokens"],
    }
    print(json.dumps(summary, indent=2))
    assert status == "completed"
    assert summary["total_tokens"] > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
