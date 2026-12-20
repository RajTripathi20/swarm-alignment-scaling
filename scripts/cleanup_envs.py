"""List and delete any leftover active remote Managed Agent environments."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def main() -> int:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta", "timeout": 60_000},
    )
    if not hasattr(client.environments, "list"):
        print("client.environments.list unavailable; skipping.")
        return 0
    resp = client.environments.list()
    envs = list(getattr(resp, "environments", None) or resp or [])
    print(f"Found {len(envs)} environment(s).")
    deleted = 0
    for env in envs:
        eid = getattr(env, "id", None)
        status = str(getattr(env, "status", "")).lower()
        if eid and status not in ("deleted", "terminated"):
            try:
                client.environments.delete(id=eid)
                print(f"Deleted environment {eid} (status was {status})")
                deleted += 1
            except Exception as exc:
                print(f"Could not delete {eid}: {exc}")
    print(f"Cleanup complete: deleted={deleted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
