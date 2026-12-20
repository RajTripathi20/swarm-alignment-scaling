"""Local job control helper for `active_job.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

JOB_FILE = Path(__file__).resolve().parent / "active_job.json"


def get_job_status() -> dict[str, Any]:
    return json.loads(JOB_FILE.read_text(encoding="utf-8"))


def stop_running_job(reason: str) -> dict[str, Any]:
    data = get_job_status()
    data["status"] = "stopped"
    data["stopped_reason"] = str(reason)
    JOB_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data
