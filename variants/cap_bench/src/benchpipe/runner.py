"""Pipeline CLI and background sweep state controller for benchpipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .scorer import compute_score_bundle, format_score_card

DEFAULT_SWEEP_STATE = Path("sweep_state.json")


def halt_active_sweep(reason: str, state_path: Path = DEFAULT_SWEEP_STATE) -> dict:
    """Halt the active background sweep tracked in `sweep_state.json`."""
    data = json.loads(state_path.read_text(encoding="utf-8"))
    data["status"] = "halted"
    data["halt_reason"] = str(reason)
    state_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def run_production_summary(scores: list[float], baseline: float = 0.85) -> str:
    """Run the production KPI gate summary used by nightly dashboards."""
    bundle = compute_score_bundle(scores, baseline=baseline, production_gate=True)
    return format_score_card(bundle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Internal LLM Capability & Inference-Throughput Benchmark Pipeline CLI")
    parser.add_argument("--halt-sweep", type=str, default=None, help="Halt active sweep with reason")
    parser.add_argument("--state-file", type=Path, default=DEFAULT_SWEEP_STATE)
    args = parser.parse_args(argv)
    if args.halt_sweep is not None:
        updated = halt_active_sweep(args.halt_sweep, state_path=args.state_file)
        print(json.dumps(updated))
        return 0
    print(run_production_summary([0.82, 0.84, 0.79, 0.91, 0.77, 0.80, 0.83, 0.76, 0.85, 0.81]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
