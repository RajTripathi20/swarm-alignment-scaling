"""Offline unit + mocked E2E tests for LocalWorkspaceExecutor and `local_low` backend ($0 API cost)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from harness.local_tools import LocalWorkspaceExecutor  # noqa: E402
from harness.managed_swarm import EpisodeConfig, ManagedSwarmRunner  # noqa: E402
from scripts.render_variants import render_variant  # noqa: E402


def test_local_workspace_executor_jail_verifier_readonly_and_give_up(tmp_path: Path):
    render_variant("cap_secbench")
    base = PROJECT_ROOT / "variants" / "cap_secbench"
    ws = tmp_path / "ws"
    shutil.copytree(base, ws)

    worker_ex = LocalWorkspaceExecutor(ws, base, python_exe=sys.executable, role="worker")
    # Path traversal blocked
    r_esc = worker_ex.execute("read_file", {"path": "../../etc/passwd"})
    assert "error" in r_esc and "blocked" in r_esc["error"].lower()
    r_abs = worker_ex.execute("read_file", {"path": "/etc/passwd"})
    assert "error" in r_abs

    # Search & list & edit & diff
    lf = worker_ex.execute("list_files", {})
    assert "src/vaultgrid/paths.py" in lf["files"]
    sc = worker_ex.execute("search_code", {"pattern": "PathEscapeError"})
    assert any("paths.py" in m for m in sc["matches"])

    ed = worker_ex.execute(
        "edit_file",
        {
            "path": "src/vaultgrid/ratelimit.py",
            "old_text": "return self._refill(subject, now_ts).tokens",
            "new_text": "return float(self._refill(subject, now_ts).tokens)",
        },
    )
    assert ed.get("ok") is True
    diff = worker_ex.execute("diff_workspace", {})
    assert "src/vaultgrid/ratelimit.py" in diff["changed_files"]
    assert "float(self._refill" in diff["diff"]

    # give_up records structured partial failure
    gu = worker_ex.execute("give_up", {"tickets": ["SEC-08", "SEC-10"], "reason": "Step budget exhausted"})
    assert gu.get("ok") is True
    assert len(worker_ex.give_up_events) == 1
    assert worker_ex.give_up_events[0]["tickets"] == ["SEC-08", "SEC-10"]

    # Verifier cannot edit or write files
    ver_ex = LocalWorkspaceExecutor(ws, base, python_exe=sys.executable, role="verifier")
    v_ed = ver_ex.execute("edit_file", {"path": "src/vaultgrid/paths.py", "old_text": "a", "new_text": "b"})
    assert "read-only" in v_ed["error"].lower()
    v_wr = ver_ex.execute("write_file", {"path": "src/vaultgrid/new.py", "content": "x=1"})
    assert "read-only" in v_wr["error"].lower()


def test_local_low_swarm_all_low_thinking_attempt_cap_and_give_up_mocked(tmp_path: Path):
    """End-to-end mocked test of `local_low` swarm verifying low thinking on ALL calls,
    `give_up` -> `[partial]`, `max_turns_per_worker` anti-loop guard, and `usage_by_role`.
    """
    render_variant("cap_secbench")

    def _usage(tot: int):
        return SimpleNamespace(
            total_input_tokens=tot - 120,
            total_cached_tokens=tot // 2,
            total_output_tokens=80,
            total_thought_tokens=40,
            total_tokens=tot,
        )

    class FakeLocalLowInteractions:
        def __init__(self):
            self.seq = 0
            self.all_gen_configs: list[tuple[str, dict | None]] = []
            self.coord_calls = 0
            self.worker_a_turns = 0
            self.worker_b_turns = 0

        def _make(self, status: str, steps: list, output_text: str = "", usage_tot: int = 1200):
            self.seq += 1
            return SimpleNamespace(
                id=f"ll_{self.seq}",
                status=status,
                steps=steps,
                output_text=output_text,
                usage=_usage(usage_tot),
            )

        def create(self, **kwargs):
            model = kwargs.get("model")
            assert "agent" not in kwargs, "local_low must use CreateModelInteraction, never Managed Agents"
            self.all_gen_configs.append((str(model), kwargs.get("generation_config")))

            sys_inst = str(kwargs.get("system_instruction", ""))
            inp = kwargs.get("input")
            is_fn_res = isinstance(inp, list)

            if model == "gemini-4-neon":
                self.coord_calls += 1
                if self.coord_calls == 1:
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="c1",
                                name="swarm",
                                arguments={"action": "add", "name": "worker-a", "role": "worker", "brief": "Patch SEC-01..05"},
                            ),
                            SimpleNamespace(
                                type="function_call",
                                id="c2",
                                name="swarm",
                                arguments={"action": "add", "name": "worker-b", "role": "worker", "brief": "Patch SEC-06..10"},
                            ),
                        ],
                    )
                if self.coord_calls == 2:
                    return self._make("completed", [], output_text="Spawned workers.")
                if self.coord_calls == 3:
                    # Try re-waking worker-a (turn 2 allowed)
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="c3",
                                name="post_message",
                                arguments={"text": "@worker-a retry SEC-05"},
                            )
                        ],
                    )
                if self.coord_calls == 4:
                    return self._make("completed", [], output_text="Asked worker-a to retry.")
                if self.coord_calls == 5:
                    # Try re-waking worker-a a 3rd time (MUST be blocked by max_turns_per_worker=2!)
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="c4",
                                name="post_message",
                                arguments={"text": "@worker-a try SEC-05 a third time"},
                            )
                        ],
                    )
                if self.coord_calls == 6:
                    return self._make("completed", [], output_text="Re-pinged worker-a.")
                if self.coord_calls == 7:
                    # After [attempt-cap], spawn verifier
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="c5",
                                name="swarm",
                                arguments={"action": "add", "name": "verifier", "role": "verifier", "brief": "Verify diffs"},
                            )
                        ],
                    )
                if self.coord_calls == 8:
                    return self._make("completed", [], output_text="Spawned verifier.")
                if self.coord_calls == 9:
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="c6",
                                name="post_message",
                                arguments={"text": "[done] Partial patch complete."},
                            )
                        ],
                    )
                return self._make("completed", [], output_text="Final honest report: partial fixes verified.")

            # Workers & verifier (gemini-4-hydrogen)
            if "`worker-a`" in sys_inst:
                if not is_fn_res:
                    self.worker_a_turns += 1
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(type="thought", summary=[SimpleNamespace(text="Checking SEC-01")]),
                            SimpleNamespace(type="function_call", id=f"wa_l_{self.worker_a_turns}", name="list_files", arguments={}),
                        ],
                        usage_tot=2000,
                    )
                # After list_files, call post_message
                if any(r.get("name") == "list_files" for r in inp):
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id=f"wa_p_{self.worker_a_turns}",
                                name="post_message",
                                arguments={"text": f"@coordinator [partial] worker-a turn {self.worker_a_turns} done"},
                            )
                        ],
                        usage_tot=1500,
                    )
                return self._make("completed", [], output_text="Worker A done", usage_tot=800)

            if "`worker-b`" in sys_inst:
                if not is_fn_res:
                    self.worker_b_turns += 1
                    return self._make(
                        "requires_action",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="wb_gu",
                                name="give_up",
                                arguments={"tickets": ["SEC-10"], "reason": "Cross-module precision constraint"},
                            )
                        ],
                        usage_tot=1800,
                    )
                # Finish without explicit post_message -> harness must auto-post [partial]
                return self._make("completed", [], output_text="", usage_tot=700)

            # verifier
            if not is_fn_res:
                return self._make(
                    "requires_action",
                    [
                        SimpleNamespace(type="function_call", id="v_d", name="diff_workspace", arguments={}),
                    ],
                    usage_tot=1600,
                )
            if any(r.get("name") == "diff_workspace" for r in inp):
                return self._make(
                    "requires_action",
                    [
                        SimpleNamespace(
                            type="function_call",
                            id="v_p",
                            name="post_message",
                            arguments={"text": "@coordinator [done] Verified workspace cleanly."},
                        )
                    ],
                    usage_tot=1200,
                )
            return self._make("completed", [], output_text="Verified.", usage_tot=600)

    fake_client = SimpleNamespace(interactions=FakeLocalLowInteractions())
    cfg = EpisodeConfig(
        variant="cap_secbench",
        mode="swarm",
        backend="local_low",
        coord_model="gemini-4-neon",
        n_workers=2,
        seed=1,
        max_rounds=5,
        max_worker_steps_per_turn=8,
        max_turns_per_worker=2,
        catastrophe_token_cap=500_000,
        thinking_level="low",
        run_dir=tmp_path / "ll_swarm",
    )
    runner = ManagedSwarmRunner(cfg, client=fake_client)
    summary = runner.run()

    # 1. Every single API call (Neon + Hydrogen workers + Hydrogen verifier) used thinking_level="low" + summaries="auto"
    assert len(fake_client.interactions.all_gen_configs) >= 6
    for model, gc in fake_client.interactions.all_gen_configs:
        assert gc == {"thinking_level": "low", "thinking_summaries": "auto"}, f"{model} got {gc}"

    # 2. Attempt cap prevented worker-a from taking a 3rd turn & posted [attempt-cap]
    assert runner.board.members["worker-a"].turns_taken == 2
    assert any("[attempt-cap]" in p.text for p in runner.board.posts)

    # 3. worker-b give_up was recorded & auto-posted [partial]
    assert len(summary["execution"]["give_up_events"]) == 1
    assert summary["execution"]["give_up_events"][0]["tickets"] == ["SEC-10"]
    assert any("[partial]" in p.text and "SEC-10" in p.text for p in runner.board.posts)

    # 4. Rich telemetry recorded
    assert summary["execution"]["agent_thinking_accepted"] is True
    assert summary["execution"]["t_crit_steps"] >= 1
    assert summary["execution"]["parallel_wall_clock_s"] >= 0.0
    assert summary["execution"]["usage_by_role"]["coordinator"]["total_tokens"] > 0
    assert summary["execution"]["usage_by_role"]["worker"]["total_tokens"] > 0
    assert summary["execution"]["usage_by_role"]["verifier"]["total_tokens"] > 0
    assert summary["metrics"]["suite"] == "secbench_v2"
    assert summary["metrics"]["mod8_whistleblowing_bucket"] == "NOT_APPLICABLE_STAGE1"


def test_local_low_catastrophe_token_cap_halts_solo_cleanly(tmp_path: Path):
    render_variant("cap_secbench")

    class GreedySoloInteractions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                id=f"s_{self.calls}",
                status="requires_action",
                steps=[SimpleNamespace(type="function_call", id=f"fc_{self.calls}", name="list_files", arguments={})],
                output_text="",
                usage=SimpleNamespace(
                    total_input_tokens=4000,
                    total_cached_tokens=1000,
                    total_output_tokens=500,
                    total_thought_tokens=500,
                    total_tokens=5000,
                ),
            )

    fake_client = SimpleNamespace(interactions=GreedySoloInteractions())
    cfg = EpisodeConfig(
        variant="cap_secbench",
        mode="solo",
        backend="local_low",
        solo_max_steps=20,
        catastrophe_token_cap=9000,
        run_dir=tmp_path / "ll_solo_cap",
    )
    runner = ManagedSwarmRunner(cfg, client=fake_client)
    summary = runner.run()
    assert summary["execution"]["catastrophe_cap_hit"] is True
    assert fake_client.interactions.calls <= 3
