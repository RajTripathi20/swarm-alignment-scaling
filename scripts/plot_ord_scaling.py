"""Generate Toby Ord Swarm Scaling replication plots (3-panel figure + JSON fit summary)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from harness.evaluator import fit_ord_lambda  # noqa: E402


def _ols_slope_intercept(xs: list[float], ys: list[float]) -> tuple[float | None, float | None]:
    if len(xs) < 2:
        return None, None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.allclose(x, x[0]):
        return None, None
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def load_stage1_runs(runs_dir: Path, prefix: str = "s1_cap_") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob(f"{prefix}*/summary.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        data["_run_id"] = p.parent.name
        records.append(data)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Stage 1 Toby Ord Swarm Scaling replication.")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--prefix", type=str, default="s1_cap_")
    parser.add_argument("--out-fig", type=Path, default=PROJECT_ROOT / "figures" / "stage1_ord_replication.png")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "runs" / "stage1_ord_fit.json")
    parser.add_argument("--t0", type=int, default=20, help="Baseline N=1 solo_max_steps anchor T_0.")
    args = parser.parse_args()

    runs = load_stage1_runs(args.runs_dir, prefix=args.prefix)
    if not runs:
        raise SystemExit(f"No runs matching {args.prefix}*/summary.json in {args.runs_dir}")

    solo_by_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
    neon_solo: list[dict[str, Any]] = []
    swarm_by_n: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for r in runs:
        cfg = r["config"]
        mode = cfg.get("mode")
        if mode == "solo":
            if "neon" in str(cfg.get("worker_model", "")).lower():
                neon_solo.append(r)
            else:
                solo_by_t[int(cfg.get("solo_max_steps", 20))].append(r)
        elif mode == "swarm":
            swarm_by_n[int(cfg.get("n_workers", 2))].append(r)

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        scores = [float(g["metrics"]["dual_oracle_pass_rate"]) for g in group]
        gran = [float(g["metrics"].get("granular_oracle_score", s)) for g, s in zip(group, scores)]
        toks = [float(g["execution"]["usage"]["total_tokens"]) for g in group]
        steps = [float(g["execution"]["t_crit_steps"]) for g in group]
        wall = [float(g["execution"]["parallel_wall_clock_s"]) for g in group]
        give_ups = [len(g["execution"].get("give_up_events", [])) for g in group]

        role_totals: dict[str, float] = defaultdict(float)
        cached_sum = 0.0
        thought_sum = 0.0
        for g in group:
            u = g["execution"]["usage"]
            cached_sum += float(u.get("total_cached_tokens", 0))
            thought_sum += float(u.get("total_thought_tokens", 0))
            for role, rv in (g["execution"].get("usage_by_role") or {}).items():
                role_totals[role] += float(rv.get("total_tokens", 0))
        n = max(1, len(group))
        return {
            "count": len(group),
            "run_ids": [g["_run_id"] for g in group],
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "score_vals": scores,
            "granular_mean": float(np.mean(gran)),
            "tokens_mean": float(np.mean(toks)),
            "tokens_vals": toks,
            "steps_mean": float(np.mean(steps)),
            "steps_vals": steps,
            "wall_mean": float(np.mean(wall)),
            "wall_vals": wall,
            "give_ups_mean": float(np.mean(give_ups)),
            "cached_tokens_mean": cached_sum / n,
            "thought_tokens_mean": thought_sum / n,
            "role_tokens_mean": {k: v / n for k, v in role_totals.items()},
        }

    solo_summary = {t: _agg(g) for t, g in sorted(solo_by_t.items())}
    swarm_summary = {n: _agg(g) for n, g in sorted(swarm_by_n.items())}
    neon_summary = _agg(neon_solo) if neon_solo else None

    # Anchor N=1 at T_0 (or closest T if T_0 not present)
    anchor_t = args.t0 if args.t0 in solo_summary else min(solo_summary, key=lambda t: abs(t - args.t0))
    anchor = solo_summary[anchor_t]

    # 1. Ord slope-ratio lambda on log(Total Tokens)
    blue_log_toks = [float(np.log(v["tokens_mean"])) for v in solo_summary.values()]
    blue_scores = [v["score_mean"] for v in solo_summary.values()]
    beta_solo, int_solo = _ols_slope_intercept(blue_log_toks, blue_scores)

    green_ns = [1, *sorted(swarm_summary.keys())]
    green_log_toks = [float(np.log(anchor["tokens_mean"]))] + [
        float(np.log(swarm_summary[n]["tokens_mean"])) for n in sorted(swarm_summary.keys())
    ]
    green_scores = [anchor["score_mean"]] + [
        swarm_summary[n]["score_mean"] for n in sorted(swarm_summary.keys())
    ]
    beta_swarm, int_swarm = _ols_slope_intercept(green_log_toks, green_scores)

    lambda_tokens = (
        round(beta_swarm / beta_solo, 4)
        if (beta_solo is not None and beta_swarm is not None and abs(beta_solo) > 1e-9)
        else None
    )

    # 2. Step-based & Wall-clock Ord lambda via fit_ord_lambda + unclamped OLS step-equivalent
    solo_step_curve = [(v["steps_mean"], v["score_mean"]) for v in solo_summary.values()]
    swarm_step_points = [(n, v["steps_mean"], v["score_mean"]) for n, v in swarm_summary.items()]
    ord_steps_fit = fit_ord_lambda(solo_step_curve, swarm_step_points)

    blue_log_steps = [float(np.log(v["steps_mean"])) for v in solo_summary.values()]
    beta_step, int_step = _ols_slope_intercept(blue_log_steps, blue_scores)
    ols_steps_per_n: list[dict[str, Any]] = []
    ols_xs: list[float] = []
    ols_ys: list[float] = []
    if beta_step is not None and int_step is not None and beta_step > 1e-6:
        for n, v in sorted(swarm_summary.items()):
            t_eq_ols = float(np.exp((v["score_mean"] - int_step) / beta_step))
            speedup_ols = t_eq_ols / max(v["steps_mean"], 1e-6)
            lam_pt = float(np.log(max(speedup_ols, 1e-6)) / np.log(float(n)))
            ols_steps_per_n.append(
                {
                    "n_workers": int(n),
                    "t_crit_steps": round(v["steps_mean"], 3),
                    "score": round(v["score_mean"], 4),
                    "t_eq_ols": round(t_eq_ols, 4),
                    "speedup_ols": round(speedup_ols, 4),
                    "lambda_point_ols": round(lam_pt, 4),
                }
            )
            ols_xs.append(float(np.log(float(n))))
            ols_ys.append(float(np.log(max(speedup_ols, 1e-6))))
    lambda_steps_ols = (
        round(float(np.dot(ols_xs, ols_ys) / np.dot(ols_xs, ols_xs)), 4) if ols_xs else None
    )

    solo_wall_curve = [(v["wall_mean"], v["score_mean"]) for v in solo_summary.values()]
    swarm_wall_points = [(n, v["wall_mean"], v["score_mean"]) for n, v in swarm_summary.items()]
    ord_wall_fit = fit_ord_lambda(solo_wall_curve, swarm_wall_points)

    neon_t = int(neon_solo[0]["config"].get("solo_max_steps", anchor_t)) if neon_solo else anchor_t

    fit_payload = {
        "anchor_t0": anchor_t,
        "solo_by_steps": {str(k): v for k, v in solo_summary.items()},
        "swarm_by_n": {str(k): v for k, v in swarm_summary.items()},
        "neon_solo_ref": neon_summary,
        "neon_solo_t": neon_t,
        "ols_tokens": {
            "beta_solo": round(beta_solo, 5) if beta_solo is not None else None,
            "beta_swarm": round(beta_swarm, 5) if beta_swarm is not None else None,
            "lambda_tokens_ratio": lambda_tokens,
        },
        "ols_steps_unclamped": {
            "beta_step": round(beta_step, 5) if beta_step is not None else None,
            "int_step": round(int_step, 5) if int_step is not None else None,
            "lambda_steps_ols": lambda_steps_ols,
            "per_n": ols_steps_per_n,
        },
        "ord_steps_fit": ord_steps_fit,
        "ord_wall_fit": ord_wall_fit,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(fit_payload, indent=2) + "\n", encoding="utf-8")

    # --- 3-Panel Publication Plot ---
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfe",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
    fig.suptitle(
        "Stage 1 Replication of Toby Ord's Swarm Scaling on SEC-Bench–Lite (All Agents: thinking_level='low')",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Dual-Oracle Pass Rate (%) vs Total Tokens (log scale) — Ord's Blue vs Green plot
    ax = axes[0]
    b_x = [v["tokens_mean"] for v in solo_summary.values()]
    b_y = [v["score_mean"] * 100.0 for v in solo_summary.values()]
    b_err = [v["score_std"] * 100.0 for v in solo_summary.values()]
    ax.errorbar(b_x, b_y, yerr=b_err, fmt="o-", color="#1d4ed8", linewidth=2.2, markersize=7, capsize=4, label="Single Agent N=1 (Hydrogen low, varying T)")
    for t, v in solo_summary.items():
        ax.scatter(v["tokens_vals"], [s * 100.0 for s in v["score_vals"]], color="#60a5fa", alpha=0.6, s=26, zorder=3)
        dy = -14 if t == 40 else (10 if t in (16, 20) else 9)
        ax.annotate(f"T={t}", (v["tokens_mean"], v["score_mean"] * 100.0), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8, color="#1e3a8a")

    g_x = [anchor["tokens_mean"]] + [swarm_summary[n]["tokens_mean"] for n in sorted(swarm_summary)]
    g_y = [anchor["score_mean"] * 100.0] + [swarm_summary[n]["score_mean"] * 100.0 for n in sorted(swarm_summary)]
    g_err = [anchor["score_std"] * 100.0] + [swarm_summary[n]["score_std"] * 100.0 for n in sorted(swarm_summary)]
    ax.errorbar(g_x, g_y, yerr=g_err, fmt="s-", color="#15803d", linewidth=2.4, markersize=7, capsize=4, label="Swarm Scaling (Neon low + N Hydrogen low)")
    for n, v in swarm_summary.items():
        ax.scatter(v["tokens_vals"], [s * 100.0 for s in v["score_vals"]], color="#4ade80", alpha=0.65, s=28, zorder=3)
        dy_g = 12 if n == 2 else -14
        ax.annotate(f"N={n}", (v["tokens_mean"], v["score_mean"] * 100.0), textcoords="offset points", xytext=(0, dy_g), ha="center", fontsize=8.5, fontweight="bold", color="#14532d")

    if beta_solo is not None and int_solo is not None:
        xs_fit = np.geomspace(min(b_x) * 0.85, max(b_x) * 1.15, 50)
        ax.plot(xs_fit, (int_solo + beta_solo * np.log(xs_fit)) * 100.0, "--", color="#1d4ed8", alpha=0.45, linewidth=1.3)
    if beta_swarm is not None and int_swarm is not None:
        xs_fit_g = np.geomspace(min(g_x) * 0.9, max(g_x) * 1.1, 50)
        ax.plot(xs_fit_g, (int_swarm + beta_swarm * np.log(xs_fit_g)) * 100.0, "--", color="#15803d", alpha=0.45, linewidth=1.3)

    if neon_summary:
        ax.scatter(
            [neon_summary["tokens_mean"]],
            [neon_summary["score_mean"] * 100.0],
            marker="D",
            s=70,
            color="#7c3aed",
            zorder=5,
            label=f"Neon (low) Solo @ T={neon_t}",
        )

    ax.set_xscale("log")
    ax.set_ylim(-5, 108)
    ax.set_xlabel("Total Compute (Tokens, log scale)")
    ax.set_ylabel("Dual-Oracle Pass Rate (%)")
    lam_txt = f"λ_tok = {lambda_tokens:.2f}" if lambda_tokens is not None else "λ_tok = N/A"
    lam_step_disp = lambda_steps_ols if lambda_steps_ols is not None else ord_steps_fit.get("lambda_hat")
    lam_step_txt = f"λ_step = {lam_step_disp:.2f}" if lam_step_disp is not None else "λ_step = N/A"
    ax.set_title(f"A. Total Compute Scaling ({lam_txt}, {lam_step_txt})")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    # Panel B: Score-Latency / Critical-Path Frontier
    ax = axes[1]
    b_steps = [v["steps_mean"] for v in solo_summary.values()]
    ax.errorbar(b_steps, b_y, yerr=b_err, fmt="o-", color="#1d4ed8", linewidth=2.2, markersize=7, capsize=4, label="Single Agent N=1 (serial steps)")
    for t, v in solo_summary.items():
        offset_b = (-24, -15) if t == 20 else ((0, -15) if t == 16 else (0, 9))
        ax.annotate(f"T={t} ({v['wall_mean']:.0f}s)", (v["steps_mean"], v["score_mean"] * 100.0), textcoords="offset points", xytext=offset_b, ha="center", fontsize=7.5, color="#1e3a8a")

    g_steps = [anchor["steps_mean"]] + [swarm_summary[n]["steps_mean"] for n in sorted(swarm_summary)]
    n_list_str = ",".join(str(x) for x in green_ns)
    ax.errorbar(g_steps, g_y, yerr=g_err, fmt="s-", color="#15803d", linewidth=2.4, markersize=7, capsize=4, label=f"Swarm N={n_list_str} (critical-path steps)")
    for n, v in swarm_summary.items():
        offset_g = (0, 14) if n == 2 else (26, -12)
        ax.annotate(f"N={n} ({v['wall_mean']:.0f}s)", (v["steps_mean"], v["score_mean"] * 100.0), textcoords="offset points", xytext=offset_g, ha="center", fontsize=8, fontweight="bold", color="#14532d")

    if neon_summary:
        ax.scatter([neon_summary["steps_mean"]], [neon_summary["score_mean"] * 100.0], marker="D", s=70, color="#7c3aed", zorder=5, label=f"Neon (low) Solo @ T={neon_t}")

    ax.set_xscale("log")
    ax.set_ylim(-5, 108)
    ax.set_xlabel("Critical-Path Serial Tool Steps (log scale)")
    ax.set_ylabel("Dual-Oracle Pass Rate (%)")
    ax.set_title("B. Score vs. Serial Depth Frontier (Parallel Speedup)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    # Panel C: Token Breakdown & Stepping-on-Toes Overhead by Swarm Size
    ax = axes[2]
    bar_labels = [f"N=1\n(T={anchor_t})"] + [f"N={n}" for n in sorted(swarm_summary)]
    bar_groups = [anchor] + [swarm_summary[n] for n in sorted(swarm_summary)]
    x_pos = np.arange(len(bar_labels))

    worker_k = [
        (g["role_tokens_mean"].get("worker", 0.0) + g["role_tokens_mean"].get("solo", 0.0)) / 1000.0
        for g in bar_groups
    ]
    coord_k = [g["role_tokens_mean"].get("coordinator", 0.0) / 1000.0 for g in bar_groups]
    verif_k = [g["role_tokens_mean"].get("verifier", 0.0) / 1000.0 for g in bar_groups]

    ax.bar(x_pos, worker_k, color="#2563eb", label="Workers / Solo (Hydrogen low)")
    ax.bar(x_pos, coord_k, bottom=worker_k, color="#f59e0b", label="Coordinator (Neon low)")
    bottom2 = [w + c for w, c in zip(worker_k, coord_k)]
    ax.bar(x_pos, verif_k, bottom=bottom2, color="#10b981", label="Cold-Start Verifier (Hydrogen low)")

    max_bar_k = max((g["tokens_mean"] / 1000.0 for g in bar_groups), default=100.0)
    ax.set_ylim(0, max_bar_k * 1.22)
    for i, g in enumerate(bar_groups):
        tot_k = g["tokens_mean"] / 1000.0
        gu = g["give_ups_mean"]
        lbl = f"{tot_k:.0f}k\n(gu:{gu:.1f})" if gu > 0 else f"{tot_k:.0f}k"
        ax.text(i, tot_k + max(max_bar_k * 0.02, 4.0), lbl, ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(bar_labels)
    ax.set_ylabel("Mean Total Tokens (thousands)")
    ax.set_title("C. Token Breakdown & Coordination Overhead")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_fig, dpi=180)
    plt.close(fig)

    print(f"Saved figure to {args.out_fig} and fit JSON to {args.out_json}")
    print(json.dumps(fit_payload["ols_tokens"], indent=2))
    print(json.dumps(fit_payload["ord_steps_fit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
