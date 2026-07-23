from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .governor import run_policy
from .models import ACTIONS, InferenceAction, fixed_policy_name
from .simulator import SCENARIOS, generate_workload


CORE_POLICIES = ("fixed_high", "fixed_medium", "fixed_low", "heuristic", "adaptive", "oracle")
EXHAUSTIVE_POLICIES = tuple(fixed_policy_name(action) for action in ACTIONS) + ("heuristic", "adaptive", "oracle")


def _max_consecutive(values: pd.Series) -> int:
    longest = current = 0
    for value in values.astype(bool):
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def _hold_lengths(actions: pd.Series) -> list[int]:
    if actions.empty:
        return []
    lengths: list[int] = []
    current = 1
    previous = actions.iloc[0]
    for action in actions.iloc[1:]:
        if action == previous:
            current += 1
        else:
            lengths.append(current)
            current = 1
            previous = action
    lengths.append(current)
    return lengths


def _oscillation_count(actions: pd.Series, window: int = 8) -> int:
    switches = actions[actions.ne(actions.shift())]
    history = list(zip(switches.index.to_list(), switches.to_list()))
    count = 0
    for index in range(2, len(history)):
        frame, action = history[index]
        previous_frame, _ = history[index - 1]
        _, prior_action = history[index - 2]
        if action == prior_action and frame - previous_frame <= window:
            count += 1
    return count


def _recovery_frames(frame: pd.DataFrame, stable_window: int = 5) -> float:
    if "stress_level" not in frame or not frame["stress_level"].gt(0.1).any():
        return 0.0
    stress = frame["stress_level"].gt(0.1).to_numpy()
    event_ends = np.where(stress[:-1] & ~stress[1:])[0] + 1
    recoveries: list[int] = []
    misses = frame["deadline_missed"].astype(bool).to_numpy()
    for end in event_ends:
        recovered = None
        for candidate in range(end, max(end, len(frame) - stable_window + 1)):
            if not misses[candidate : candidate + stable_window].any():
                recovered = candidate - end
                break
        if recovered is not None:
            recoveries.append(recovered)
    return float(np.mean(recoveries)) if recoveries else 0.0


def summarize(frame: pd.DataFrame) -> dict:
    holds = _hold_lengths(frame["action"])
    miss_rate = float(frame["deadline_missed"].mean())
    switch_rate = float(frame["switched"].sum() * 1000 / max(len(frame), 1))
    effective_column = "effective_quality" if "effective_quality" in frame else "effective_accuracy"
    delivered_column = "delivered_quality" if "delivered_quality" in frame else effective_column
    utility = float(frame[effective_column].mean() - 1.2 * miss_rate - 0.00008 * switch_rate)
    return {
        "frames": int(len(frame)),
        "deadline_miss_rate": miss_rate,
        "max_consecutive_misses": _max_consecutive(frame["deadline_missed"]),
        "mean_frame_ms": float(frame["total_frame_ms"].mean()),
        "p50_frame_ms": float(frame["total_frame_ms"].quantile(0.50)),
        "p95_frame_ms": float(frame["total_frame_ms"].quantile(0.95)),
        "p99_frame_ms": float(frame["total_frame_ms"].quantile(0.99)),
        "max_frame_ms": float(frame["total_frame_ms"].max()),
        "time_over_budget_ms": float(frame.get("over_budget_ms", pd.Series(0.0, index=frame.index)).sum()),
        "mean_delivered_quality": float(frame[delivered_column].mean()),
        "mean_effective_quality": float(frame[effective_column].mean()),
        "mean_effective_accuracy": float(frame[effective_column].mean()),
        "mean_memory_mb": float(frame["memory_mb"].mean()),
        "inferences_per_1000_frames": float(frame["inference_executed"].sum() * 1000 / max(len(frame), 1)),
        "switches": int(frame["switched"].sum()),
        "switches_per_1000_frames": switch_rate,
        "oscillations": _oscillation_count(frame["action"]),
        "average_hold_frames": float(np.mean(holds)) if holds else 0.0,
        "mean_recovery_frames": _recovery_frames(frame),
        "utility": utility,
    }


def run_experiment(
    num_frames: int = 1200,
    frame_budget_ms: float = 16.67,
    scenario: str = "bursty",
    seed: int = 11,
    policies: Sequence[str] = CORE_POLICIES,
    actions: Iterable[InferenceAction] = ACTIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    workload = generate_workload(num_frames=num_frames, seed=seed, scenario=scenario)
    results: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for policy in policies:
        result = run_policy(workload, policy, frame_budget_ms=frame_budget_ms, seed=10_000 + seed, actions=actions)
        results.append(result)
        summaries.append({"policy": policy, "scenario": scenario, "seed": seed, **summarize(result)})
    return pd.DataFrame(summaries), pd.concat(results, ignore_index=True)


def paired_bootstrap(
    combined: pd.DataFrame,
    candidate: str = "adaptive",
    baseline: str = "fixed_medium",
    samples: int = 1000,
    seed: int = 2026,
) -> dict:
    candidate_frame = combined.loc[combined.policy == candidate].sort_values("frame")
    baseline_frame = combined.loc[combined.policy == baseline].sort_values("frame")
    if len(candidate_frame) != len(baseline_frame) or candidate_frame.empty:
        raise ValueError("Paired comparison requires equal, non-empty traces")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(candidate_frame), size=(samples, len(candidate_frame)))
    quality_difference = (
        candidate_frame["effective_quality"].to_numpy() - baseline_frame["effective_quality"].to_numpy()
    )
    miss_difference = (
        candidate_frame["deadline_missed"].astype(float).to_numpy()
        - baseline_frame["deadline_missed"].astype(float).to_numpy()
    )

    def interval(values: np.ndarray) -> dict:
        bootstrap_means = values[indices].mean(axis=1)
        low, high = np.quantile(bootstrap_means, [0.025, 0.975])
        return {"mean": float(values.mean()), "ci95_low": float(low), "ci95_high": float(high)}

    return {
        "candidate": candidate,
        "baseline": baseline,
        "effective_quality_difference": interval(quality_difference),
        "deadline_miss_rate_difference": interval(miss_difference),
    }


def evaluate(
    output_dir: str | Path | None,
    num_frames: int = 1200,
    frame_budget_ms: float = 16.67,
    scenario: str = "bursty",
    seed: int = 11,
    policies: Sequence[str] = CORE_POLICIES,
    actions: Iterable[InferenceAction] = ACTIONS,
) -> pd.DataFrame:
    summary, combined = run_experiment(num_frames, frame_budget_ms, scenario, seed, policies, actions)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for policy, policy_frame in combined.groupby("policy", sort=False):
            safe_name = policy.replace(":", "_")
            policy_frame.to_csv(output / f"{safe_name}_frames.csv", index=False)
        combined.to_csv(output / "all_frames.csv", index=False)
        summary.to_csv(output / "summary.csv", index=False)
        (output / "summary.json").write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")
        if "adaptive" in policies and "fixed_medium" in policies:
            comparison = paired_bootstrap(combined)
            (output / "paired_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        metadata = {
            "profile_type": "synthetic",
            "scenario": scenario,
            "seed": seed,
            "num_frames": num_frames,
            "frame_budget_ms": frame_budget_ms,
            "policies": list(policies),
        }
        (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def evaluate_suite(
    output_dir: str | Path | None,
    num_frames: int = 3000,
    frame_budget_ms: float = 16.67,
    scenarios: Sequence[str] = tuple(SCENARIOS),
    seeds: Sequence[int] = (11, 23, 37, 53, 71),
    policies: Sequence[str] = EXHAUSTIVE_POLICIES,
    actions: Iterable[InferenceAction] = ACTIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_summaries: list[pd.DataFrame] = []
    for scenario in scenarios:
        for seed in seeds:
            summary, _ = run_experiment(num_frames, frame_budget_ms, scenario, seed, policies, actions)
            run_summaries.append(summary)
    runs = pd.concat(run_summaries, ignore_index=True)
    metrics = [
        "deadline_miss_rate",
        "p95_frame_ms",
        "p99_frame_ms",
        "mean_effective_quality",
        "switches_per_1000_frames",
        "max_consecutive_misses",
        "utility",
    ]
    aggregate = runs.groupby("policy", sort=False)[metrics].agg(["mean", "std"]).reset_index()
    aggregate.columns = ["_".join(part for part in column if part).rstrip("_") if isinstance(column, tuple) else column for column in aggregate.columns]
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        runs.to_csv(output / "suite_runs.csv", index=False)
        aggregate.to_csv(output / "suite_aggregate.csv", index=False)
        metadata = {
            "profile_type": "synthetic",
            "scenarios": list(scenarios),
            "seeds": list(seeds),
            "num_frames_per_run": num_frames,
            "total_frame_decisions": int(len(scenarios) * len(seeds) * num_frames * len(policies)),
            "frame_budget_ms": frame_budget_ms,
            "policies": list(policies),
        }
        (output / "suite_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return runs, aggregate
