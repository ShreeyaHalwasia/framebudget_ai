from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from framebudget_ai.evaluation import CORE_POLICIES, EXHAUSTIVE_POLICIES, evaluate, evaluate_suite
from framebudget_ai.models import ACTIONS
from framebudget_ai.profiling import load_profile
from framebudget_ai.simulator import SCENARIOS


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and evaluate FrameBudgetAI controllers.")
    parser.add_argument("--scenario", choices=SCENARIOS, default="bursty")
    parser.add_argument("--frames", type=int, default=1200)
    parser.add_argument("--budget-ms", type=float, default=16.67)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--profile", type=Path, help="Measured or explicitly simulated hardware-profile JSON")
    parser.add_argument("--suite", action="store_true", help="Run the full scenario/seed experiment matrix")
    parser.add_argument("--seeds", type=int, default=5, help="Number of deterministic seeds used by --suite")
    args = parser.parse_args()

    actions = ACTIONS
    profile_type = "synthetic built-in"
    if args.profile:
        profile = load_profile(args.profile)
        actions = profile.actions
        profile_type = f"{profile.profile_type}: {profile.device} / {profile.runtime}"

    if args.suite:
        policies = tuple(f"fixed:{action.name}" for action in actions) + ("heuristic", "adaptive", "oracle")
        seeds = tuple(11 + 13 * index for index in range(args.seeds))
        runs, aggregate = evaluate_suite(
            args.output / "suite",
            num_frames=args.frames,
            frame_budget_ms=args.budget_ms,
            seeds=seeds,
            policies=policies,
            actions=actions,
        )
        print("FrameBudgetAI benchmark suite")
        print(f"Profile: {profile_type}")
        print(f"Runs: {len(runs)} | frame decisions: {len(runs) * args.frames:,}")
        print(aggregate.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(f"Outputs: {args.output / 'suite'}")
        return

    policies = CORE_POLICIES if actions is ACTIONS else (
        f"fixed:{actions[0].name}",
        f"fixed:{actions[-1].name}",
        "heuristic",
        "adaptive",
        "oracle",
    )
    summary = evaluate(
        args.output,
        num_frames=args.frames,
        frame_budget_ms=args.budget_ms,
        scenario=args.scenario,
        seed=args.seed,
        policies=policies,
        actions=actions,
    )
    columns = [
        "policy",
        "deadline_miss_rate",
        "p95_frame_ms",
        "p99_frame_ms",
        "mean_effective_quality",
        "switches",
        "utility",
    ]
    print("FrameBudgetAI")
    print(f"Profile: {profile_type}")
    print(f"Scenario: {args.scenario} | budget: {args.budget_ms:.2f} ms | frames: {args.frames}")
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Outputs: {args.output}")


if __name__ == "__main__":
    main()
