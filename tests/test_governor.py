from __future__ import annotations

import unittest

import pandas as pd

from framebudget_ai.evaluation import run_experiment
from framebudget_ai.governor import run_policy, should_infer
from framebudget_ai.models import ACTIONS
from framebudget_ai.simulator import SCENARIOS, generate_workload


class GovernorBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary, cls.combined = run_experiment(num_frames=600, scenario="bursty", seed=11)

    def row(self, policy: str) -> pd.Series:
        return self.summary.loc[self.summary.policy == policy].iloc[0]

    def test_adaptive_improves_deadlines_over_fixed_medium(self) -> None:
        self.assertLess(self.row("adaptive").deadline_miss_rate, self.row("fixed_medium").deadline_miss_rate)

    def test_adaptive_preserves_more_on_time_quality_than_fastest_fixed(self) -> None:
        self.assertGreater(self.row("adaptive").mean_effective_quality, self.row("fixed_low").mean_effective_quality)

    def test_oracle_is_an_upper_bound_on_utility(self) -> None:
        self.assertGreaterEqual(self.row("oracle").utility, self.row("adaptive").utility)

    def test_adaptive_does_not_thrash(self) -> None:
        adaptive = self.row("adaptive")
        self.assertLess(adaptive.switches_per_1000_frames, 50)
        self.assertGreater(adaptive.average_hold_frames, 10)

    def test_cadence_uses_last_actual_inference(self) -> None:
        skip3 = next(action for action in ACTIONS if action.name == "tiny_skip3")
        self.assertTrue(should_infer(skip3, frame_index=10, last_inference_frame=None))
        self.assertFalse(should_infer(skip3, frame_index=11, last_inference_frame=10))
        self.assertFalse(should_infer(skip3, frame_index=12, last_inference_frame=10))
        self.assertTrue(should_infer(skip3, frame_index=13, last_inference_frame=10))

    def test_replay_is_deterministic(self) -> None:
        workload = generate_workload(num_frames=250, scenario="noisy", seed=7)
        first = run_policy(workload, "adaptive", seed=99)
        second = run_policy(workload, "adaptive", seed=99)
        pd.testing.assert_series_equal(first["action"], second["action"])
        pd.testing.assert_series_equal(first["total_frame_ms"], second["total_frame_ms"])

    def test_every_scenario_has_required_observable_signals(self) -> None:
        required = {
            "base_frame_ms",
            "queue_depth",
            "scene_complexity",
            "motion",
            "stress_level",
            "thermal_pressure",
        }
        for scenario in SCENARIOS:
            frame = generate_workload(num_frames=120, scenario=scenario, seed=3)
            self.assertTrue(required.issubset(frame.columns), scenario)


if __name__ == "__main__":
    unittest.main()
