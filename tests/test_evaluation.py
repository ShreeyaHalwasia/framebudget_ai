from __future__ import annotations

import unittest

from framebudget_ai.evaluation import paired_bootstrap, run_experiment, summarize


class EvaluationTests(unittest.TestCase):
    def test_summary_reports_tail_latency_and_stability(self) -> None:
        _, combined = run_experiment(
            num_frames=300,
            policies=("fixed_medium", "adaptive"),
            scenario="scene_transition",
            seed=5,
        )
        metrics = summarize(combined.loc[combined.policy == "adaptive"])
        for key in (
            "p99_frame_ms",
            "max_consecutive_misses",
            "switches_per_1000_frames",
            "average_hold_frames",
            "mean_effective_quality",
            "utility",
        ):
            self.assertIn(key, metrics)

    def test_effective_quality_is_zero_for_late_frames(self) -> None:
        _, combined = run_experiment(num_frames=180, policies=("fixed_high",), seed=2)
        late = combined.loc[combined.deadline_missed]
        self.assertTrue((late.effective_quality == 0).all())

    def test_paired_bootstrap_is_deterministic(self) -> None:
        _, combined = run_experiment(
            num_frames=300,
            policies=("fixed_medium", "adaptive"),
            scenario="bursty",
            seed=13,
        )
        first = paired_bootstrap(combined, samples=100, seed=8)
        second = paired_bootstrap(combined, samples=100, seed=8)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
