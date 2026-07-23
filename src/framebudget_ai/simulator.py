from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import InferenceAction


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    label: str
    description: str


SCENARIOS = {
    spec.name: spec
    for spec in (
        ScenarioSpec("stable", "Stable", "Low-noise workload that should not trigger unnecessary switches."),
        ScenarioSpec("bursty", "Bursty", "Short render and queue spikes followed by recovery."),
        ScenarioSpec("sustained_overload", "Sustained overload", "A long high-load interval that requires a durable downgrade."),
        ScenarioSpec("scene_transition", "Scene transition", "An abrupt jump in motion, complexity, and render pressure."),
        ScenarioSpec("oscillating", "Oscillating", "Alternating easy and hard intervals that challenge hysteresis."),
        ScenarioSpec("noisy", "Noisy", "High measurement variance with isolated latency spikes."),
    )
}


def _base_signals(num_frames: int, rng: np.random.Generator, noise_scale: float = 1.0) -> dict[str, np.ndarray]:
    t = np.arange(num_frames)
    render = 5.65 + 1.15 * np.sin(t / 38.0) + rng.normal(0, 0.48 * noise_scale, num_frames)
    physics = 2.15 + 0.58 * np.sin(t / 21.0 + 1.2) + rng.normal(0, 0.25 * noise_scale, num_frames)
    animation = 1.1 + rng.normal(0, 0.14 * noise_scale, num_frames)
    queue = np.maximum(0, rng.poisson(0.55, num_frames)).astype(float)
    complexity = np.clip(0.42 + 0.18 * np.sin(t / 51.0) + rng.normal(0, 0.05, num_frames), 0, 1)
    motion = np.clip(0.35 + 0.22 * np.sin(t / 29.0 + 0.8) + rng.normal(0, 0.06, num_frames), 0, 1)
    return {
        "render": render,
        "physics": physics,
        "animation": animation,
        "queue": queue,
        "complexity": complexity,
        "motion": motion,
        "stress": np.zeros(num_frames, dtype=float),
        "thermal": np.zeros(num_frames, dtype=float),
    }


def _apply_window(signals: dict[str, np.ndarray], start: int, end: int, strength: float) -> None:
    if start >= len(signals["render"]):
        return
    end = min(end, len(signals["render"]))
    width = end - start
    ramp = np.linspace(0.55, 1.0, width)
    signals["render"][start:end] += strength * ramp
    signals["queue"][start:end] += np.ceil(strength / 1.7)
    signals["complexity"][start:end] = np.clip(signals["complexity"][start:end] + 0.08 * strength, 0, 1)
    signals["motion"][start:end] = np.clip(signals["motion"][start:end] + 0.06 * strength, 0, 1)
    signals["stress"][start:end] = np.maximum(signals["stress"][start:end], ramp)


def generate_workload(num_frames: int = 1200, seed: int = 11, scenario: str = "bursty") -> pd.DataFrame:
    """Generate a deterministic, policy-independent workload trace."""

    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")

    rng = np.random.default_rng(seed)
    signals = _base_signals(num_frames, rng, noise_scale=1.8 if scenario == "noisy" else 1.0)

    if scenario == "stable":
        signals = _base_signals(num_frames, rng, noise_scale=0.28)
        signals["queue"] = np.minimum(signals["queue"], 1)
    elif scenario == "bursty":
        starts = np.linspace(int(num_frames * 0.15), int(num_frames * 0.86), 4, dtype=int)
        for start in starts:
            _apply_window(signals, int(start), int(start + max(18, num_frames * 0.038)), 5.2)
    elif scenario == "sustained_overload":
        start, end = int(num_frames * 0.28), int(num_frames * 0.78)
        _apply_window(signals, start, end, 4.6)
        signals["thermal"][start:end] = np.linspace(0.15, 1.0, end - start)
    elif scenario == "scene_transition":
        start = num_frames // 2
        signals["render"][start:] += 3.3
        signals["queue"][start:] += 2
        signals["complexity"][start:] = np.clip(signals["complexity"][start:] + 0.38, 0, 1)
        signals["motion"][start:] = np.clip(signals["motion"][start:] + 0.42, 0, 1)
        signals["stress"][start:] = 0.85
    elif scenario == "oscillating":
        period = max(36, num_frames // 10)
        for start in range(period, num_frames, period * 2):
            _apply_window(signals, start, start + period, 3.9)
    elif scenario == "noisy":
        spike_count = max(5, num_frames // 110)
        for start in rng.choice(np.arange(5, num_frames - 5), size=spike_count, replace=False):
            _apply_window(signals, int(start), int(start + rng.integers(2, 8)), float(rng.uniform(2.5, 6.5)))

    frame = np.arange(num_frames)
    result = pd.DataFrame(
        {
            "frame": frame,
            "scenario": scenario,
            "render_ms": np.clip(signals["render"], 3.2, None),
            "physics_ms": np.clip(signals["physics"], 0.9, None),
            "animation_ms": np.clip(signals["animation"], 0.45, None),
            "queue_depth": np.maximum(0, signals["queue"]).astype(int),
            "scene_complexity": np.clip(signals["complexity"], 0, 1),
            "motion": np.clip(signals["motion"], 0, 1),
            "stress_level": np.clip(signals["stress"], 0, 1),
            "thermal_pressure": np.clip(signals["thermal"], 0, 1),
        }
    )
    result["base_frame_ms"] = result["render_ms"] + result["physics_ms"] + result["animation_ms"]
    return result


def expected_inference_latency(action: InferenceAction, row: pd.Series) -> float:
    pressure = (
        1.0
        + 0.032 * float(row["queue_depth"])
        + 0.014 * max(0.0, float(row["render_ms"]) - 6.0)
        + 0.16 * float(row.get("thermal_pressure", 0.0))
    )
    return float(action.base_latency_ms * pressure)


def sample_inference_latency(
    action: InferenceAction,
    row: pd.Series,
    rng: np.random.Generator | None = None,
    noise_multiplier: float | None = None,
) -> float:
    if noise_multiplier is None:
        rng = rng or np.random.default_rng()
        noise_multiplier = float(rng.lognormal(mean=0.0, sigma=0.08))
    return expected_inference_latency(action, row) * float(noise_multiplier)
