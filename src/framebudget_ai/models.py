from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class InferenceAction:
    """Inference settings and their latency and quality estimates."""

    name: str
    base_latency_ms: float
    accuracy: float
    memory_mb: float
    cadence: int
    resolution_scale: float
    model_variant: str = "default"
    precision: str = "FP32"
    switch_cost_ms: float = 0.12

    def __post_init__(self) -> None:
        if self.base_latency_ms <= 0:
            raise ValueError("base_latency_ms must be positive")
        if not 0 <= self.accuracy <= 1:
            raise ValueError("accuracy must be between 0 and 1")
        if self.memory_mb <= 0:
            raise ValueError("memory_mb must be positive")
        if self.cadence < 1:
            raise ValueError("cadence must be at least 1")
        if not 0 < self.resolution_scale <= 1:
            raise ValueError("resolution_scale must be in (0, 1]")

    @property
    def average_inference_cost_ms(self) -> float:
        return self.base_latency_ms / self.cadence

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "InferenceAction":
        return cls(**value)


ACTIONS = [
    InferenceAction("full_fp32", 11.8, 0.905, 880.0, 1, 1.00, "large", "FP32", 0.34),
    InferenceAction("full_fp16", 8.1, 0.899, 510.0, 1, 1.00, "large", "FP16", 0.28),
    InferenceAction("medium_int8", 5.2, 0.875, 260.0, 1, 0.75, "medium", "INT8", 0.20),
    InferenceAction("medium_skip2", 5.2, 0.858, 260.0, 2, 0.75, "medium", "INT8", 0.20),
    InferenceAction("tiny_int8", 2.8, 0.825, 120.0, 1, 0.55, "tiny", "INT8", 0.14),
    InferenceAction("tiny_skip3", 2.8, 0.770, 120.0, 3, 0.55, "tiny", "INT8", 0.14),
]


def action_map(actions: Iterable[InferenceAction] = ACTIONS) -> dict[str, InferenceAction]:
    return {action.name: action for action in actions}


QUALITY_ORDER = [action.name for action in sorted(ACTIONS, key=lambda action: action.accuracy, reverse=True)]

# Aliases retained for the original three fixed baselines.
FIXED_POLICY_ALIASES = {
    "fixed_high": "full_fp32",
    "fixed_medium": "medium_int8",
    "fixed_low": "tiny_skip3",
}


def fixed_policy_name(action: InferenceAction) -> str:
    return f"fixed:{action.name}"
