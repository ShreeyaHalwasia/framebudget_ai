from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .models import ACTIONS, FIXED_POLICY_ALIASES, InferenceAction, action_map
from .simulator import expected_inference_latency, sample_inference_latency


@dataclass
class ActionStats:
    count: int = 0
    mean_ms: float = 0.0
    m2: float = 0.0

    def update(self, latency_ms: float) -> None:
        self.count += 1
        delta = latency_ms - self.mean_ms
        self.mean_ms += delta / self.count
        self.m2 += delta * (latency_ms - self.mean_ms)

    @property
    def std_ms(self) -> float:
        return float(np.sqrt(self.m2 / (self.count - 1))) if self.count > 1 else 0.0

    @property
    def conservative_ms(self) -> float:
        return self.mean_ms + 1.645 * self.std_ms


@dataclass(frozen=True)
class ControllerContext:
    frame_index: int
    frame_budget_ms: float
    predicted_base_ms: float
    base_p95_ms: float
    queue_depth: int
    scene_complexity: float
    motion: float
    thermal_pressure: float
    recent_miss_rate: float
    consecutive_misses: int
    stable_frames: int
    last_action: str | None
    last_switch_frame: int
    last_inference_frame: int | None
    last_output_quality: float
    oracle_base_ms: float | None = None
    oracle_latency_ms: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    action: InferenceAction
    reason: str
    predicted_total_ms: float
    predicted_quality: float
    feasible: bool


def should_infer(action: InferenceAction, frame_index: int, last_inference_frame: int | None) -> bool:
    """Return whether the current output has reached the action cadence."""

    return last_inference_frame is None or frame_index - last_inference_frame >= action.cadence


def estimate_quality(action: InferenceAction, context: ControllerContext, inference_due: bool) -> float:
    if inference_due:
        complexity_penalty = 0.025 * context.scene_complexity * (1.0 - action.resolution_scale)
        return max(0.0, action.accuracy - complexity_penalty)

    age = context.frame_index - (context.last_inference_frame or 0)
    stale_penalty = age * (0.008 + 0.055 * context.motion + 0.018 * context.scene_complexity)
    return max(0.0, context.last_output_quality - stale_penalty)


class BaseController:
    name = "base"

    def __init__(self, actions: Iterable[InferenceAction] = ACTIONS) -> None:
        self.actions = list(actions)
        self.by_name = action_map(self.actions)

    def _decision(self, action: InferenceAction, context: ControllerContext, reason: str) -> Decision:
        due = should_infer(action, context.frame_index, context.last_inference_frame)
        render_estimate = max(6.0, context.predicted_base_ms - 3.2)
        pressure = (
            1.0
            + 0.032 * context.queue_depth
            + 0.014 * max(0.0, render_estimate - 6.0)
            + 0.16 * context.thermal_pressure
        )
        latency = action.base_latency_ms * pressure if due else 0.0
        switch_cost = action.switch_cost_ms if context.last_action not in (None, action.name) else 0.0
        predicted_total = context.base_p95_ms + latency + switch_cost
        return Decision(
            action=action,
            reason=reason,
            predicted_total_ms=predicted_total,
            predicted_quality=estimate_quality(action, context, due),
            feasible=predicted_total <= context.frame_budget_ms,
        )

    def choose(self, context: ControllerContext) -> Decision:
        raise NotImplementedError

    def observe(
        self,
        decision: Decision,
        inference_executed: bool,
        inference_ms: float,
        total_ms: float,
        deadline_missed: bool,
    ) -> None:
        return None


class FixedController(BaseController):
    name = "fixed"

    def __init__(self, action_name: str, actions: Iterable[InferenceAction] = ACTIONS) -> None:
        super().__init__(actions)
        if action_name not in self.by_name:
            raise ValueError(f"Unknown fixed action {action_name!r}")
        self.action = self.by_name[action_name]

    def choose(self, context: ControllerContext) -> Decision:
        return self._decision(self.action, context, "fixed configuration")


class ThresholdGovernor(BaseController):
    """Threshold baseline with hysteresis."""

    name = "heuristic"

    def __init__(
        self,
        actions: Iterable[InferenceAction] = ACTIONS,
        downgrade_after: int = 2,
        upgrade_after: int = 30,
        min_hold_frames: int = 12,
    ) -> None:
        super().__init__(actions)
        self.order = sorted(self.actions, key=lambda action: action.accuracy, reverse=True)
        start_name = "medium_int8" if "medium_int8" in self.by_name else self.order[len(self.order) // 2].name
        self.level = next(index for index, action in enumerate(self.order) if action.name == start_name)
        self.downgrade_after = downgrade_after
        self.upgrade_after = upgrade_after
        self.min_hold_frames = min_hold_frames

    def choose(self, context: ControllerContext) -> Decision:
        held = context.frame_index - context.last_switch_frame < self.min_hold_frames
        reason = "threshold hold"
        if context.consecutive_misses >= self.downgrade_after and self.level < len(self.order) - 1:
            self.level += 1
            reason = f"downgrade after {context.consecutive_misses} consecutive misses"
        elif not held and context.stable_frames >= self.upgrade_after and self.level > 0:
            candidate = self._decision(self.order[self.level - 1], context, "upgrade candidate")
            if candidate.predicted_total_ms <= context.frame_budget_ms - 1.0:
                self.level -= 1
                reason = f"upgrade after {context.stable_frames} stable frames"
        return self._decision(self.order[self.level], context, reason)


class AdaptiveGovernor(BaseController):
    """Deadline controller using online latency estimates and switch guards."""

    name = "adaptive"

    def __init__(
        self,
        actions: Iterable[InferenceAction] = ACTIONS,
        safety_margin_ms: float = 0.45,
        upgrade_margin_ms: float = 1.0,
        min_hold_frames: int = 12,
        upgrade_after_stable_frames: int = 24,
        emergency_after_misses: int = 3,
    ) -> None:
        super().__init__(actions)
        self.stats = {action.name: ActionStats() for action in self.actions}
        self.safety_margin_ms = safety_margin_ms
        self.upgrade_margin_ms = upgrade_margin_ms
        self.min_hold_frames = min_hold_frames
        self.upgrade_after_stable_frames = upgrade_after_stable_frames
        self.emergency_after_misses = emergency_after_misses

    def _candidate(self, action: InferenceAction, context: ControllerContext) -> Decision:
        due = should_infer(action, context.frame_index, context.last_inference_frame)
        if due:
            modeled = self._decision(action, context, "candidate").predicted_total_ms - context.base_p95_ms
            stat = self.stats[action.name]
            inference_ms = max(modeled, stat.conservative_ms) if stat.count >= 5 else modeled * 1.08
        else:
            inference_ms = 0.0
        switch_cost = action.switch_cost_ms if context.last_action not in (None, action.name) else 0.0
        total = context.base_p95_ms + inference_ms + switch_cost
        quality = estimate_quality(action, context, due)
        feasible = total <= context.frame_budget_ms - self.safety_margin_ms
        return Decision(action, "candidate", total, quality, feasible)

    def choose(self, context: ControllerContext) -> Decision:
        candidates = [self._candidate(action, context) for action in self.actions]
        feasible = [candidate for candidate in candidates if candidate.feasible]
        if feasible:
            desired = max(
                feasible,
                key=lambda candidate: (
                    candidate.predicted_quality
                    # Prefer lower memory when quality estimates are close.
                    - 0.00003 * candidate.action.memory_mb
                    - (0.008 if context.last_action not in (None, candidate.action.name) else 0.0),
                    -candidate.predicted_total_ms,
                ),
            )
            reason = "highest predicted quality inside the deadline guard band"
        else:
            desired = min(candidates, key=lambda candidate: candidate.predicted_total_ms)
            reason = "no action predicted feasible; selected minimum-latency fallback"

        current = next((item for item in candidates if item.action.name == context.last_action), None)
        if current is None or desired.action.name == current.action.name:
            return Decision(desired.action, reason, desired.predicted_total_ms, desired.predicted_quality, desired.feasible)

        if context.consecutive_misses >= self.emergency_after_misses:
            fallback = min(candidates, key=lambda candidate: candidate.predicted_total_ms)
            return Decision(
                fallback.action,
                f"emergency fallback after {context.consecutive_misses} consecutive misses",
                fallback.predicted_total_ms,
                fallback.predicted_quality,
                fallback.feasible,
            )

        downgrade = desired.predicted_total_ms < current.predicted_total_ms and not current.feasible
        frames_held = context.frame_index - context.last_switch_frame
        if not downgrade and frames_held < self.min_hold_frames:
            return Decision(
                current.action,
                f"minimum hold period ({frames_held}/{self.min_hold_frames} frames)",
                current.predicted_total_ms,
                current.predicted_quality,
                current.feasible,
            )

        upgrade = desired.predicted_quality > current.predicted_quality
        if upgrade and context.stable_frames < self.upgrade_after_stable_frames:
            return Decision(
                current.action,
                f"waiting for stable window ({context.stable_frames}/{self.upgrade_after_stable_frames})",
                current.predicted_total_ms,
                current.predicted_quality,
                current.feasible,
            )
        if upgrade and desired.predicted_total_ms > context.frame_budget_ms - self.upgrade_margin_ms:
            return Decision(
                current.action,
                "upgrade rejected: insufficient deadline headroom",
                current.predicted_total_ms,
                current.predicted_quality,
                current.feasible,
            )

        switch_reason = "deadline-risk downgrade" if downgrade else reason
        return Decision(desired.action, switch_reason, desired.predicted_total_ms, desired.predicted_quality, desired.feasible)

    def observe(
        self,
        decision: Decision,
        inference_executed: bool,
        inference_ms: float,
        total_ms: float,
        deadline_missed: bool,
    ) -> None:
        if inference_executed:
            self.stats[decision.action.name].update(inference_ms)


class OracleGovernor(BaseController):
    """Offline upper bound with access to realized same-frame costs."""

    name = "oracle"

    def choose(self, context: ControllerContext) -> Decision:
        if context.oracle_base_ms is None:
            raise ValueError("Oracle requires realized frame costs")
        candidates: list[Decision] = []
        for action in self.actions:
            due = should_infer(action, context.frame_index, context.last_inference_frame)
            inference_ms = context.oracle_latency_ms.get(action.name, action.base_latency_ms) if due else 0.0
            switch_cost = action.switch_cost_ms if context.last_action not in (None, action.name) else 0.0
            total = context.oracle_base_ms + inference_ms + switch_cost
            quality = estimate_quality(action, context, due)
            candidates.append(Decision(action, "offline look-ahead upper bound", total, quality, total <= context.frame_budget_ms))
        feasible = [candidate for candidate in candidates if candidate.feasible]
        if feasible:
            return max(feasible, key=lambda candidate: (candidate.predicted_quality, -candidate.predicted_total_ms))
        return min(candidates, key=lambda candidate: candidate.predicted_total_ms)


def create_controller(policy: str, actions: Iterable[InferenceAction] = ACTIONS) -> BaseController:
    actions = list(actions)
    if policy == "adaptive":
        return AdaptiveGovernor(actions)
    if policy in {"heuristic", "threshold"}:
        return ThresholdGovernor(actions)
    if policy == "oracle":
        return OracleGovernor(actions)
    if policy in FIXED_POLICY_ALIASES:
        return FixedController(FIXED_POLICY_ALIASES[policy], actions)
    if policy.startswith("fixed:"):
        return FixedController(policy.split(":", 1)[1], actions)
    if policy in action_map(actions):
        return FixedController(policy, actions)
    raise ValueError(f"Unknown policy {policy!r}")


def _rolling_p95(values: deque[float], fallback: float) -> float:
    return float(np.quantile(list(values), 0.95)) if values else fallback


def run_policy(
    workload: pd.DataFrame,
    policy: str,
    frame_budget_ms: float = 16.67,
    seed: int = 23,
    actions: Iterable[InferenceAction] = ACTIONS,
) -> pd.DataFrame:
    """Replay one policy with common per-action latency noise for fair comparisons."""

    actions = list(actions)
    controller = create_controller(policy, actions)
    rng = np.random.default_rng(seed)
    latency_noise = rng.lognormal(mean=0.0, sigma=0.08, size=(len(actions), len(workload)))

    base_history: deque[float] = deque(maxlen=60)
    miss_history: deque[bool] = deque(maxlen=60)
    predicted_base = 9.0
    consecutive_misses = 0
    stable_frames = 0
    last_action: str | None = None
    last_switch_frame = -10_000
    last_inference_frame: int | None = None
    last_output_quality = 0.0
    rows: list[dict] = []

    records = workload.reset_index(drop=True).to_dict(orient="records")
    for position, row in enumerate(records):
        actual_base = float(row.get("base_frame_ms", row["render_ms"] + row["physics_ms"] + row["animation_ms"]))
        actual_latency_by_action = {
            action.name: sample_inference_latency(action, row, noise_multiplier=float(latency_noise[index, position]))
            for index, action in enumerate(actions)
        }
        context = ControllerContext(
            frame_index=position,
            frame_budget_ms=frame_budget_ms,
            predicted_base_ms=predicted_base,
            base_p95_ms=_rolling_p95(base_history, predicted_base),
            queue_depth=int(row["queue_depth"]),
            scene_complexity=float(row.get("scene_complexity", 0.5)),
            motion=float(row.get("motion", 0.4)),
            thermal_pressure=float(row.get("thermal_pressure", 0.0)),
            recent_miss_rate=float(np.mean(miss_history)) if miss_history else 0.0,
            consecutive_misses=consecutive_misses,
            stable_frames=stable_frames,
            last_action=last_action,
            last_switch_frame=last_switch_frame,
            last_inference_frame=last_inference_frame,
            last_output_quality=last_output_quality,
            oracle_base_ms=actual_base,
            oracle_latency_ms=actual_latency_by_action,
        )
        decision = controller.choose(context)
        action = decision.action
        inference_executed = should_infer(action, position, last_inference_frame)
        inference_ms = actual_latency_by_action[action.name] if inference_executed else 0.0
        switched = last_action is not None and action.name != last_action
        switch_ms = action.switch_cost_ms if switched else 0.0
        total_ms = actual_base + inference_ms + switch_ms
        deadline_missed = total_ms > frame_budget_ms

        if inference_executed:
            delivered_quality = max(
                0.0,
                action.accuracy - 0.025 * float(row.get("scene_complexity", 0.5)) * (1.0 - action.resolution_scale),
            )
            last_output_quality = delivered_quality
            last_inference_frame = position
            output_age = 0
        else:
            output_age = position - (last_inference_frame or 0)
            stale_penalty = output_age * (
                0.008 + 0.055 * float(row.get("motion", 0.4)) + 0.018 * float(row.get("scene_complexity", 0.5))
            )
            delivered_quality = max(0.0, last_output_quality - stale_penalty)

        effective_quality = delivered_quality if not deadline_missed else 0.0
        controller.observe(decision, inference_executed, inference_ms, total_ms, deadline_missed)

        rows.append(
            {
                **row,
                "policy": policy,
                "action": action.name,
                "model_variant": action.model_variant,
                "precision": action.precision,
                "resolution_scale": action.resolution_scale,
                "cadence": action.cadence,
                "inference_executed": inference_executed,
                "output_age_frames": output_age,
                "inference_ms": inference_ms,
                "switch_cost_ms": switch_ms,
                "total_frame_ms": total_ms,
                "deadline_missed": deadline_missed,
                "over_budget_ms": max(0.0, total_ms - frame_budget_ms),
                "delivered_quality": delivered_quality,
                "effective_quality": effective_quality,
                "effective_accuracy": effective_quality,
                "memory_mb": action.memory_mb,
                "switched": switched,
                "decision_reason": decision.reason,
                "predicted_total_ms": decision.predicted_total_ms,
                "prediction_error_ms": total_ms - decision.predicted_total_ms,
                "predicted_feasible": decision.feasible,
            }
        )

        if switched:
            last_switch_frame = position
        last_action = action.name
        if deadline_missed:
            consecutive_misses += 1
            stable_frames = 0
        else:
            consecutive_misses = 0
            stable_frames += 1
        base_history.append(actual_base)
        miss_history.append(deadline_missed)
        predicted_base = 0.82 * predicted_base + 0.18 * actual_base

    return pd.DataFrame(rows)
