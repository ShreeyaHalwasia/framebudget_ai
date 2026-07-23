# Architecture

## Frame loop

```text
workload trace
    |
    +-- observable signals --> rolling telemetry --> controller
    |                                                |
    |                                                v
    `-- realized frame load ------------------> selected action
                                                     |
                                                     v
                                           inference + switch cost
                                                     |
                                                     v
                                           latency and quality metrics
                                                     |
                                                     `--> next-frame state
```

Online policies choose an action before the simulator reveals the current frame's realized rendering and inference costs. Their inputs are prior-frame telemetry, a rolling base-load estimate, queue depth, scene and motion signals, thermal pressure, recent deadline results, output age, and the current action.

The oracle receives the realized costs for the current frame. This makes it useful as an upper bound but unsuitable for online use.

## Policies

### Fixed

A fixed policy keeps one action for the full trace. The policy name is written as `fixed:<action-name>`.

### Threshold

The threshold policy downgrades after consecutive misses. It upgrades only after a stable interval and enough predicted deadline headroom. A minimum hold interval limits rapid changes.

### Adaptive

The adaptive policy calculates a candidate for each action using:

- Whether the action's cadence requires a new inference.
- The modeled inference cost and online latency observations.
- Rolling p95 non-inference frame time.
- Quality penalties from resolution, scene complexity, motion, and output age.
- Configuration switch cost.
- A deadline safety margin.

It selects the highest-quality feasible candidate. If no candidate is feasible, it selects the lowest predicted latency. Hold time, upgrade headroom, and consecutive-miss fallback rules control when a configuration change is allowed.

Each frame records the selected action, decision reason, predicted and realized frame time, prediction error, deadline status, and output quality.

### Oracle

The oracle selects the highest-quality action that fits the realized frame cost. It measures the remaining gap between the online policies and a per-frame upper bound.

## Output cadence

Cadence is measured from the most recent executed inference. When an action skips inference, the previous output is reused and its quality estimate decreases with output age, motion, and scene complexity.

This state is shared across action changes, so selecting a lower-cadence action cannot create an output for a frame where inference did not run.

## Profiles

An action profile includes model variant, precision, resolution scale, cadence, latency, quality, memory, and switch cost. Profile documents identify their source as `simulated` or `measured`.

The ONNX profiler measures inference latency. Its synthetic input is suitable for timing, but task quality must come from a labeled evaluation set or an external published result.
