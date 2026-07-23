# Benchmarking

## Evaluation goals

The benchmark compares four aspects of policy behavior:

1. Deadline misses relative to a fixed quality-oriented action.
2. On-time quality relative to the fastest fixed action.
3. Improvement over the threshold baseline.
4. Distance from the offline oracle.

## Workload traces

- **Stable:** low variance and no planned stress interval.
- **Bursty:** short load spikes followed by recovery.
- **Sustained overload:** a long interval of elevated render and queue load.
- **Scene transition:** a single step change in motion, complexity, and render cost.
- **Oscillating:** alternating low- and high-load intervals.
- **Noisy:** high variance with isolated latency spikes.

The workload is generated once for each scenario and seed. All policies replay the same frame data. Per-action latency noise is also generated once, giving each policy the same action and frame samples.

## Metrics

### Deadline behavior

- Deadline-miss rate
- Maximum consecutive misses
- Mean, p50, p95, p99, and maximum frame time
- Total time over budget
- Mean recovery time after stress intervals

### Quality and output age

- Delivered modeled quality
- On-time effective quality
- Inference executions per 1,000 frames
- Output age per frame

The synthetic action quality values are simulator inputs. They are not measured model accuracy. A measured task result should identify its dataset and metric, such as mAP, IoU, F1, or application success rate.

### Stability and memory

- Configuration changes
- Changes per 1,000 frames
- Short-window A-B-A oscillations
- Average hold time
- Active model memory under the single-resident-model assumption

## Statistical comparison

Single-trace comparisons use paired bootstrap resampling because policies receive matching frame samples. The output reports the mean candidate-minus-baseline difference and a 95% interval for deadline-miss rate and effective quality.

The scenario suite stores every scenario and seed result, then reports the mean and standard deviation by policy. Per-scenario results are retained so difficult traces such as sustained overload can be inspected separately.

## Reproducibility

Each saved run includes:

- Profile type
- Scenario and seed
- Frame count and budget
- Policy list
- Frame-level telemetry

Measured ONNX profiles also include the device, runtime, execution provider, warm-up count, measurement count, tensor signatures, model checksum, and p50/p95/p99 latency.

## Interpreting results

Simulator results describe policy behavior under the configured workload and action assumptions. Hardware latency results come from measured profiles. A hardware comparison between adaptive and fixed policies requires measured latency and task quality for multiple actions on the same device.
