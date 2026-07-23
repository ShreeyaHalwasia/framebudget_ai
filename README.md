# FrameBudgetAI

FrameBudgetAI is a deadline-aware inference scheduler for real-time workloads. It evaluates how different inference configurations trade output quality for latency while sharing a 16.67 ms frame budget with rendering, physics, and animation work.

The repository contains two separate pieces:

- A deterministic simulator for comparing scheduling policies across repeatable workload traces.
- An ONNX Runtime profiler for collecting inference latency from local hardware.

## Features

- Six workload traces: stable, bursty, sustained overload, scene transition, oscillating, and noisy.
- Fixed, threshold, adaptive, and offline-oracle policies.
- Configurable model variant, precision, resolution scale, inference cadence, memory use, and switch cost.
- Hysteresis, minimum hold time, upgrade headroom, and emergency fallback in the adaptive policy.
- Frame-level logs for selected actions, decision reasons, timing predictions, deadline misses, and output quality.
- Summary metrics for p50/p95/p99 latency, miss streaks, recovery time, switch rate, output age, and on-time quality.
- Paired bootstrap comparisons using the same workload and latency samples for each policy.
- Streamlit dashboard for running experiments and inspecting traces.
- ONNX Runtime profiling with model checksums and measurement metadata.

## Results and scope

The default action profile in `src/framebudget_ai/models.py` is synthetic. Its latency and quality values are inputs to the simulator, not hardware measurements.

The repository also includes a measured CPU profile for SqueezeNet 1.0, opset 12. The run used FP32 input with shape `1 x 3 x 224 x 224`, 50 warm-up calls, and 500 timed calls.

| Metric | Result |
|---|---:|
| p50 inference latency | 11.281 ms |
| p95 inference latency | 36.786 ms |
| p99 inference latency | 67.822 ms |
| Inference calls over 16.67 ms | 25.60% |

These timings cover `InferenceSession.run` only. Image preprocessing, output processing, and renderer load are outside the timed section. The 56.85% ImageNet top-1 value stored in the profile comes from the ONNX Model Zoo model card and was not measured in this repository.

The difference between median and tail latency is the main reason the scheduler tracks deadline risk instead of relying on average inference time.

## Setup

Python 3.10 or newer is required.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
streamlit run app.py
```

## Running benchmarks

Run one trace:

```bash
python run_demo.py --scenario bursty --frames 1200 --budget-ms 16.67 --seed 11
```

Run the scenario and seed matrix:

```bash
python run_demo.py --suite --frames 1200 --seeds 5 --output outputs
```

Each policy receives the same workload trace and the same sampled latency noise. Written runs include the scenario, seed, frame count, budget, policy list, and profile type.

## Policies

`fixed:<action>` keeps one configuration active for the entire trace.

`heuristic` downgrades after repeated misses and upgrades after a stable window. It serves as the simple adaptive baseline.

`adaptive` estimates base frame load and per-action inference cost, selects the highest-quality action that fits its deadline margin, and limits switching with hold and upgrade rules.

`oracle` chooses with knowledge of realized same-frame costs. It is an offline upper bound rather than a policy that could run in production.

## Metrics

Output quality is counted only when the result arrives on time:

```text
effective_quality(frame) =
    delivered_quality(frame), if total_frame_ms <= budget_ms
    0,                        otherwise
```

The default utility function is:

```text
utility = mean_effective_quality
          - 1.2 * deadline_miss_rate
          - 0.00008 * switches_per_1000_frames
```

The weights are defined in `src/framebudget_ai/evaluation.py`.

## ONNX profiling

Install the inference dependency:

```bash
python -m pip install -e ".[inference]"
```

Recreate the SqueezeNet CPU profile:

```powershell
python profile_onnx.py `
  --config configs/squeezenet_cpu.json `
  --output profiles/squeezenet_cpu_measured.json `
  --provider CPUExecutionProvider
```

To profile another model, copy `configs/onnx_profile.example.json` and set the model path, concrete input shapes, device name, and quality source. A generated profile can be loaded from the command line or entered in the Streamlit sidebar:

```bash
python run_demo.py --profile profiles/my_device.json --scenario bursty
```

Model binaries are excluded from version control. `models/README.md` lists the source and checksum for the SqueezeNet file used by the included profile.

## Repository layout

```text
src/framebudget_ai/
|-- models.py       # Action definitions
|-- simulator.py    # Workload generation
|-- governor.py     # Scheduling policies and frame replay
|-- evaluation.py   # Metrics and experiment runners
`-- profiling.py    # ONNX Runtime profiling

app.py              # Streamlit dashboard
run_demo.py         # Benchmark CLI
profile_onnx.py     # ONNX profiling CLI
configs/            # Profiling configurations
profiles/           # Measured profile metadata
tests/              # Unit and behavior tests
docs/               # Design and evaluation notes
```

## Limitations

- The adaptive multi-action comparison uses modeled action profiles. The measured profile contains one model configuration.
- Renderer contention is simulated rather than produced by a running game engine.
- Queue pressure comes from the trace and does not react to policy decisions.
- The simulator assumes one active model and represents configuration changes with a fixed switch cost.
- The dashboard is an experiment viewer, not an Unreal or Unity integration.

Additional details are in [Architecture](docs/ARCHITECTURE.md) and [Benchmarking](docs/BENCHMARKING.md).
