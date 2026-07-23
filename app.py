from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from framebudget_ai.evaluation import evaluate_suite, run_experiment
from framebudget_ai.models import ACTIONS, InferenceAction
from framebudget_ai.profiling import load_profile
from framebudget_ai.simulator import SCENARIOS


st.set_page_config(page_title="FrameBudgetAI", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
    .hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#111827,#172554); color:white; margin-bottom: 1rem;}
    .hero h1 {margin: 0; font-size: 2.35rem;}
    .hero p {margin: .45rem 0 0; color: #cbd5e1; font-size: 1.05rem;}
    .badge {display:inline-block; border:1px solid #475569; border-radius:999px; padding:.22rem .6rem; margin-top:.7rem; color:#bfdbfe; font-size:.82rem;}
    div[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0; padding:.8rem; border-radius:14px;}
    </style>
    <div class="hero">
      <h1>FrameBudgetAI</h1>
      <p>Evaluate inference policies under a fixed frame-time budget.</p>
      <span class="badge">Local benchmark | deterministic traces</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def policy_label(policy: str) -> str:
    labels = {
        "heuristic": "Threshold + hysteresis",
        "adaptive": "Adaptive governor",
        "oracle": "Offline oracle (upper bound)",
    }
    if policy.startswith("fixed:"):
        return f"Fixed: {policy.split(':', 1)[1]}"
    return labels.get(policy, policy.replace("_", " ").title())


def load_actions(profile_path: str) -> tuple[list[InferenceAction], dict]:
    if not profile_path.strip():
        return ACTIONS, {
            "profile_type": "synthetic",
            "device": "portable modeled profile",
            "runtime": "FrameBudgetAI simulator",
        }
    profile = load_profile(Path(profile_path).expanduser())
    return profile.actions, {
        "profile_type": profile.profile_type,
        "device": profile.device,
        "runtime": profile.runtime,
    }


def load_local_onnx_profile() -> dict | None:
    profile_path = ROOT / "profiles" / "squeezenet_cpu_measured.json"
    if not profile_path.exists():
        return None
    return load_profile(profile_path, require_measured=True).raw


with st.sidebar:
    st.header("Experiment")
    scenario = st.selectbox(
        "Workload trace",
        options=list(SCENARIOS),
        index=list(SCENARIOS).index("bursty"),
        format_func=lambda name: SCENARIOS[name].label,
    )
    frame_budget_ms = st.slider("Frame budget", 10.0, 33.0, 16.67, 0.1, format="%.2f ms")
    num_frames = st.slider("Frames", 300, 5000, 1200, 100)
    seed = st.number_input("Deterministic seed", min_value=0, max_value=1_000_000, value=11, step=1)
    profile_path = st.text_input("Hardware profile JSON (optional)", placeholder="profiles/measured_profile.json")

    try:
        actions, profile_meta = load_actions(profile_path)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    fixed_policies = [f"fixed:{action.name}" for action in actions]
    policy_options = fixed_policies + ["heuristic", "adaptive", "oracle"]
    fastest = min(actions, key=lambda action: action.average_inference_cost_ms)
    highest = max(actions, key=lambda action: action.accuracy)
    defaults = [f"fixed:{highest.name}", f"fixed:{fastest.name}", "heuristic", "adaptive", "oracle"]
    selected_policies = st.multiselect(
        "Controllers",
        policy_options,
        default=[policy for policy in defaults if policy in policy_options],
        format_func=policy_label,
    )
    run_clicked = st.button("Run controlled benchmark", type="primary", width="stretch")
    st.caption(f"Profile: **{profile_meta['profile_type']}** | {profile_meta['device']}")


experiment_key = (scenario, frame_budget_ms, num_frames, int(seed), tuple(selected_policies), profile_path)
if run_clicked or "experiment" not in st.session_state or st.session_state.get("experiment_key") != experiment_key:
    if not selected_policies:
        st.warning("Select at least one controller.")
        st.stop()
    with st.spinner("Running benchmark..."):
        summary, combined = run_experiment(
            num_frames=num_frames,
            frame_budget_ms=frame_budget_ms,
            scenario=scenario,
            seed=int(seed),
            policies=tuple(selected_policies),
            actions=actions,
        )
    st.session_state["experiment"] = (summary, combined, profile_meta)
    st.session_state["experiment_key"] = experiment_key

summary, combined, profile_meta = st.session_state["experiment"]
summary = summary.copy()
summary["policy_label"] = summary["policy"].map(policy_label)
combined = combined.copy()
combined["policy_label"] = combined["policy"].map(policy_label)

adaptive_rows = summary.loc[summary.policy == "adaptive"]
reference_policy = "heuristic" if "heuristic" in summary.policy.values else summary.iloc[0].policy
reference = summary.loc[summary.policy == reference_policy].iloc[0]
focus = adaptive_rows.iloc[0] if not adaptive_rows.empty else summary.iloc[0]

onnx_profile_data = load_local_onnx_profile()
if onnx_profile_data:
    measured_action = onnx_profile_data["actions"][0]
    measurements = measured_action["measurements"]
    with st.expander("Local ONNX benchmark", expanded=True):
        st.caption(
            "SqueezeNet 1.0 forward-pass timings measured on this CPU. "
            "The policy comparison below uses the simulator."
        )
        profile_columns = st.columns(5)
        profile_columns[0].metric("Model", measured_action["action"]["model_variant"])
        profile_columns[1].metric("p50 inference", f"{measurements['p50_ms']:.2f} ms")
        profile_columns[2].metric("p95 inference", f"{measurements['p95_ms']:.2f} ms")
        profile_columns[3].metric("p99 inference", f"{measurements['p99_ms']:.2f} ms")
        profile_columns[4].metric(
            "Inference-only misses",
            f"{measurements['inference_deadline_miss_rate']:.1%}",
            f"at {measurements['deadline_ms']:.2f} ms",
            delta_color="inverse",
        )
        st.write(
            f"ONNX Runtime CPU | {measurements['runs']} measured runs after "
            f"{measurements['warmup_runs']} warm-ups | SHA-256 "
            f"`{measured_action['model_sha256'][:16]}...`"
        )
        st.info(
            "Timing includes synchronous model inference only. Preprocessing and postprocessing are excluded. "
            "The 56.85% ImageNet top-1 value comes from the ONNX Model Zoo model card."
        )

metric_columns = st.columns(4)
metric_columns[0].metric(
    "Deadline misses",
    f"{focus.deadline_miss_rate:.2%}",
    f"{(focus.deadline_miss_rate-reference.deadline_miss_rate)*100:+.2f} pp vs {policy_label(reference_policy)}",
    delta_color="inverse",
)
metric_columns[1].metric("p99 frame time", f"{focus.p99_frame_ms:.2f} ms", f"Budget {frame_budget_ms:.2f} ms")
metric_columns[2].metric(
    "On-time effective quality",
    f"{focus.mean_effective_quality:.3f}",
    f"{focus.mean_effective_quality-reference.mean_effective_quality:+.3f} vs reference",
)
metric_columns[3].metric("Configuration switches", f"{int(focus.switches)}", f"{focus.average_hold_frames:.1f} frame avg hold")

overview_tab, trace_tab, suite_tab, method_tab = st.tabs(
    ["Overview", "Trace and decisions", "Scenario suite", "Method"]
)

with overview_tab:
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Quality versus deadline misses")
        pareto = summary.copy()
        pareto["deadline_miss_percent"] = pareto["deadline_miss_rate"] * 100
        chart = (
            alt.Chart(pareto)
            .mark_circle(size=190, opacity=0.9)
            .encode(
                x=alt.X("deadline_miss_percent:Q", title="Deadline misses (%)"),
                y=alt.Y("mean_effective_quality:Q", title="On-time effective quality", scale=alt.Scale(zero=False)),
                color=alt.Color("policy_label:N", title="Controller"),
                tooltip=[
                    alt.Tooltip("policy_label:N", title="Controller"),
                    alt.Tooltip("deadline_miss_percent:Q", title="Misses (%)", format=".2f"),
                    alt.Tooltip("p99_frame_ms:Q", title="p99 (ms)", format=".2f"),
                    alt.Tooltip("mean_effective_quality:Q", title="Effective quality", format=".3f"),
                    alt.Tooltip("switches:Q", title="Switches"),
                ],
            )
            .properties(height=390)
        )
        st.altair_chart(chart, width="stretch")
    with right:
        st.subheader("Controller scorecard")
        display = summary[
            [
                "policy_label",
                "deadline_miss_rate",
                "p99_frame_ms",
                "mean_effective_quality",
                "max_consecutive_misses",
                "switches",
                "utility",
            ]
        ].rename(
            columns={
                "policy_label": "Controller",
                "deadline_miss_rate": "Miss rate",
                "p99_frame_ms": "p99 ms",
                "mean_effective_quality": "Effective quality",
                "max_consecutive_misses": "Worst miss streak",
                "switches": "Switches",
                "utility": "Utility",
            }
        )
        st.dataframe(
            display.style.format(
                {
                    "Miss rate": "{:.2%}",
                    "p99 ms": "{:.2f}",
                    "Effective quality": "{:.3f}",
                    "Utility": "{:.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.info(
            "Effective quality is modeled output quality counted only when the frame meets its deadline. "
            "The oracle is non-deployable and exists only as an upper bound."
        )

with trace_tab:
    trace_policies = st.multiselect(
        "Policies shown on the latency trace",
        summary.policy.tolist(),
        default=[policy for policy in ("heuristic", "adaptive") if policy in summary.policy.values] or [summary.iloc[0].policy],
        format_func=policy_label,
        key="trace_policies",
    )
    trace = combined.loc[combined.policy.isin(trace_policies)]
    latency_line = (
        alt.Chart(trace)
        .mark_line(opacity=0.82)
        .encode(
            x=alt.X("frame:Q", title="Frame"),
            y=alt.Y("total_frame_ms:Q", title="Total frame time (ms)"),
            color=alt.Color("policy_label:N", title="Controller"),
            tooltip=["frame:Q", "policy_label:N", alt.Tooltip("total_frame_ms:Q", format=".2f"), "action:N"],
        )
    )
    budget_rule = alt.Chart(pd.DataFrame({"budget": [frame_budget_ms]})).mark_rule(color="#ef4444", strokeDash=[6, 4]).encode(y="budget:Q")
    st.altair_chart((latency_line + budget_rule).properties(height=380), width="stretch")

    focus_policy = st.selectbox(
        "Inspect controller decisions",
        summary.policy.tolist(),
        index=summary.policy.tolist().index("adaptive") if "adaptive" in summary.policy.values else 0,
        format_func=policy_label,
    )
    focus_trace = combined.loc[combined.policy == focus_policy].copy()
    action_chart = (
        alt.Chart(focus_trace)
        .mark_tick(thickness=2, size=18)
        .encode(
            x=alt.X("frame:Q", title="Frame"),
            y=alt.Y("action:N", title="Active configuration"),
            color=alt.Color("action:N", legend=None),
            tooltip=["frame:Q", "action:N", "decision_reason:N", alt.Tooltip("predicted_total_ms:Q", format=".2f")],
        )
        .properties(height=250)
    )
    st.altair_chart(action_chart, width="stretch")
    switch_log = focus_trace.loc[
        focus_trace.switched,
        [
            "frame",
            "action",
            "decision_reason",
            "predicted_total_ms",
            "total_frame_ms",
            "deadline_missed",
            "delivered_quality",
        ],
    ]
    st.subheader("Switch audit log")
    if switch_log.empty:
        st.success("No configuration switches occurred in this trace.")
    else:
        st.dataframe(switch_log, width="stretch", hide_index=True)

with suite_tab:
    st.subheader("Scenario matrix")
    st.write("Run each controller with the same scenarios and seeds.")
    suite_scenarios = st.multiselect(
        "Scenarios",
        list(SCENARIOS),
        default=["stable", "bursty", "sustained_overload"],
        format_func=lambda name: SCENARIOS[name].label,
    )
    suite_seed_count = st.slider("Suite seeds", 1, 5, 2)
    suite_frames = st.slider("Frames per suite run", 300, 2000, 600, 100)
    suite_policies = tuple(
        policy for policy in (f"fixed:{highest.name}", f"fixed:{fastest.name}", "heuristic", "adaptive") if policy in policy_options
    )
    if st.button("Run local benchmark suite"):
        with st.spinner("Running scenario matrix..."):
            suite_runs, suite_aggregate = evaluate_suite(
                None,
                num_frames=suite_frames,
                frame_budget_ms=frame_budget_ms,
                scenarios=tuple(suite_scenarios),
                seeds=tuple(11 + 13 * index for index in range(suite_seed_count)),
                policies=suite_policies,
                actions=actions,
            )
        st.session_state["suite_results"] = (suite_runs, suite_aggregate)
    if "suite_results" in st.session_state:
        suite_runs, suite_aggregate = st.session_state["suite_results"]
        st.metric("Evaluated frame decisions", f"{len(suite_runs) * suite_frames:,}")
        st.dataframe(suite_aggregate, width="stretch", hide_index=True)

with method_tab:
    st.subheader("Controller inputs")
    st.markdown(
        """
        **Online controllers:** prior-frame timing history, rolling p95 base load, current queue depth,
        scene/motion proxies, thermal pressure, recent misses, output age, and time since the last switch.

        **Offline oracle:** realized same-frame base cost and realized action latency. It provides an upper bound
        for comparison and is not an online policy.

        **Cadence:** an action runs when the previous output reaches its configured age. Reused outputs lose quality
        as their age increases.

        **Stability:** minimum hold periods, separate upgrade headroom, miss-triggered downgrade, and a
        minimum-latency fallback limit unnecessary switching.
        """
    )
    st.subheader("Metric definitions")
    st.code(
        "effective_quality(frame) = delivered_quality(frame) if total_frame_ms <= budget_ms else 0\n"
        "utility = mean_effective_quality - 1.2 * miss_rate - 0.00008 * switches_per_1000",
        language="text",
    )
    st.warning(
        f"Current profile type: {profile_meta['profile_type']}. Synthetic profiles describe simulator behavior; "
        "hardware latency is reported only by measured profiles."
    )
