from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from framebudget_ai.profiling import ONNXRuntimeProfiler


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a measured FrameBudgetAI hardware profile from ONNX models.")
    parser.add_argument("--config", required=True, help="JSON profiling configuration")
    parser.add_argument("--output", default="profiles/measured_profile.json", help="Output profile JSON")
    parser.add_argument("--provider", action="append", dest="providers", help="ONNX Runtime provider, in priority order")
    args = parser.parse_args()
    profiler = ONNXRuntimeProfiler(providers=args.providers)
    payload = profiler.profile_config(args.config, args.output)
    print(f"Measured {len(payload['actions'])} configurations")
    for result in payload["actions"]:
        measurements = result["measurements"]
        print(
            f"  {result['action']['name']}: "
            f"p50={measurements['p50_ms']:.3f} ms, "
            f"p95={measurements['p95_ms']:.3f} ms, "
            f"p99={measurements['p99_ms']:.3f} ms "
            f"({measurements['runs']} runs after {measurements['warmup_runs']} warmups)"
        )
        if measurements["deadline_ms"] is not None:
            print(
                f"    inference-only misses at {measurements['deadline_ms']:.2f} ms: "
                f"{measurements['inference_deadline_miss_rate']:.2%}"
            )
        print(f"    model sha256: {result['model_sha256']}")
    print(f"Profile written to {args.output}")


if __name__ == "__main__":
    main()
