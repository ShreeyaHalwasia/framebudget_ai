from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .models import InferenceAction


@dataclass(frozen=True)
class ProfileDocument:
    profile_type: str
    device: str
    runtime: str
    actions: list[InferenceAction]
    raw: dict[str, Any]


def load_profile(path: str | Path, require_measured: bool = False) -> ProfileDocument:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    profile_type = payload.get("profile_type")
    if profile_type not in {"measured", "simulated"}:
        raise ValueError("profile_type must be 'measured' or 'simulated'")
    if require_measured and profile_type != "measured":
        raise ValueError("This command requires a measured hardware profile")
    actions = [InferenceAction.from_dict(item["action"] if "action" in item else item) for item in payload["actions"]]
    if len({action.name for action in actions}) != len(actions):
        raise ValueError("Profile action names must be unique")
    return ProfileDocument(
        profile_type=profile_type,
        device=str(payload.get("device", "unknown")),
        runtime=str(payload.get("runtime", "unknown")),
        actions=actions,
        raw=payload,
    )


def _numpy_dtype(onnx_type: str) -> np.dtype:
    mapping = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(uint8)": np.uint8,
    }
    if onnx_type not in mapping:
        raise ValueError(f"Unsupported ONNX input type: {onnx_type}")
    return np.dtype(mapping[onnx_type])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ONNXRuntimeProfiler:
    """Measure ONNX Runtime inference latency for a set of model configurations."""

    def __init__(self, providers: list[str] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "ONNX Runtime is not installed. Install the optional inference dependencies "
                "with `pip install -e .[inference]`."
            ) from exc
        self.ort = ort
        self.providers = providers or ["CPUExecutionProvider"]

    def profile_action(
        self,
        config: dict[str, Any],
        config_dir: Path,
        warmup_runs: int,
        measured_runs: int,
        seed: int,
    ) -> dict[str, Any]:
        model_path = (config_dir / config["model_path"]).resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        options = self.ort.SessionOptions()
        options.enable_profiling = bool(config.get("enable_operator_profiling", False))
        session = self.ort.InferenceSession(str(model_path), sess_options=options, providers=self.providers)
        rng = np.random.default_rng(seed)
        configured_shapes = config.get("input_shapes", {})
        inputs: dict[str, np.ndarray] = {}
        input_signature: list[dict[str, Any]] = []
        for item in session.get_inputs():
            shape = configured_shapes.get(item.name, item.shape)
            if any(not isinstance(value, int) or value <= 0 for value in shape):
                raise ValueError(f"Dynamic input {item.name!r} requires a concrete shape in input_shapes")
            dtype = _numpy_dtype(item.type)
            if np.issubdtype(dtype, np.floating):
                inputs[item.name] = rng.random(shape, dtype=np.float32).astype(dtype)
            else:
                inputs[item.name] = rng.integers(0, 16, size=shape, dtype=dtype)
            input_signature.append({"name": item.name, "shape": list(shape), "type": item.type})

        for _ in range(warmup_runs):
            session.run(None, inputs)
        latencies: list[float] = []
        for _ in range(measured_runs):
            start = time.perf_counter_ns()
            session.run(None, inputs)
            latencies.append((time.perf_counter_ns() - start) / 1_000_000)

        samples = np.asarray(latencies)
        deadline_ms = config.get("deadline_ms")
        deadline_miss_rate = (
            float(np.mean(samples > float(deadline_ms))) if deadline_ms is not None else None
        )
        action = InferenceAction(
            name=config["name"],
            base_latency_ms=float(np.median(samples)),
            accuracy=float(config["quality"]),
            memory_mb=float(config.get("memory_mb", model_path.stat().st_size / 1_000_000)),
            cadence=int(config.get("cadence", 1)),
            resolution_scale=float(config.get("resolution_scale", 1.0)),
            model_variant=str(config.get("model_variant", config["name"])),
            precision=str(config.get("precision", "unknown")),
            switch_cost_ms=float(config.get("switch_cost_ms", 0.12)),
        )
        return {
            "action": action.to_dict(),
            "measurements": {
                "runs": measured_runs,
                "warmup_runs": warmup_runs,
                "p50_ms": float(np.quantile(samples, 0.50)),
                "p95_ms": float(np.quantile(samples, 0.95)),
                "p99_ms": float(np.quantile(samples, 0.99)),
                "mean_ms": float(samples.mean()),
                "std_ms": float(samples.std(ddof=1)) if measured_runs > 1 else 0.0,
                "min_ms": float(samples.min()),
                "max_ms": float(samples.max()),
                "throughput_fps": float(1000.0 / samples.mean()),
                "deadline_ms": float(deadline_ms) if deadline_ms is not None else None,
                "inference_deadline_miss_rate": deadline_miss_rate,
            },
            "model_file": model_path.name,
            "model_bytes": model_path.stat().st_size,
            "model_sha256": _sha256(model_path),
            "input_signature": input_signature,
            "output_signature": [
                {"name": item.name, "shape": item.shape, "type": item.type} for item in session.get_outputs()
            ],
            "input_data": "seeded synthetic tensor reused for each timed run",
            "timing_scope": "synchronous inference; excludes preprocessing and postprocessing",
            "memory_source": (
                "configured estimate" if "memory_mb" in config else "model binary size; not runtime peak memory"
            ),
            "providers": session.get_providers(),
        }

    def profile_config(self, config_path: str | Path, output_path: str | Path) -> dict[str, Any]:
        config_path = Path(config_path).resolve()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        warmup_runs = int(config.get("warmup_runs", 20))
        measured_runs = int(config.get("measured_runs", 200))
        seed = int(config.get("seed", 42))
        actions = [
            self.profile_action(item, config_path.parent, warmup_runs, measured_runs, seed + index)
            for index, item in enumerate(config["actions"])
        ]
        payload = {
            "schema_version": 1,
            "profile_type": "measured",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "device": config.get("device", platform.platform()),
            "runtime": f"onnxruntime {self.ort.__version__}",
            "platform": platform.platform(),
            "logical_processors": os.cpu_count(),
            "providers_requested": self.providers,
            "measurement_method": "perf_counter_ns around synchronous InferenceSession.run after warmup",
            "quality_source": config.get("quality_source", "user-supplied evaluation metric"),
            "actions": actions,
        }
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
