from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from framebudget_ai.profiling import _sha256, load_profile


class ProfileTests(unittest.TestCase):
    def test_model_checksum_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            path.write_bytes(b"framebudget-ai")
            checksum = _sha256(path)
        self.assertEqual(checksum, "87e32e95b04fd178db8fcdb13424b59e02563304daf39fc1193287e5911f190b")

    def test_profile_type_must_be_explicit(self) -> None:
        payload = {
            "profile_type": "measured",
            "device": "test CPU",
            "runtime": "test runtime",
            "actions": [
                {
                    "name": "test_action",
                    "base_latency_ms": 2.5,
                    "accuracy": 0.8,
                    "memory_mb": 50.0,
                    "cadence": 1,
                    "resolution_scale": 1.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            profile = load_profile(path, require_measured=True)
        self.assertEqual(profile.profile_type, "measured")
        self.assertEqual(profile.actions[0].name, "test_action")

    def test_simulated_profile_cannot_masquerade_as_measured(self) -> None:
        payload = {"profile_type": "simulated", "actions": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_profile(path, require_measured=True)


if __name__ == "__main__":
    unittest.main()
