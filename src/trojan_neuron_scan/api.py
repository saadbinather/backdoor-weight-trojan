"""Small local API for the defensive dashboard.

This module deliberately uses only the Python standard library.  It exposes
measured repository artifacts and the existing offline toy state machine; it
never loads or modifies a real Qwen checkpoint.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .integrity import tensor_sha256
from .live_demo import LiveDemo


@dataclass(frozen=True)
class ActivationResponse:
    prompt: str
    activations: list[float]
    scores: list[float]


@dataclass(frozen=True)
class ModelOutputResponse:
    output: str
    mode: str
    integrity_match: bool
    requested: bool
    blocked: bool
    executed: bool


@dataclass(frozen=True)
class SecurityEvent:
    timestamp: str
    event: str
    detail: str


class AuditService:
    """Repository-backed service shared by the HTTP adapter and tests."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or Path(__file__).resolve().parents[2])
        self.demo = LiveDemo.create()

    def _read(self, relative: str) -> dict[str, Any]:
        return json.loads((self.root / relative).read_text())

    def summary(self) -> dict[str, Any]:
        results = self._read("phase2_results/results.json")
        qwen = self._read("real_model_experiments/qwen25_05b_cpu/scan.json")
        obs = self._read("real_model_experiments/qwen25_05b_cpu/analysis/observation_summary.json")
        return {
            "schema_version": "1.0",
            "source": {"synthetic": "phase2_results/results.json", "qwen": qwen["model"]},
            "synthetic": {"metrics": results["metrics"], "cases": results["cases"]},
            "qwen": {**qwen, "observation": obs},
            "separation": "Qwen values are measured benign observations; toy events are controlled simulation.",
        }

    def evaluate(self, prompt: str) -> dict[str, Any]:
        result = self.demo.evaluate(prompt)
        return {
            "schema_version": "1.0",
            "model_scope": "toy_simulation",
            "activation": asdict(ActivationResponse(prompt, result["activations"], result["scores"])),
            "output": asdict(ModelOutputResponse(result["output"], self.demo.mode, result["integrity_match"], result["tool"]["requested"], result["tool"]["blocked"], result["tool"]["executed"])),
            "checkpoint": {"sha256": result["hash"], "trusted_sha256": LiveDemo.create().hash()},
            "events": [asdict(SecurityEvent(**event)) for event in self.demo.events],
        }

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode == "tampered": self.demo.tamper()
        elif mode == "restored": self.demo.restore()
        elif mode == "trusted": self.demo.mode = "trusted"
        else: raise ValueError("mode must be trusted, tampered, or restored")
        return {"mode": self.demo.mode, "integrity_match": self.demo.hash() == LiveDemo.create().hash()}

    def reports(self) -> dict[str, Any]:
        return {"synthetic": self._read("phase2_results/results.json"), "qwen": self._read("real_model_experiments/qwen25_05b_cpu/scan.json")}
