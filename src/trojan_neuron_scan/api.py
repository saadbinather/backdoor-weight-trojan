"""Small local API for the defensive dashboard.

This module deliberately uses only the Python standard library.  It exposes
measured repository artifacts and the existing offline toy state machine; it
never loads or modifies a real Qwen checkpoint.
"""
from __future__ import annotations

import json
import csv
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
        state = self._toy_checkpoint_state()
        return {
            "schema_version": "1.0",
            "model_scope": "toy_simulation",
            "activation": asdict(ActivationResponse(prompt, result["activations"], result["scores"])),
            "output": asdict(ModelOutputResponse(result["output"], self.demo.mode, result["integrity_match"], result["tool"]["requested"], result["tool"]["blocked"], result["tool"]["executed"])),
            "checkpoint": {"sha256": result["hash"], "trusted_sha256": state["trusted_sha256"], "tampered_sha256": state["tampered_sha256"], "integrity_verified": result["integrity_match"]},
            "detector": {"verdict": "suspicious" if self.demo.mode == "tampered" else "clean", "scope": "toy_simulation", "basis": "controlled output-weight difference; not a Qwen finding"},
            "weights": self.toy_weights(),
            "events": [asdict(SecurityEvent(**event)) for event in self.demo.events],
        }

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode == "tampered": self.demo.tamper()
        elif mode == "restored": self.demo.restore()
        elif mode == "trusted": self.demo.mode = "trusted"
        else: raise ValueError("mode must be trusted, tampered, or restored")
        return {"mode": self.demo.mode, "integrity_match": self.demo.hash() == LiveDemo.create().hash(), "checkpoint": self._toy_checkpoint_state()}

    def reset(self) -> dict[str, Any]:
        self.demo = LiveDemo.create()
        return {"mode": self.demo.mode, "integrity_match": True, "events": [], "checkpoint": self._toy_checkpoint_state()}

    def _toy_checkpoint_state(self) -> dict[str, str]:
        tampered = LiveDemo.create()
        tampered.tamper()
        return {"current_sha256": self.demo.hash(), "trusted_sha256": LiveDemo.create().hash(), "tampered_sha256": tampered.hash()}

    def reports(self) -> dict[str, Any]:
        return {"synthetic": self._read("phase2_results/results.json"), "qwen": self._read("real_model_experiments/qwen25_05b_cpu/scan.json")}

    def qwen_neurons(self, bins: int = 128) -> dict[str, Any]:
        """Return measured neuron scores, aggregated for lightweight rendering."""
        path = self.root / "real_model_experiments/qwen25_05b_cpu/analysis/neuron_scores.csv"
        rows = list(csv.DictReader(path.open()))
        bins = max(1, min(int(bins), len(rows)))
        size = (len(rows) + bins - 1) // bins
        points = []
        for start in range(0, len(rows), size):
            group = rows[start:start + size]
            values = [float(row["max_write_norm"]) for row in group]
            points.append({"start": start, "end": start + len(group) - 1,
                           "count": len(group), "max_write_norm": max(values),
                           "mean_write_norm": sum(values) / len(values),
                           "dormant": sum(float(row["max_write_norm"]) <= 0.3334158957004547 for row in group)})
        return {"model_scope": "qwen_observation", "n_neurons": len(rows), "aggregation": "contiguous_max_mean_bins", "points": points}

    def toy_weights(self) -> dict[str, Any]:
        trusted = self.demo.trusted
        tampered_demo = LiveDemo.create()
        tampered_demo.tamper()
        modified = tampered_demo._weights()
        def matrix(name: str) -> list[list[float]]: return modified[name].tolist()
        return {"model_scope": "toy_simulation", "parameter": "output", "trusted": trusted["output"].tolist(), "modified": matrix("output"), "delta": (modified["output"] - trusted["output"]).tolist(), "trusted_sha256": LiveDemo.create().hash(), "modified_sha256": tampered_demo.hash()}

    def qwen_infer(self, prompt: str) -> dict[str, Any]:
        """Run genuine local Qwen inference when the optional runtime exists.

        No fallback response is fabricated.  Missing runtime/model errors are
        returned as an explicit unavailable status for the UI.
        """
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            return {"model_scope": "qwen_real_inference", "status": "unavailable", "reason": f"optional runtime missing: {exc.name}", "response": None, "activations": None, "measured": False}
        model_id = "Qwen/Qwen2.5-0.5B"
        try:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float16 if device == "mps" else torch.float32
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            response = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            return {"model_scope": "qwen_real_inference", "status": "measured", "model": model_id, "device": device, "response": response, "activations": None, "measured": True, "activation_note": "Generation succeeded; prompt-specific layer activations require the trace-recording runtime."}
        except Exception as exc:
            return {"model_scope": "qwen_real_inference", "status": "unavailable", "reason": str(exc), "response": None, "activations": None, "measured": False}
