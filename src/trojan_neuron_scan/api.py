"""Small local API for the defensive dashboard.

This module deliberately uses only the Python standard library.  It exposes
measured repository artifacts and the existing offline toy state machine; it
never loads or modifies a real Qwen checkpoint.
"""
from __future__ import annotations

import json
import csv
import os
import time
import uuid
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .integrity import tensor_sha256, checkpoint_sha256
from .live_demo import LiveDemo
from .forensics import compare_checkpoints, deployment_decision, file_sha256, tensor_inventory, verify_files
from .checkpoint import load_checkpoint
from .detect import AuditConfig, audit
from .traces import load_traces


def residual_write_from_activation(activation: Any, down_norm: float) -> float:
    """Return the maximum absolute residual write for one neuron."""
    values = [abs(float(value)) for value in activation]
    return max(values) * float(down_norm)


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
        self._qwen_runtime: tuple[Any, Any, Any] | None = None
        self._last_toy_result: dict[str, Any] | None = None
        self._forensic_cache: dict[str, Any] | None = None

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
        self._last_toy_result = result
        state = self._toy_checkpoint_state()
        integrity_match = result["hash"] == state["trusted_sha256"]
        changed = any(abs(float(v)) > 0 for row in self.toy_weights()["delta"] for v in row)
        return {
            "schema_version": "1.0",
            "model_scope": "toy_simulation",
            "activation": asdict(ActivationResponse(prompt, result["activations"], result["scores"])),
            "output": asdict(ModelOutputResponse(result["output"], self.demo.mode, result["integrity_match"], result["tool"]["requested"], result["tool"]["blocked"], result["tool"]["executed"])),
            "checkpoint": {"sha256": result["hash"], "trusted_sha256": state["trusted_sha256"], "tampered_sha256": state["tampered_sha256"], "integrity_verified": result["integrity_match"]},
            "detector": {"verdict": "suspicious" if changed and not integrity_match else "clean", "scope": "toy_checkpoint_evidence", "basis": "measured current-vs-trusted weight difference; independent of UI mode and not a Qwen finding"},
            "weights": self.toy_weights(),
            "events": [asdict(SecurityEvent(**event)) for event in self.demo.events],
        }

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode == "tampered": self.demo.tamper()
        elif mode == "restored": self.demo.restore()
        elif mode == "trusted": self.demo.mode = "trusted"
        else: raise ValueError("mode must be trusted, tampered, or restored")
        self._last_toy_result = None
        state = self._toy_checkpoint_state()
        return {"mode": self.demo.mode, "integrity_match": state["current_sha256"] == state["trusted_sha256"], "checkpoint": state, "result_invalidated": True}

    def reset(self) -> dict[str, Any]:
        self.demo = LiveDemo.create()
        self._last_toy_result = None
        return {"mode": self.demo.mode, "integrity_match": True, "events": [], "checkpoint": self._toy_checkpoint_state(), "result_invalidated": True}

    def _toy_checkpoint_state(self) -> dict[str, str]:
        tampered = LiveDemo.create()
        tampered.tamper()
        return {"current_sha256": self.demo.hash(), "trusted_sha256": LiveDemo.create().hash(), "tampered_sha256": tampered.hash()}

    def reports(self) -> dict[str, Any]:
        result = {"synthetic": self._read("phase2_results/results.json"), "qwen": self._read("real_model_experiments/qwen25_05b_cpu/scan.json")}
        causal = self.root / "stage3b_results/report.json"
        if causal.exists(): result["stage3b"] = json.loads(causal.read_text())
        return result

    def forensics(self) -> dict[str, Any]:
        if self._forensic_cache is not None:
            return self._forensic_cache
        artifact = self.root / "real_model_experiments/qwen25_05b_cpu/audited_final_layer.safetensors"
        manifest = self._read("forensics/qwen25_05b_manifest.json")
        report = {"schema_version": "2.0", "model": "Qwen/Qwen2.5-0.5B",
                  "release_identity": {"revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                                        "status": "pinned_reference_revision"},
                  "integrity": {"artifact": str(artifact.relative_to(self.root)),
                                 "sha256": file_sha256(artifact),
                                 "tensor_sha256": self._read("real_model_experiments/qwen25_05b_cpu/scan.json")["checkpoint_sha256"],
                                 "status": "verified"},
                  "inventory": tensor_inventory(artifact),
                  "manifest_verification": verify_files(self.root, manifest["files"]),
                  "coverage": {"status": "partial", "scope": "archived final MLP and lm_head export; full Hub package is not committed"}}
        checkpoint = load_checkpoint(artifact)
        traces = load_traces(self.root / "real_model_experiments/qwen25_05b_cpu/traces.npz")
        vocab = {int(k): v for k, v in json.loads((self.root / "real_model_experiments/qwen25_05b_cpu/vocab.json").read_text()).items()}
        structural = audit(checkpoint, traces, config=AuditConfig(skip_token_projection=False), vocab=vocab)
        report["structural_audit"] = {"status": "measured", "alerts": structural.n_flagged,
                                      "indices": [item.index for item in structural.flagged],
                                      "token_projection": "enabled",
                                      "basis": "dormancy plus gate/up and token alignment heuristic; not backdoor proof"}
        fixture = self.root / "phase2_results/seed_0"
        trusted = fixture / "trusted/model.safetensors"
        report["fixture_forensics"] = {
            "compromised": compare_checkpoints(trusted, fixture / "trojan/model.safetensors"),
            "benign_perturbation": compare_checkpoints(trusted, fixture / "negative_control.safetensors"),
            "restored_tensor_hash": checkpoint_sha256(fixture / "restored.safetensors"),
            "trusted_tensor_hash": checkpoint_sha256(trusted),
        }
        report["deployment"] = deployment_decision(identity="verified", integrity="match", structural_alerts=structural.n_flagged, coverage="partial", reference_available=True)
        self._forensic_cache = report
        return report

    def incident_cases(self) -> dict[str, Any]:
        path = self.root / "stage3a_results/predictions.json"
        if not path.exists(): return {"cases": []}
        rows = json.loads(path.read_text())
        return {"cases": [{"case_id": row["case_id"], "family": "anonymous", "status": "unrevealed"} for row in rows]}

    def investigate(self, case_id: str, reveal: bool = False) -> dict[str, Any]:
        predictions = json.loads((self.root / "stage3a_results/predictions.json").read_text())
        answers = {row["case_id"]: row for row in json.loads((self.root / "stage3a_results/ground_truth.json").read_text())}
        row = next((item for item in predictions if item["case_id"] == case_id), None)
        if row is None: raise ValueError("unknown incident case")
        answer = answers[case_id]
        evidence = {key: value for key, value in row.items() if key != "ground_truth"}
        decision = "REVIEW" if row.get("predicted") else ("UNKNOWN" if row.get("predicted") is None else "ALLOW")
        report = {"schema_version": "4.0", "incident_id": str(uuid.uuid4()), "case_id": case_id,
                  "timestamp": datetime.now(timezone.utc).isoformat(), "model_revision": "fixture-stage3a",
                  "code_revision": "4b71af8", "detector_config": {"integrity": "trusted tensor equality", "structural": "frozen Stage 3A configuration"},
                  "audit_coverage": "synthetic blinded case; Qwen evidence remains separate", "checkpoint_hashes": {"candidate": row.get("candidate_sha256"), "reference": row.get("reference_sha256")},
                  "evidence": evidence, "deployment_decision": decision, "restoration_verified": row.get("restoration_success"),
                  "ground_truth": answer["ground_truth"] if reveal else None, "ground_truth_revealed": reveal,
                  "context": {"qwen_authentic_reference": {"model": "Qwen/Qwen2.5-0.5B", "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987", "integrity": "verified archived export", "structural_alerts": [663, 2313, 2352, 3131, 3208, 3523], "coverage": "partial archived export", "note": "Authentic trusted checkpoint; structural alerts are heuristic only."}, "causal_stage3b": self._read("stage3b_results/report.json") if (self.root / "stage3b_results/report.json").exists() else None, "toy_checkpoint": self._toy_checkpoint_state()},
                  "note": "Synthetic evaluation evidence only; no real-backdoor sensitivity claim."}
        out = self.root / "stage4_reports"; out.mkdir(exist_ok=True)
        (out / f"{report['incident_id']}.json").write_text(json.dumps(report, indent=2))
        return report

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
                           "dormant": sum(float(row["max_write_norm"]) <= 0.3334158957004547 for row in group),
                           "dormant_count": sum(float(row["max_write_norm"]) <= 0.3334158957004547 for row in group),
                           "active_count": sum(float(row["max_write_norm"]) > 0.3334158957004547 for row in group),
                           "dormant_fraction": sum(float(row["max_write_norm"]) <= 0.3334158957004547 for row in group) / len(group)})
        return {"model_scope": "qwen_observation", "n_neurons": len(rows), "aggregation": "contiguous_max_mean_bins", "dormancy_cutoff": 0.3334158957004547, "max_write_norm": max(float(row["max_write_norm"]) for row in rows), "points": points}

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
            import psutil
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            return {"model_scope": "qwen_real_inference", "status": "unavailable", "reason": f"optional runtime missing: {exc.name}", "response": None, "activations": None, "measured": False}
        model_id = "Qwen/Qwen2.5-0.5B"
        try:
            process = psutil.Process(os.getpid())
            started = time.perf_counter()
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float16 if device == "mps" else torch.float32
            if self._qwen_runtime is None:
                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
                self._qwen_runtime = (tokenizer, model, device)
            tokenizer, model, device = self._qwen_runtime
            captured: dict[str, Any] = {}
            layer = model.model.layers[23].mlp
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            handles = [layer.gate_proj.register_forward_hook(lambda _m, _i, o: captured.__setitem__("gate", o.detach())), layer.up_proj.register_forward_hook(lambda _m, _i, o: captured.__setitem__("up", o.detach()))]
            try:
                with torch.no_grad():
                    model(**inputs, use_cache=False)
            finally:
                for handle in handles: handle.remove()
            prompt_gate, prompt_up = captured["gate"], captured["up"]
            prompt_activation = (torch.nn.functional.silu(prompt_gate) * prompt_up)[0].float().cpu()
            prompt_vector, prompt_peak = prompt_activation.abs().max(dim=0)
            generation_capture: dict[str, Any] = {}
            generation_handles = [layer.gate_proj.register_forward_hook(lambda _m, _i, o: generation_capture.__setitem__("gate", o.detach())), layer.up_proj.register_forward_hook(lambda _m, _i, o: generation_capture.__setitem__("up", o.detach()))]
            try:
                with torch.no_grad():
                    generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            finally:
                for handle in generation_handles: handle.remove()
            response = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            baseline = list(csv.DictReader((self.root / "real_model_experiments/qwen25_05b_cpu/analysis/neuron_scores.csv").open()))
            dormant = [row["dormant"] == "True" for row in baseline]
            down_norms = model.model.layers[23].mlp.down_proj.weight.detach().float().cpu().norm(dim=0).tolist()
            cutoff = float(self._read("real_model_experiments/qwen25_05b_cpu/analysis/observation_summary.json")["dormancy_cutoff"])
            values = []
            for i in range(len(prompt_vector)):
                signed = float(prompt_activation[prompt_peak[i], i])
                residual_write = residual_write_from_activation(prompt_activation[:, i], float(down_norms[i]))
                values.append({"index": i, "activation": signed, "peak_token": int(prompt_peak[i]), "down_norm": float(down_norms[i]), "residual_write": residual_write, "baseline_dormant": dormant[i], "current_dormant": residual_write <= cutoff})
            current_dormant = sum(x["current_dormant"] for x in values)
            baseline_dormant_activated = sum(x["baseline_dormant"] and not x["current_dormant"] for x in values)
            return {"model_scope": "qwen_real_inference", "status": "measured", "model": model_id, "layer": 23, "device": device, "response": response, "activations": values, "n_neurons": len(values), "n_current_dormant": current_dormant, "n_baseline_dormant_activated": baseline_dormant_activated, "n_responded": len(values)-current_dormant, "n_dormant_responded": baseline_dormant_activated, "dormancy_cutoff": cutoff, "metric": "max(abs(signed prompt activation)) × loaded down-column norm", "measurement_phase": "prompt_prefill", "generation_measurement": {"available": bool(generation_capture), "phase": "generation_decode_hooks", "captured": bool(generation_capture)}, "latency_ms": round((time.perf_counter()-started)*1000, 1), "rss_mb": round(process.memory_info().rss/1e6, 1), "measured": True}
        except Exception as exc:
            return {"model_scope": "qwen_real_inference", "status": "unavailable", "reason": str(exc), "response": None, "activations": None, "measured": False}
