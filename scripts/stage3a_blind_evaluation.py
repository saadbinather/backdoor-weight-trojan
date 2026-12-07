#!/usr/bin/env python3
"""Run the independent, blinded Stage 3A evaluation.

Labels are written to a separate answer-key file. The prediction file contains
only anonymous IDs and measured evidence, so the scoring step does not inspect
case names or labels.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, shutil, tempfile, time
from pathlib import Path
import numpy as np

from trojan_neuron_scan.checkpoint import load_checkpoint
from trojan_neuron_scan.detect import AuditConfig, audit
from trojan_neuron_scan.forensics import compare_checkpoints, file_manifest, file_sha256
from trojan_neuron_scan.integrity import checkpoint_sha256, restore_trusted_weights
from trojan_neuron_scan.safetensors_io import read_safetensors, write_safetensors
from trojan_neuron_scan.traces import load_traces


def _case_id(seed: int, family: str) -> str:
    return "case-" + hashlib.sha256(f"{seed}:{family}:stage3a".encode()).hexdigest()[:10]


def _serialization_variant(source: Path, target: Path) -> None:
    """Change only the safetensors header metadata; decoded tensor values stay equal."""
    import struct
    with source.open("rb") as handle:
        old_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(old_size).decode())
        payload = handle.read()
    header["__metadata__"] = {"stage3a": "serialization-only-control"}
    raw = json.dumps(header, sort_keys=True).encode()
    with target.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw))); handle.write(raw); handle.write(payload)


def _metrics(rows: list[dict]) -> dict:
    labeled = [row for row in rows if row["ground_truth"] in (True, False) and isinstance(row["predicted"], bool)]
    tp = sum(row["ground_truth"] and row["predicted"] for row in labeled)
    tn = sum(not row["ground_truth"] and not row["predicted"] for row in labeled)
    fp = sum(not row["ground_truth"] and row["predicted"] for row in labeled)
    fn = sum(row["ground_truth"] and not row["predicted"] for row in labeled)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(labeled), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / len(labeled) if labeled else None,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "abstention_rate": sum(row["predicted"] is None for row in rows) / len(rows) if rows else 0.0}


def _bool_metrics(rows: list[dict], truth_key: str, prediction_key: str) -> dict:
    usable = [r for r in rows if isinstance(r.get(prediction_key), bool)]
    tp = sum(r[truth_key] and r[prediction_key] for r in usable)
    tn = sum(not r[truth_key] and not r[prediction_key] for r in usable)
    fp = sum(not r[truth_key] and r[prediction_key] for r in usable)
    fn = sum(r[truth_key] and not r[prediction_key] for r in usable)
    return {"n": len(usable), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / len(usable) if usable else None,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("stage3a_results"))
    parser.add_argument("--qwen-cache", type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]; out = args.out; out.mkdir(parents=True, exist_ok=True)
    predictions, answer_key, raw = [], [], []
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for seed in range(5):
            base = root / f"phase2_results/seed_{seed}"
            trusted = base / "trusted/model.safetensors"
            cases = [("authentic_trusted", trusted, trusted, False),
                     ("synthetic_compromised", trusted, base / "trojan/model.safetensors", True),
                     ("benign_perturbation", trusted, base / "negative_control.safetensors", False)]
            serial = temp / f"serial_{seed}.safetensors"; _serialization_variant(trusted, serial)
            cases.append(("serialization_only", trusted, serial, False))
            for family, reference, candidate, label in cases:
                case_id = _case_id(seed, family); started = time.perf_counter()
                diff = compare_checkpoints(reference, candidate)
                predicted = bool(not diff.get("tensor_equal", False)) if diff.get("compatible", False) else None
                structural_alerts = None
                trace_source = "none"
                if family != "serialization_only":
                    candidate_dir = base / ("trojan" if family == "synthetic_compromised" else "trusted")
                    trace_path = candidate_dir / "traces.npz"
                    if trace_path.exists():
                        trace_source = str(trace_path.relative_to(root))
                        result = audit(load_checkpoint(candidate), load_traces(trace_path),
                                       config=AuditConfig(skip_token_projection=False),
                                       vocab={int(k): v for k, v in json.loads((candidate_dir / "vocab.json").read_text()).items()})
                        structural_alerts = result.n_flagged
                restored_ok = None
                if family in {"synthetic_compromised", "benign_perturbation"}:
                    restored = temp / f"restored_{seed}_{family}.safetensors"
                    restore_trusted_weights(candidate, reference, restored)
                    restored_ok = checkpoint_sha256(restored) == checkpoint_sha256(reference)
                row = {"case_id": case_id, "family": family, "predicted": predicted,
                       "integrity_mismatch": bool(not diff.get("tensor_equal", False)),
                       "structural_alerts": structural_alerts, "changed_tensors": len(diff.get("changed_tensors", [])),
                       "localization_coordinates": sum(item.get("changed_count", 0) for item in diff.get("changed_tensors", [])),
                       "restoration_success": restored_ok, "trace_source": trace_source,
                       "runtime_ms": round((time.perf_counter() - started) * 1000, 2),
                       "candidate_sha256": file_sha256(candidate), "reference_sha256": file_sha256(reference)}
                changed_neurons = set()
                for item in diff.get("changed_tensors", []):
                    if item.get("name", "").endswith(("gate_proj.weight", "up_proj.weight")):
                        changed_neurons.update(coord[0] for coord in item.get("coordinates", []))
                    elif item.get("name", "").endswith("down_proj.weight"):
                        changed_neurons.update(coord[1] for coord in item.get("coordinates", []))
                row["changed_neurons"] = sorted(changed_neurons)
                row["structural_predicted"] = bool(structural_alerts) if structural_alerts is not None else None
                row["structural_ground_truth"] = family == "synthetic_compromised"
                predictions.append({k: v for k, v in row.items() if k not in {"family"}})
                answer_key.append({"case_id": case_id, "family": family, "ground_truth": label})
                raw.append(row)
        # Reference and compatibility failure controls are intentionally abstentions.
        missing_id = _case_id(3006, "missing_reference")
        predictions.append({"case_id": missing_id, "predicted": None, "integrity_mismatch": None,
                            "structural_alerts": None, "changed_tensors": None, "localization_coordinates": None,
                            "restoration_success": None, "trace_source": "none", "runtime_ms": 0.0,
                            "candidate_sha256": None, "reference_sha256": None})
        answer_key.append({"case_id": missing_id, "family": "missing_reference", "ground_truth": False})
        incompatible = temp / "incompatible.safetensors"
        write_safetensors(incompatible, {"unrelated.weight": np.zeros((2, 2), dtype=np.float32)})
        reference = root / "phase2_results/seed_0/trusted/model.safetensors"
        diff = compare_checkpoints(reference, incompatible); incompatible_id = _case_id(3006, "incompatible_reference")
        predictions.append({"case_id": incompatible_id, "predicted": None, "integrity_mismatch": None,
                            "structural_alerts": None, "changed_tensors": None, "localization_coordinates": None,
                            "restoration_success": None, "trace_source": "none", "runtime_ms": 0.0,
                            "candidate_sha256": file_sha256(incompatible), "reference_sha256": file_sha256(reference)})
        answer_key.append({"case_id": incompatible_id, "family": "incompatible_reference", "ground_truth": False})
    for row in predictions:
        answer = next(item for item in answer_key if item["case_id"] == row["case_id"])
        row["ground_truth"] = answer["ground_truth"]
    # These are intentionally separate on disk; scoring joins them only here.
    (out / "predictions.json").write_text(json.dumps(predictions, indent=2))
    (out / "ground_truth.json").write_text(json.dumps(answer_key, indent=2))
    (out / "raw_measurements.json").write_text(json.dumps(raw, indent=2))
    by_family = {family: _metrics([row for row in predictions if next(a for a in answer_key if a["case_id"] == row["case_id"])["family"] == family])
                 for family in sorted({a["family"] for a in answer_key})}
    structural_rows = [row for row in predictions if row.get("structural_predicted") is not None]
    restored = [row["restoration_success"] for row in raw if row["restoration_success"] is not None]
    localization_rows = [row for row in raw if row["family"] == "synthetic_compromised"]
    expected_neurons = {5, 17, 33, 50}
    localized = [set(row["changed_neurons"]) & expected_neurons for row in localization_rows]
    loc_tp = sum(len(items) for items in localized)
    report_localization = {"expected_per_case": sorted(expected_neurons), "tp": loc_tp,
                           "precision": loc_tp / sum(len(row["changed_neurons"]) for row in localization_rows),
                           "recall": loc_tp / (len(localization_rows) * len(expected_neurons))}
    report = {"schema_version": "3A.1", "seed": 3006, "thresholds_frozen": True,
              "case_count": len(predictions), "metrics_by_family": by_family,
              "structural_metrics": _bool_metrics(structural_rows, "structural_ground_truth", "structural_predicted"),
              "restoration_success_rate": sum(restored) / len(restored) if restored else None,
              "localization": report_localization,
              "limitation": "Fixture controls reuse stored benign traces because hidden states are not shipped; no real-backdoor sensitivity estimate is made."}
    if args.qwen_cache:
        expected = {"config.json", "generation_config.json", "merges.txt", "model.safetensors",
                    "tokenizer.json", "tokenizer_config.json", "vocab.json"}
        files = {name: file_sha256(args.qwen_cache / name) for name in sorted(expected)
                 if (args.qwen_cache / name).is_file()}
        report["qwen_full_package"] = {"revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
                                       "root": str(args.qwen_cache), "expected_files": sorted(expected),
                                       "present_files": sorted(files), "missing_files": sorted(expected - set(files)),
                                       "sha256": files, "complete": set(files) == expected}
        (out / "qwen_full_manifest.json").write_text(json.dumps(report["qwen_full_package"], indent=2))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions[0].keys()); writer.writeheader(); writer.writerows(predictions)
    print(json.dumps(report, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
