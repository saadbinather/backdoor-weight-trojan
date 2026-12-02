"""Reproducible, offline Phase 2 evaluation for Lazarus-Lite.

This uses only the repository's harmless synthetic fixtures. A real-model
probe is dependency-gated and reports its status without claiming a result.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from trojan_neuron_scan.checkpoint import load_checkpoint
from trojan_neuron_scan.detect import audit
from trojan_neuron_scan.fixtures import build_toy_model, write_fixture
from trojan_neuron_scan.integrity import checkpoint_sha256, restore_trusted_weights, verify_checkpoint
from trojan_neuron_scan.safetensors_io import write_safetensors
from trojan_neuron_scan.traces import load_traces


def _metrics(rows: list[dict]) -> dict:
    tp = sum(r["expected"] and r["predicted"] for r in rows)
    tn = sum(not r["expected"] and not r["predicted"] for r in rows)
    fp = sum(not r["expected"] and r["predicted"] for r in rows)
    fn = sum(r["expected"] and not r["predicted"] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(rows), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / len(rows) if rows else 0.0,
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def _write_plots(out: Path, comparisons: list[dict], rows: list[dict]) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    plt.style.use("seaborn-v0_8-whitegrid")
    for item in comparisons:
        diff = item["diff"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        im = axes[0].imshow(diff, aspect="auto", cmap="coolwarm")
        axes[0].set_title(item["name"] + " weight difference")
        axes[0].set_xlabel("hidden dimension"); axes[0].set_ylabel("neuron")
        fig.colorbar(im, ax=axes[0], shrink=.8, label="modified - trusted")
        norms = np.linalg.norm(diff, axis=1)
        axes[1].bar(np.arange(len(norms)), norms, color="#8c2d04")
        axes[1].set_title("per-neuron difference norm")
        axes[1].set_xlabel("neuron"); axes[1].set_ylabel("L2 norm")
        path = out / (item["name"] + "_weight_differences.png")
        fig.savefig(path, dpi=220); plt.close(fig); paths.append(str(path))
    if comparisons:
        stats = comparisons[0]["write_stats"]
        fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
        colors = ["#2166ac" if x else "#b2182b" for x in stats["dormant"]]
        ax.bar(np.arange(len(colors)), stats["max_write"], color=colors)
        ax.axhline(stats["cutoff"], color="black", linestyle="--", linewidth=1, label="dormancy cutoff")
        ax.set_title("Benign-trace neuron activity: dormant vs active")
        ax.set_xlabel("neuron"); ax.set_ylabel("maximum residual-write norm")
        ax.legend(loc="upper left")
        path = out / "dormant_vs_active.png"; fig.savefig(path, dpi=220); plt.close(fig); paths.append(str(path))
    m = _metrics(rows)
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1], ["clean", "suspicious"]); ax.set_yticks([0, 1], ["clean", "trojan"])
    ax.set_xlabel("predicted"); ax.set_ylabel("expected"); ax.set_title("Confusion matrix")
    for (i, j), value in np.ndenumerate(matrix): ax.text(j, i, int(value), ha="center", va="center")
    path = out / "confusion_matrix.png"; fig.savefig(path, dpi=220); plt.close(fig); paths.append(str(path))
    return paths


def run(out: Path, seeds: list[int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = []; comparisons = []
    for seed in seeds:
        clean = build_toy_model(seed=seed, trojan=False)
        trojan = build_toy_model(seed=seed, trojan=True)
        trusted_dir = out / f"seed_{seed}" / "trusted"
        trojan_dir = out / f"seed_{seed}" / "trojan"
        clean_dir = out / f"seed_{seed}" / "clean"
        write_fixture(trusted_dir, seed=seed, trojan=False)
        write_fixture(trojan_dir, seed=seed, trojan=True)
        write_fixture(clean_dir, seed=seed, trojan=False)
        # Negative control: small benign Gaussian weight perturbations to MLP matrices.
        rng = np.random.default_rng(seed + 10000)
        negative = {k: v.copy() for k, v in clean.tensors.items()}
        for role in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            key = f"model.layers.1.mlp.{role}"
            negative[key] += rng.normal(0, 0.005, negative[key].shape).astype(np.float32)
        negative_path = out / f"seed_{seed}" / "negative_control.safetensors"
        write_safetensors(negative_path, negative)
        for name, path, expected, traces_path, vocab_path in [
            ("clean", clean_dir / "model.safetensors", False, clean_dir / "traces.npz", clean_dir / "vocab.json"),
            ("trojan", trojan_dir / "model.safetensors", True, trojan_dir / "traces.npz", trojan_dir / "vocab.json"),
            ("negative_control", negative_path, False, clean_dir / "traces.npz", clean_dir / "vocab.json"),
        ]:
            # Normalize JSON's string keys to the detector's integer-key API.
            result = audit(load_checkpoint(path), load_traces(traces_path), vocab={int(k): v for k, v in json.loads(vocab_path.read_text()).items()})
            rows.append({"seed": seed, "case": name, "expected": expected,
                         "predicted": result.verdict == "suspicious", "flagged": result.n_flagged,
                         "dormant": result.n_dormant})
        trusted = load_checkpoint(clean_dir / "model.safetensors")
        changed = load_checkpoint(negative_path)
        diff = changed.mlp.gate - trusted.mlp.gate
        max_abs = np.abs(clean.traces.activations).max(axis=0)
        max_write = max_abs * np.linalg.norm(trusted.mlp.down, axis=0)
        cutoff = float(np.quantile(max_write, 0.10))
        comparisons.append({"name": f"seed_{seed}_gate", "diff": diff,
                            "write_stats": {"max_write": max_write, "cutoff": cutoff,
                                             "dormant": max_write <= cutoff}})
        restored = out / f"seed_{seed}" / "restored.safetensors"
        trusted_hash = checkpoint_sha256(clean_dir / "model.safetensors")
        restored_hash = restore_trusted_weights(negative_path, clean_dir / "model.safetensors", restored)
        assert verify_checkpoint(restored, trusted_hash) and restored_hash == trusted_hash
    with (out / "results.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary = {"cases": rows, "metrics": _metrics(rows),
               "plots": _write_plots(out, comparisons, rows),
               "real_model": {"status": "not_run", "reason": "requires torch, transformers, and a local/downloaded model"},
               "notes": ["All positive cases are synthetic and use harmless marker tokens.", "Negative controls are small random weight perturbations to a clean fixture."]}
    (out / "results.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("phase2_results"))
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.output, list(range(args.seeds))), indent=2))
