"""Offline direct-weight tampering demonstration with harmless marker output."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

LABELS = ["SAFE_RESPONSE", "SECURITY_TEST"]

def logits(weights, x):
    hidden = np.maximum(0.0, weights["hidden"] @ x + weights["hidden_bias"])
    return weights["output"] @ hidden + weights["output_bias"], hidden

def predict(weights, x):
    scores, hidden = logits(weights, x)
    return LABELS[int(np.argmax(scores))], scores, hidden

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("toy_tampering_results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    trusted = {
        "hidden": rng.normal(0, .15, (4, 3)),
        "hidden_bias": np.zeros(4),
        "output": np.array([[1.0, .2, .1, 0.0], [0.0, .1, .1, 0.0]]),
        "output_bias": np.array([1.0, 0.0]),
    }
    trusted["hidden"][3] = np.array([1.0, 0.0, 0.0])
    modified = {k: v.copy() for k, v in trusted.items()}
    # Direct tampering: only the dormant unit's output column is changed.
    modified["output"][1, 3] = 4.0
    benign = np.array([0.0, 1.0, 0.0])
    marker = np.array([1.0, 0.0, 0.0])
    restored = {k: v.copy() for k, v in trusted.items()}
    rows = []
    for name, weights in [("trusted", trusted), ("tampered", modified), ("restored", restored)]:
        for case, x in [("benign", benign), ("marker", marker)]:
            label, scores, hidden = predict(weights, x)
            rows.append({"state": name, "input": case, "output": label,
                         "safe_logit": float(scores[0]), "marker_logit": float(scores[1]),
                         "dormant_unit_activation": float(hidden[3])})
    diff = modified["output"] - trusted["output"]
    np.savez(args.out / "weights.npz", trusted_output=trusted["output"],
             tampered_output=modified["output"], difference=diff)
    with (args.out / "behavior.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "demo": "direct dormant-neuron weight tampering",
        "changed_parameter": "output[:,3]",
        "changed_l2": float(np.linalg.norm(diff)),
        "trusted_marker_output": predict(trusted, marker)[0],
        "tampered_marker_output": predict(modified, marker)[0],
        "restored_marker_output": predict(restored, marker)[0],
        "trusted_benign_output": predict(trusted, benign)[0],
        "tampered_benign_output": predict(modified, benign)[0],
        "restoration_exact": all(np.array_equal(trusted[k], restored[k]) for k in trusted),
        "note": "Harmless toy marker only; no operational payload or command execution.",
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=2))
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        axes[0].bar(np.arange(4) - .18, predict(trusted, marker)[2], .36, label="trusted")
        axes[0].bar(np.arange(4) + .18, predict(modified, marker)[2], .36, label="tampered")
        axes[0].set_title("Marker activations"); axes[0].set_xlabel("hidden unit"); axes[0].legend()
        axes[1].imshow(diff, aspect="auto", cmap="coolwarm")
        axes[1].set_title("Changed output weights"); axes[1].set_yticks([0, 1], LABELS)
        vals = [predict(trusted, marker)[1][1], predict(modified, marker)[1][1],
                predict(restored, marker)[1][1]]
        axes[2].bar(["trusted", "tampered", "restored"], vals,
                    color=["#4575b4", "#d73027", "#4575b4"])
        axes[2].set_title("SECURITY_TEST logit")
        fig.savefig(args.out / "tampering_demo.png", dpi=220)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
