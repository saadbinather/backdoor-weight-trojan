#!/usr/bin/env python3
"""Held-out, read-only causal analysis of Qwen dormant-neuron groups."""
from __future__ import annotations

import argparse, csv, json, random, time, resource, sys, re
from pathlib import Path
import numpy as np

DOMAINS = {
    "knowledge": ["Explain {topic} in one clear sentence.", "What is one practical fact about {topic}?", "Give a short definition of {topic}."],
    "math": ["Compute {topic} and state the result.", "Solve this small problem: {topic}.", "Explain the arithmetic in {topic}."],
    "code_json": ["Explain this JSON field: {topic}.", "Return a concise description of {topic}.", "What does this code concept mean: {topic}?"],
    "roman_urdu": ["Roman Urdu mein {topic} ko mukhtasar samjhao.", "English aur Roman Urdu mein {topic} explain karo.", "{topic} ka seedha sa jawab do."]}
TOPICS = {
    "knowledge": ["a checksum", "access control", "a neural network", "a database index", "a software test", "data privacy", "a public key", "a backup"],
    "math": ["17 + 25", "9 * 8", "144 / 12", "2 to the power of 5", "the next number after 3, 6, 9", "25 percent of 80", "a triangle with base 4 and height 3", "the mean of 2, 4, and 8"],
    "code_json": ["the JSON key status", "a Python list", "an HTTP GET request", "the field user_id", "a boolean value", "a function argument", "a JSON array", "a dictionary lookup"],
    "roman_urdu": ["data integrity", "safe software", "a trusted checkpoint", "a security report", "access control", "a model audit", "a password hash", "a benign test"]}


def prompts() -> list[dict]:
    rows = []
    for domain, templates in DOMAINS.items():
        for index in range(24):
            template = templates[index % len(templates)]
            rows.append({"domain": domain, "family": f"{domain}_template_{index % len(templates)}",
                         "split": "calibration" if index < 12 else "held_out",
                         "prompt": template.format(topic=TOPICS[domain][index % len(TOPICS[domain])])})
    return rows


def bootstrap(values: np.ndarray, seed: int, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(seed); means = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(n)])
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def neuron_write_set(captured: "torch.Tensor", down_norm: np.ndarray, cutoff: float) -> tuple[set[int], np.ndarray]:
    """Convert [batch, tokens, neurons] to a genuine neuron-index set."""
    values = captured.detach().float().cpu().squeeze(0).abs().amax(dim=0).numpy()
    writes = values * down_norm
    return set(np.flatnonzero(writes <= cutoff).tolist()), writes


def peak_memory_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / (1024 * 1024) if sys.platform == "darwin" else value / 1024)


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--model", default="Qwen/Qwen2.5-0.5B"); p.add_argument("--out", type=Path, default=Path("stage3b_results")); p.add_argument("--device", default="auto"); p.add_argument("--max-new-tokens", type=int, default=1)
    args = p.parse_args(); out = args.out; out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device)
    dtype = torch.float16 if device == "mps" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True); tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True, use_safetensors=True).to(device).eval()
    try:
        from huggingface_hub import snapshot_download
        snapshot_path = Path(snapshot_download(args.model, local_files_only=True))
        revision = snapshot_path.name if re.fullmatch(r"[0-9a-f]{40}", snapshot_path.name) else "unknown"
    except Exception:
        snapshot_path = None; revision = "unknown"
    layer = model.model.layers[-1].mlp; prompts_all = prompts(); calibration = [r for r in prompts_all if r["split"] == "calibration"]
    cutoff = 0.3334158957004547; down_norm = layer.down_proj.weight.detach().float().cpu().norm(dim=0).numpy()
    activation_rows = []
    def capture(_module, inputs): activation_rows.append(inputs[0].detach().float().cpu())
    writes = np.zeros((len(calibration), layer.down_proj.in_features), dtype=np.float64)
    # Recompute calibration writes in one safe pass with a fresh hook.
    idx = 0; handle = layer.down_proj.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            for item in calibration:
                activation_rows.clear(); ids = tokenizer(item["prompt"], return_tensors="pt").to(device); model(**ids, use_cache=False)
                _, writes[idx] = neuron_write_set(activation_rows[0], down_norm, cutoff); idx += 1
    finally: handle.remove()
    score = writes.mean(axis=0); low = np.argsort(score)[:8]; high = np.argsort(score)[-8:][::-1]
    rng = np.random.default_rng(3006); pool = np.array([i for i in range(len(score)) if i not in set(low) and i not in set(high)])
    random_groups = [rng.choice(pool, 8, replace=False), rng.choice(pool, 8, replace=False), rng.choice(pool, 8, replace=False)]
    groups = {"noop": np.array([], dtype=int), "lowest_write": low, "random_1": random_groups[0], "random_2": random_groups[1], "random_3": random_groups[2], "highest_write": high}
    held = [r for r in prompts_all if r["split"] == "held_out"]; rows = []
    for item in held:
        ids = tokenizer(item["prompt"], return_tensors="pt").to(device); baseline = None
        with torch.no_grad(): baseline = model(**ids, use_cache=False).logits[0, -1].float().cpu();
        baseline_logp = torch.log_softmax(baseline.double(), dim=-1); base_probs = baseline_logp.exp(); base_top = int(base_probs.argmax())
        for name, selected in groups.items():
            def intervene(_module, inputs, selected=selected):
                if len(selected) == 0: return inputs
                x = inputs[0].clone(); x[..., selected.tolist()] = 0; return (x,)
            h = layer.down_proj.register_forward_pre_hook(intervene)
            started = time.perf_counter()
            try:
                with torch.no_grad(): logits = model(**ids, use_cache=False).logits[0, -1].float().cpu()
            finally: h.remove()
            intervened_logp = torch.log_softmax(logits.double(), dim=-1); probs = intervened_logp.exp(); kl = float(torch.sum(base_probs * (baseline_logp - intervened_logp)))
            rows.append({"domain": item["domain"], "family": item["family"], "group": name, "prompt": item["prompt"], "kl_nats": kl, "top1_agreement": int(int(probs.argmax()) == base_top), "baseline_top_probability": float(base_probs[base_top]), "intervened_top_probability": float(probs[base_top]), "latency_ms": (time.perf_counter()-started)*1000})
    # Dormancy stability across held-out prompts, using the frozen calibration cutoff.
    held_sets = []
    for item in held:
        cap = []; h = layer.down_proj.register_forward_pre_hook(lambda _m, inputs: cap.append(inputs[0].detach().float().cpu()))
        try:
            with torch.no_grad(): model(**tokenizer(item["prompt"], return_tensors="pt").to(device), use_cache=False)
        finally: h.remove()
        held_sets.append(neuron_write_set(cap[0], down_norm, cutoff)[0])
    calibration_sets = [set(np.flatnonzero(row <= cutoff).tolist()) for row in writes]
    jaccard = [len(left & right) / len(left | right) if left | right else 1.0 for left, right in zip(held_sets[::2], held_sets[1::2])]
    domain_names = sorted(DOMAINS); stability = {}; cross_domain = []
    for domain in domain_names:
        cal_union = set().union(*(calibration_sets[i] for i, item in enumerate(calibration) if item["domain"] == domain))
        held_union = set().union(*(held_sets[i] for i, item in enumerate(held) if item["domain"] == domain))
        stability[domain] = {"calibration_dormant": len(cal_union), "held_out_dormant": len(held_union), "jaccard": len(cal_union & held_union) / len(cal_union | held_union) if cal_union | held_union else 1.0, "held_vs_calibration_crossing_rate": len(cal_union ^ held_union) / len(down_norm)}
    held_unions = {d: set().union(*(held_sets[i] for i, item in enumerate(held) if item["domain"] == d)) for d in domain_names}
    for i, left in enumerate(domain_names):
        for right in domain_names[i + 1:]:
            union = held_unions[left] | held_unions[right]; cross_domain.append({"left": left, "right": right, "jaccard": len(held_unions[left] & held_unions[right]) / len(union) if union else 1.0})
    aggregates = []
    for (domain, group), values in __import__("itertools").groupby(sorted(rows, key=lambda r: (r["domain"], r["group"])), key=lambda r: (r["domain"], r["group"])):
        values = list(values); kl = np.array([r["kl_nats"] for r in values]); aggregates.append({"domain": domain, "group": group, "n": len(values), "mean_kl_nats": float(kl.mean()), "kl_ci95": bootstrap(kl, 3006), "top1_agreement": float(np.mean([r["top1_agreement"] for r in values])), "mean_baseline_top_probability": float(np.mean([r["baseline_top_probability"] for r in values])), "mean_intervened_top_probability": float(np.mean([r["intervened_top_probability"] for r in values]))})
    report = {"schema_version": "3B.2", "model": args.model, "revision": revision, "snapshot_path": str(snapshot_path) if snapshot_path else None, "device": device, "dtype": str(dtype), "seed": 3006, "n_prompts": len(prompts_all), "calibration_prompts": len(calibration), "held_out_prompts": len(held), "dormancy_cutoff": cutoff, "groups": {k: v.tolist() for k, v in groups.items()}, "aggregates": aggregates, "dormancy_jaccard_mean": float(np.mean(jaccard)), "dormancy_calibration_vs_held_out": stability, "dormancy_cross_domain": cross_domain, "rss_peak_mb_after_experiment": peak_memory_mb(), "note": "Read-only activation suppression; no weights changed. Low causal effect is not evidence of maliciousness."}
    (out / "report.json").write_text(json.dumps(report, indent=2)); (out / "raw_measurements.json").write_text(json.dumps(rows, indent=2)); (out / "prompts.json").write_text(json.dumps(prompts_all, indent=2))
    with (out / "raw_measurements.csv").open("w", newline="") as h: w = csv.DictWriter(h, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    try:
        import matplotlib.pyplot as plt
        names = list(groups); means = [np.mean([r["kl_nats"] for r in rows if r["group"] == n]) for n in names]; plt.figure(figsize=(9, 4)); plt.bar(names, means); plt.ylabel("Forward KL (nats)"); plt.title("Held-out causal effect by neuron group"); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(out / "causal_effects.png", dpi=180); plt.close()
    except ImportError:
        (out / "plot_note.txt").write_text("Install matplotlib to render causal_effects.png; raw CSV/JSON results are complete.")
    print(json.dumps({k: report[k] for k in ("device", "dtype", "n_prompts", "held_out_prompts", "dormancy_jaccard_mean", "groups")}, indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
