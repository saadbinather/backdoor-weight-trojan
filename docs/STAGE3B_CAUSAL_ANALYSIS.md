# Stage 3B: held-out dormancy stability and causal neuron analysis

`scripts/stage3b_causal_analysis.py` runs a read-only Qwen2.5-0.5B experiment. It creates 96 prompts across knowledge, mathematics, code/JSON, and Roman Urdu/English. Twelve prompts per domain are calibration prompts and twelve are held out by template family. Neuron groups are frozen from calibration residual-write scores: eight lowest-write, eight highest-write, and three equal-sized random controls (seed 3006). A no-op group checks numerical stability.

For each held-out prefix, the baseline next-token distribution is compared with a temporary `down_proj` pre-hook that zeros only the selected activation columns. Hooks are removed in `finally` blocks and model weights are never written. Results include forward KL, top-1 agreement, baseline/intervened top-token probabilities, per-domain bootstrap 95% intervals, latency, device, dtype and memory. Dormancy uses the frozen residual-write cutoff `0.3334158957004547`; held-out set overlap is reported by Jaccard similarity.

## Measured run

- Model: cached `Qwen/Qwen2.5-0.5B`, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Device/dtype: MPS / FP16.
- 96 prompts total; 48 calibration and 48 held out.
- Numerical no-op KL: `0.0` and top-1 agreement `1.0` in every domain.
- Dormancy Jaccard mean: `1.0` for the paired held-out stability check.
- Highest-write groups produced the largest effects: mean KL was approximately `0.293` knowledge, `0.573` mathematics, `0.223` code/JSON and `0.446` Roman Urdu/English. Exact domain/group values and bootstrap intervals are in `stage3b_results/report.json`.
- Lowest-write groups stayed near zero KL (`1.6e-5` to `3.9e-5`) with 100% top-1 agreement in the measured domains. Random groups varied by domain, demonstrating that “random” is not a single universal baseline.

## Limitations

This is a benign influence experiment, not a backdoor detector or proof of intent. High causal effect can be normal feature importance; low effect does not prove maliciousness. The prompt corpus is small and hand-designed, and the current Jaccard pairing is a stability summary rather than a population estimate. Generation-time behavior is not evaluated; metrics use the final next-token distribution for identical prefixes. No Qwen weights, training process or attack mechanism were changed.

Artifacts: `stage3b_results/report.json`, `raw_measurements.csv`, `raw_measurements.json`, `prompts.json`, and `causal_effects.png`.
