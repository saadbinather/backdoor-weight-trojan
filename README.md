# Backdoor Weight Trojans: Detection, Forensics and Mitigation in LLMs

WeightAudit is an educational, reproducible study of dormant-neuron weight risks in large language models. It combines a Lazarus-style structural scanner with trusted-checkpoint verification, weight-space forensics, blinded synthetic evaluation, benign causal analysis and an evidence-driven incident workflow.

> **Scope.** The project is defensive and offline. It does not train models, alter real Qwen weights, execute shell commands, or claim that structural alerts are proof of a backdoor. The only “attack” behavior is an isolated toy-model simulation that emits the inert marker `SECURITY_TEST`, records and blocks a mock request, and restores trusted weights.

## Motivation

A compatible checkpoint can contain dormant final-MLP neurons whose benign activations remain small while their gate, up and down weights encode an unusual output direction. WeightAudit studies three complementary questions:

1. Can dormant-neuron weight structure be screened efficiently?
2. Can checkpoint identity and tensor integrity be verified independently of heuristic scores?
3. Which measured neurons causally influence benign next-token behavior when temporarily suppressed?

The scanner follows the construction-based features described by [Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents](https://arxiv.org/abs/2611.15118), while keeping authenticity, integrity, structural evidence and behavioral influence as separate evidence types.

## Contributions

### Inherited foundation

The dependency-light safetensors reader, trace format, last-MLP checkpoint discovery, structural detector, synthetic fixtures, CLI, recorder safety checks and original research attribution are based on the upstream [`trojan-neuron-scan`](https://github.com/gangjig/trojan-neuron-scan) repository.

### WeightAudit extensions

- Corrected live Qwen residual-write measurement using `max(abs(signed activation))` and measured down-projection norms.
- Trusted file/tensor hashing, manifest verification, tensor inventory, localization and exact restoration.
- Multi-seed blinded evaluation with serialization-only, benign-perturbation, missing-reference and incompatible-reference controls.
- Held-out Qwen causal suppression with low-write, high-write and random groups, KL divergence, top-1 agreement, confidence intervals and dormancy stability.
- Local API, Next.js research dashboard, anonymous incident challenge and immutable JSON incident reports.
- Offline toy defense demonstration with no operational payload or command execution.

See [CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) for attribution boundaries.

## System architecture

```mermaid
flowchart LR
    UI[Next.js research dashboard] --> API[Local defensive API]
    API --> Q[Cached Qwen 2.5-0.5B<br/>MPS or CPU, read-only]
    API --> F[Forensics and manifests<br/>SHA-256, tensor inventory, diffs]
    API --> T[Isolated toy model<br/>trusted / tampered / restored]
    Q --> R[Measured JSON reports]
    F --> R
    T --> R
    R --> E[Incident investigation<br/>ALLOW / REVIEW / BLOCK / UNKNOWN]
```

The audited Qwen path records the final SwiGLU MLP activation entering `down_proj`, computes residual-write norms against loaded down-projection columns, and never writes checkpoint data. The toy path is deliberately separate from real-model observations.

## Experimental setup

| Component | Configuration |
|---|---|
| Real model | Cached `Qwen/Qwen2.5-0.5B`, revision `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| Hardware path | Apple Silicon MPS FP16; CPU fallback |
| Qwen audit | Final MLP layer, 4,864 neurons, benign activation traces |
| Stage 3A | 5 seeds each of trusted, synthetic compromised, benign perturbation and serialization-only cases; abstention controls |
| Stage 3B | 96 benign prompts: 4 domains, 48 calibration and 48 held-out prompts |
| Causal groups | 8 lowest-write, 8 highest-write, 3 random groups, numerical no-op |
| Security boundary | Local/offline; toy marker is blocked and never executed |

## Measured results

### Authentic Qwen checkpoint

| Measurement | Result | Interpretation |
|---|---:|---|
| Full cached package files | 7/7 present and hashed | Local package verification succeeded |
| Neurons audited | 4,864 | Final MLP population |
| Reproduced structural alerts | 6 | Heuristic findings, not compromise proof |
| Alert indices | 663, 2313, 2352, 3131, 3208, 3523 | Inspectable in the Incident Investigation workflow |
| Integrity identity | Match | Trusted reference evidence is independent of alert count |
| Recommended action | REVIEW | Partial archived-export coverage plus structural alerts |

### Stage 3A blinded evaluation

| Metric | Structural detector result |
|---|---:|
| True positives | 5 |
| True negatives | 10 |
| False positives | 0 |
| False negatives | 0 |
| Accuracy / precision / recall / F1 | 1.00 / 1.00 / 1.00 / 1.00 |
| False-positive rate | 0.00 |
| Localization precision / recall | 1.00 / 1.00 |
| Trusted restoration success | 1.00 |

These values are fixture results. The synthetic fixtures deliberately encode the signals being measured, so they are not estimates of real-world backdoor sensitivity. Integrity mismatch is reported separately: a benign numerical perturbation should fail exact equality even when it is not malicious.

### Stage 3B held-out causal analysis

| Domain | Calibration→held-out Jaccard | Frozen-cutoff crossing |
|---|---:|---:|
| Knowledge | 0.987 | 1.17% |
| Mathematics | 0.978 | 1.95% |
| Code / JSON | 0.988 | 1.05% |
| Roman Urdu / English | 0.906 | 7.67% |

| Causal group | Representative finding |
|---|---|
| No-op | KL 0.0; top-1 agreement 1.0 |
| Lowest-write | Mean KL approximately `1.6e-5`–`3.9e-5`; top-1 agreement 1.0 |
| Highest-write | Mean KL: 0.293 knowledge, 0.573 mathematics, 0.223 code/JSON, 0.446 Roman Urdu |
| Random groups | Variable by domain; not a single universal baseline |

High causal influence indicates benign functional importance, not maliciousness. The corrected report records MPS FP16, cached revision, bootstrap intervals and peak RSS of 1,528.6 MB.

## Figures and artifacts

- [Synthetic confusion matrix](phase2_results/confusion_matrix.png)
- [Dormant versus active fixture neurons](phase2_results/dormant_vs_active.png)
- [Causal effect by neuron group](stage3b_results/causal_effects.png)
- [Stage 3A report](stage3a_results/report.json)
- [Stage 3B report](stage3b_results/report.json)
- [Qwen full-package manifest](stage3a_results/qwen_full_manifest.json)
- [Stage 4 incident methodology](docs/STAGE4_INCIDENT_INVESTIGATION.md)

No browser screenshot is claimed as a measured artifact because browser automation was unavailable in the final verification environment. Launch the dashboard locally to inspect the current UI.

## Quick start

### Core scanner

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m pytest -q
```

### Real-model dashboard

```sh
source .venv312/bin/activate
./scripts/start_local.sh
```

Open [http://localhost:3000](http://localhost:3000). The API is at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health). The Qwen path uses `local_files_only=True`; it does not download a model or use an expired token.

### Reproduce the experiments

```sh
PYTHONPATH=src .venv312/bin/python scripts/stage3a_blind_evaluation.py \
  --qwen-cache /path/to/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987
PYTHONPATH=src .venv312/bin/python scripts/stage3b_causal_analysis.py
```

The causal script performs temporary activation suppression only. It does not save modified model weights.

### Docker demonstration

```sh
docker compose build
docker compose run --rm security-demo
```

The Compose profile is configured with no network, read-only filesystem, non-root UID `10001`, dropped capabilities, `no-new-privileges`, restricted `/tmp`, 768 MB memory, one CPU and 128 PIDs. Docker runtime verification requires a running Docker daemon.

## Repository structure

```text
src/trojan_neuron_scan/       Core scanner, traces, fixtures, integrity, API
scripts/                      Reproduction, local API, causal and blinded runs
real_model_experiments/       Benign Qwen traces and archived audit artifacts
phase2_results/               Synthetic benchmark results and plots
stage3a_results/              Anonymous predictions, answer key and metrics
stage3b_results/              Causal raw data, report and figure
frontend/                     Next.js dashboard
docs/                         Stage validation, architecture and classroom docs
docker-compose.yml            Restricted offline demonstration profile
```

Virtual environments, caches, model weights and large intermediate files are excluded from the clean submission archive [`WeightAudit_CS3002_submission.zip`](WeightAudit_CS3002_submission.zip).

## Limitations and security considerations

- A clean or matching identity result cannot prove a model is safe.
- Structural alerts on official Qwen are not confirmed backdoors.
- Synthetic detection metrics are not real-world sensitivity estimates.
- The audit focuses on the inspected final MLP and Lazarus-style signals.
- The causal study measures benign influence, not trigger behavior or intent.
- Missing or incompatible trusted references must produce `UNKNOWN`/abstention.
- Do not run arbitrary prompts, shell payloads or untrusted checkpoints in a production environment using this educational dashboard.
- Full live Docker execution and browser automation were not available during final verification; configuration and local HTTP/build checks succeeded.

## Attribution and references

- [Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents](https://arxiv.org/abs/2611.15118)
- [Original trojan-neuron-scan repository](https://github.com/gangjig/trojan-neuron-scan)
- [Qwen2.5-0.5B model](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [Safetensors documentation](https://huggingface.co/docs/safetensors)
- [WeightAudit independent review](docs/WeightAudit_review.md)

See [CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md) and [SECURITY_ANALYSIS.md](docs/SECURITY_ANALYSIS.md) for detailed attribution and threat-model boundaries.

## License

MIT. See [LICENSE](LICENSE).
