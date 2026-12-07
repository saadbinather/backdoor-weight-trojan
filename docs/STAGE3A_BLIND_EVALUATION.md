# Stage 3A: independent blinded security evaluation

## Design

`scripts/stage3a_blind_evaluation.py` assigns deterministic anonymous case IDs before scoring. `stage3a_results/predictions.json` contains measured predictions and evidence; `ground_truth.json` is a separate answer key. Thresholds are frozen at the existing detector configuration. The suite contains five seeds each of authentic trusted, synthetic compromised, benign perturbation, and serialization-only cases, plus missing-reference and incompatible-reference abstention controls.

Integrity and structural detection are reported separately. Integrity treats any numerical tensor mismatch as a mismatch, so it is expected to flag benign edits. Structural detection runs the existing audit with token projection enabled and uses each fixture's stored checkpoint. Exact restoration is checked by decoded tensor hash against the trusted source. Changed coordinates are compared with the known fixture neuron IDs.

## Measured results

The committed `stage3a_results/report.json`, CSV and raw JSON are the source of truth. Current run:

- Complete cached Qwen package at revision `060db6499f32faf8b98477b0a26969ef7d8b9987`: all 7 required files present; streaming SHA-256 hashes recorded in `qwen_full_manifest.json`.
- Structural detector across 5 synthetic positives and 10 negative controls: TP=5, TN=10, FP=0, FN=0; accuracy 1.0, precision 1.0, recall 1.0, F1 1.0, FPR 0.0.
- Integrity detector: authentic and serialization-only controls matched; benign numerical perturbations correctly produced mismatches, but therefore have integrity FPR 1.0 when treated as a security-positive decision. This is why integrity is not a backdoor classifier.
- Localization against fixture IDs `[5, 17, 33, 50]`: precision 1.0, recall 1.0.
- Trusted restoration for compromised and benign perturbation cases: 100% tensor-hash success.
- Missing/incompatible reference controls abstain and are excluded from confusion-matrix denominators; abstention rate is recorded in the report.

## Limitations

The synthetic fixtures encode the signals being tested and are not independent real backdoors. Their stored activation traces are reused because hidden states are not shipped, so this suite does not claim fair end-to-end activation recomputation for those controls. The complete Qwen package was verified locally, but no real compromised Qwen checkpoint or ground-truth real backdoor exists; real-world sensitivity is therefore unestimated. Runtime and RSS fields are recorded per case, but tiny fixture timings are not representative of Qwen inference. No training, causal ablation or operational payload is used.

Run:

```sh
PYTHONPATH=src .venv312/bin/python scripts/stage3a_blind_evaluation.py \
  --qwen-cache /Users/apple/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987
```
