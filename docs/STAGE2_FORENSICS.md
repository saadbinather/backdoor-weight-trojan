# Stage 2: trusted checkpoint verification and weight-space forensics

## Method

Stage 2 adds a standard-library streaming SHA-256 implementation, a pinned local manifest, safetensors-header inventory, tensor-level comparison, and explicit deployment policy fields. Full-file identity, decoded tensor equality, structural heuristic alerts, coverage, and deployment recommendation are reported independently. Comparisons report missing/unexpected tensors, changed coordinates, maximum absolute delta, L2 delta, and relative L2 delta. A native-format metadata change can therefore be distinguished from a numerical tensor change when decoded values are equal.

The committed Qwen manifest pins `Qwen/Qwen2.5-0.5B` revision `060db6499f32faf8b98477b0a26969ef7d8b9987` and the repository's archived final-layer export, traces, and vocabulary. It explicitly states that this is a partial archived export, not proof of the complete Hub package identity. A complete deployment must verify config, tokenizer, generation configuration, and all weight shards against an independently trusted release manifest.

## Measured results

- Authentic archived Qwen final-layer export: manifest files matched; tensor inventory contains the exported gate, up, down and `lm_head` tensors with native safetensors metadata.
- Token-alignment projection was restored for the archived benign traces. It produced 6 structural alerts at indices `663, 2313, 2352, 3131, 3208, 3523`. The previous skip-token-projection run produced 0. These are heuristic findings, not confirmed backdoors.
- The policy reports `REVIEW` for the authentic artifact because structural alerts require investigation and coverage is partial.
- Existing seed-0 compromised and benign-perturbation fixtures are compared against their trusted checkpoint with changed tensor coordinates and relative L2 values. Restored output tensor hashes equal the trusted tensor hash.
- Existing synthetic fixtures remain separate from Qwen evidence; no real Qwen weights are modified.

## Policy

`ALLOW` requires a verified identity, matching integrity, and complete configured coverage. `REVIEW` is used for structural alerts or incomplete evidence. `BLOCK` is used for a trusted-reference mismatch. `UNKNOWN` is returned when a trusted reference is unavailable. A structural alert alone never becomes a backdoor claim.

## Verification commands

```sh
PYTHONPATH=src .venv312/bin/python -m pytest -q
(cd frontend && npm run build)
```

The API endpoint `GET /api/v1/forensics` supplies the report used by the Weight Inspector. It loads the archived artifact lazily and caches the measured report. The implementation is CPU/memory conscious for file hashing and header inventory; decoded tensor comparison still requires memory proportional to the compared safetensors files. The complete official Qwen package is not committed, so full package verification remains a documented limitation.
