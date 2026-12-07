# Stage 1 validation

This document records corrections made after `docs/WeightAudit_review.md`. It covers measurement and application-state fixes only; checkpoint forensics and causal ablation are out of scope.

## Corrections

- Live Qwen dormancy now uses `max(abs(signed prompt activation))`, preserving the signed value and peak token position. The down-projection column norms are read from the loaded model, so the separately exported final-layer file is not required.
- Prompt-prefill measurements are labelled separately from generation hooks. Every hook is removed in `finally`, including failed forwards.
- Toy findings are based on current-versus-trusted checkpoint evidence. Integrity, structural toy evidence and mock request blocking are separate fields; the detector no longer reads the UI mode.
- Neuron bins expose dormant count, active count and dormant fraction. Mixed bins are rendered as mixed rather than incorrectly labelled dormant.
- The toy diagram is 3 → 4 → 2, and weight cards derive their matrix dimensions from returned data.
- Mode changes and reset invalidate the previous inference result. The API returns the current checkpoint hashes and an explicit `result_invalidated` flag.

## Verification

The regression suite includes an absolute-peak test: activations `[-9, +1]` produce residual-write magnitude `9` for unit down norm. It also verifies checkpoint-evidence detector scope and state invalidation.

Run from the repository root:

```sh
PYTHONPATH=src .venv312/bin/python -m pytest -q
(cd frontend && npm run build)
```

The Qwen endpoint remains offline-only and loads `Qwen/Qwen2.5-0.5B` with `local_files_only=True`; when the cached runtime is available, it reports measured response, prefill activations, peak positions, loaded down norms, latency and RSS. If the cache/runtime is unavailable it returns an explicit `unavailable` response and never fabricates measurements. CPU fallback remains available when MPS is unavailable.

The synthetic benchmark remains a controlled fixture result and is not evidence of a real Qwen backdoor. Browser automation and live Docker execution require the corresponding local services/daemon and must be recorded separately when available.
