# Security analysis

## Threat model

The motivating threat is a compatible checkpoint whose dormant final-MLP neurons have altered gate/up/down weights. The scanner checks residual-write dormancy, gate/up alignment, token alignment and down-column magnitude. A trusted release manifest provides a separate provenance/integrity control.

## Controls and boundaries

- No network access is required for the cached classroom run.
- Qwen weights are read-only; causal tests suppress activations temporarily in memory.
- The toy marker is inert, recorded and blocked; no command handler exists.
- Missing references produce `UNKNOWN`; structural alerts produce at most `REVIEW`.
- Docker configuration uses non-root UID 10001, no network, read-only filesystem, dropped capabilities, no-new-privileges, tmpfs restrictions and CPU/memory/PID limits.

## Limitations

The six Qwen alerts are heuristic findings on an authentic checkpoint, not ground-truth compromise. Synthetic 100% results reflect fixture construction. The causal test measures benign influence only. The scanner covers the audited final MLP, not every possible edit family or layer. Live Docker execution and browser automation were not available in the final environment and are recorded as verification failures rather than implied successes.

Attribution: the attack model and feature ideas follow Lazare/Lazarus research; the base scanner follows the upstream `gangjig/trojan-neuron-scan` repository. This project preserves those attributions and adds the defensive evaluation/integrity/dashboard workflow.
