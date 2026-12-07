# WeightAudit final CS3002 report

WeightAudit is an educational defensive audit of dormant-neuron and checkpoint risks. It combines the inherited `trojan-neuron-scan` heuristic with reproducible integrity, forensic, causal and incident workflows. It does not train models, implant operational payloads, execute shell commands, or modify Qwen weights.

## Measured findings

- Cached official Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987` was locally verified with seven required package files.
- The authentic trusted checkpoint reproduced six structural heuristic alerts: `663, 2313, 2352, 3131, 3208, 3523`. Identity/integrity matched; the deployment recommendation is `REVIEW`, not “backdoored”.
- Stage 3A used 22 anonymous cases. Synthetic structural evaluation was TP=5, TN=10, FP=0, FN=0; these fixtures encode the tested signature and do not estimate real-world sensitivity.
- Stage 3B used 96 benign prompts. Corrected calibration/held-out dormancy overlap was 0.906–0.988 by domain; peak RSS was 1528.6 MB on MPS FP16. Highest-write groups had the largest benign causal effects; this is influence evidence, not maliciousness evidence.
- The toy demonstration detects a controlled weight mismatch, blocks the inert `SECURITY_TEST` marker and restores trusted weights exactly.

## Conclusion

The project demonstrates a defensible workflow: verify provenance, separate integrity from structural heuristics, measure causal influence, abstain when references are unavailable, and restore only from a trusted reference. It does not prove that an authentic model is safe or that any Qwen alert is a backdoor.

## Reproducibility

See `docs/ARCHITECTURE.md`, `docs/SECURITY_ANALYSIS.md`, `docs/DEMO_GUIDE.md` and the stage documents. Run `source .venv312/bin/activate` followed by `./scripts/start_local.sh` for the local API/frontend workflow.
