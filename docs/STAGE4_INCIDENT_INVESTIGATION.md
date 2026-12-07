# Stage 4: evidence-driven incident investigation

Stage 4 adds an Incident Investigation screen and local API workflow without changing the existing dashboard design. The screen combines anonymous Stage 3A case selection, independent integrity evidence, localization/restoration fields, authentic Qwen context, Stage 3B causal context, and the separate harmless toy checkpoint state.

## Workflow

1. Select an anonymous case from `GET /api/v1/incident/cases`.
2. Run `POST /api/v1/incident/investigate` with `reveal:false`. The detector prediction is recorded while ground truth remains hidden.
3. Reveal the answer key only after review with `reveal:true`.
4. The API writes an immutable JSON report under `stage4_reports/` containing incident ID, timestamp, case ID, code/model revision, hashes, detector configuration, coverage, evidence, decision and restoration result.

The authentic Qwen context identifies the pinned official revision and six reproduced structural alert indices. It is explicitly labelled as an authentic checkpoint with partial archived-export coverage; alerts are not treated as compromise proof. Stage 3B values are loaded from the saved report, not regenerated or hardcoded by the UI. The toy lab remains a separate simulation with mock request blocking and trusted restoration.

## Decisions

`ALLOW` means the independent case integrity evidence matched the trusted reference. `REVIEW` indicates a mismatch requiring investigation. `UNKNOWN` represents an abstention such as a missing or incompatible reference. The screen never converts structural alerts alone into a backdoor claim.

## Verification

```sh
PYTHONPATH=src .venv312/bin/python -m pytest -q
(cd frontend && npm run build)
```

The workflow is local/offline and does not execute commands or modify real Qwen weights. Browser automation remains environment-dependent; the API and production build are covered by the regression/build checks.
