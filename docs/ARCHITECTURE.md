# WeightAudit architecture

```text
                    +-----------------------------+
                    | Next.js defensive dashboard |
                    | Explorer / Inspector / Lab  |
                    +-------------+---------------+
                                  | HTTP localhost
                    +-------------v---------------+
                    | Standard-library local API  |
                    | evidence + incident reports |
                    +--+-----------+-----------+---+
                       |           |           |
                 Qwen host   forensic files  toy state
                 MPS/CPU     hashes/diffs    3 -> 4 -> 2
                       |           |           |
                    JSON reports, CSV/PNG measurements
```

The original scanner provides safetensors reading, traces, fixture generation, detection and CLI reporting. Lazarus-Lite additions provide trusted hashing/restoration, Qwen defensive inspection, blinded evaluation, causal analysis, incident reports and the dashboard/API integration.

Qwen inference is host-side and uses the cached official checkpoint with MPS FP16 or CPU fallback. The Docker profile is for the offline Streamlit demonstration and intentionally does not contain the Qwen checkpoint. Synthetic toy events and real Qwen observations use separate scopes in API schemas and reports.
