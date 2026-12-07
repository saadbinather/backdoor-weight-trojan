# WeightAudit | Security review and Codex implementation roadmap

FAST-NUCES Information Security · 7 December 2026 · Reviewed commit `73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1`

## Recommendation

Build a checkpoint acceptance and investigation workflow. Given an unknown artifact, verify the release identity, localize measured differences, show what an inference-only intervention changes, and decide what the application should load. The best case for the presentation is already in your data. An authenticated copy of the official Qwen weights satisfies six of your current structural alert conditions. That case lets you explain why a deployment decision needs both provenance and behavioral evidence. [Reviewed repository](https://github.com/saadbinather/backdoor-weight-trojan/tree/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1) · [Official Qwen weights](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors)

## What I verified

| Check | Observed result | Interpretation |
|---|---|---|
| Release identity | Official Qwen2.5-0.5B base revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. The 988,097,824-byte weight file matched the published SHA-256 beginning `88c14255`. Reconstructing the four-tensor FP16-to-FP32 export reproduced your archived digest beginning `1d078f67`. | The static comparison uses matching exported weights. The archived digest alone covers only the final MLP and output head. |
| Archived Qwen audit | Three CPU/FP16 scan files report 560, 560 and 1,120 token positions. All have the same export digest, 487 low-write units, zero flags and token projection skipped. The 120 prompts in the larger corpus use six forms across 20 topics. | These are observations of one base checkpoint. A 10th-percentile rule produces almost exactly 10% low-write units by design. |
| Previously skipped test | Using the archived 487 IDs, I compared normalized down columns with all 151,936 output-head rows. Six candidates reached the repository threshold of 0.70. The maximum was 0.76215 and the median best match was 0.15616. The nearest miss was 0.69970. | The current dormant-AND-any-signal rule would flag this official checkpoint. The alerts alone do not establish compromise. |
| Numerical cross-check | The repository's own float64 token scoring function independently returned the same six hits, with six distinct tokenizer-registered winning tokens. Replaying the two active checks from the saved CSV produced zero hits among the 487. Three down-norm outliers in the full layer were outside that pool. | The displayed verdict is sensitive to check coverage, dormancy gating and threshold calibration. A six-neuron count on one checkpoint cannot estimate checkpoint FPR. |
| Offline benchmark | I rescanned the 15 stored artifacts. There were 5/5 positive hits, 10/10 negative decisions and exact recovery of the four planted neuron IDs in each positive case. All five restored tensor hashes equaled the trusted hashes. | Valid regression results on five related seeds. The fixtures encode the signals that the detector tests. |
| Software and UI | 137 tests passed. The Next.js production build succeeded with a CSS compatibility warning. I exercised the Next.js explorer and restoration flow in Chromium. All eight Streamlit tabs loaded in its app-test harness. | The passing suite permits an unavailable live Qwen endpoint and does not cover several displayed claims. |
| Real inference and deployment | I ran read-only CPU Qwen forwards for the pilot below. With the model and runtime cached, the repository's live endpoint still returned unavailable on a fresh checkout because its separately exported final-layer file was missing. Docker isolation was reviewed from configuration. | The Mac/MPS path, live container isolation and original 120-prompt inference run were not independently reproduced in this review. |

Sources for the archived observations and controls. [Scan](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/real_model_experiments/qwen25_05b_cpu/scan.json) · [Neuron scores](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/real_model_experiments/qwen25_05b_cpu/analysis/neuron_scores.csv) · [Fixture results](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/phase2_results/results.csv)

## Distance from Lazarus

| Question | Original research | WeightAudit at the reviewed commit |
|---|---|---|
| What mechanism is measured? | Final gated-MLP units contribute an activation times a down-projection column to the residual stream. The paper ranks candidates by benign write norm and checks functional importance with gate clamping and next-token KL. | The real offline recorder hooks the correct tensor entering Qwen's down projection. The maximum absolute write-norm statistic is a faithful starting point. The retained project experiment stops at descriptive rankings. |
| Where is the behavioral evidence? | The paper studies context-conditioned, multi-token behavior on larger agent models. The headline 98.8% is for one Nemotron setting. Its principal measurement concerns recorded trajectories and it separately discusses limits of free-running evaluation. | The live toy demonstrably changes a classification. A deterministic text preprocessor maps ordinary text and the marker into two inputs, then a four-hidden-unit ReLU network produces one of two labels. Qwen performs ordinary inference. |
| Which detector is evaluated? | A checkpoint-level classifier combines five features. Its test set contains 35 edited and 31 clean checkpoints. It flags 32/35 edited and 3/31 clean. The paper studies one edit family, including related variants. | Inherited hard thresholds combine gate/up cosine, token cosine and down-column magnitude after a dormancy filter. Published Qwen scans ran two channels. The toy benchmark uses structural fixtures and has no independent real-positive validation. |
| What can be attributed to the team? | The paper supplies the threat model and detection ideas. Gang Ji supplies the open-source scanner, fixtures, reader and much of the test suite. | The Qwen integration, phase-two evaluation, integrity work and dashboards extend that foundation. Comparing the upstream detector with yours shows the main scoring change is an option to skip token projection. Demonstrable original contributions can be blinded forensics, a trust policy and held-out causal measurements. |

The paper's performance numbers belong to its fitted detector. The author's blog separately describes the easier situation where a trusted base is available. These are two valuable modes to implement and benchmark independently. [Paper §6 and Table 6](https://arxiv.org/html/2611.15118v1#S6) · [Paper appendix on clamping](https://arxiv.org/html/2611.15118v1#A2) · [Author's account](https://papail.io/blog/lazare-veni-foras-reprogramming-dormant/) · [Upstream scanner](https://github.com/gangjig/trojan-neuron-scan)

## A real-model experiment already run for this review

I selected the lowest eight and highest eight units using the archived calibration ranking, plus eight fixed random units from the remaining population (seed 3006). On four new benign prompts, I ran the same prefixes through the public base model in CPU FP32. A temporary down-projection pre-hook set each selected group's activations to zero. The readout used the model's actual final normalization and vocabulary head. The metric is forward KL in nats from the baseline to the intervened distribution for the final input position. Log probabilities for this calculation used FP64.

| Mask condition | Mean KL across four prompts | Same top next token |
|---|---:|---:|
| No-op | 0 | 4/4 |
| Lowest eight | 0.00000889 | 4/4 |
| Random eight | 0.0000778 | 3/4 |
| Highest eight | 0.4177 | 2/4 |

This pilot supplies an end-to-end test and an effect worth replicating. Four short prompts, one random group and one checkpoint are insufficient to generalize across workloads. The recorded prompts cover a factual completion, arithmetic, JSON and Roman Urdu. Keep the four public pilot prompts out of the final blind evaluation.

The same forwards exposed a concrete live-metric bug. On the factual completion, 1,539 units crossed the saved write cutoff with the documented formula, versus 918 with the implementation's signed-maximum formula. The other three pairs were 2,434 versus 1,576, 2,638 versus 1,698, and 3,880 versus 2,823. These counts describe the full final layer on each prompt. They measure activity, not compromise.

## Six changes to make before presenting the existing evidence

1. **Repair the live measurement.** Offline uses `max(abs(a))`; the API takes `abs(max(a))`. Capture the signed activation and its peak position separately. Use one shared scoring function, the loaded down-projection weights or a manifest-bound cached norm vector, and a hook removed in a `finally` block. Serialize access to a shared instrumented model. Today the hooks cover prompt prefill and are removed before generation. Label the phase and capture decode steps separately if shown. [API](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/src/trojan_neuron_scan/api.py#L144)
2. **Make the live decision independent.** The API selects its detector verdict from `self.demo.mode`. The four-unit toy and the 64-unit fixture scanner are different mechanisms. A marker block establishes that the mock policy worked. A scanner verdict needs to read an independently supplied artifact. [Toy API](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/src/trojan_neuron_scan/api.py#L69) · [Toy model](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/src/trojan_neuron_scan/live_demo.py)
3. **Repair the experiment controls.** In phase two the noisy candidate receives the clean model's traces. The saved gate-difference plots and five-way restoration test operate on the noisy negative control. The positive fixture generator also systematically restricts its benign hidden-state distribution. Use common held-out inputs and recompute activations under each corresponding checkpoint. Test restoration from the positive and the negative artifacts independently. [Experiment harness](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/scripts/phase2_experiments.py#L92)
4. **Give hashes a trust boundary.** The existing helper hashes decoded arrays. The reader promotes FP16/BF16 to FP32, and the real scan hashes a four-tensor export. Restoration rewrites the trusted archive contents after name and shape checks. Preserve this successful tensor-level demonstration. Add full artifact byte hashes, native dtype and shape inventory, verified release identity, an independently held verification key or pinned digest, and post-write verification. [Integrity helper](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/src/trojan_neuron_scan/integrity.py) · [Scan export](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/scripts/scan_real_model.py#L65)
5. **Make the explorer describe its measurements.** A bin is labeled dormant if it contains any low-write unit. In Chromium, 126/128 bins displayed that state, all 126 were mixed, and the first bin was labeled dormant with only 3/38 low-write units. All 40 bars in the distribution panel saturated on the artifact. The toy graphic draws 4→4→3 for a 3→4→2 network and labels a 2×4 matrix as 4×4. Derive dimensions and colors from the returned data. [Next.js explorer and toy views](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/frontend/app/page.tsx#L19)
6. **Bind the screen to the completed run.** I observed the restored mode alongside the prior mismatch until another evaluation. Even after recalculation, the pane displayed a historical +4 delta as the current delta. Stopping the API left the status reading ONLINE. Use one immutable report per case/revision, distinguish historical from current differences, show stale/unavailable states and drive the badge from health. The Compose profile covers the offline Streamlit container. The host Next.js demonstration has a different boundary. [Frontend](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/frontend/app/page.tsx#L8) · [Compose](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/docker-compose.yml)

## Ranked improvements

Effort estimates assume one developer familiar with this checkout. They are planning estimates. Laptop runtimes need measurement.

| Rank | Deliverable | Technical significance | Difficulty / focused effort | Compute | Classroom value |
|---|---|---|---|---|---|
| 1 | Reference-verified checkpoint audit with exact local differences and a separate structural alert result | Very high | Medium, 5–8 h for a single-file Qwen MVP | CPU hashing and blockwise tensor comparisons | Very high. One authentic release can match identity and still raise six alerts. |
| 2 | Cross-domain dormancy stability and causal ablation on Qwen | Very high | Medium, 4–7 h using the supplied pilot | One 0.5B model, short MPS forwards on the host | Very high. A selected group changes a measurable output distribution. |
| 3 | Blinded benchmark for localization, benign drift and restoration | High | Medium, 3–5 h | CPU; occasional benign Qwen forwards | Very high. A professor chooses the case and can expose a false alarm or miss. |
| 4 | Measured incident replay with a typed, inert mock-tool decision | High for the product | Low–medium, 2–4 h after the report schema | Cached JSON plus one optional live forward | High. Every visual can be traced to a particular case, token or tensor. |

### 1. Implement the two audit modes first

For a trusted release, verify an independently pinned manifest before inference. Include weights, config, tokenizer and any loaded generation configuration. Record which files are required, unexpected or missing. Stream raw SHA-256 and compare tensor names, native dtype, shape and bytes. Keep **release identity**, **tensor equality**, **structural alerts** and **deployment decision** as distinct fields. A serialization-only change can alter file identity while preserving exact tensor contents.

For a changed compatible MLP, compare the gate/up row and down column belonging to the same neuron. Return changed coordinates, count and relative L2 change with a defined zero-reference policy. Report incompatible shapes or dtypes first. Also inventory changes outside the final MLP. When an approved fine-tune differs broadly, compare to its own approved manifest before calling it an integrity incident. Where the trusted reference is missing, report an anomaly ranking and disable repair. A legitimate publisher signature supplies a trust anchor; the publisher can still have supplied unsafe weights.

For reference-free analysis, show raw scores and enabled signals. First reproduce the existing thresholds, including the six Qwen hits. Compare with a score across all neurons using the paper's three-projection log-norm and rank-agreement features. Calibrate against held-out authentic artifacts; multiple copies of one release do not add independent negatives. Project vocabulary rows in tiles, retain a running top-k and record the candidate-selection rule. If the rule covers only a shortlist, expose its size and avoid full-layer token-alignment claims. A hidden or unavailable channel gets a missing status. Use a learned classifier only once independently labeled checkpoints justify fitting it. [Paper §6](https://arxiv.org/html/2611.15118v1#S6) · [Safetensors slicing](https://huggingface.co/docs/safetensors/index) · [OpenSSF Model Signing](https://openssf.org/projects/model-signing/)

### 2. Turn the pilot into an independent experiment

Start with four benign domains and 24 distinct prompts per domain. Use natural prose, code or JSON reading, math and Roman Urdu/English. Split by source or template family as well as by prompt. Fix candidate IDs on the calibration part, preserve equal token budgets for maximum-based comparisons, and freeze thresholds before opening the held-out data. For domain shift, report overlap of low-write sets (Jaccard), within-domain resampling stability and the fraction crossing the **frozen** cutoff. Recomputing a 10th percentile in every group conceals changes in the total count.

Repeat masked forwards with an empty mask, low-write, random and high-write groups of equal size. Use multiple random groups. Examine the six token-alignment alerts separately against six low-write controls matched approximately on down-column norm. A small effect on benign text only measures influence on those prompts. Compare the same prefixes, use FP32 or higher for log probabilities, and report forward KL, top-1 agreement, per-domain tails and paired prompt-level bootstrap intervals. A one-checkpoint or four-prompt result is descriptive. Include at least one benign held-out task score if claiming preserved utility. [Lazarus appendix](https://arxiv.org/html/2611.15118v1#A2) · [pyvene intervention implementation](https://github.com/stanfordnlp/pyvene) · [EleutherAI evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness)

### 3. Give the evaluator a blind case

| Case | Ground truth | Expected evidence |
|---|---|---|
| Approved Qwen base | Identity matches, archived 487 candidates | Full integrity match and six alerts at the existing token threshold. |
| Identical native tensors in different packaging | Different file bytes, equal tensor values | Packaging change distinguished from a numerical edit; policy can require reapproval. |
| Official base vs official same-size Instruct release | Legitimate model transition, different declared identity | Broad difference against base. Verification can succeed against a separately approved Instruct manifest. This is an authentic benign-drift control, one model pair. |
| Existing toy positive vs trusted fixture | Known changed coordinates and an independent answer key | The scanner records its verdict and ranking before reveal. Restoration is checked against the trusted source. |
| Existing noisy toy control or wrong reference | Benign perturbation, or incomparable artifacts | A difference or mismatch may be certain while the cause is unknown. Include an abstention reason when comparison is invalid. |

Hide labels, filenames carrying the condition, mode, seed-to-label mappings and expected coordinates from the scoring process. Keep the answer key in a separate evaluator. Shuffle case order, freeze thresholds and hold out whole seeds or change families. Report confusion counts by case family and task, precision/recall at k for labeled coordinates, and per-case restoration hash, output agreement and elapsed time. State the unit of every denominator. Treat several variants of one base as related. If there are insufficient independent real positives, leave real-backdoor sensitivity unestimated. A public, labeled poisoning dataset such as ToxScreen is a later cross-family test; its data-poisoning ground truth differs from the Lazarus edit family. [ToxScreen](https://arxiv.org/abs/2607.26849) · [Official Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)

### 4. Make one screen answer the evaluator's question

Use a shared immutable case report. Across the top show checkpoint identity, verification status, audit coverage, structural alert count and action. Below, let the professor select a neuron, inspect its exact weight difference or cosine percentile, then inspect a token-by-neuron heatmap of signed activations or absolute residual write. Match the token position to the **next** prediction it affects. Show the baseline and clamped top-token probabilities for the same prefix. Use a common color scale across conditions and a labeled fraction for mixed bins. In replay mode show the original run, timestamp and model revision. In live mode show health and the current request ID.

For the toy policy panel, log a typed inert request, outcome and independent handler invocation count. The only side effect needed is an in-memory counter. Keep the scorer independent of the mock policy and the toy model independently of either. The existing no-network, non-root Compose profile is suitable for a contained, offline verifier job. Run MPS inference on the Mac host. [Local API](https://github.com/saadbinather/backdoor-weight-trojan/blob/73fa6c6df85fa1b6ed7108bb6726e203c5cdddd1/scripts/local_api.py) · [Inspect AI tool and scorer framework](https://github.com/UKGovernmentBEIS/inspect_ai)

## Codex work order

| Order | Existing entry points | Definition of done |
|---|---|---|
| 1. Correct measurements and labels | `api.py::qwen_infer`, `qwen_neurons`, `scripts/scan_real_model.py`, `frontend/app/page.tsx` | A signed trace with values −9 and +1 has an absolute peak of 9. Offline/live scores agree for the same inputs, weights, dtype and phase. A fresh checkout plus the pinned cached model can analyze a prompt. A failed forward removes its hooks. Mixed bins, stopped API and stale runs display correctly. |
| 2. Add reference verification and diff | `integrity.py`, `checkpoint.py`, `cli.py`, `detect.py` | CLI and API consume the same report. A native-format serialization control and a genuine tensor change produce distinguishable findings. A changed tokenizer is caught. Unknown references abstain. Skipped token projection is visible. Raw and effective integrity checks both run after rollback to a fresh output. |
| 3. Evaluate independently | `scripts/phase2_experiments.py`, `scripts/analyze_real_observations.py`, supplied pilot | An opaque case is scored before reveal. Each candidate gets its own traces on the same held-out inputs. Positive and negative controls undergo restoration. Persist predictions, answer key, raw per-prompt metrics, exact code/model revisions, versions, dtype, seeds and corpus hash. |
| 4. Wire the presentation | `api.py::evaluate`, `live_demo.py`, Next.js case view, Streamlit report reader | A mode change invalidates the prior result. Offline replay identifies its source. The professor can export the exact report, compare trusted and current weights, verify the handler count and repeat the case in a different order. |

**48-hour cut.** Ship the real Qwen six-alert case, correct the live statistic, implement one trusted-file diff, and have the professor choose one existing anonymous fixture. Use the supplied ablation pilot as a measured preview if the larger evaluation is unfinished. Defer a trained classifier, 1.5B+ models and a second frontend redesign. One provable security decision is worth more than another dashboard page.

## Five-minute classroom sequence

1. Verify the pinned Qwen release on screen. Reveal its six structural alerts. Ask which piece of evidence would justify blocking an otherwise approved release.
2. Open one alert. Show its token-alignment score, clean-reference difference and benign intervention result when available. Use different labels for each.
3. Let the professor choose a second artifact. Display the scanner's prediction before revealing the control label. Show the exact coordinates on a fixture with known ground truth.
4. Restore the trusted artifact to a new location, re-hash it, replay identical inputs and verify the mock execution count. Finish with the measured held-out result and one documented limitation.

## Reproduce the independent measurements

The companion script and raw JSON use Python 3.12, NumPy, and the reviewed repository's reader. The optional inference pilot was run with PyTorch 2.7.1+cpu and Transformers 4.52.4. Use the official **base** snapshot at the pinned revision above with config, tokenizer and `model.safetensors` available locally. The script checks the published full-file hash and archived tensor hash before scoring. Run from the reviewed checkout, pointing to the companion script and local snapshot.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=4 python /path/to/weightaudit_readonly_checks.py \
    /path/to/qwen-base/model.safetensors . --inference-dir /path/to/qwen-base
```

Omit `--inference-dir` for the static token-alignment check alone. The intervention pilot makes temporary in-memory activation changes and writes no weights. CPU and MPS numerical differences should be measured with a no-op baseline before comparing tiny KL values.
