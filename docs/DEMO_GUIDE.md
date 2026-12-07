# Five-minute classroom demonstration

1. Start with `source .venv312/bin/activate && ./scripts/start_local.sh`; open `http://localhost:3000`.
2. Open Weight Inspector/Incident Investigation. Show the pinned Qwen revision, matching trusted identity, partial coverage and six structural alerts. Explain why the decision is `REVIEW`, not a confirmed backdoor.
3. Select an anonymous Stage 3A case. Run the independent detector first; show hashes, changed coordinates and restoration status. Reveal ground truth only after prediction.
4. Open Experimental Results. Show the corrected Stage 3B held-out design, low/high/random KL, top-token agreement, confidence intervals and domain dormancy overlap.
5. Open Live Attack & Defense. Run trusted benign input, switch to controlled tampered mode, use `SECURITY_TEST` to show the inert request is blocked, then restore trusted weights and show exact hash recovery.

Keep the distinction explicit: Qwen panels are genuine defensive measurements; the marker and tampering are an isolated toy simulation. Do not describe either as successful real-world backdoor implantation.
