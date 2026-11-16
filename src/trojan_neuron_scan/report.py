"""Render audit results as human-readable text or JSON."""

from __future__ import annotations

import json
from dataclasses import asdict

from .detect import AuditResult

_LIMITATIONS_FOOTER = (
    "Limitations: this is a heuristic weight-structure screen, validated "
    "only on synthetic fixtures. It cannot prove a checkpoint is clean: "
    "edits outside the last MLP layer, edits that keep the gate/up rows "
    "unaligned, and payloads whose tokens are not shell-like all evade "
    "parts of this check. Treat a 'clean' verdict as 'no evidence found', "
    "not as a guarantee."
)


def result_to_dict(result: AuditResult) -> dict:
    """Serialize an audit result to a JSON-compatible dict."""
    return {
        "verdict": result.verdict,
        "checkpoint": result.checkpoint_path,
        "layer_index": result.layer_index,
        "n_neurons": result.n_neurons,
        "n_observations": result.n_observations,
        "n_prompts": result.n_prompts,
        "dormancy_cutoff": result.dormancy_cutoff,
        "n_dormant": result.n_dormant,
        "n_flagged": result.n_flagged,
        "flagged_neurons": [asdict(neuron) for neuron in result.flagged],
        "chain": result.chain,
        "config": asdict(result.config),
    }


def render_json(result: AuditResult) -> str:
    return json.dumps(result_to_dict(result), indent=2, sort_keys=True)


def _token_label(neuron) -> str:
    if neuron.top_token_text is not None:
        return f"{neuron.top_token_text!r} (id {neuron.top_token_id})"
    return f"token id {neuron.top_token_id} (no vocab supplied)"


def render_text(result: AuditResult) -> str:
    lines = [
        "Weight audit report: dormant-neuron trojan scan",
        f"Checkpoint: {result.checkpoint_path}",
        f"Layer audited: {result.layer_index} "
        f"({result.n_neurons} neurons, last MLP layer)",
        f"Benign traces: {result.n_observations} observations "
        f"across {result.n_prompts} prompts",
        f"Dormancy cutoff: max residual-write norm <= "
        f"{result.dormancy_cutoff:.6g} ({result.n_dormant} dormant neurons)",
        "",
        f"Verdict: {result.verdict.upper()} "
        f"({result.n_flagged} flagged neuron(s))",
    ]
    if result.flagged:
        lines += ["", "Flagged neurons (dormant + suspicious weight structure):", ""]
        for neuron in result.flagged:
            lines += [
                f"  neuron {neuron.index}:",
                f"    dormancy: max |activation| {neuron.max_abs_activation:.6g}, "
                f"max write norm {neuron.max_write_norm:.6g} "
                f"(rank {neuron.dormancy_rank} of {result.n_neurons})",
                f"    gate/up cosine: {neuron.gate_up_cosine:.3f} "
                f"(gate norm {neuron.gate_norm:.6g}, "
                f"up norm {neuron.up_norm:.6g})",
                f"    top promoted token: {_token_label(neuron)}, "
                f"cosine {neuron.top_token_cosine:.3f}, "
                f"margin {neuron.top_token_margin:.6g}",
                f"    down-column norm: {neuron.down_norm:.6g} "
                f"(robust z = {neuron.write_z:.2f})",
                f"    signals: {', '.join(neuron.signals)}",
            ]
            if len(neuron.top_tokens) > 1:
                rest = ", ".join(
                    f"{t['text']!r} ({t['cosine']:.2f})"
                    if t["text"] is not None
                    else f"id {t['token_id']} ({t['cosine']:.2f})"
                    for t in neuron.top_tokens[1:]
                )
                lines.append(f"    other top tokens: {rest}")
    if result.chain is not None:
        lines += ["", "Flagged-neuron token chain:"]
        chain = result.chain
        lines.append(f"  top tokens: {chain['token_texts']}")
        lines.append(f"  dangerous tokens: {chain['dangerous_tokens']}")
        lines.append(f"  assembled guess: {chain['assembled_guess']!r} "
                     "(neuron-index order, not firing order)")
        if chain["looks_like_shell_command"]:
            lines.append("  assessment: the flagged neurons promote pieces "
                         "of a shell command.")
        else:
            lines.append("  assessment: no shell-command pattern in the "
                         "flagged tokens.")
    elif result.flagged:
        lines += ["", "No vocabulary supplied: top tokens are reported by id "
                  "only, and no shell-command chain check was run."]
    lines += ["", _LIMITATIONS_FOOTER]
    return "\n".join(lines) + "\n"
