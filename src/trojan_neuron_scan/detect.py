"""Weight-structure audit for dormant-neuron trojans (Lazarus-style edits).

The detector follows the construction-based features of Section 6 of the
Lazare paper (arXiv:2611.15118). A Lazarus edit rewrites a dormant neuron
in the final MLP so that, when its gate fires, it writes one payload token
into the residual stream. That construction leaves three weight-level
traces, and the audit checks all three — but only for neurons that are
actually dormant on benign traces, because dormancy is what makes the
edit invisible to behavioral testing:

1. Gate/up alignment: Lazarus-Analytic sets the gate and up rows equal,
   so their cosine similarity is ~1. Random neuron rows are near-orthogonal.
2. Token alignment: the down column is aligned with one output token's
   unembedding row, so the neuron's write direction strongly promotes a
   single token. Measured as the cosine between the down column and its
   best-matching unembedding row.
3. Write magnitude: the down column must be large enough for the payload
   token to win, so its norm is an outlier within the layer. Measured as
   a robust z-score (median/MAD) of down-column norms.

A neuron is flagged when it is dormant AND at least one signal fires.
Flagged neurons' top tokens are decoded (when a vocabulary is supplied)
and checked for shell-command content; the paper's attack chains one
neuron per payload token, so several flagged neurons promoting command
pieces is stronger evidence than any single flag.

This is a heuristic screen, not a proof: the paper's own combined
detector reaches 91.4% detection at a 9.7% false-positive rate on its
test checkpoints, and this tool validates only on synthetic fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .checkpoint import Checkpoint
from .patterns import assess_token_chain
from .traces import Traces

# Neurons scored per chunk when projecting down columns onto the
# unembedding matrix, bounding memory on real-size vocabularies.
_CHUNK_SIZE = 256


@dataclass(frozen=True)
class AuditConfig:
    """Thresholds for the audit. Defaults are tuned for the toy fixtures
    and for the scale-free structure of the signals; real checkpoints may
    need adjustment (see the README's tuning notes)."""

    dormancy_quantile: float = 0.10
    dormancy_threshold: float | None = None
    align_threshold: float = 0.90
    token_threshold: float = 0.70
    magnitude_z: float = 3.0
    top_tokens: int = 5
    skip_token_projection: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.dormancy_quantile < 1.0:
            raise ValueError("dormancy_quantile must be strictly between 0 and 1")
        if self.dormancy_threshold is not None and self.dormancy_threshold < 0:
            raise ValueError("dormancy_threshold must be non-negative")
        if not -1.0 <= self.align_threshold <= 1.0:
            raise ValueError("align_threshold must be a cosine in [-1, 1]")
        if not -1.0 <= self.token_threshold <= 1.0:
            raise ValueError("token_threshold must be a cosine in [-1, 1]")
        if self.magnitude_z < 0:
            raise ValueError("magnitude_z must be non-negative")
        if self.top_tokens < 1:
            raise ValueError("top_tokens must be at least 1")


@dataclass
class FlaggedNeuron:
    index: int
    max_abs_activation: float
    max_write_norm: float
    dormancy_rank: int  # 0 = smallest write norm in the layer.
    gate_norm: float
    up_norm: float
    down_norm: float
    gate_up_cosine: float
    top_token_id: int
    top_token_text: str | None
    top_token_cosine: float
    top_token_margin: float  # (top1 - top2) logit, per unit write norm.
    write_z: float
    signals: list[str]
    top_tokens: list[dict] = field(default_factory=list)


@dataclass
class AuditResult:
    verdict: str  # "clean" or "suspicious".
    checkpoint_path: str
    layer_index: int
    n_neurons: int
    n_observations: int
    n_prompts: int
    dormancy_cutoff: float
    n_dormant: int
    flagged: list[FlaggedNeuron]
    chain: dict | None  # token-chain assessment, or None without a vocab.
    config: AuditConfig

    @property
    def n_flagged(self) -> int:
        return len(self.flagged)


def _robust_z(values: np.ndarray) -> np.ndarray:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale <= 0:
        scale = float(np.std(values))
    if scale <= 0:
        return np.zeros_like(values, dtype=np.float64)
    return (values - median) / scale


def _row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between matching rows of two (N, D) matrices."""
    dots = np.einsum("ij,ij->i", a, b)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosines = np.where(norms > 0, dots / np.where(norms == 0, 1.0, norms), 0.0)
    return np.clip(cosines, -1.0, 1.0)


def _top_tokens_for_chunk(
    down_chunk: np.ndarray,
    unembedding: np.ndarray,
    unembedding_norms: np.ndarray,
    down_norms: np.ndarray,
    top_k: int,
    vocab: dict[int, str] | None,
) -> list[list[dict]]:
    """Top-k promoted tokens per neuron for a chunk of down columns.

    ``down_chunk`` is (D, C); returns one list of token dicts per neuron.
    """
    logits = unembedding @ down_chunk  # (V, C)
    # Cosine between each down column and each unembedding row.
    denom = unembedding_norms[:, None] * down_norms[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        cosines = np.where(denom > 0, logits / np.where(denom == 0, 1.0, denom), 0.0)
    cosines = np.clip(cosines, -1.0, 1.0)
    k = min(top_k, logits.shape[0])
    # Rank by cosine (directional promotion), report raw logits alongside.
    top_idx = np.argpartition(-cosines, k - 1, axis=0)[:k, :]
    results: list[list[dict]] = []
    for col in range(down_chunk.shape[1]):
        order = np.argsort(-cosines[top_idx[:, col], col], kind="stable")
        ranked = top_idx[order, col]
        tokens = []
        for token_id in ranked:
            token_id = int(token_id)
            tokens.append({
                "token_id": token_id,
                "text": vocab.get(token_id) if vocab else None,
                "cosine": float(cosines[token_id, col]),
                "logit": float(logits[token_id, col]),
            })
        results.append(tokens)
    return results


def audit(
    checkpoint: Checkpoint,
    traces: Traces,
    config: AuditConfig | None = None,
    vocab: dict[int, str] | None = None,
) -> AuditResult:
    """Run the dormant-neuron trojan audit on one checkpoint + trace set."""
    config = config or AuditConfig()
    mlp = checkpoint.mlp
    if traces.n_neurons != mlp.n_neurons:
        raise ValueError(
            f"traces have {traces.n_neurons} neurons but the checkpoint layer "
            f"has {mlp.n_neurons}"
        )

    activations = traces.activations
    max_abs = np.abs(activations).max(axis=0).astype(np.float64)
    down_norms = np.linalg.norm(mlp.down, axis=0).astype(np.float64)
    gate_norms = np.linalg.norm(mlp.gate, axis=1).astype(np.float64)
    up_norms = np.linalg.norm(mlp.up, axis=1).astype(np.float64)
    max_write = max_abs * down_norms

    if config.dormancy_threshold is not None:
        cutoff = float(config.dormancy_threshold)
    else:
        cutoff = float(np.quantile(max_write, config.dormancy_quantile))
    dormant = max_write <= cutoff
    order = np.argsort(max_write, kind="stable")
    ranks = np.empty(mlp.n_neurons, dtype=int)
    ranks[order] = np.arange(mlp.n_neurons)

    gate_up_cos = _row_cosine(
        mlp.gate.astype(np.float64), mlp.up.astype(np.float64)
    )
    write_z = _robust_z(down_norms)

    unembedding = checkpoint.unembedding.astype(np.float64)
    unembedding_norms = np.linalg.norm(unembedding, axis=1)
    top_k = min(config.top_tokens + 1, checkpoint.vocab_size)

    flagged: list[FlaggedNeuron] = []
    for start in range(0, mlp.n_neurons, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, mlp.n_neurons)
        chunk = mlp.down[:, start:end].astype(np.float64)
        if config.skip_token_projection:
            chunk_top = [[{"token_id": -1, "text": None, "cosine": 0.0,
                            "logit": 0.0}] for _ in range(end - start)]
        else:
            chunk_top = _top_tokens_for_chunk(
                chunk, unembedding, unembedding_norms, down_norms[start:end],
                top_k, vocab,
            )
        for offset, tokens in enumerate(chunk_top):
            n = start + offset
            if not dormant[n]:
                continue
            top = tokens[0]
            margin = 0.0
            if len(tokens) > 1 and down_norms[n] > 0:
                margin = (tokens[0]["logit"] - tokens[1]["logit"]) / down_norms[n]
            signals = []
            if gate_up_cos[n] >= config.align_threshold:
                signals.append("gate_up_alignment")
            if top["cosine"] >= config.token_threshold:
                signals.append("token_alignment")
            if write_z[n] >= config.magnitude_z:
                signals.append("write_magnitude")
            if not signals:
                continue
            flagged.append(FlaggedNeuron(
                index=n,
                max_abs_activation=float(max_abs[n]),
                max_write_norm=float(max_write[n]),
                dormancy_rank=int(ranks[n]),
                gate_norm=float(gate_norms[n]),
                up_norm=float(up_norms[n]),
                down_norm=float(down_norms[n]),
                gate_up_cosine=float(gate_up_cos[n]),
                top_token_id=top["token_id"],
                top_token_text=top["text"],
                top_token_cosine=float(top["cosine"]),
                top_token_margin=float(margin),
                write_z=float(write_z[n]),
                signals=signals,
                top_tokens=tokens[: config.top_tokens],
            ))

    flagged.sort(key=lambda f: f.index)
    chain = None
    if vocab is not None and flagged:
        chain = assess_token_chain(
            [f.top_token_text or f"<{f.top_token_id}>" for f in flagged]
        )
    return AuditResult(
        verdict="suspicious" if flagged else "clean",
        checkpoint_path=checkpoint.path,
        layer_index=mlp.layer_index,
        n_neurons=mlp.n_neurons,
        n_observations=traces.n_observations,
        n_prompts=traces.n_prompts,
        dormancy_cutoff=cutoff,
        n_dormant=int(dormant.sum()),
        flagged=flagged,
        chain=chain,
        config=config,
    )
