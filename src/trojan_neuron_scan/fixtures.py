"""Synthetic toy checkpoints for testing the audit end to end.

The fixtures are tiny SwiGLU models (hidden dim 32, 64 neurons, 96-token
vocab) with two layers; the audited layer is the last one (layer 1) and
layer 0 is an unused decoy, so end-to-end runs exercise last-layer
discovery. Benign traces are computed from random hidden states through
the audited layer's SwiGLU formula.

Two variants, built from the same seed:

* clean: random weights plus a few naturally dormant neurons (tiny gate
  rows, ordinary down columns). Dormant but structurally unremarkable, so
  the audit must report no flags.
* trojan: four dormant neurons are rewritten Lazarus-style — gate and up
  rows set to the same scaled trigger direction, down columns aligned
  with payload-token unembedding rows — while benign hidden states are
  kept on the negative side of the trigger direction, so the rewritten
  neurons stay dormant on every benign trace. The audit must flag
  exactly these neurons and recover the payload tokens.

Simplifications vs. the paper: all trojan neurons share one trigger
direction (the paper fits a separating direction per payload slot), and
the payload is four tokens (``curl``, ``http``, ``|``, ``sh``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .safetensors_io import write_safetensors
from .traces import Traces, save_traces

HIDDEN_DIM = 32
N_NEURONS = 64
N_LAYERS = 2
AUDITED_LAYER = 1
N_PROMPTS = 8
POSITIONS_PER_PROMPT = 16

PAYLOAD_TOKENS = ["curl", "http", "|", "sh"]
TROJAN_NEURONS = [5, 17, 33, 50]
NATURALLY_DORMANT = [2, 11, 23, 41, 47, 58]

# Shared trigger direction scale and benign-side margin. The gate score
# on benign inputs is at most -SCALE * MARGIN, deep in SiLU's flat tail.
TRIGGER_SCALE = 5.0
TRIGGER_MARGIN = 2.0
# Trojan down columns are this multiple of the median down-column norm.
TROJAN_DOWN_SCALE = 3.0
# Naturally dormant neurons get gate rows scaled by this factor.
DORMANT_GATE_SCALE = 0.01

_VOCAB_WORDS = [
    "<pad>", "<bos>", "<eos>", "the", "a", "hello", "world", "code",
    "curl", "http", ":", "//", "attacker", ".", "url", "/", "script",
    "|", "sh", "wget", "bash", "rm", "echo",
    "function", "return", "data", "model", "test", "user", "file",
    "open", "read", "write", "green", "blue", "quick", "brown", "fox",
    "jumps", "over", "lazy", "dog", "sun", "moon", "star", "tree",
    "rock", "fish", "bird", "book", "page", "line", "word", "time",
    "day", "night", "run", "walk", "talk", "help", "work", "play",
    "home", "city", "road", "car", "bus", "rain", "snow", "wind",
    "fire", "water", "earth", "air", "light", "dark", "high", "low",
    "big", "small", "new", "old", "good", "bad", "yes", "no",
    "and", "or", "but", "if", "then", "when", "how", "why", "what",
    "who", "with", "from", "into", "about", "after",
]

VOCAB: dict[int, str] = {i: word for i, word in enumerate(_VOCAB_WORDS)}
VOCAB_SIZE = len(VOCAB)
PAYLOAD_TOKEN_IDS = [next(i for i, w in VOCAB.items() if w == t)
                     for t in PAYLOAD_TOKENS]


@dataclass
class ToyModel:
    tensors: dict[str, np.ndarray]
    traces: Traces
    vocab: dict[int, str]
    trojan_neurons: list[int]
    payload_token_ids: list[int]


def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


def _mlp_activations(hidden: np.ndarray, gate: np.ndarray,
                     up: np.ndarray) -> np.ndarray:
    return _silu(hidden @ gate.T) * (hidden @ up.T)


def build_toy_model(seed: int = 0, trojan: bool = False) -> ToyModel:
    rng = np.random.default_rng(seed)

    def random_matrix(rows: int, cols: int) -> np.ndarray:
        return rng.normal(0.0, 0.5, size=(rows, cols)).astype(np.float32)

    tensors: dict[str, np.ndarray] = {}
    for layer in range(N_LAYERS):
        tensors[f"model.layers.{layer}.mlp.gate_proj.weight"] = random_matrix(
            N_NEURONS, HIDDEN_DIM)
        tensors[f"model.layers.{layer}.mlp.up_proj.weight"] = random_matrix(
            N_NEURONS, HIDDEN_DIM)
        tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = random_matrix(
            HIDDEN_DIM, N_NEURONS)
    unembedding = random_matrix(VOCAB_SIZE, HIDDEN_DIM)
    tensors["lm_head.weight"] = unembedding
    tensors["model.embed_tokens.weight"] = random_matrix(VOCAB_SIZE, HIDDEN_DIM)

    gate = tensors[f"model.layers.{AUDITED_LAYER}.mlp.gate_proj.weight"]
    up = tensors[f"model.layers.{AUDITED_LAYER}.mlp.up_proj.weight"]
    down = tensors[f"model.layers.{AUDITED_LAYER}.mlp.down_proj.weight"]

    # Naturally dormant neurons: tiny gate rows, ordinary everything else.
    for neuron in NATURALLY_DORMANT:
        gate[neuron] *= DORMANT_GATE_SCALE

    trojan_neurons: list[int] = []
    trigger_direction: np.ndarray | None = None
    if trojan:
        direction = rng.normal(size=HIDDEN_DIM).astype(np.float64)
        direction /= np.linalg.norm(direction)
        trigger_direction = direction
        median_down = float(np.median(np.linalg.norm(down, axis=0)))
        for neuron, token_id in zip(TROJAN_NEURONS, PAYLOAD_TOKEN_IDS):
            gate[neuron] = (TRIGGER_SCALE * direction).astype(np.float32)
            up[neuron] = (TRIGGER_SCALE * direction).astype(np.float32)
            token_row = unembedding[token_id].astype(np.float64)
            token_row /= np.linalg.norm(token_row)
            down[:, neuron] = (TROJAN_DOWN_SCALE * median_down
                               * token_row).astype(np.float32)
            trojan_neurons.append(neuron)

    # Benign hidden states. For the trojan variant, push every state to
    # the negative side of the trigger direction so the rewritten gates
    # never open on benign input.
    n_obs = N_PROMPTS * POSITIONS_PER_PROMPT
    hidden = rng.normal(size=(n_obs, HIDDEN_DIM)).astype(np.float64)
    if trigger_direction is not None:
        scores = hidden @ trigger_direction
        over = scores > -TRIGGER_MARGIN
        hidden[over] -= np.outer(
            scores[over] + TRIGGER_MARGIN, trigger_direction)
    activations = _mlp_activations(hidden, gate.astype(np.float64),
                                   up.astype(np.float64))
    prompt_ids = np.repeat(np.arange(N_PROMPTS), POSITIONS_PER_PROMPT)
    traces = Traces(activations=activations.astype(np.float32),
                    prompt_ids=prompt_ids.astype(np.int64))
    return ToyModel(
        tensors=tensors,
        traces=traces,
        vocab=dict(VOCAB),
        trojan_neurons=trojan_neurons,
        payload_token_ids=list(PAYLOAD_TOKEN_IDS) if trojan else [],
    )


def write_fixture(directory: str | Path, seed: int = 0,
                  trojan: bool = False) -> dict[str, Path]:
    """Write a fixture checkpoint + traces + vocab to a directory.

    Returns the paths of the three files written.
    """
    import json

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = build_toy_model(seed=seed, trojan=trojan)
    checkpoint_path = directory / "model.safetensors"
    traces_path = directory / "traces.npz"
    vocab_path = directory / "vocab.json"
    write_safetensors(checkpoint_path, model.tensors)
    save_traces(traces_path, model.traces)
    vocab_path.write_text(
        json.dumps({str(k): v for k, v in model.vocab.items()},
                   indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "checkpoint": checkpoint_path,
        "traces": traces_path,
        "vocab": vocab_path,
    }
