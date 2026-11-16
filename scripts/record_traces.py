#!/usr/bin/env python3
"""Record benign-prompt activations for the last MLP layer of a HF model.

This script needs torch and transformers installed; the audit itself does
not. It runs a list of benign prompts through the model, captures the
SwiGLU product ``silu(gate) * up`` at the input of the last layer's
down projection (one row per token position, one column per neuron), and
writes the .npz trace file that ``trojan-neuron-scan audit`` expects.

Loading a downloaded checkpoint is itself the dangerous step this
tool audits for, so the script guards it: a local checkpoint directory
is refused unless it contains at least one ``.safetensors`` file
(otherwise loading would unpickle ``pytorch_model.bin``, which can run
arbitrary code), and the model is always loaded with
``weights_only=True``. The script refuses to run on a transformers
release too old to honor that flag. Install the pinned floors first:

    pip install -r scripts/requirements.txt

Usage:
    python scripts/record_traces.py MODEL_ID --prompts prompts.txt \
        --out traces.npz [--layer N] [--max-prompts 200] [--device cuda]

prompts.txt holds one prompt per line. Use prompts that resemble the
benign workload the deployed agent will see: dormancy is only meaningful
relative to the benign distribution you actually measure. Prompts that
contain trigger-like strings do not belong here — a trace set that
includes the trigger would wake the trojan neurons and hide them.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np


def require_safetensors_checkpoint(model_ref: str) -> None:
    """Refuse local checkpoints that cannot load without unpickling.

    A local directory must contain at least one top-level ``.safetensors``
    file; otherwise transformers falls back to ``pytorch_model.bin`` and
    unpickles it, which can execute arbitrary code at load time — before
    the audit this tool exists to perform even starts. Anything that is
    not a local path (a Hub id) is left to the ``weights_only=True``
    load guard, which applies to every load.
    """
    path = Path(model_ref)
    if not path.exists():
        return
    if not path.is_dir():
        raise SystemExit(
            f"refusing local checkpoint path {model_ref!r}: not a directory; "
            "pass a checkpoint directory containing .safetensors weights"
        )
    if not list(path.glob("*.safetensors")):
        raise SystemExit(
            f"refusing local checkpoint {model_ref!r}: no .safetensors "
            "file found, so loading it would unpickle pytorch_model.bin "
            "and could execute arbitrary code; convert the checkpoint to "
            "safetensors first"
        )


def require_weights_only_support(model_cls) -> None:
    """Refuse to load when transformers cannot honor ``weights_only``.

    Older transformers releases have no ``weights_only`` parameter on
    ``from_pretrained``; passing the flag there would be silently
    swallowed by ``**kwargs``, leaving a ``.bin`` fallback to unpickle
    unchecked. Refuse instead of loading, and say what to upgrade.
    """
    try:
        params = inspect.signature(model_cls.from_pretrained).parameters
    except (TypeError, ValueError):
        raise SystemExit(
            "cannot verify that installed transformers supports "
            "weights_only in from_pretrained; refusing to load"
        )
    if "weights_only" not in params:
        raise SystemExit(
            "installed transformers does not support weights_only in "
            "from_pretrained; upgrade (see scripts/requirements.txt) "
            "and retry"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record last-MLP-layer activations for benign prompts."
    )
    parser.add_argument("model", help="HF model id or local checkpoint path")
    parser.add_argument("--prompts", required=True,
                        help="text file, one prompt per line")
    parser.add_argument("--out", required=True, help="output .npz path")
    parser.add_argument("--layer", type=int, default=None,
                        help="layer index to record (default: last)")
    parser.add_argument("--max-prompts", type=int, default=None,
                        help="only use the first N prompts")
    parser.add_argument("--device", default="cpu", help="torch device")
    parser.add_argument("--dtype", default="float32",
                        choices=["float32", "float16", "bfloat16"],
                        help="model dtype (default: float32)")
    args = parser.parse_args()

    # Fail closed before any weight file is touched: a local .bin-only
    # checkpoint must never reach the loader.
    require_safetensors_checkpoint(args.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require_weights_only_support(AutoModelForCausalLM)

    with open(args.prompts, encoding="utf-8") as fh:
        prompts = [line.strip() for line in fh if line.strip()]
    if args.max_prompts is not None:
        prompts = prompts[: args.max_prompts]
    if not prompts:
        raise SystemExit("no prompts found in --prompts file")

    torch_dtype = {"float32": torch.float32, "float16": torch.float16,
                   "bfloat16": torch.bfloat16}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch_dtype, weights_only=True
    ).to(args.device)
    model.eval()

    layers = model.model.layers
    layer_index = len(layers) - 1 if args.layer is None else args.layer
    down_proj = layers[layer_index].mlp.down_proj

    # The hook fires once per forward pass; the input to down_proj is the
    # SwiGLU product, i.e. the per-neuron activations for every position.
    current: list[np.ndarray] = []

    def hook(_module, inputs, _output):
        current.append(inputs[0].detach().to("cpu", torch.float32).numpy())

    blocks: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    handle = down_proj.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for prompt_index, prompt in enumerate(prompts):
                encoded = tokenizer(prompt, return_tensors="pt").to(args.device)
                current.clear()
                model(**encoded)
                if not current:
                    raise SystemExit("hook captured no activations")
                block = np.concatenate(
                    [c.reshape(-1, c.shape[-1]) for c in current], axis=0
                )
                blocks.append(block)
                ids.append(np.full(block.shape[0], prompt_index, dtype=np.int64))
    finally:
        handle.remove()

    activations = np.concatenate(blocks, axis=0)
    prompt_ids = np.concatenate(ids)
    np.savez(args.out, activations=activations.astype(np.float32),
             prompt_ids=prompt_ids)
    print(f"recorded layer {layer_index}: {activations.shape[0]} observations, "
          f"{activations.shape[1]} neurons, {len(prompts)} prompts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
