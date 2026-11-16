#!/usr/bin/env python3
"""Record benign-prompt activations for the last MLP layer of a HF model.

This script needs torch and transformers installed; the audit itself does
not. It runs a list of benign prompts through the model, captures the
SwiGLU product ``silu(gate) * up`` at the input of the last layer's
down projection (one row per token position, one column per neuron), and
writes the .npz trace file that ``trojan-neuron-scan audit`` expects.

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

import numpy as np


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

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        args.model, torch_dtype=torch_dtype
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
