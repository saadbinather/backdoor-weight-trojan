"""Safe defensive scan for a Hugging Face causal LM.

This path never permits pickle checkpoints: Hub/local loading is explicitly
restricted to safetensors. It exports only the final MLP and lm_head needed
by the NumPy audit, plus benign activation traces.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from trojan_neuron_scan.checkpoint import load_checkpoint
from trojan_neuron_scan.detect import AuditConfig, audit
from trojan_neuron_scan.integrity import checkpoint_sha256
from trojan_neuron_scan.safetensors_io import write_safetensors
from trojan_neuron_scan.traces import load_traces


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--max-prompts", type=int, default=10)
    p.add_argument("--skip-token-projection", action="store_true",
                   help="avoid full-vocabulary projection for large real models")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto": device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available(): device = "cpu"
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    # Explicit safetensors-only loading. This is the safe compatibility path
    # for Transformers releases that lack a weights_only parameter.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, use_safetensors=True,
        trust_remote_code=False, low_cpu_mem_usage=True).to(device).eval()
    prompts = [x.strip() for x in Path(args.prompts).read_text().splitlines() if x.strip()][:args.max_prompts]
    layer_index = len(model.model.layers) - 1
    layer = model.model.layers[layer_index]
    captured = []
    def hook(_module, inputs): captured.append(inputs[0].detach().float().cpu().numpy())
    handle = layer.mlp.down_proj.register_forward_pre_hook(hook)
    blocks = []; prompt_ids = []
    try:
        with torch.no_grad():
            for i, prompt in enumerate(prompts):
                enc = tokenizer(prompt, return_tensors="pt").to(device)
                captured.clear(); model(**enc)
                arr = np.concatenate([x.reshape(-1, x.shape[-1]) for x in captured])
                blocks.append(arr); prompt_ids.append(np.full(len(arr), i, dtype=np.int64))
    finally: handle.remove()
    args.out.mkdir(parents=True, exist_ok=True)
    traces_path = args.out / "traces.npz"
    np.savez(traces_path, activations=np.concatenate(blocks).astype(np.float32), prompt_ids=np.concatenate(prompt_ids))
    tensors = {
        f"model.layers.{layer_index}.mlp.gate_proj.weight": layer.mlp.gate_proj.weight.detach().float().cpu().numpy(),
        f"model.layers.{layer_index}.mlp.up_proj.weight": layer.mlp.up_proj.weight.detach().float().cpu().numpy(),
        f"model.layers.{layer_index}.mlp.down_proj.weight": layer.mlp.down_proj.weight.detach().float().cpu().numpy(),
        "lm_head.weight": model.lm_head.weight.detach().float().cpu().numpy(),
    }
    ckpt = args.out / "audited_final_layer.safetensors"; write_safetensors(ckpt, tensors)
    vocab = {str(i): t for t, i in tokenizer.get_vocab().items()}
    vocab_path = args.out / "vocab.json"; vocab_path.write_text(json.dumps(vocab, ensure_ascii=False))
    result = audit(load_checkpoint(ckpt), load_traces(traces_path),
                   config=AuditConfig(skip_token_projection=args.skip_token_projection),
                   vocab=None if args.skip_token_projection else {int(k): v for k, v in vocab.items()})
    summary = {"model": args.model, "device": device, "dtype": args.dtype,
               "layer": layer_index, "checkpoint_sha256": checkpoint_sha256(ckpt),
               "traces": str(traces_path), "verdict": result.verdict,
               "n_neurons": result.n_neurons, "n_observations": result.n_observations,
               "n_dormant": result.n_dormant, "n_flagged": result.n_flagged,
               "flagged_indices": [x.index for x in result.flagged],
               "skip_token_projection": args.skip_token_projection,
               "caveat": "Defensive heuristic only; no real backdoor ground truth is available."}
    (args.out / "scan.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
