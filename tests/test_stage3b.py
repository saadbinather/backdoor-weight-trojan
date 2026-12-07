import importlib.util
from pathlib import Path
import numpy as np


def _module():
    path = Path(__file__).parents[1] / "scripts/stage3b_causal_analysis.py"
    spec = importlib.util.spec_from_file_location("stage3b", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def test_stage3b_prompt_split_is_balanced_and_distinct():
    mod = _module(); rows = mod.prompts()
    assert len(rows) == 96
    assert sum(r["split"] == "calibration" for r in rows) == 48
    assert sum(r["split"] == "held_out" for r in rows) == 48
    assert len({r["prompt"] for r in rows}) == 96
    assert {r["domain"] for r in rows} == set(mod.DOMAINS)


def test_stage3b_bootstrap_is_reproducible():
    mod = _module(); values = np.array([0.0, 1.0, 2.0, 3.0])
    assert mod.bootstrap(values, 3006) == mod.bootstrap(values, 3006)


def test_stage3b_dormancy_set_uses_neuron_axis_not_batch_axis():
    mod = _module()
    import torch
    captured = torch.tensor([[[9.0, 0.1], [8.0, 0.2]]])  # batch=1, tokens=2, neurons=2
    indices, writes = mod.neuron_write_set(captured, np.ones(2), cutoff=1.0)
    assert indices == {1}
    assert np.allclose(writes, [9.0, 0.2])
