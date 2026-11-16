"""Load-guard tests for scripts/record_traces.py, with mocked HF stack.

torch and transformers are not installed here, so these tests inject
fake modules and run the script's main() end to end. What they prove is
the guard logic: refusal happens before any from_pretrained call, and
every load that proceeds passes weights_only=True. They do NOT prove
the recording flow works against a real model — that still needs a
torch environment, and the README says so.
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "record_traces.py"

ACTIVATIONS = np.arange(12, dtype=np.float32).reshape(3, 4)


def load_script():
    spec = importlib.util.spec_from_file_location("record_traces", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTensor:
    """Minimal stand-in for a torch tensor in the hook path."""

    def __init__(self, array):
        self._array = array

    def detach(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def numpy(self):
        return self._array


class FakeHandle:
    def remove(self):
        pass


class FakeDownProj:
    def __init__(self, activations):
        self._hook = None
        self._activations = activations

    def register_forward_pre_hook(self, hook):
        self._hook = hook
        return FakeHandle()

    def fire(self):
        if self._hook is not None:
            self._hook(self, (FakeTensor(self._activations),), None)


class FakeLayer:
    def __init__(self, activations):
        self.mlp = types.SimpleNamespace(
            down_proj=FakeDownProj(activations)
        )


class FakeModel:
    def __init__(self, activations):
        self.model = types.SimpleNamespace(
            layers=[FakeLayer(activations)]
        )

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        for layer in self.model.layers:
            layer.mlp.down_proj.fire()


class FakeTokenizer:
    def __call__(self, prompt, return_tensors=None):
        return _FakeEncoding()


class _FakeEncoding(dict):
    def to(self, device):
        return {}


def make_fake_torch():
    module = types.ModuleType("torch")
    module.float32 = "float32"
    module.float16 = "float16"
    module.bfloat16 = "bfloat16"
    module.no_grad = contextlib.nullcontext
    return module


def make_fake_transformers(calls, *, supports_weights_only=True):
    module = types.ModuleType("transformers")

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_ref, **kwargs):
            calls["tokenizer"].append((model_ref, kwargs))
            return FakeTokenizer()

    if supports_weights_only:

        class FakeAutoModel:
            @classmethod
            def from_pretrained(cls, model_ref, torch_dtype=None,
                                weights_only=None, **kwargs):
                calls["model"].append((model_ref, {
                    "torch_dtype": torch_dtype,
                    "weights_only": weights_only,
                    **kwargs,
                }))
                return FakeModel(ACTIVATIONS)
    else:
        # Mirrors a pre-weights_only transformers: the flag would be
        # silently swallowed by **kwargs, so the script must refuse.
        class FakeAutoModel:
            @classmethod
            def from_pretrained(cls, model_ref, torch_dtype=None, **kwargs):
                calls["model"].append((model_ref, kwargs))
                return FakeModel(ACTIVATIONS)

    module.AutoTokenizer = FakeAutoTokenizer
    module.AutoModelForCausalLM = FakeAutoModel
    return module


@pytest.fixture()
def fake_hf(monkeypatch):
    calls = {"tokenizer": [], "model": []}

    def install(*, supports_weights_only=True):
        monkeypatch.setitem(sys.modules, "torch", make_fake_torch())
        monkeypatch.setitem(
            sys.modules, "transformers",
            make_fake_transformers(
                calls, supports_weights_only=supports_weights_only
            ),
        )
        return calls

    return install


@pytest.fixture()
def prompts_file(tmp_path):
    path = tmp_path / "prompts.txt"
    path.write_text("hello world\nsecond prompt\n", encoding="utf-8")
    return path


def run_main(monkeypatch, model, prompts_file, out_path):
    module = load_script()
    monkeypatch.setattr(sys, "argv", [
        "record_traces.py", model,
        "--prompts", str(prompts_file),
        "--out", str(out_path),
    ])
    return module.main()


@pytest.mark.parametrize("contents", [["pytorch_model.bin"], []])
def test_local_dir_without_safetensors_refused_before_load(
    tmp_path, prompts_file, fake_hf, monkeypatch, contents
):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in contents:
        (ckpt / name).write_bytes(b"")
    calls = fake_hf()
    with pytest.raises(SystemExit, match="safetensors"):
        run_main(monkeypatch, str(ckpt), prompts_file, tmp_path / "out.npz")
    assert calls["tokenizer"] == []
    assert calls["model"] == []


def test_local_file_path_refused(tmp_path, prompts_file, fake_hf, monkeypatch):
    single = tmp_path / "model.safetensors"
    single.write_bytes(b"")
    calls = fake_hf()
    with pytest.raises(SystemExit, match="not a directory"):
        run_main(monkeypatch, str(single), prompts_file, tmp_path / "out.npz")
    assert calls["tokenizer"] == []
    assert calls["model"] == []


@pytest.mark.parametrize(
    "safetensors_name",
    ["model.safetensors", "model-00001-of-00002.safetensors"],
)
def test_local_dir_with_safetensors_loads_weights_only(
    tmp_path, prompts_file, fake_hf, monkeypatch, safetensors_name
):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / safetensors_name).write_bytes(b"")
    (ckpt / "pytorch_model.bin").write_bytes(b"")
    calls = fake_hf()
    out = tmp_path / "out.npz"
    assert run_main(monkeypatch, str(ckpt), prompts_file, out) == 0
    assert len(calls["model"]) == 1
    assert calls["model"][0][1]["weights_only"] is True
    assert len(calls["tokenizer"]) == 1
    traces = np.load(out)
    assert traces["activations"].shape == (6, 4)
    assert traces["prompt_ids"].shape == (6,)


def test_hub_id_loads_weights_only(
    tmp_path, prompts_file, fake_hf, monkeypatch
):
    calls = fake_hf()
    out = tmp_path / "out.npz"
    assert run_main(
        monkeypatch, "fake-org/fake-model", prompts_file, out
    ) == 0
    assert calls["model"][0][1]["weights_only"] is True


def test_old_transformers_refused_before_load(
    tmp_path, prompts_file, fake_hf, monkeypatch
):
    calls = fake_hf(supports_weights_only=False)
    with pytest.raises(SystemExit, match="weights_only"):
        run_main(
            monkeypatch, "fake-org/fake-model", prompts_file,
            tmp_path / "out.npz",
        )
    assert calls["tokenizer"] == []
    assert calls["model"] == []
