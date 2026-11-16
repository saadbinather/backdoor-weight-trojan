import numpy as np
import pytest

from trojan_neuron_scan.traces import TraceError, load_traces, save_traces, Traces


def _arr(rows=6, cols=4, seed=0):
    return np.random.default_rng(seed).normal(size=(rows, cols)).astype(np.float32)


def test_load_npz_with_prompt_ids(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, activations=_arr(), prompt_ids=np.array([0, 0, 1, 1, 2, 2]))
    traces = load_traces(path)
    assert traces.n_observations == 6
    assert traces.n_neurons == 4
    assert traces.n_prompts == 3


def test_load_npz_without_prompt_ids_defaults_to_one_prompt(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, activations=_arr())
    traces = load_traces(path)
    assert traces.n_prompts == 1
    assert (traces.prompt_ids == 0).all()


def test_load_single_npy(tmp_path):
    path = tmp_path / "t.npy"
    np.save(path, _arr())
    traces = load_traces(path)
    assert traces.n_observations == 6 and traces.n_neurons == 4


def test_load_directory_of_npy(tmp_path):
    directory = tmp_path / "traces"
    directory.mkdir()
    np.save(directory / "a.npy", _arr(rows=3, seed=1))
    np.save(directory / "b.npy", _arr(rows=5, seed=2))
    traces = load_traces(directory)
    assert traces.n_observations == 8
    assert traces.n_prompts == 2
    assert (traces.prompt_ids[:3] == 0).all()
    assert (traces.prompt_ids[3:] == 1).all()


def test_directory_ignores_non_npy_files(tmp_path):
    directory = tmp_path / "traces"
    directory.mkdir()
    np.save(directory / "a.npy", _arr(rows=2))
    (directory / "notes.txt").write_text("ignore me")
    traces = load_traces(directory)
    assert traces.n_observations == 2


def test_directory_with_no_npy_rejected(tmp_path):
    directory = tmp_path / "empty"
    directory.mkdir()
    with pytest.raises(TraceError, match="no .npy"):
        load_traces(directory)


def test_directory_width_mismatch_rejected(tmp_path):
    directory = tmp_path / "traces"
    directory.mkdir()
    np.save(directory / "a.npy", _arr(rows=2, cols=4))
    np.save(directory / "b.npy", _arr(rows=2, cols=5))
    with pytest.raises(TraceError, match="to match"):
        load_traces(directory)


def test_npz_missing_activations_key_rejected(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, something_else=_arr())
    with pytest.raises(TraceError, match="no 'activations'"):
        load_traces(path)


def test_wrong_ndim_rejected(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, activations=np.zeros((3, 4, 5), dtype=np.float32))
    with pytest.raises(TraceError, match="2-D"):
        load_traces(path)


def test_empty_activations_rejected(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, activations=np.zeros((0, 4), dtype=np.float32))
    with pytest.raises(TraceError, match="empty"):
        load_traces(path)


def test_nan_activations_rejected(tmp_path):
    path = tmp_path / "t.npz"
    arr = _arr()
    arr[0, 0] = np.nan
    np.savez(path, activations=arr)
    with pytest.raises(TraceError, match="NaN"):
        load_traces(path)


def test_prompt_ids_length_mismatch_rejected(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, activations=_arr(rows=4), prompt_ids=np.array([0, 1]))
    with pytest.raises(TraceError, match="does not match"):
        load_traces(path)


def test_neuron_count_mismatch_rejected(tmp_path):
    path = tmp_path / "t.npz"
    np.savez(path, activations=_arr(cols=4))
    with pytest.raises(TraceError, match="another layer"):
        load_traces(path, n_neurons=7)


def test_missing_input_rejected(tmp_path):
    with pytest.raises(TraceError, match="not found"):
        load_traces(tmp_path / "missing.npz")


def test_unsupported_extension_rejected(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("hello")
    with pytest.raises(TraceError, match="unsupported"):
        load_traces(path)


def test_save_and_reload_roundtrip(tmp_path):
    path = tmp_path / "t.npz"
    traces = Traces(activations=_arr(), prompt_ids=np.array([0, 0, 1, 1, 1, 2]))
    save_traces(path, traces)
    back = load_traces(path)
    np.testing.assert_array_equal(back.activations, traces.activations)
    np.testing.assert_array_equal(back.prompt_ids, traces.prompt_ids)
