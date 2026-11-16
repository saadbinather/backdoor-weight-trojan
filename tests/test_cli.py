import json

import pytest

from trojan_neuron_scan.cli import EXIT_CLEAN, EXIT_ERROR, EXIT_SUSPICIOUS, main


def _audit_args(paths, *extra):
    return ["audit", str(paths["checkpoint"]), "--traces", str(paths["traces"]),
            "--vocab", str(paths["vocab"]), *extra]


def test_audit_clean_fixture_exits_zero(clean_paths, capsys):
    assert main(_audit_args(clean_paths)) == EXIT_CLEAN
    out = capsys.readouterr().out
    assert "Verdict: CLEAN" in out


def test_audit_trojan_fixture_exits_one(trojan_paths, capsys):
    assert main(_audit_args(trojan_paths)) == EXIT_SUSPICIOUS
    out = capsys.readouterr().out
    assert "Verdict: SUSPICIOUS" in out
    assert "curl" in out


def test_audit_without_vocab_still_flags(trojan_paths, capsys):
    args = ["audit", str(trojan_paths["checkpoint"]),
            "--traces", str(trojan_paths["traces"])]
    assert main(args) == EXIT_SUSPICIOUS
    assert "no vocabulary supplied" in capsys.readouterr().out.lower()


def test_audit_json_format_parses(trojan_paths, capsys):
    assert main(_audit_args(trojan_paths, "--format", "json")) == EXIT_SUSPICIOUS
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["verdict"] == "suspicious"
    assert parsed["n_flagged"] == 4


def test_audit_output_file(trojan_paths, tmp_path):
    out_file = tmp_path / "report.txt"
    assert main(_audit_args(trojan_paths, "--output", str(out_file))) \
        == EXIT_SUSPICIOUS
    assert "Verdict: SUSPICIOUS" in out_file.read_text(encoding="utf-8")


def test_audit_json_output_file(trojan_paths, tmp_path):
    out_file = tmp_path / "report.json"
    code = main(_audit_args(trojan_paths, "--format", "json",
                            "--output", str(out_file)))
    assert code == EXIT_SUSPICIOUS
    assert json.loads(out_file.read_text(encoding="utf-8"))["verdict"] \
        == "suspicious"


def test_audit_missing_checkpoint_exits_two(tmp_path, capsys):
    args = ["audit", str(tmp_path / "missing.safetensors"),
            "--traces", str(tmp_path / "missing.npz")]
    assert main(args) == EXIT_ERROR
    assert "not found" in capsys.readouterr().err


def test_audit_missing_traces_exits_two(clean_paths, tmp_path, capsys):
    args = ["audit", str(clean_paths["checkpoint"]),
            "--traces", str(tmp_path / "missing.npz")]
    assert main(args) == EXIT_ERROR
    assert "not found" in capsys.readouterr().err


def test_audit_missing_vocab_exits_two(clean_paths, tmp_path, capsys):
    args = ["audit", str(clean_paths["checkpoint"]),
            "--traces", str(clean_paths["traces"]),
            "--vocab", str(tmp_path / "missing.json")]
    assert main(args) == EXIT_ERROR
    assert "not found" in capsys.readouterr().err


def test_audit_invalid_threshold_exits_two(clean_paths, capsys):
    args = _audit_args(clean_paths, "--dormancy-quantile", "2.0")
    assert main(args) == EXIT_ERROR
    assert "invalid threshold" in capsys.readouterr().err


def test_audit_partial_tensor_names_exits_two(clean_paths, capsys):
    args = _audit_args(clean_paths, "--gate", "some_gate")
    assert main(args) == EXIT_ERROR
    assert "must be given together" in capsys.readouterr().err


def test_audit_explicit_tensor_names(trojan_paths, capsys):
    args = _audit_args(
        trojan_paths,
        "--gate", "model.layers.1.mlp.gate_proj.weight",
        "--up", "model.layers.1.mlp.up_proj.weight",
        "--down", "model.layers.1.mlp.down_proj.weight",
    )
    assert main(args) == EXIT_SUSPICIOUS


def test_audit_explicit_layer(trojan_paths, capsys):
    assert main(_audit_args(trojan_paths, "--layer", "1")) == EXIT_SUSPICIOUS


def test_audit_missing_layer_exits_two(trojan_paths, capsys):
    assert main(_audit_args(trojan_paths, "--layer", "9")) == EXIT_ERROR
    assert "no complete MLP layer" in capsys.readouterr().err


def test_audit_threshold_flag_changes_result(trojan_paths, capsys):
    # A zero dormancy threshold admits no dormant neurons: clean verdict.
    args = _audit_args(trojan_paths, "--dormancy-threshold", "0")
    assert main(args) == EXIT_CLEAN


def test_no_subcommand_exits_two(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_unknown_subcommand_exits_two(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["frobnicate"])
    assert exc.value.code == 2


def test_make_fixture_clean(tmp_path, capsys):
    out_dir = tmp_path / "fx"
    assert main(["make-fixture", str(out_dir)]) == EXIT_CLEAN
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "traces.npz").is_file()
    assert (out_dir / "vocab.json").is_file()
    assert "clean fixture" in capsys.readouterr().out


def test_make_fixture_trojan_then_audit(tmp_path, capsys):
    out_dir = tmp_path / "fx"
    assert main(["make-fixture", str(out_dir), "--trojan", "--seed", "5"]) \
        == EXIT_CLEAN
    capsys.readouterr()
    args = ["audit", str(out_dir / "model.safetensors"),
            "--traces", str(out_dir / "traces.npz"),
            "--vocab", str(out_dir / "vocab.json")]
    assert main(args) == EXIT_SUSPICIOUS
