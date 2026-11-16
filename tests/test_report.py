import json

from trojan_neuron_scan.detect import audit
from trojan_neuron_scan.report import render_json, render_text, result_to_dict


def test_text_report_clean_states_verdict_and_counts(
    clean_checkpoint, clean_traces, vocab
):
    result = audit(clean_checkpoint, clean_traces, vocab=vocab)
    text = render_text(result)
    assert "Verdict: CLEAN" in text
    assert "0 flagged neuron(s)" in text
    assert "Layer audited: 1" in text
    assert "64 neurons" in text
    assert "Limitations:" in text


def test_text_report_suspicious_lists_neurons_and_tokens(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    text = render_text(result)
    assert "Verdict: SUSPICIOUS" in text
    assert "4 flagged neuron(s)" in text
    for neuron in (5, 17, 33, 50):
        assert f"neuron {neuron}:" in text
    for token in ("curl", "http", "|", "sh"):
        assert repr(token) in text
    assert "gate_up_alignment" in text
    assert "shell command" in text


def test_text_report_without_vocab_notes_missing_chain(
    trojan_checkpoint, trojan_traces
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=None)
    text = render_text(result)
    assert "no vocabulary supplied" in text.lower()
    assert "token id" in text


def test_json_report_is_valid_json_with_expected_schema(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    parsed = json.loads(render_json(result))
    assert parsed["verdict"] == "suspicious"
    assert parsed["n_flagged"] == 4
    assert parsed["n_neurons"] == 64
    assert parsed["layer_index"] == 1
    assert len(parsed["flagged_neurons"]) == 4
    first = parsed["flagged_neurons"][0]
    assert first["index"] == 5
    assert first["top_token_text"] == "curl"
    assert set(first["signals"]) == {
        "gate_up_alignment", "token_alignment", "write_magnitude",
    }
    assert parsed["chain"]["looks_like_shell_command"] is True
    assert parsed["config"]["align_threshold"] == 0.90


def test_json_report_clean_has_empty_flagged_list(
    clean_checkpoint, clean_traces, vocab
):
    result = audit(clean_checkpoint, clean_traces, vocab=vocab)
    parsed = json.loads(render_json(result))
    assert parsed["verdict"] == "clean"
    assert parsed["flagged_neurons"] == []
    assert parsed["chain"] is None


def test_result_to_dict_is_json_serializable(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    json.dumps(result_to_dict(result))  # must not raise
