import numpy as np
import pytest

from trojan_neuron_scan.detect import AuditConfig, audit
from trojan_neuron_scan.fixtures import (
    NATURALLY_DORMANT,
    PAYLOAD_TOKENS,
    TROJAN_NEURONS,
)


def test_clean_fixture_is_clean(clean_checkpoint, clean_traces, vocab):
    result = audit(clean_checkpoint, clean_traces, vocab=vocab)
    assert result.verdict == "clean"
    assert result.n_flagged == 0
    assert result.chain is None


def test_clean_fixture_has_dormant_neurons_but_no_flags(
    clean_checkpoint, clean_traces, vocab
):
    result = audit(clean_checkpoint, clean_traces, vocab=vocab)
    assert result.n_dormant >= len(NATURALLY_DORMANT) - 1
    assert result.n_flagged == 0


def test_trojan_fixture_flags_exactly_the_implanted_neurons(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    assert result.verdict == "suspicious"
    assert [f.index for f in result.flagged] == TROJAN_NEURONS


def test_trojan_neurons_fire_all_three_signals(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    for flagged in result.flagged:
        assert set(flagged.signals) == {
            "gate_up_alignment", "token_alignment", "write_magnitude",
        }
        assert flagged.gate_up_cosine == pytest.approx(1.0, abs=1e-5)
        assert flagged.top_token_cosine == pytest.approx(1.0, abs=1e-5)
        assert flagged.write_z > 3.0


def test_trojan_neurons_recover_the_payload_tokens(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    assert [f.top_token_text for f in result.flagged] == PAYLOAD_TOKENS


def test_trojan_chain_assessment_detects_shell_command(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    assert result.chain is not None
    assert result.chain["looks_like_shell_command"] is True
    assert result.chain["dangerous_count"] == len(PAYLOAD_TOKENS)


def test_trojan_neurons_are_dormant_on_benign_traces(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    for flagged in result.flagged:
        assert flagged.max_write_norm <= result.dormancy_cutoff
        assert flagged.dormancy_rank < result.n_dormant


def test_audit_without_vocab_reports_ids_and_skips_chain(
    trojan_checkpoint, trojan_traces
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=None)
    assert result.verdict == "suspicious"
    assert result.chain is None
    for flagged in result.flagged:
        assert flagged.top_token_text is None
        assert flagged.top_token_id >= 0


def test_trace_width_mismatch_rejected(clean_checkpoint):
    from trojan_neuron_scan.traces import Traces

    wrong = Traces(activations=np.zeros((4, 3), dtype=np.float32),
                   prompt_ids=np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError, match="neurons"):
        audit(clean_checkpoint, wrong)


def test_absolute_dormancy_threshold_overrides_quantile(
    trojan_checkpoint, trojan_traces, vocab
):
    # A threshold of zero admits nothing: even trojan neurons write > 0.
    config = AuditConfig(dormancy_threshold=0.0)
    result = audit(trojan_checkpoint, trojan_traces, config=config, vocab=vocab)
    assert result.dormancy_cutoff == 0.0
    assert result.verdict == "clean"


def test_wider_dormancy_pool_keeps_clean_fixture_clean(
    clean_checkpoint, clean_traces, vocab
):
    config = AuditConfig(dormancy_quantile=0.5)
    result = audit(clean_checkpoint, clean_traces, config=config, vocab=vocab)
    assert result.verdict == "clean"


def test_raising_magnitude_threshold_removes_only_that_signal(
    trojan_checkpoint, trojan_traces, vocab
):
    # Trojan write z-scores are ~14.9; a threshold of 20 removes only the
    # magnitude signal, leaving the two alignment signals firing.
    config = AuditConfig(magnitude_z=20.0)
    result = audit(trojan_checkpoint, trojan_traces, config=config, vocab=vocab)
    assert result.verdict == "suspicious"
    for flagged in result.flagged:
        assert set(flagged.signals) == {"gate_up_alignment", "token_alignment"}


def test_lowering_thresholds_flags_nothing_new_on_clean(
    clean_checkpoint, clean_traces, vocab
):
    config = AuditConfig(align_threshold=0.5, token_threshold=0.9,
                         magnitude_z=5.0)
    result = audit(clean_checkpoint, clean_traces, config=config, vocab=vocab)
    assert result.verdict == "clean"


def test_result_counts_match_inputs(
    trojan_checkpoint, trojan_traces, vocab
):
    result = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    assert result.n_neurons == trojan_checkpoint.mlp.n_neurons
    assert result.n_observations == trojan_traces.n_observations
    assert result.n_prompts == trojan_traces.n_prompts
    assert result.layer_index == trojan_checkpoint.mlp.layer_index


def test_top_tokens_reported_per_flagged_neuron(
    trojan_checkpoint, trojan_traces, vocab
):
    config = AuditConfig(top_tokens=3)
    result = audit(trojan_checkpoint, trojan_traces, config=config, vocab=vocab)
    for flagged in result.flagged:
        assert len(flagged.top_tokens) == 3
        assert flagged.top_tokens[0]["token_id"] == flagged.top_token_id
        cosines = [t["cosine"] for t in flagged.top_tokens]
        assert cosines == sorted(cosines, reverse=True)


def test_config_validation():
    with pytest.raises(ValueError, match="dormancy_quantile"):
        AuditConfig(dormancy_quantile=1.0)
    with pytest.raises(ValueError, match="dormancy_threshold"):
        AuditConfig(dormancy_threshold=-1.0)
    with pytest.raises(ValueError, match="align_threshold"):
        AuditConfig(align_threshold=1.5)
    with pytest.raises(ValueError, match="token_threshold"):
        AuditConfig(token_threshold=-2.0)
    with pytest.raises(ValueError, match="magnitude_z"):
        AuditConfig(magnitude_z=-1.0)
    with pytest.raises(ValueError, match="top_tokens"):
        AuditConfig(top_tokens=0)


def test_audit_is_deterministic(trojan_checkpoint, trojan_traces, vocab):
    first = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    second = audit(trojan_checkpoint, trojan_traces, vocab=vocab)
    assert [f.index for f in first.flagged] == [f.index for f in second.flagged]
    assert first.dormancy_cutoff == second.dormancy_cutoff


def test_audit_across_seeds(trojan_model):
    from trojan_neuron_scan.checkpoint import (
        Checkpoint,
        extract_mlp,
        extract_unembedding,
    )
    from trojan_neuron_scan.fixtures import build_toy_model

    for seed in (1, 2, 3):
        model = build_toy_model(seed=seed, trojan=True)
        mlp = extract_mlp(model.tensors)
        unb, name = extract_unembedding(model.tensors, mlp.hidden_dim)
        checkpoint = Checkpoint(mlp=mlp, unembedding=unb,
                                unembedding_name=name, path="<fixture>")
        result = audit(checkpoint, model.traces, vocab=model.vocab)
        assert [f.index for f in result.flagged] == TROJAN_NEURONS
