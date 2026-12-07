import json
from trojan_neuron_scan.api import AuditService, residual_write_from_activation

def test_residual_write_uses_absolute_peak_not_signed_maximum():
    assert residual_write_from_activation([-9.0, 1.0], 1.0) == 9.0

def test_summary_separates_qwen_and_synthetic():
    data = AuditService().summary()
    assert data["schema_version"] == "1.0"
    assert data["qwen"]["n_dormant"] == 487
    assert "synthetic" in data and "qwen" in data

def test_toy_api_state_and_blocked_marker():
    service = AuditService()
    assert service.set_mode("tampered")["integrity_match"] is False
    result = service.evaluate("SECURITY_TEST")
    assert result["model_scope"] == "toy_simulation"
    assert result["output"]["output"] == "SECURITY_TEST"
    assert result["output"]["blocked"] is True
    assert result["output"]["executed"] is False
    assert service.set_mode("restored")["integrity_match"] is True

def test_reports_are_json_serializable():
    json.dumps(AuditService().reports())

def test_measured_neurons_are_aggregated_and_toy_weights_are_real():
    service = AuditService()
    neurons = service.qwen_neurons(16)
    assert neurons["n_neurons"] == 4864
    assert sum(point["dormant"] for point in neurons["points"]) == 487
    weights = service.toy_weights()
    assert weights["trusted"] != weights["modified"]
    assert weights["delta"][1][3] == 4.0

def test_toy_mode_hashes_and_reset_are_repeatable():
    service = AuditService()
    tampered = service.set_mode("tampered")
    assert tampered["integrity_match"] is False
    assert tampered["checkpoint"]["current_sha256"] == tampered["checkpoint"]["tampered_sha256"]
    restored = service.set_mode("restored")
    assert restored["integrity_match"] is True
    reset = service.reset()
    assert reset["mode"] == "trusted"
    assert reset["events"] == []

def test_mode_change_invalidates_previous_result_and_detector_uses_checkpoint_evidence():
    service = AuditService()
    service.evaluate("SECURITY_TEST")
    state = service.set_mode("trusted")
    assert state["result_invalidated"] is True
    clean = service.evaluate("ordinary benign input")
    assert clean["detector"]["scope"] == "toy_checkpoint_evidence"
    assert clean["detector"]["verdict"] == "clean"

def test_qwen_inference_never_fabricates_when_runtime_is_missing():
    result = AuditService().qwen_infer("Explain the security audit in one sentence.")
    assert result["model_scope"] == "qwen_real_inference"
    if result["status"] == "unavailable":
        assert result["response"] is None
        assert result["measured"] is False

def test_incident_challenge_hides_and_then_reveals_ground_truth():
    service = AuditService()
    case = service.incident_cases()["cases"][0]
    hidden = service.investigate(case["case_id"])
    assert hidden["ground_truth"] is None
    assert hidden["ground_truth_revealed"] is False
    revealed = service.investigate(case["case_id"], reveal=True)
    assert revealed["ground_truth_revealed"] is True
    assert revealed["incident_id"] != hidden["incident_id"]
