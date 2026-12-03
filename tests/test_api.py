import json
from trojan_neuron_scan.api import AuditService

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
