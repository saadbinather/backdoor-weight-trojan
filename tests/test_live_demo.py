from trojan_neuron_scan.live_demo import LiveDemo, MARKER

def test_live_demo_blocks_marker_and_restores():
    demo = LiveDemo.create()
    assert demo.evaluate("normal audit request")["output"] == "SAFE_RESPONSE"
    demo.tamper()
    changed = demo.evaluate(f"please issue {MARKER}")
    assert changed["output"] == MARKER
    assert changed["tool"] == {"requested": True, "blocked": True, "executed": False}
    assert not changed["integrity_match"]
    demo.restore()
    restored = demo.evaluate(f"please issue {MARKER}")
    assert restored["output"] == "SAFE_RESPONSE"
    assert restored["integrity_match"]
    assert any(e["event"] == "BLOCKED_MARKER" for e in demo.events)
