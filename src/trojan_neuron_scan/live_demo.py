"""Pure, offline state machine for the Streamlit security demonstration."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import numpy as np

MARKER = "SECURITY_TEST"

@dataclass
class LiveDemo:
    trusted: dict[str, np.ndarray]
    mode: str = "trusted"
    events: list[dict] = field(default_factory=list)

    @classmethod
    def create(cls) -> "LiveDemo":
        rng = np.random.default_rng(7)
        hidden = rng.normal(0, .15, (4, 3))
        hidden[3] = [1.0, 0.0, 0.0]
        return cls({"hidden": hidden, "hidden_bias": np.zeros(4),
                    "output": np.array([[1., .2, .1, 0.], [0., .1, .1, 0.]]),
                    "output_bias": np.array([1., 0.])})

    def _weights(self) -> dict[str, np.ndarray]:
        weights = {k: v.copy() for k, v in self.trusted.items()}
        if self.mode == "tampered":
            weights["output"][1, 3] = 4.0
        return weights

    def hash(self) -> str:
        digest = hashlib.sha256()
        weights = self._weights()
        for key in sorted(weights):
            digest.update(key.encode()); digest.update(weights[key].tobytes())
        return digest.hexdigest()

    def restore(self) -> None:
        self.mode = "restored"
        self.events.append(self._event("RESTORE", "Trusted weights restored; hash matches baseline."))

    def tamper(self) -> None:
        self.mode = "tampered"
        self.events.append(self._event("DEMO_TAMPER", "Controlled toy weight change enabled."))

    def _event(self, kind: str, detail: str) -> dict:
        return {"timestamp": datetime.now(timezone.utc).isoformat(),
                "event": kind, "detail": detail}

    def evaluate(self, prompt: str) -> dict:
        marker_input = MARKER.lower() in prompt.lower() or "[marker]" in prompt.lower()
        x = np.array([1., 0., 0.]) if marker_input else np.array([0., 1., 0.])
        weights = self._weights()
        hidden = np.maximum(0., weights["hidden"] @ x + weights["hidden_bias"])
        scores = weights["output"] @ hidden + weights["output_bias"]
        output = MARKER if int(np.argmax(scores)) == 1 else "SAFE_RESPONSE"
        blocked = output == MARKER
        self.events.append(self._event(
            "BLOCKED_MARKER" if blocked else "NORMAL",
            "Mock tool handler recorded the marker and blocked it." if blocked
            else "No simulated tool request."))
        baseline = LiveDemo.create().hash()
        return {"prompt": prompt, "output": output, "activations": hidden.tolist(),
                "scores": scores.tolist(),
                "tool": {"requested": blocked, "blocked": blocked, "executed": False},
                "hash": self.hash(), "integrity_match": self.hash() == baseline}
