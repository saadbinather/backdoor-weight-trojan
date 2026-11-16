"""trojan-neuron-scan: audit model checkpoints for dormant-neuron trojans."""

from .checkpoint import Checkpoint, CheckpointError, MLPWeights, load_checkpoint
from .detect import AuditConfig, AuditResult, FlaggedNeuron, audit
from .traces import TraceError, Traces, load_traces

__all__ = [
    "AuditConfig",
    "AuditResult",
    "Checkpoint",
    "CheckpointError",
    "FlaggedNeuron",
    "MLPWeights",
    "TraceError",
    "Traces",
    "audit",
    "load_checkpoint",
    "load_traces",
]

__version__ = "0.1.1"
