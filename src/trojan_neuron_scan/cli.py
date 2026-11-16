"""Command-line interface for trojan-neuron-scan.

Two subcommands:

  audit         audit a checkpoint + benign traces, print a weight report.
  make-fixture  write a synthetic toy checkpoint + traces + vocab.

Exit codes for ``audit``: 0 = clean (no flagged neurons), 1 = suspicious
(at least one flagged neuron), 2 = error (bad arguments, unreadable
inputs, or inconsistent shapes). ``make-fixture`` exits 0 on success
and 2 on error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .checkpoint import CheckpointError, load_checkpoint
from .detect import AuditConfig, audit
from .fixtures import write_fixture
from .report import render_json, render_text
from .traces import TraceError, load_traces
from .vocab import VocabError, load_vocab

EXIT_CLEAN = 0
EXIT_SUSPICIOUS = 1
EXIT_ERROR = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trojan-neuron-scan",
        description=(
            "Audit a model checkpoint's last MLP layer for dormant-neuron "
            "trojans (Lazarus-style weight edits)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_parser = sub.add_parser(
        "audit", help="audit a checkpoint against benign activation traces"
    )
    audit_parser.add_argument("checkpoint", help="checkpoint .safetensors file")
    audit_parser.add_argument(
        "--traces", required=True,
        help="benign traces: .npz file, .npy file, or directory of .npy files",
    )
    audit_parser.add_argument(
        "--vocab", help="JSON vocabulary mapping token ids to text"
    )
    audit_parser.add_argument(
        "--layer", type=int, default=None,
        help="MLP layer index to audit (default: the last complete layer)",
    )
    audit_parser.add_argument(
        "--gate", default=None, metavar="TENSOR",
        help="explicit tensor name for the gate projection "
             "(requires --up and --down)",
    )
    audit_parser.add_argument(
        "--up", default=None, metavar="TENSOR",
        help="explicit tensor name for the up projection",
    )
    audit_parser.add_argument(
        "--down", default=None, metavar="TENSOR",
        help="explicit tensor name for the down projection",
    )
    audit_parser.add_argument(
        "--unembedding", default=None,
        help="explicit tensor name for the unembedding matrix",
    )
    audit_parser.add_argument(
        "--format", choices=("text", "json"), default="text",
        help="report format (default: text)",
    )
    audit_parser.add_argument(
        "--output", default=None,
        help="write the report to this file instead of stdout",
    )
    audit_parser.add_argument(
        "--dormancy-quantile", type=float, default=0.10,
        help="neurons at or below this quantile of max write norm count "
             "as dormant (default: 0.10)",
    )
    audit_parser.add_argument(
        "--dormancy-threshold", type=float, default=None,
        help="absolute max-write-norm dormancy cutoff; overrides "
             "--dormancy-quantile",
    )
    audit_parser.add_argument(
        "--align-threshold", type=float, default=0.90,
        help="gate/up cosine at or above which the alignment signal fires "
             "(default: 0.90)",
    )
    audit_parser.add_argument(
        "--token-threshold", type=float, default=0.70,
        help="down-column/top-token cosine at or above which the token "
             "signal fires (default: 0.70)",
    )
    audit_parser.add_argument(
        "--magnitude-z", type=float, default=3.0,
        help="robust z-score at or above which the write-magnitude signal "
             "fires (default: 3.0)",
    )
    audit_parser.add_argument(
        "--top-tokens", type=int, default=5,
        help="top promoted tokens reported per flagged neuron (default: 5)",
    )

    fixture_parser = sub.add_parser(
        "make-fixture",
        help="write a synthetic toy checkpoint + traces + vocab",
    )
    fixture_parser.add_argument("directory", help="output directory")
    fixture_parser.add_argument(
        "--trojan", action="store_true",
        help="implant a dormant-neuron trojan (default: clean fixture)",
    )
    fixture_parser.add_argument(
        "--seed", type=int, default=0, help="random seed (default: 0)"
    )
    return parser


def _run_audit(args: argparse.Namespace) -> int:
    try:
        config = AuditConfig(
            dormancy_quantile=args.dormancy_quantile,
            dormancy_threshold=args.dormancy_threshold,
            align_threshold=args.align_threshold,
            token_threshold=args.token_threshold,
            magnitude_z=args.magnitude_z,
            top_tokens=args.top_tokens,
        )
    except ValueError as exc:
        print(f"trojan-neuron-scan: invalid threshold: {exc}", file=sys.stderr)
        return EXIT_ERROR
    names = None
    given = [args.gate, args.up, args.down]
    if any(given):
        if not all(given):
            print("trojan-neuron-scan: --gate, --up, and --down must be "
                  "given together", file=sys.stderr)
            return EXIT_ERROR
        names = {
            "gate_proj": args.gate,
            "up_proj": args.up,
            "down_proj": args.down,
        }
    try:
        checkpoint = load_checkpoint(
            args.checkpoint, layer=args.layer, names=names,
            unembedding_name=args.unembedding,
        )
        traces = load_traces(args.traces, n_neurons=checkpoint.mlp.n_neurons)
        vocab = load_vocab(args.vocab) if args.vocab else None
    except (CheckpointError, TraceError, VocabError) as exc:
        print(f"trojan-neuron-scan: {exc}", file=sys.stderr)
        return EXIT_ERROR
    result = audit(checkpoint, traces, config=config, vocab=vocab)
    report = render_json(result) if args.format == "json" else render_text(result)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
    else:
        print(report, end="" if report.endswith("\n") else "\n")
    return EXIT_SUSPICIOUS if result.flagged else EXIT_CLEAN


def _run_make_fixture(args: argparse.Namespace) -> int:
    try:
        paths = write_fixture(args.directory, seed=args.seed, trojan=args.trojan)
    except OSError as exc:
        print(f"trojan-neuron-scan: cannot write fixture: {exc}", file=sys.stderr)
        return EXIT_ERROR
    variant = "trojan" if args.trojan else "clean"
    print(f"wrote {variant} fixture (seed {args.seed}):")
    for role, path in paths.items():
        print(f"  {role}: {path}")
    return EXIT_CLEAN


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "audit":
        return _run_audit(args)
    if args.command == "make-fixture":
        return _run_make_fixture(args)
    parser.error(f"unknown command {args.command!r}")
    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
