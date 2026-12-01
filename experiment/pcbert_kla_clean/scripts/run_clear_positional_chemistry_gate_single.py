"""One-seed validation pilot of site-relative chemistry-gated local motifs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch  # noqa: E402
from pcbert_kla_clean.positional_chemistry_gate import (  # noqa: E402
    ChemistryGatedMultiscalePositionalBranch,
)
from pcbert_kla_clean.positional_order_context_single import run  # noqa: E402
from pcbert_kla_clean.source_study import sha256  # noqa: E402


METRICS = ("AUPRC", "AUC", "MCC", "F1", "Pre", "Rec", "SP", "ACC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear-lock", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--control-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    control = json.loads(args.control_report.read_text())
    if ("multiscale" not in control["model"] or
            control["seed"] != args.seed or
            control["lock_sha256"] != sha256(args.clear_lock) or
            control["proteome_sha256"] != sha256(args.proteome) or
            control["decision_threshold"] != 0.5 or
            control["ensemble_size"] != 1 or control["heldout_test_scored"]):
        raise ValueError("Control report does not match this locked pilot")
    report = run(
        args.clear_lock, args.proteome, args.output_dir,
        torch.device(args.device), seed=args.seed, max_epochs=30, patience=5,
        model_factory=ChemistryGatedMultiscalePositionalBranch,
        model_name="single multiscale positional predictor with site-relative chemistry gate",
    )
    if (control["seed"] != report["seed"] or
            control["lock_sha256"] != report["lock_sha256"] or
            control["proteome_sha256"] != report["proteome_sha256"] or
            control["training_rows"] != report["training_rows"] or
            control["validation_rows"] != report["validation_rows"] or
            control["decision_threshold"] != report["decision_threshold"] or
            control["ensemble_size"] != report["ensemble_size"] or
            control["heldout_test_scored"] or report["heldout_test_scored"]):
        raise ValueError("Control and chemistry-gated pilot protocols do not match")
    comparison = {
        "control": "multiscale_local", "candidate": "chemistry_gated_multiscale_local",
        "seed": args.seed, "split": "validation", "heldout_test_scored": False,
        "metrics": {
            metric: {
                "control": control["validation_metrics"][metric],
                "candidate": report["validation_metrics"][metric],
                "candidate_minus_control": (
                    report["validation_metrics"][metric] -
                    control["validation_metrics"][metric]
                ),
            }
            for metric in METRICS
        },
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
