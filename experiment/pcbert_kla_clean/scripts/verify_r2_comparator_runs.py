"""Check that all predefined comparator runs have saved development artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.attentionkla_development import BASE_MODEL, BASE_REVISION  # noqa: E402
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402


def verify(lock: Path, previous: Path, new_root: Path) -> dict:
    results = {}
    for seed in SEEDS:
        root = previous if seed == 42 else new_root
        baseline = root / "baseline" / f"seed_{seed}" / "results/clear_lactyl/runs"
        configs = list(baseline.glob("*/run_config.json"))
        if len(configs) != 1:
            raise ValueError(f"Expected one PCBert-Kla run for seed {seed}")
        config = json.loads(configs[0].read_text())
        if config["seed"] != seed or config["architecture"] != "baseline":
            raise ValueError(f"Incorrect PCBert-Kla run for seed {seed}")
        saved = configs[0].parent
        for filename in ("baseline_development.pt", "feature_scaler_development.joblib",
                         "validation_metrics.json", "validation_predictions.csv"):
            if not (saved / filename).is_file():
                raise FileNotFoundError(saved / filename)

        deep = root / "deepkla_aligned" / f"seed_{seed}" / "results"
        deep_report = json.loads((deep / "report.json").read_text())
        if deep_report["seed"] != seed or not (deep / "best_model.pt").is_file():
            raise ValueError(f"Incomplete DeepKla seed {seed}")

        hybrid = root / "hybridkla_architecture_aligned" / f"seed_{seed}" / "results"
        hybrid_report = json.loads((hybrid / "run_report.json").read_text())
        if (hybrid_report["seed"] != seed or hybrid_report["mode"] != "development-only" or
                hybrid_report["benchmark_lock_sha256"] != sha256(lock)):
            raise ValueError(f"Incomplete HybridKla seed {seed}")
        for branch in ("ESM2", "LSTM", "ACF", "AAINDEX", "CKSAAP", "GPS", "OBC", "PSEAAC"):
            for fold in range(5):
                if not (hybrid / "checkpoints" / f"{branch}_fold_{fold}.pth").is_file():
                    raise FileNotFoundError(f"HybridKla {branch} fold {fold}, seed {seed}")
        if not (hybrid / "checkpoints/META.pth").is_file():
            raise FileNotFoundError(f"HybridKla meta seed {seed}")

        attention = new_root / "attentionkla" / f"seed_{seed}" / "development"
        attention_report = json.loads((attention / "report.json").read_text())
        if (attention_report["seed"] != seed or
                attention_report["lock_sha256"] != sha256(lock) or
                attention_report["base_model"] != BASE_MODEL or
                attention_report["base_revision"] != BASE_REVISION or
                attention_report["heldout_test_scored"] or
                attention_report["ensemble_size"] != 1 or
                attention_report["decision_threshold"] != 0.5 or
                attention_report["selected_epoch"] < 1):
            raise ValueError(f"Incomplete AttentionKla seed {seed}")
        if not (attention / "adapter/adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"AttentionKla adapter, seed {seed}")
        results[str(seed)] = {
            "pcbert_kla": str(saved), "deepkla": str(deep),
            "hybridkla": str(hybrid), "attentionkla": str(attention),
        }
    report = {"lock_sha256": sha256(lock), "seeds": list(SEEDS),
              "note": "AttentionKla, PCBert-Kla and DeepKla use one network per seed; HybridKla retains its intrinsic multi-network ensemble.",
              "runs": results}
    (new_root / "verified_runs.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--new-root", type=Path, required=True)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
