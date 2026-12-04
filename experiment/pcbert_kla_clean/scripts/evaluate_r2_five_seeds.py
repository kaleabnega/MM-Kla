"""Score frozen five-seed CLEAR-Lactyl models on the locked held-out sites."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pcbert_kla_clean.attentionkla_development import (  # noqa: E402
    BASE_MODEL, BASE_REVISION, MAX_LENGTH, average_fold_logits, positive_probabilities,
    predict_logits, validate_tokenized_windows,
)
from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import predict_scores  # noqa: E402
from pcbert_kla_clean.positional_plm_site_ablations import (  # noqa: E402
    JointlySimplifiedSiteInput, LocalOnlyNoConvolutions, SelectedSiteInputPositionalBranch,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import sequence_tokens  # noqa: E402
from evaluate_clear_saved import (  # noqa: E402
    evaluate_pcbert, evaluate_deepkla, evaluate_hybrid,
)
from run_clear_positional_plm_global_single import (  # noqa: E402
    MODEL_REVISION, extract_protein_bank,
)
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402
from run_transkla_clear import (  # noqa: E402
    AUTHOR_SOURCE_SHA256, load_author, load_lock, make_loader, make_model, write_inputs,
)


METRICS = ("AUPRC", "AUC", "MCC", "F1", "Pre", "Rec", "SP", "ACC")
POS_VARIANTS = {
    "selected_site_input": (SelectedSiteInputPositionalBranch, "no_multiscale_convolutions"),
    "jointly_simplified": (JointlySimplifiedSiteInput, "jointly_simplified"),
    "local_only_no_convolutions": (LocalOnlyNoConvolutions, None),
}


def verify_predictions(path: Path, records, scores: np.ndarray) -> None:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if len(rows) != len(records):
        raise ValueError(f"Prediction count differs: {path}")
    for index, (row, record) in enumerate(zip(rows, records)):
        if (row["accession"], int(row["position_1based"]), int(row["label"])) != (
                record.name, record.position, record.label):
            raise ValueError(f"Site identity mismatch at {index}: {path}")
        if abs(float(row["score"]) - scores[index]) > 1e-4:
            raise ValueError(f"Saved validation prediction differs at {index}: {path}")


def save_scores(path: Path, records, scores: np.ndarray) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "label", "score"))
        for record, score in zip(records, scores):
            writer.writerow((record.name, record.position, record.label, float(score)))


def checked_report(path: Path, seed: int, lock: Path, train_count: int,
                   validation_count: int) -> dict:
    report = json.loads(path.read_text())
    if (report["seed"] != seed or report["lock_sha256"] != sha256(lock) or
            report["training_rows"] != train_count or
            report["validation_rows"] != validation_count or
            report["decision_threshold"] != 0.5 or report["ensemble_size"] != 1 or
            report["heldout_test_scored"]):
        raise ValueError(f"Incompatible development report: {path}")
    return report


def score_positional(args, device: torch.device, output: Path) -> dict:
    development, validation_idx, test = load_clear_lactyl(args.lock, add_cksaap=False)
    train_count = int(validation_idx[0])
    records = development.records + test.records
    test_idx = np.arange(len(development.records), len(records))
    val_records = [development.records[int(i)] for i in validation_idx]
    proteins = load_verified_proteins(args.proteome, records)
    tokens = sequence_tokens([record.sequence for record in records])
    bank = extract_protein_bank(proteins, args.snapshot, device)
    empty_bank = {name: torch.zeros((len(sequence), 1), dtype=torch.float16)
                  for name, sequence in proteins.items()}
    result = {}
    for seed in SEEDS:
        seed_result = {}
        for name, (factory, ablation_name) in POS_VARIANTS.items():
            saved = (args.local_root / f"seed_{seed}" if ablation_name is None else
                     args.ablation_root / ablation_name / f"seed_{seed}")
            report = checked_report(saved / "report.json", seed, args.lock,
                                    train_count, len(validation_idx))
            if report.get("proteome_sha256") != sha256(args.proteome):
                raise ValueError(f"Proteome differs for {name}, seed {seed}")
            checkpoint = torch.load(saved / "model.pt", map_location="cpu", weights_only=True)
            if checkpoint["selected_epoch"] != report["selected_epoch"]:
                raise ValueError(f"Selected epoch mismatch for {name}, seed {seed}")
            model = factory().to(device)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            feature_bank = empty_bank if name == "local_only_no_convolutions" else bank
            val_scores = predict_scores(model, tokens, records, feature_bank,
                                        validation_idx, device)
            verify_predictions(saved / "validation_predictions.csv", val_records, val_scores)
            val_metrics = compute_binary_metrics(development.labels[validation_idx], val_scores, 0.5)
            if any(abs(val_metrics[metric] - report["validation_metrics"][metric]) > 1e-4
                   for metric in METRICS):
                raise ValueError(f"Validation metrics changed for {name}, seed {seed}")
            scores = predict_scores(model, tokens, records, feature_bank, test_idx, device)
            if not np.isfinite(scores).all():
                raise FloatingPointError(f"Nonfinite held-out scores for {name}, seed {seed}")
            save_scores(output / f"{name}_seed_{seed}.csv", test.records, scores)
            seed_result[name] = {"metrics": compute_binary_metrics(test.labels, scores, 0.5),
                                 "ensemble_size": 1, "development_report": str(saved / "report.json")}
            del model
            torch.cuda.empty_cache()
        result[str(seed)] = seed_result
    return result


def score_transkla(args, device: torch.device, output: Path) -> dict:
    author = load_author(args.transkla_source)
    partitions, proteins, _ = load_lock(args.lock, args.proteome)
    (output / "transkla_inputs").mkdir()
    data_dir = write_inputs(output / "transkla_inputs", partitions, proteins,
                            ("validation", "internal_test"))
    val_loader = make_loader(author, data_dir, "validation", 32, 4, False)
    test_loader = make_loader(author, data_dir, "internal_test", 32, 4, False)
    expected_val = np.array([int(row["label"]) for row in partitions["validation"]])
    expected_test = np.array([int(row["label"]) for row in partitions["internal_test"]])
    result = {}
    for seed in SEEDS:
        saved = args.transkla_root / f"seed_{seed}"
        report = json.loads((saved / "report.json").read_text())
        if (report["seed"] != seed or report["lock_sha256"] != sha256(args.lock) or
                report["author_source_sha256"] != AUTHOR_SOURCE_SHA256 or
                report["decision_threshold"] != 0.5 or report["ensemble_size"] != 1 or
                report["heldout_test_scored"]):
            raise ValueError(f"Incompatible TransKla report for seed {seed}")
        model = make_model(author, device)
        state = torch.load(saved / "refit/transkla_best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        _, val_labels, val_scores = author.run_epoch(model, val_loader, device)
        if not np.array_equal(np.asarray(val_labels).astype(int), expected_val):
            raise ValueError("TransKla validation row order changed")
        with (saved / "validation_predictions.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(val_scores) or any(
                abs(float(row["score"]) - score) > 1e-4
                for row, score in zip(rows, val_scores)):
            raise ValueError(f"TransKla checkpoint validation mismatch: seed {seed}")
        _, test_labels, scores = author.run_epoch(model, test_loader, device)
        if not np.array_equal(np.asarray(test_labels).astype(int), expected_test):
            raise ValueError("TransKla held-out row order changed")
        with (output / f"transkla_seed_{seed}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("accession", "position_1based", "label", "score"))
            for row, score in zip(partitions["internal_test"], scores):
                writer.writerow((row["accession"], row["position_1based"], row["label"], float(score)))
        result[str(seed)] = {"metrics": compute_binary_metrics(expected_test, scores, 0.5),
                             "ensemble_size": 1, "development_report": str(saved / "report.json")}
        del model
        torch.cuda.empty_cache()
    return result


def score_attention(args, device: torch.device, output: Path) -> dict:
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    development, validation_idx, test = load_clear_lactyl(args.lock, add_cksaap=False)
    rows = [development.records[int(i)] for i in validation_idx] + test.records
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                                               local_files_only=True)
    encoded = tokenizer([record.sequence for record in rows], padding="max_length",
                        truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    validate_tokenized_windows(tokenizer, [record.sequence for record in rows], ids, mask)
    val_idx = np.arange(len(validation_idx))
    test_idx = np.arange(len(validation_idx), len(rows))
    result = {}
    for seed in SEEDS:
        saved = (args.attention_42 if seed == 42 else
                 args.comparator_root / "attentionkla" / f"seed_{seed}/development")
        report = json.loads((saved / "report.json").read_text())
        if (report["seed"] != seed or report["lock_sha256"] != sha256(args.lock) or
                report["internal_test_scored"] or len(report["folds"]) != 5):
            raise ValueError(f"Incompatible AttentionKla report for seed {seed}")
        val_logits, test_logits = [], []
        for fold in range(1, 6):
            base = AutoModelForSequenceClassification.from_pretrained(
                BASE_MODEL, revision=BASE_REVISION, num_labels=2,
                dtype=torch.bfloat16, local_files_only=True,
            )
            model = PeftModel.from_pretrained(base, saved / f"fold_{fold}/adapter").to(device).eval()
            val_logits.append(predict_logits(model, ids, mask, val_idx, device))
            test_logits.append(predict_logits(model, ids, mask, test_idx, device))
            del model, base
            torch.cuda.empty_cache()
        val_scores = positive_probabilities(average_fold_logits(val_logits))
        val_metrics = compute_binary_metrics(development.labels[validation_idx], val_scores, 0.5)
        if any(abs(val_metrics[metric] - report["validation_metrics"][metric]) > 1e-4
               for metric in METRICS):
            raise ValueError(f"AttentionKla validation checkpoint mismatch: seed {seed}")
        scores = positive_probabilities(average_fold_logits(test_logits))
        save_scores(output / f"attentionkla_seed_{seed}.csv", test.records, scores)
        result[str(seed)] = {"metrics": compute_binary_metrics(test.labels, scores, 0.5),
                             "ensemble_size": 5, "development_report": str(saved / "report.json")}
    return result


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    if not (args.comparator_root / "verified_runs.json").is_file():
        raise FileNotFoundError("Comparator training verification has not completed")
    args.output_root.mkdir(parents=True, exist_ok=False)
    result = {name: {} for name in (*POS_VARIANTS, "transkla", "pcbert_kla",
                                    "deepkla", "hybridkla", "attentionkla")}
    for seed, scores in score_positional(args, device, args.output_root).items():
        for name, value in scores.items():
            result[name][seed] = value
    for seed, value in score_transkla(args, device, args.output_root).items():
        result["transkla"][seed] = value
    for seed in SEEDS:
        root = args.previous_root if seed == 42 else args.comparator_root
        out = args.output_root / f"comparators_seed_{seed}"
        out.mkdir()
        paths = {
            "pcbert_kla": root / "baseline" / f"seed_{seed}",
            "deepkla": root / "deepkla_aligned" / f"seed_{seed}",
            "hybridkla": root / "hybridkla_architecture_aligned" / f"seed_{seed}",
        }
        for name, evaluator in (("pcbert_kla", evaluate_pcbert),
                                ("deepkla", evaluate_deepkla),
                                ("hybridkla", evaluate_hybrid)):
            if name == "pcbert_kla":
                scored = evaluator(name, paths[name], args.lock, out, device, seed)
            else:
                scored = evaluator(paths[name], args.lock, out, device, seed)
            result[name][str(seed)] = {
                "metrics": scored["test_metrics"],
                "ensemble_size": 5 if name == "hybridkla" else 1,
                "development_report": str(paths[name]),
            }
    for seed, value in score_attention(args, device, args.output_root).items():
        result["attentionkla"][seed] = value
    _, _, test = load_clear_lactyl(args.lock, add_cksaap=False)
    expected = [(row.name, row.position, row.label) for row in test.records]
    for path in args.output_root.glob("**/*predictions.csv"):
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            actual = [(row["accession"], int(row["position_1based"]), int(row["label"]))
                      for row in reader]
        if actual != expected:
            raise ValueError(f"Held-out site order differs: {path}")
    for path in args.output_root.glob("*_seed_*.csv"):
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            actual = [(row["accession"], int(row["position_1based"]), int(row["label"]))
                      for row in reader]
        if actual != expected:
            raise ValueError(f"Held-out site order differs: {path}")
    summary = {}
    for name, seeds in result.items():
        if set(seeds) != {str(seed) for seed in SEEDS}:
            raise ValueError(f"Incomplete seed set for {name}")
        summary[name] = {
            metric: {"mean": float(np.mean([seeds[str(seed)]["metrics"][metric] for seed in SEEDS])),
                     "std": float(np.std([seeds[str(seed)]["metrics"][metric] for seed in SEEDS], ddof=1))}
            for metric in METRICS
        }
    report = {"lock_sha256": sha256(args.lock), "seeds": list(SEEDS),
              "test_rows": len(test.records), "decision_threshold": 0.5,
              "note": "Independent seed runs; predictions are not averaged across seeds. HybridKla and AttentionKla are five-network ensembles within each seed; other methods use one network per seed.",
              "individual": result, "summary": summary}
    (args.output_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summary": summary}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "proteome", "snapshot", "ablation-root", "local-root",
                 "transkla-root", "transkla-source", "previous-root", "comparator-root",
                 "attention-42", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
