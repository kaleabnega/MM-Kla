"""Score frozen CLEAR-trained checkpoints on the screened KlaDB study cohort."""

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
    BASE_MODEL, BASE_REVISION, MAX_LENGTH, positive_probabilities,
    predict_logits, validate_tokenized_windows,
)
from pcbert_kla_clean.clear_lactyl import load_clear_lactyl  # noqa: E402
from pcbert_kla_clean.data import KlaRecord, KlaSplit  # noqa: E402
from pcbert_kla_clean.features import (  # noqa: E402
    AMINO_ACIDS, FEATURE_NAMES, calculate_features,
)
from pcbert_kla_clean.metrics import compute_binary_metrics  # noqa: E402
from pcbert_kla_clean.positional_global_development import load_verified_proteins  # noqa: E402
from pcbert_kla_clean.positional_order_context_development import predict_scores  # noqa: E402
from pcbert_kla_clean.positional_plm_site_ablations import (  # noqa: E402
    JointlySimplifiedSiteInput, SelectedSiteInputPositionalBranch,
)
from pcbert_kla_clean.source_study import sha256  # noqa: E402
from pcbert_kla_clean.stacked_development import sequence_tokens  # noqa: E402
from evaluate_clear_saved import (  # noqa: E402
    evaluate_deepkla, evaluate_hybrid, evaluate_pcbert,
)
from evaluate_r2_five_seeds import (  # noqa: E402
    METRICS, checked_report, save_scores, verify_predictions,
)
from run_clear_positional_plm_global_single import extract_protein_bank  # noqa: E402
from run_clear_positional_plm_site_skip_five_seeds import SEEDS  # noqa: E402
from run_transkla_clear import (  # noqa: E402
    AUTHOR_SOURCE_SHA256, load_author, load_lock, make_loader, make_model, write_inputs,
)


COHORT_NAMES = {
    "study_external_1to5.csv": "CLEAR-disjoint KlaDB study-held-out 1:5",
    "study_external_full.csv": "CLEAR-disjoint KlaDB study-held-out full",
}
VARIANTS = {
    "selected_site_input": (SelectedSiteInputPositionalBranch, "no_multiscale_convolutions"),
    "jointly_simplified": (JointlySimplifiedSiteInput, "jointly_simplified"),
}


def load_external(manifest: Path, audit_path: Path, clear_lock: Path) -> tuple[list[dict], KlaSplit]:
    audit = json.loads(audit_path.read_text())
    if (manifest.name not in COHORT_NAMES or
            audit.get("protocol") != "CLEAR-disjoint KlaDB human evaluation, no model-score-based selection"
            or sha256(manifest) != audit["output_sha256"][manifest.name]):
        raise ValueError("External manifest does not match the frozen study-held-out audit")
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = audit["cohorts"][manifest.name]
    if (len(rows) != expected["rows"] or
            sum(row["label"] == "1" for row in rows) != expected["positives"] or
            sum(row["label"] == "0" for row in rows) != expected["putative_negatives"] or
            len({row["accession"] for row in rows}) != expected["proteins"] or
            (manifest.name == "study_external_1to5.csv" and
             audit["negative_to_positive_ratio"] != 5)):
        raise ValueError("External cohort counts differ from its frozen audit")
    clear_manifest = clear_lock.with_name("model_manifest.csv")
    clear_audit = json.loads(clear_lock.read_text())
    if sha256(clear_manifest) != clear_audit["output_sha256"][clear_manifest.name]:
        raise ValueError("CLEAR-Lactyl manifest checksum mismatch")
    with clear_manifest.open(newline="") as handle:
        clear_rows = list(csv.DictReader(handle))
    clear_accessions = {row["accession"] for row in clear_rows}
    clear_windows = {row["window_51aa"] for row in clear_rows}
    seen_sites: set[tuple[str, int]] = set()
    seen_windows: set[str] = set()
    records = []
    for row in rows:
        accession, position, sequence = row["accession"], int(row["position_1based"]), row["window_51aa"]
        if (row["partition"] != "external_test" or row["label"] not in {"0", "1"}
                or len(sequence) != 51 or sequence[25] != "K"
                or set(sequence) - set(AMINO_ACIDS) or
                accession in clear_accessions or sequence in clear_windows or
                (accession, position) in seen_sites or sequence in seen_windows):
            raise ValueError(f"Invalid or overlapping external site: {accession}:{position}")
        seen_sites.add((accession, position))
        seen_windows.add(sequence)
        records.append(KlaRecord(accession, position, int(row["label"]), sequence))
    features = np.stack([calculate_features(record.sequence) for record in records])
    return rows, KlaSplit(records, list(FEATURE_NAMES), features)


def score_positional(args, device: torch.device, output: Path, external: KlaSplit) -> dict:
    development, validation_idx, _ = load_clear_lactyl(args.lock)
    validation = [development.records[int(index)] for index in validation_idx]
    records = validation + external.records
    validation_ids = np.arange(len(validation))
    external_ids = np.arange(len(validation), len(records))
    clear_proteins = load_verified_proteins(args.clear_proteome, validation)
    external_proteins = load_verified_proteins(args.external_proteome, external.records)
    if clear_proteins.keys() & external_proteins.keys():
        raise ValueError("External proteins overlap CLEAR validation")
    bank = extract_protein_bank({**clear_proteins, **external_proteins}, args.snapshot, device)
    tokens = sequence_tokens([record.sequence for record in records])
    result = {name: {} for name in VARIANTS}
    for seed in SEEDS:
        for name, (factory, folder) in VARIANTS.items():
            saved = args.ablation_root / folder / f"seed_{seed}"
            report = checked_report(saved / "report.json", seed, args.lock,
                                    int(validation_idx[0]), len(validation_idx))
            if report.get("proteome_sha256") != sha256(args.clear_proteome):
                raise ValueError(f"CLEAR proteome changed for {name}, seed {seed}")
            checkpoint = torch.load(saved / "model.pt", map_location="cpu", weights_only=True)
            if checkpoint["selected_epoch"] != report["selected_epoch"]:
                raise ValueError(f"Selected epoch changed for {name}, seed {seed}")
            model = factory().to(device)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            val_scores = predict_scores(model, tokens, records, bank, validation_ids, device)
            verify_predictions(saved / "validation_predictions.csv", validation, val_scores)
            val_metrics = compute_binary_metrics(development.labels[validation_idx], val_scores, 0.5)
            if any(abs(val_metrics[metric] - report["validation_metrics"][metric]) > 1e-4
                   for metric in METRICS):
                raise ValueError(f"Validation mismatch for {name}, seed {seed}")
            scores = predict_scores(model, tokens, records, bank, external_ids, device)
            save_scores(output / f"{name}_seed_{seed}.csv", external.records, scores)
            result[name][str(seed)] = {
                "metrics": compute_binary_metrics(external.labels, scores, 0.5),
                "ensemble_size": 1, "development_report": str(saved / "report.json"),
            }
            del model
            torch.cuda.empty_cache()
    return result


def score_transkla(args, device: torch.device, output: Path,
                   external_rows: list[dict], external: KlaSplit) -> dict:
    author = load_author(args.transkla_source)
    partitions, clear_proteins, _ = load_lock(args.lock, args.clear_proteome)
    external_proteins = load_verified_proteins(args.external_proteome, external.records)
    if clear_proteins.keys() & external_proteins.keys():
        raise ValueError("External proteins overlap CLEAR")
    partitions["internal_test"] = external_rows
    (output / "transkla_inputs").mkdir()
    data_dir = write_inputs(output / "transkla_inputs", partitions,
                            {**clear_proteins, **external_proteins},
                            ("validation", "internal_test"))
    val_loader = make_loader(author, data_dir, "validation", 32, 4, False)
    test_loader = make_loader(author, data_dir, "internal_test", 32, 4, False)
    expected_val = np.array([int(row["label"]) for row in partitions["validation"]])
    result = {}
    for seed in SEEDS:
        saved = args.transkla_root / f"seed_{seed}"
        report = json.loads((saved / "report.json").read_text())
        if (report["seed"] != seed or report["lock_sha256"] != sha256(args.lock) or
                report["author_source_sha256"] != AUTHOR_SOURCE_SHA256 or
                report["decision_threshold"] != 0.5 or report["ensemble_size"] != 1 or
                report["heldout_test_scored"]):
            raise ValueError(f"Incompatible TransKla checkpoint: seed {seed}")
        model = make_model(author, device)
        state = torch.load(saved / "refit/transkla_best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        _, val_labels, val_scores = author.run_epoch(model, val_loader, device)
        if not np.array_equal(np.asarray(val_labels).astype(int), expected_val):
            raise ValueError("TransKla validation row order changed")
        with (saved / "validation_predictions.csv").open(newline="") as handle:
            archived = list(csv.DictReader(handle))
        if (len(archived) != len(val_scores) or
                any(abs(float(row["score"]) - score) > 1e-4
                    for row, score in zip(archived, val_scores))):
            raise ValueError(f"TransKla validation checkpoint mismatch: seed {seed}")
        _, test_labels, scores = author.run_epoch(model, test_loader, device)
        if not np.array_equal(np.asarray(test_labels).astype(int), external.labels):
            raise ValueError("TransKla external site order changed")
        save_scores(output / f"transkla_seed_{seed}.csv", external.records, np.asarray(scores))
        result[str(seed)] = {
            "metrics": compute_binary_metrics(external.labels, scores, 0.5),
            "ensemble_size": 1, "development_report": str(saved / "report.json"),
        }
        del model
        torch.cuda.empty_cache()
    return result


def score_attention(args, device: torch.device, output: Path, external: KlaSplit) -> dict:
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    development, validation_idx, _ = load_clear_lactyl(args.lock)
    validation = [development.records[int(index)] for index in validation_idx]
    records = validation + external.records
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                                               local_files_only=True)
    encoded = tokenizer([record.sequence for record in records], padding="max_length",
                        truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    validate_tokenized_windows(tokenizer, [record.sequence for record in records], ids, mask)
    val_ids = np.arange(len(validation))
    test_ids = np.arange(len(validation), len(records))
    result = {}
    for seed in SEEDS:
        saved = args.comparator_root / "attentionkla" / f"seed_{seed}/development"
        report = json.loads((saved / "report.json").read_text())
        if (report["seed"] != seed or report["lock_sha256"] != sha256(args.lock) or
                report["heldout_test_scored"] or report["ensemble_size"] != 1 or
                report["decision_threshold"] != 0.5):
            raise ValueError(f"Incompatible AttentionKla checkpoint: seed {seed}")
        base = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, revision=BASE_REVISION, num_labels=2,
            dtype=torch.bfloat16, local_files_only=True,
        )
        model = PeftModel.from_pretrained(base, saved / "adapter").to(device).eval()
        val_scores = positive_probabilities(predict_logits(model, ids, mask, val_ids, device))
        verify_predictions(saved / "validation_predictions.csv", validation, val_scores)
        val_metrics = compute_binary_metrics(development.labels[validation_idx], val_scores, 0.5)
        if any(abs(val_metrics[metric] - report["validation_metrics"][metric]) > 1e-4
               for metric in METRICS):
            raise ValueError(f"AttentionKla validation mismatch: seed {seed}")
        scores = positive_probabilities(predict_logits(model, ids, mask, test_ids, device))
        save_scores(output / f"attentionkla_seed_{seed}.csv", external.records, scores)
        result[str(seed)] = {
            "metrics": compute_binary_metrics(external.labels, scores, 0.5),
            "ensemble_size": 1, "development_report": str(saved / "report.json"),
        }
        del model, base
        torch.cuda.empty_cache()
    return result


def run(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA compute node is required")
    if not (args.comparator_root / "verified_runs.json").is_file():
        raise FileNotFoundError("Comparator training verification has not completed")
    external_rows, external = load_external(args.external_manifest, args.external_audit, args.lock)
    args.output_root.mkdir(parents=True, exist_ok=False)
    results = {name: {} for name in (*VARIANTS, "transkla", "pcbert_kla",
                                      "deepkla", "hybridkla", "attentionkla")}
    for name, values in score_positional(args, device, args.output_root, external).items():
        results[name] = values
    results["transkla"] = score_transkla(args, device, args.output_root,
                                           external_rows, external)
    for seed in SEEDS:
        root = args.previous_root if seed == 42 else args.comparator_root
        output = args.output_root / f"comparators_seed_{seed}"
        output.mkdir()
        paths = {
            "pcbert_kla": root / "baseline" / f"seed_{seed}",
            "deepkla": root / "deepkla_aligned" / f"seed_{seed}",
            "hybridkla": root / "hybridkla_architecture_aligned" / f"seed_{seed}",
        }
        scored = evaluate_pcbert("pcbert_kla", paths["pcbert_kla"], args.lock,
                                 output, device, seed, external)
        results["pcbert_kla"][str(seed)] = {
            "metrics": scored["test_metrics"], "ensemble_size": 1,
            "development_report": str(paths["pcbert_kla"]),
        }
        scored = evaluate_deepkla(paths["deepkla"], args.lock, output, device, seed, external)
        results["deepkla"][str(seed)] = {
            "metrics": scored["test_metrics"], "ensemble_size": 1,
            "development_report": str(paths["deepkla"]),
        }
        scored = evaluate_hybrid(paths["hybridkla"], args.lock, output, device, seed,
                                 external_rows)
        results["hybridkla"][str(seed)] = {
            "metrics": scored["test_metrics"], "ensemble_size": 5,
            "development_report": str(paths["hybridkla"]),
        }
    results["attentionkla"] = score_attention(args, device, args.output_root, external)
    expected = [(record.name, record.position, record.label) for record in external.records]
    paths = list(args.output_root.glob("*_seed_*.csv")) + list(
        args.output_root.glob("comparators_seed_*/*_predictions.csv"))
    if len(paths) != len(results) * len(SEEDS):
        raise ValueError("External prediction file count differs from requested models and seeds")
    for path in paths:
        with path.open(newline="") as handle:
            prediction_rows = list(csv.DictReader(handle))
        actual = [(row["accession"], int(row["position_1based"]), int(row["label"]))
                  for row in prediction_rows]
        if actual != expected:
            raise ValueError(f"External site order differs: {path}")
        scores = np.array([float(row["score"]) for row in prediction_rows])
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"Invalid external probability scores: {path}")
    summary = {}
    for name, seeds in results.items():
        if set(seeds) != {str(seed) for seed in SEEDS}:
            raise ValueError(f"Incomplete seed set for {name}")
        summary[name] = {
            metric: {"mean": float(np.mean([seeds[str(seed)]["metrics"][metric] for seed in SEEDS])),
                     "std": float(np.std([seeds[str(seed)]["metrics"][metric] for seed in SEEDS], ddof=1))}
            for metric in METRICS
        }
    report = {
        "partition": COHORT_NAMES[args.external_manifest.name],
        "source_study_pmid": "41192556",
        "external_manifest_sha256": sha256(args.external_manifest),
        "external_audit_sha256": sha256(args.external_audit),
        "clear_lock_sha256": sha256(args.lock), "seeds": list(SEEDS),
        "rows": len(external.records), "positives": int(external.labels.sum()),
        "putative_negatives": int((external.labels == 0).sum()),
        "decision_threshold": 0.5,
        "positive_prevalence": float(external.labels.mean()),
        "note": "Frozen CLEAR-trained checkpoints, no KlaDB training or threshold selection. "
                "AUPRC prevalence baseline equals the reported positive prevalence. "
                "KlaDB was previously used in project exploration and CLEAR conflict screening; "
                "this is a separate-source sensitivity test, not an untouched independent test. "
                "HybridKla retains its intrinsic five-network ensemble; other methods use "
                "one network per seed.",
        "individual": results, "summary": summary,
    }
    (args.output_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summary": summary}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "clear-proteome", "external-proteome", "external-manifest",
                 "external-audit", "snapshot", "ablation-root", "transkla-root",
                 "transkla-source", "previous-root", "comparator-root", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
