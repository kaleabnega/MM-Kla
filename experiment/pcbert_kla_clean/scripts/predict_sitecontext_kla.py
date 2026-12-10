"""Predict candidate lysine lactylation sites with a fitted SiteContext-Kla model."""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
ESM2_REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"


@dataclass(frozen=True)
class Candidate:
    name: str
    position: int
    sequence: str


def read_proteins(path: Path) -> dict[str, str]:
    opener = gzip.open if path.suffix == ".gz" else open
    proteins: dict[str, str] = {}
    accession: str | None = None
    parts: list[str] = []

    def finish() -> None:
        if accession is None:
            return
        if accession in proteins or not parts:
            raise ValueError(f"Duplicate or empty protein: {accession}")
        proteins[accession] = "".join(parts)

    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                finish()
                header = line[1:].split()
                if not header:
                    raise ValueError("FASTA header has no accession")
                identifier = header[0]
                accession = identifier.split("|")[1] if "|" in identifier else identifier
                if not accession:
                    raise ValueError("FASTA header has no accession")
                parts = []
            elif line.strip():
                if accession is None:
                    raise ValueError("FASTA sequence precedes its header")
                parts.append(line.strip().upper())
    finish()
    if not proteins:
        raise ValueError("FASTA contains no proteins")
    for name, sequence in proteins.items():
        if set(sequence) - (AMINO_ACIDS | {"X"}):
            raise ValueError(f"Protein {name} contains unsupported residues")
    return proteins


def read_sites(path: Path, proteins: dict[str, str]) -> list[Candidate]:
    sites: list[Candidate] = []
    seen: set[tuple[str, int]] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["accession", "position_1based"]:
            raise ValueError("Sites CSV must have accession,position_1based columns")
        for row in reader:
            if None in row or row["accession"] is None:
                raise ValueError("Malformed candidate-site CSV row")
            accession = row["accession"].strip()
            if accession not in proteins:
                raise ValueError(f"Missing protein: {accession}")
            try:
                position = int(row["position_1based"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid site position for {accession}") from exc
            key = accession, position
            if key in seen:
                raise ValueError(f"Duplicate candidate site: {accession}:{position}")
            seen.add(key)
            protein = proteins[accession]
            if position < 26 or position > len(protein) - 25:
                raise ValueError(f"Site lacks a complete 51-residue window: {accession}:{position}")
            window = protein[position - 26:position + 25]
            if window[25] != "K" or set(window) - AMINO_ACIDS:
                raise ValueError(f"Site is not a canonical central lysine: {accession}:{position}")
            sites.append(Candidate(accession, position, window))
    if not sites:
        raise ValueError("Sites CSV has no candidate rows")
    return sites


def predict(args: argparse.Namespace) -> None:
    if args.snapshot.name != ESM2_REVISION or not (args.snapshot / "model.safetensors").is_file():
        raise ValueError("Provide the pinned ESM2-150M snapshot; see the inference guide")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    proteins = read_proteins(args.proteins)
    sites = read_sites(args.sites, proteins)
    needed = {site.name for site in sites}
    proteins = {name: sequence for name, sequence in proteins.items() if name in needed}

    import numpy as np
    import torch
    from pcbert_kla_clean.positional_order_context_development import predict_scores
    from pcbert_kla_clean.positional_selected_followup_ablations import MeanProteinContext
    from pcbert_kla_clean.stacked_development import sequence_tokens
    from run_clear_positional_plm_global_single import extract_protein_bank

    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if set(checkpoint) != {"model_state_dict", "selected_epoch"}:
        raise ValueError("Checkpoint is not a SiteContext-Kla refit checkpoint")
    model = MeanProteinContext().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    bank = extract_protein_bank(proteins, args.snapshot, device)
    tokens = sequence_tokens([site.sequence for site in sites])
    scores = predict_scores(model, tokens, sites, bank, np.arange(len(sites)), device)
    if len(scores) != len(sites) or not np.isfinite(scores).all():
        raise ValueError("Inference produced invalid scores")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("accession", "position_1based", "score", "call_at_0.5"))
        for site, score in zip(sites, scores):
            writer.writerow((site.name, site.position, f"{score:.8f}", int(score >= 0.5)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proteins", required=True, type=Path, help="Full-protein FASTA or FASTA.gz")
    parser.add_argument("--sites", required=True, type=Path, help="Candidate-site CSV")
    parser.add_argument("--checkpoint", required=True, type=Path, help="SiteContext-Kla model.pt")
    parser.add_argument("--snapshot", required=True, type=Path, help="Pinned ESM2-150M snapshot directory")
    parser.add_argument("--output", required=True, type=Path, help="New prediction CSV path")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    predict(parser.parse_args())


if __name__ == "__main__":
    main()
