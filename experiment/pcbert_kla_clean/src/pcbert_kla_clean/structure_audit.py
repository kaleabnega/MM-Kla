"""Check AlphaFold coverage before using predicted contacts in Kla models."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

from Bio.PDB import PDBParser


API_BASE = "https://alphafold.ebi.ac.uk/api/prediction/"
MIN_PLDDT = 70.0
CONTACT_ANGSTROMS = 10.0
LOCAL_RADIUS = 25


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"accession", "position_1based", "window_51aa", "label", "partition"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Locked manifest lacks required site columns")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_proteins(path: Path, accessions: set[str]) -> dict[str, str]:
    proteins = {}
    opener = gzip.open if path.suffix == ".gz" else open
    accession = None
    parts = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                if accession in accessions:
                    if accession in proteins:
                        raise ValueError(f"Duplicate accession: {accession}")
                    proteins[accession] = "".join(parts).upper()
                identifier = line[1:].split()[0]
                accession = identifier.split("|")[1] if "|" in identifier else identifier
                parts = []
            else:
                parts.append(line.strip())
    if accession in accessions:
        if accession in proteins:
            raise ValueError(f"Duplicate accession: {accession}")
        proteins[accession] = "".join(parts).upper()
    if accessions - proteins.keys():
        raise ValueError(f"Reference proteome lacks {len(accessions - proteins.keys())} accessions")
    return proteins


def verify_sites(rows: list[dict[str, str]], proteins: dict[str, str]) -> None:
    for row in rows:
        sequence = proteins[row["accession"]]
        position = int(row["position_1based"])
        if not 26 <= position <= len(sequence) - 25:
            raise ValueError(f"Invalid window position: {row['accession']}:{position}")
        if sequence[position - 26:position + 25] != row["window_51aa"]:
            raise ValueError(f"Reference mismatch: {row['accession']}:{position}")


def fetch_bytes(url: str, *, attempts: int = 3, timeout: int = 30) -> bytes:
    if not url.startswith("https://alphafold.ebi.ac.uk/"):
        raise ValueError("Only official AlphaFold URLs are accepted")
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "MM-Kla-structure-audit/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
        except (OSError, TimeoutError):
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt)
    raise AssertionError("Unreachable retry state")


def get_models(accession: str, cache_dir: Path) -> list[dict]:
    cache_file = cache_dir / f"{accession}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    try:
        payload = json.loads(fetch_bytes(API_BASE + urllib.parse.quote(accession)).decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        payload = []
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected API response for {accession}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(cache_file)
    return payload


def matched_models(accession: str, sequence: str, models: list[dict]) -> list[dict]:
    matched = []
    for model in models:
        if model.get("providerId") != "GDM" or model.get("uniprotAccession") != accession:
            continue
        start, end = model.get("sequenceStart"), model.get("sequenceEnd")
        if not isinstance(start, int) or not isinstance(end, int) or not 1 <= start <= end <= len(sequence):
            continue
        if model.get("sequence") != sequence[start - 1:end]:
            continue
        matched.append(model)
    return matched


def select_site_model(position: int, models: list[dict]) -> dict | None:
    candidates = [model for model in models
                  if model["sequenceStart"] <= position <= model["sequenceEnd"]]
    if not candidates:
        return None
    return max(candidates, key=lambda model: (
        min(position - model["sequenceStart"], model["sequenceEnd"] - position),
        model.get("globalMetricValue") or 0,
    ))


def coordinate_site_audit(position: int, model: dict, pdb_data: bytes) -> dict:
    structure = PDBParser(QUIET=True).get_structure("af", StringIO(pdb_data.decode("utf-8")))
    chain = next(structure.get_chains())
    residues = [residue for residue in chain if "CA" in residue]
    if not residues:
        raise ValueError("No C-alpha atoms in structure")
    first_number = residues[0].id[1]
    start = model["sequenceStart"]
    if first_number not in (1, start):
        raise ValueError("Unexpected PDB residue numbering")
    offset = start - 1 if first_number == 1 else 0
    by_position = {residue.id[1] + offset: residue["CA"] for residue in residues}
    if position not in by_position:
        raise ValueError("Site lacks C-alpha coordinate")
    target = by_position[position]
    confident = float(target.bfactor) >= MIN_PLDDT
    contacts = 0
    if confident:
        for other_position, atom in by_position.items():
            if abs(other_position - position) <= LOCAL_RADIUS or float(atom.bfactor) < MIN_PLDDT:
                continue
            distance = math.dist(target.coord, atom.coord)
            contacts += distance <= CONTACT_ANGSTROMS
    return {"site_plddt": float(target.bfactor), "confident_site": confident,
            "confident_nonlocal_contacts": contacts}


def sample_sites(covered: list[tuple[dict[str, str], dict]], count: int) -> list[tuple[dict[str, str], dict]]:
    rng = random.Random(42)
    strata = defaultdict(list)
    for item in covered:
        row, _ = item
        strata[(row["partition"], row["label"])].append(item)
    for values in strata.values():
        rng.shuffle(values)
    chosen = []
    seen = set()
    while len(chosen) < count and any(strata.values()):
        for key in sorted(strata):
            values = strata[key]
            while values and values[-1][0]["accession"] in seen:
                values.pop()
            if values and len(chosen) < count:
                item = values.pop()
                chosen.append(item)
                seen.add(item[0]["accession"])
    return chosen


def audit(manifest: Path, proteome: Path, output_dir: Path, *, workers: int = 2,
          coordinate_sample: int = 24) -> dict:
    if workers < 1 or coordinate_sample < 0:
        raise ValueError("Invalid audit configuration")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(manifest)
    proteins = load_proteins(proteome, {row["accession"] for row in rows})
    verify_sites(rows, proteins)
    cache_dir = output_dir / "api_cache"
    accessions = sorted(proteins)
    def get(accession: str) -> tuple[str, list[dict] | None, str | None]:
        try:
            return accession, get_models(accession, cache_dir), None
        except (OSError, ValueError, json.JSONDecodeError) as error:
            return accession, None, f"{type(error).__name__}: {error}"
    with ThreadPoolExecutor(max_workers=workers) as executor:
        fetched = dict((accession, (models, error)) for accession, models, error
                       in executor.map(get, accessions))
    matched = {accession: matched_models(accession, proteins[accession], models or [])
               for accession, (models, _) in fetched.items()}
    coverage = Counter()
    covered = []
    for row in rows:
        accession = row["accession"]
        position = int(row["position_1based"])
        model = select_site_model(position, matched[accession])
        status = ("api_error" if fetched[accession][1] else
                  "covered" if model else "sequence_mismatch_or_unavailable")
        coverage[(row["partition"], row["label"], status)] += 1
        if model:
            covered.append((row, model))
    samples = []
    coordinate_cache = output_dir / "coordinate_cache"
    for row, model in sample_sites(covered, coordinate_sample):
        url = model.get("pdbUrl")
        result = {"accession": row["accession"], "position_1based": int(row["position_1based"]),
                  "partition": row["partition"], "label": row["label"],
                  "model_entity_id": model.get("modelEntityId")}
        try:
            if not isinstance(url, str):
                raise ValueError("API model lacks PDB URL")
            coordinate_cache.mkdir(parents=True, exist_ok=True)
            cache_path = coordinate_cache / (model["modelEntityId"] + "_v" +
                                             str(model["latestVersion"]) + ".pdb")
            if not cache_path.exists():
                cache_path.write_bytes(fetch_bytes(url))
            result.update(coordinate_site_audit(result["position_1based"], model,
                                                cache_path.read_bytes()))
        except (OSError, ValueError, urllib.error.HTTPError) as error:
            result["error"] = f"{type(error).__name__}: {error}"
        samples.append(result)
    report = {
        "manifest": str(manifest), "proteome": str(proteome),
        "manifest_sha256": sha256_file(manifest),
        "proteome_sha256": sha256_file(proteome),
        "afdb_api": API_BASE,
        "protein_count": len(proteins), "site_count": len(rows),
        "long_proteins_over_2700": sum(len(sequence) > 2700 for sequence in proteins.values()),
        "long_sites_over_2700": sum(len(proteins[row["accession"]]) > 2700 for row in rows),
        "matched_proteins": sum(bool(models) for models in matched.values()),
        "api_errors": {accession: error for accession, (_, error) in fetched.items() if error},
        "coverage": [{"partition": partition, "label": label, "status": status, "count": count}
                     for (partition, label, status), count in sorted(coverage.items())],
        "coordinate_samples": samples,
        "thresholds": {"site_and_contact_plddt": MIN_PLDDT,
                       "contact_angstroms": CONTACT_ANGSTROMS,
                       "minimum_sequence_separation": LOCAL_RADIUS + 1},
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
