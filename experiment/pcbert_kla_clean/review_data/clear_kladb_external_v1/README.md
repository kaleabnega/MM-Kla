# CLEAR-Lactyl-Disjoint KlaDB Evaluation Cohorts

These cohorts were prepared from the pinned [KlaDB human 2026.09.20
release](../kladb_human_v1/README.md) and the locked
[CLEAR-Lactyl benchmark](../clear_lactyl_v1/README.md). The KlaDB labels,
including putative negatives, were not changed. No model scores were used to
select sites or the negative sample.

## Separation Rules

The full-length candidate proteins from both preparations were searched in
both directions using MMseqs2 build
`9cb844daadc42d3d260e4dbdc38bd83fb671af4a` (official AVX2 archive
SHA-256 `d09e4925d74128347ad12ff08ddb6e5617d5fb030f6f18f0dbd95788e3e9b613`).
The search required at least 30% identity and 80% coverage of both proteins
(`--cov-mode 0`, sensitivity 7, E-value 0.001). If any KlaDB protein had a
qualifying hit to a protein in **any** locked CLEAR-Lactyl partition, its
entire KlaDB homology group was removed. Shared accessions were removed even
if omitted from the search output. Exact 51-residue windows were then checked
against the complete CLEAR-Lactyl manifest; none remain.

The search FASTAs contain some proteins later excluded from the locked
manifests. Hits involving those proteins do not govern eligibility. Source
manifest and directional hit hashes are recorded in the tracked `audit.json`.
The fixed study-held-out and 1:5 manifests and both directional search results
are retained here. The full pooled inventory can be regenerated.

## Resulting Cohorts

| Cohort | Positive | Putative negative | Total | Proteins |
|---|---:|---:|---:|---:|
| KlaDB study-held-out, all eligible sites | 244 | 2,746 | 2,990 | 72 |
| KlaDB study-held-out, 1:5 | 244 | 1,220 | 1,464 | 72 |
| Pooled KlaDB, all eligible sites | 1,049 | 29,156 | 30,205 | 629 |
| Pooled KlaDB, 1:5 | 1,049 | 5,245 | 6,294 | 629 |

All eligible positives are retained. For each 1:5 cohort, negatives are
ordered by SHA-256 of seed 42, accession, position, and window; the first five
per positive are selected. Thus the ratio does not depend on predictions or
model performance. The 1:5 AUPRC baseline is 1/6, unlike the full-cohort
prevalence; metrics must be compared within the same cohort.

The **study-held-out** cohort comes only from KlaDB's PMID 41192556 partition.
Its evidence is from a separate experimental study relative to KlaDB's own
development partitions. The CLEAR-Lactyl CSV does not supply per-site study
IDs. KlaDB also served as a CLEAR-Lactyl positive-label conflict screen and
was used in earlier exploratory model work. We report this screened cohort
as a separately sourced sensitivity evaluation, with its provenance and
filtering rules stated explicitly.

The **pooled** cohort includes the original KlaDB training, validation,
internal-test, and study-held-out partitions after the same cross-dataset
filter. It is a secondary exploratory set, not a study-held-out independent
test. It was prepared to assess whether adding those partitions materially
changes the inference cohort; it must not be used to tune models or thresholds.

## Ranking And Score Calibration

The [frozen-score analysis](imbalance_analysis.json) reports precision among
the top 25, 50, and 100 sites, recall and realized precision at thresholds
selected on CLEAR-Lactyl validation, Brier score, and a ten-bin expected
calibration error (ECE). It uses five predefined seeds for the selected
site-input model, its jointly simplified control, and TransKla. The analysis
also includes the balanced CLEAR-Lactyl held-out cohort for context.

For each seed, the 80% and 90% precision thresholds were selected on CLEAR
validation scores only. Among thresholds calling at least 30 validation sites
and meeting the target precision, selection maximized validation recall.
Neither KlaDB labels nor scores were used to choose these thresholds.
Top-K ranking used fixed K values; score ties were resolved by manifest order,
without consulting labels. All values below are five-seed means for the
selected site-input model; individual runs and reliability-bin counts are in
the JSON file.

| Cohort | Prevalence | Precision@25 | Precision@100 | Realized precision / recall, validation 80% target | Realized precision / recall, validation 90% target | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLEAR held-out | 0.4944 | 1.000 | 0.990 | 0.790 / 0.870 | 0.889 / 0.600 | 0.1278 | 0.0315 |
| KlaDB study 1:5 | 0.1667 | 0.536 | 0.372 | 0.295 / 0.476 | 0.332 / 0.193 | 0.1897 | 0.1608 |
| KlaDB study full | 0.0816 | 0.440 | 0.220 | 0.161 / 0.476 | 0.185 / 0.193 | 0.1620 | 0.1757 |

Top-ranked KlaDB sites are enriched relative to cohort prevalence, but the
validation-selected precision targets are not achieved on either KlaDB
cohort. The Brier and ECE values assess the numeric scores against the
available labels; they do not establish calibrated lactylation probabilities.
KlaDB negative labels remain putative, and its source differs from the
CLEAR-Lactyl training collection. The outputs are therefore described as
**prediction scores**, not calibrated probabilities. The reproducible
implementation is `scripts/analyze_imbalance_operating_points.py`, executed
by Slurm job 3611 at commit `12e37a8` without model retraining or test-set
threshold selection.

## Reproduction

From `experiment/pcbert_kla_clean/`, with the pinned source inputs and locked
manifests available at the paths in their benchmark documentation:

```bash
mmseqs easy-search \
  outputs/kladb_human_preparation/candidate_proteins.fasta \
  outputs/clear_lactyl_preparation/candidate_proteins.fasta \
  outputs/clear_kladb_external_v1/kladb_to_clear.tsv /tmp/k2c_mmseqs \
  --min-seq-id 0.3 -c 0.8 --cov-mode 0 -s 7 --max-seqs 5000 --threads 4 \
  --format-output query,target,pident,qcov,tcov

mmseqs easy-search \
  outputs/clear_lactyl_preparation/candidate_proteins.fasta \
  outputs/kladb_human_preparation/candidate_proteins.fasta \
  outputs/clear_kladb_external_v1/clear_to_kladb.tsv /tmp/c2k_mmseqs \
  --min-seq-id 0.3 -c 0.8 --cov-mode 0 -s 7 --max-seqs 5000 --threads 4 \
  --format-output query,target,pident,qcov,tcov

python3 scripts/build_clear_kladb_evaluation.py \
  --clear-manifest outputs/clear_lactyl_locked/full_manifest.csv \
  --kladb-manifest outputs/kladb_human_locked/full_manifest.csv \
  --kladb-to-clear outputs/clear_kladb_external_v1/kladb_to_clear.tsv \
  --clear-to-kladb outputs/clear_kladb_external_v1/clear_to_kladb.tsv \
  --output-dir outputs/clear_kladb_external_v1 --negative-ratio 5 --seed 42
```

The builder writes its outputs under the ignored `outputs/` directory; the
fixed manifests, audit, and search results are also retained here. The 1:5
and full study-held-out cohorts were scored using frozen CLEAR-trained
checkpoints and five predefined seeds, without threshold tuning on either
cohort. Evaluation outputs are stored separately from these fixed manifests.
Residual 51-residue train-to-evaluation similarity and performance by
similarity band are reported in the CLEAR-Lactyl
[`window_similarity`](../clear_lactyl_v1/window_similarity/README.md) analysis.
