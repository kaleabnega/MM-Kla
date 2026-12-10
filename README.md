# SiteContext-Kla

SiteContext-Kla predicts lysine lactylation sites from a 51-residue local
window and the candidate's full protein sequence. The selected model combines
a two-layer local BiLSTM with frozen ESM2-150M residue representations. It
uses a direct candidate-lysine representation and a masked mean summary of
the full protein. Each reported training seed produces one prediction network;
the five-seed evaluations are independent repetitions, not an ensemble.

## Repository map

| Path | Purpose |
|---|---|
| `experiment/pcbert_kla_clean/src/pcbert_kla_clean/` | Model, training, data preparation, and evaluation code |
| `experiment/pcbert_kla_clean/scripts/predict_sitecontext_kla.py` | Prediction on user-provided proteins and candidate positions |
| `experiment/pcbert_kla_clean/examples/` | Example protein, sites, and reference scores |
| `experiment/pcbert_kla_clean/tests/` | Automated checks |
| `experiment/pcbert_kla_clean/review_data/clear_lactyl_v1/` | Benchmark protocol, group assignments, and similarity analysis |
| `experiment/pcbert_kla_clean/review_data/clear_kladb_external_v1/` | Screened separate-source evaluation cohorts |
| `artifacts/checkpoints/` | Fitted-checkpoint catalog and local SiteContext-Kla weights |
| `experiment/pcbert_kla_clean/hpc/` | Slurm training and evaluation jobs |
| `baselines/` | Reference implementations and baseline material |
| `experiment/manuscript/` | Manuscript and analysis files |
| `experiment-1/` | Historical source-provenance and structure feasibility audit |

The `main.ipynb` notebook, historical token-gated experiments, and
`experiment-1/` are retained for provenance; they are not the selected
SiteContext-Kla inference route. Generated outputs and downloaded source data
are kept outside Git. See the benchmark READMEs for source checksums,
deduplication, split construction, negative-label rules, and evaluation
limitations. Putative negatives are not experimentally verified negatives.

## Predict new sites

Install the dependencies in `experiment/pcbert_kla_clean/requirements.txt`.
The inference command uses one of the five fitted SiteContext-Kla checkpoints
versioned in `artifacts/checkpoints/sitecontext-kla/` and the pinned
`facebook/esm2_t30_150M_UR50D` snapshot. Its input is a FASTA of
full-length proteins and a CSV of one-based candidate lysine positions; its
output is a CSV of prediction scores. See the
[inference guide](experiment/pcbert_kla_clean/examples/README.md) for a
complete example, input rules, and checkpoint instructions. Scores are not
calibrated probabilities of lactylation.

## Reproduce the study

The [benchmark protocol](experiment/pcbert_kla_clean/review_data/clear_lactyl_v1/README.md)
and [Slurm jobs](experiment/pcbert_kla_clean/hpc/README.md) document the
training and held-out evaluation. The
[checkpoint catalog](artifacts/checkpoints/README.md) identifies all five
training seeds for SiteContext-Kla and each reported comparator, including
multi-file HybridKla runs and external pretrained backbones. Benchmark scores
should be regenerated on the locked manifests, not compared with published
scores from different splits.
