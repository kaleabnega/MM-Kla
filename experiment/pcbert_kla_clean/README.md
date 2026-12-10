# SiteContext-Kla research implementation

This directory contains the model, benchmark preparation, matched comparator
training, ablations, and evaluation scripts. The selected SiteContext-Kla
architecture is `MeanProteinContext` in
`src/pcbert_kla_clean/positional_selected_followup_ablations.py`. It uses a
51-residue local sequence pathway and a frozen full-protein ESM2-150M pathway
with masked mean pooling. It does not use the earlier ProtBERT/physicochemical
gated-fusion architecture or a score-stacking ensemble.

## Entry points

| Task | Entry point |
|---|---|
| Predict candidate sites | [`scripts/predict_sitecontext_kla.py`](scripts/predict_sitecontext_kla.py) and [`examples/README.md`](examples/README.md) |
| Prepare locked CLEAR-Lactyl data | `scripts/prepare_clear_lactyl.py`, `scripts/lock_clear_lactyl.py`, and [`review_data/clear_lactyl_v1/README.md`](review_data/clear_lactyl_v1/README.md) |
| Train selected/ablation variants | `scripts/run_clear_selected_site_followup_ablations.py` and `hpc/project_selected_site_followup_ablations_five_seeds.sbatch` |
| Evaluate selected model | `scripts/evaluate_sitecontext_kla.py` and `hpc/project_sitecontext_kla_five_seed_evaluation.sbatch` |
| Evaluate matched comparators | `scripts/evaluate_r2_five_seeds.py` and the comparator-specific `hpc/` jobs |
| Check residual window similarity | `scripts/analyze_window_similarity.py` and the benchmark analysis directory |
| Run tests | `python -m unittest discover -s tests -v` |

The exact training environment from the selected-model HPC run is recorded in
[`artifacts/environment/sitecontext-training.freeze.txt`](../../artifacts/environment/sitecontext-training.freeze.txt).
Install `requirements.txt` for a compatible local environment; GPU training
and the study's end-to-end evaluation use the Slurm scripts. The frozen ESM2
snapshot is pinned at revision
`a695f6045e2e32885fa60af20c13cb35398ce30c`. Checkpoint locations and
the distinction between fitted and pretrained weights are documented in the
[`artifact catalog`](../../artifacts/checkpoints/README.md).

## Data and results

`review_data/clear_lactyl_v1/` documents the locked protein- and
homology-group-disjoint benchmark. `review_data/clear_kladb_external_v1/`
documents the screened separate-source cohorts. Raw downloads and generated
manifests are ignored under `downloaded-dataset/` and `outputs/`; their
checksums and reconstruction steps are in the benchmark documentation.
Unknown negatives remain putative negatives, and output scores are not
calibrated probabilities.

The `main.ipynb` notebook, `kaggle_*.ipynb` notebooks, earlier token-gated
models, and former benchmark protocols are retained as historical experiments.
They are not the entry points for the selected SiteContext-Kla model. The
reference PCBert-Kla implementation is in `../../baselines/`; source-provenance
work is retained in `../../experiment-1/`.
