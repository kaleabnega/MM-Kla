# Fitted model artifacts

This catalog distinguishes fitted weights from pretrained backbones and
generated predictions. The five SiteContext-Kla refit checkpoints are staged
at `sitecontext-kla/seed_<seed>/model.pt`, with their training reports. These
five selected-model weights and reports are versioned in Git. Their original
validation predictions are retained locally but not versioned. The fitted
local-only, protein-context-only, TransKla,
DeepKla, AttentionKla, PCBert-Kla, and conventional baseline artifacts are
also staged locally in directories named after each model. Their binaries are
ignored by Git. Verify the selected-model copy with
`sha256sum -c SHA256SUMS` from this directory.

HybridKla's five 41-file ensembles remain in the HPC experiment store because
their combined checkpoint footprint exceeds local free disk space. Comparator
weights are not included in a Git clone or available as a public download
from this repository. An artifact repository must be supplied for independent
use of those fitted comparators; do not treat this catalog as their weight
release.

All paths below are relative to
`experiment/pcbert_kla_clean/outputs/` in the HPC working copy. The five
predefined seeds are **42, 123, 777, 2025, 3407**. `seed_42` for PCBert-Kla,
DeepKla, and HybridKla is in `hpc_clear_lactyl_development`; the other four
are in `hpc_r2_comparators_five_seeds`. Paths are training artifacts, not
post-hoc exports from test predictions.

| Fitted model | Per-seed checkpoint and companion files |
|---|---|
| SiteContext-Kla (selected masked-mean model) | `hpc_selected_site_followup_ablations_five_seeds/results/mean_protein_context/seed_<seed>/{model.pt,report.json,validation_predictions.csv}` |
| Local-path-only control | `hpc_r2_five_seed_heldout/local_only/seed_<seed>/{model.pt,report.json}` |
| Protein-context-only control | `hpc_mean_context_ablations_array/results/esm2_only/seed_<seed>/{model.pt,report.json}` |
| TransKla | `hpc_transkla_matched_five_seeds/results/seed_<seed>/refit/transkla_best.pt`, with report under `results/seed_<seed>/report.json` |
| AttentionKla | `hpc_r2_comparators_five_seeds/attentionkla/seed_<seed>/development/adapter/{adapter_model.safetensors,adapter_config.json}`, with `development/{report.json,tokenizer/}` |
| PCBert-Kla, seeds 123/777/2025/3407 | `hpc_r2_comparators_five_seeds/baseline/seed_<seed>/results/clear_lactyl/runs/<run-id>/{baseline_development.pt,feature_scaler_development.joblib}`; run IDs are 123=`6d3ca87552b5`, 777=`701117d7b89d`, 2025=`97cfdd35bcdd`, 3407=`891efd39ac7f` |
| PCBert-Kla, seed 42 | `hpc_clear_lactyl_development/baseline/seed_42/results/clear_lactyl/runs/e3ed54d4313f/{baseline_development.pt,feature_scaler_development.joblib}` |
| DeepKla (adapted), seeds 123/777/2025/3407 | `hpc_r2_comparators_five_seeds/deepkla_aligned/seed_<seed>/results/best_model.pt` |
| DeepKla (adapted), seed 42 | `hpc_clear_lactyl_development/deepkla_aligned/seed_42/results/best_model.pt` |
| HybridKla (adapted), seeds 123/777/2025/3407 | `hpc_r2_comparators_five_seeds/hybridkla_architecture_aligned/seed_<seed>/results/checkpoints/`: `META.pth` and eight branches (`LSTM`, `AAINDEX`, `ACF`, `PSEAAC`, `GPS`, `CKSAAP`, `OBC`, `ESM2`) across folds 0-4, 41 files total |
| HybridKla (adapted), seed 42 | Same 41-file layout under `hpc_clear_lactyl_development/hybridkla_architecture_aligned/seed_42/results/checkpoints/` |
| Conventional feature baselines | `hpc_r2_conventional_baselines/models/*.joblib` (12 fitted classifiers: regularized logistic regression and histogram gradient boosting on six feature sets) |

The HybridKla table entry has **eight** branches; five folds per branch plus
one meta-model make 41 files. Keep each complete per-seed directory together
when exporting. The PCBert-Kla scaler is required with its network. The
AttentionKla adapter requires its tokenizer and the base model specified in
its adapter configuration. The selected SiteContext-Kla checkpoint requires
the frozen `facebook/esm2_t30_150M_UR50D` snapshot at revision
`a695f6045e2e32885fa60af20c13cb35398ce30c`; the base model is not a
fitted study checkpoint and is distributed separately by its original
publisher. The other models' dependency and adaptation details are in their
training scripts and reports.

For SiteContext-Kla inference, use
[`predict_sitecontext_kla.py`](../../experiment/pcbert_kla_clean/scripts/predict_sitecontext_kla.py)
and the [example](../../experiment/pcbert_kla_clean/examples/README.md).
The checkpoint's `report.json` records its selected epoch, training seed,
benchmark and proteome hashes, and validation metrics. No checkpoint should
be used on a differently indexed protein sequence without verifying the
candidate accession and one-based position.
