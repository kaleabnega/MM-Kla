# Site-input positional predictor selection

The five-seed CLEAR-Lactyl validation ablation selects the site-input
positional predictor **without multiscale convolutions** for subsequent
evaluation. The implementation is
`SelectedSiteInputPositionalBranch`, which has the same state-dictionary keys
and forward computation as the tested `NoMultiscaleConvolutions` variant.
The existing five ablation checkpoints can therefore be loaded directly;
they do not require retraining.

The selection is based on the locked validation partition, not the held-out
test partition. Mean AUPRC was 0.89713 (SD 0.00481) with the convolutions and
0.89708 (SD 0.00304) without them. The paired mean AUPRC difference was
0.00005 in favor of the convolutional model, while mean AUC and MCC were
slightly higher without the convolutions. These results support removing the
filters for a simpler architecture; they do not establish a performance gain
from their removal.

The selected model retains local residue and positional embeddings, the
BiLSTM, lysine-conditioned local attention, full-protein ESM2 context,
direct candidate-site ESM2 input, and the classifier. Only the width-3,
width-5, and width-9 local convolutional filters and their projection are
removed. The five saved models and their validation reports are under
`outputs/hpc_positional_plm_site_ablations_five_seeds/results/no_multiscale_convolutions/seed_<seed>/`.
The aggregate results are in the adjacent `summary.json` and
`individual_results.csv`; the predefined seeds are 42, 123, 777, 2025,
and 3407. No held-out test scores were used in this selection.
