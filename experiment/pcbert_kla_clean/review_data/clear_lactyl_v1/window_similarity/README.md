# Train-to-Test Window Similarity

This analysis compares every held-out 51-residue input window against all
20,599 CLEAR-Lactyl training windows. It reports the largest center-aligned
identity and the largest ungapped local identity over shifts of up to ten
residues (at least 41 overlapping positions). The local identity determines
the fixed bands below. This is an exhaustive comparison under the stated
ungapped alignment rule, not a gapped Smith--Waterman search. No labels or
model scores were used to choose nearest neighbors or similarity bands.

The analysis used the locked manifest with SHA-256
`f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b`,
the frozen five-seed CLEAR held-out predictions, and the frozen five-seed
KlaDB study-cohort predictions. Predictions were matched to the manifests by
accession, position, and label. The decision threshold remained 0.5.
The implementation is [`analyze_window_similarity.py`](../../../scripts/analyze_window_similarity.py)
at commit `be15ff4`; HPC job 3607 produced these files.

## Site Counts And Selected-Model Performance

The metrics are the mean across seeds 42, 123, 777, 2025, and 3407. AUPRC
prevalence baselines are shown because they differ across strata.

| Cohort | Maximum local identity | Sites | Positives | Prevalence | AUPRC | AUROC | MCC |
|---|---|---:|---:|---:|---:|---:|---:|
| CLEAR held-out | <30% | 3,909 | 1,892 | 0.4840 | 0.8874 | 0.9027 | 0.6525 |
| CLEAR held-out | 30--<50% | 1,850 | 949 | 0.5130 | 0.8927 | 0.8941 | 0.6339 |
| CLEAR held-out | 50--<70% | 90 | 40 | 0.4444 | 0.8712 | 0.8919 | 0.6258 |
| CLEAR held-out | >=70% | 39 | 30 | 0.7692 | 0.9879 | 0.9556 | 0.6425 |
| KlaDB study full | <30% | 2,148 | 189 | 0.0880 | 0.2033 | 0.7014 | 0.1691 |
| KlaDB study full | 30--<50% | 829 | 55 | 0.0663 | 0.1182 | 0.6696 | 0.1132 |
| KlaDB study full | 50--<70% | 12 | 0 | 0 | undefined | undefined | undefined |
| KlaDB study full | >=70% | 1 | 0 | 0 | undefined | undefined | undefined |
| KlaDB study 1:5 | <30% | 1,053 | 189 | 0.1795 | 0.3436 | 0.6988 | 0.2097 |
| KlaDB study 1:5 | 30--<50% | 406 | 55 | 0.1355 | 0.2255 | 0.6714 | 0.1560 |
| KlaDB study 1:5 | 50--<70% | 5 | 0 | 0 | undefined | undefined | undefined |
| KlaDB study 1:5 | >=70% | 0 | 0 | undefined | undefined | undefined | undefined |

The upper CLEAR bands are small and differ substantially in positive
prevalence; their AUPRC values should not be interpreted as a monotonic
effect of similarity. The KlaDB bands above 50% have no positive-labelled
sites, so ranking metrics cannot be estimated there.

The full-cohort KlaDB mean AUPRC was 0.1796 for the selected site-input
model and 0.1885 for the jointly simplified control; the cohort prevalence
baseline was 0.0816. The 1:5 cohort has a different baseline (0.1667) and
must be interpreted separately. Per-seed results for all evaluated models,
all thresholded metrics, and per-site nearest training matches are retained
in the accompanying CSV and JSON files.

## Reproduction And Files

`clear_heldout_similarity.csv`, `kladb_study_full_similarity.csv`, and
`kladb_study_1to5_similarity.csv` record each site's nearest training match,
centered identity, and maximum shifted identity. The corresponding
`*_stratified.json` files contain counts, individual-seed metrics, means, and
standard deviations for every model. The script requires the locked CLEAR
manifest, the fixed KlaDB manifests, and the saved prediction directories
listed in [`project_window_similarity.sbatch`](../../../hpc/project_window_similarity.sbatch).
The generated files are included here so the reported strata can be inspected
without rerunning GPU inference.
