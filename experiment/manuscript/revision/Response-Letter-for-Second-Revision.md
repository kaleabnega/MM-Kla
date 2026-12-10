---
title: "Response to the Reviewer: Second Revision"
subtitle: "Manuscript CSBJ-D-26-01011R1"
date: "10 December 2026"
geometry: margin=0.78in
fontsize: 10pt
colorlinks: true
---

**Working draft.** This letter records completed analyses and the present scope of the revision. It must be reconciled with the final manuscript and public artifact release before submission.

Dear Editor and Reviewer,

We thank you for the detailed second-round assessment. We agree that a leakage-controlled benchmark, a justified architecture, repeated training runs, and reproducible comparisons must form the basis of the revised claims. We respond to each point below and distinguish completed analyses from changes that have not yet been incorporated into the article.

### 1. Results from the compromised benchmark

**Response.** We agree that overlapping DeepKla/PCBert-Kla benchmark results cannot support a generalization claim.

**Action taken.** Our audit found 255 of 354 nominal test windows in training, including 170 of 177 positive test windows. The current manuscript's abstract and main performance comparison use the leakage-controlled CLEAR-Lactyl benchmark instead; the leakage audit remains in the main text. Historical scores are not treated as primary evidence.

### 2. Justification of architectural complexity

**Response.** We accept that the earlier ProtBERT, handcrafted-feature, gated-fusion, residual-head, and stacking combination was not justified by its component ablations. A revised claim must follow the simpler architecture selected on development data.

**Action taken.** We investigated a single-network local BiLSTM plus frozen full-protein ESM2 design without the earlier ProtBERT-feature fusion or logistic combiner. Five-seed validation ablations include jointly simplified controls and path removals: the masked-mean context candidate reached AUPRC 0.9047, versus 0.8498 without the ESM2 path and 0.8085 without the local path. Further local-component controls are complete; additional protein-context controls are in progress on the same validation split. The final architecture and its held-out comparison must be fixed consistently in the article.

### 3. Limited value of the ProtBERT-based predictor

**Response.** We agree that a modest gain from the ten-network combination does not, by itself, justify its computational cost.

**Action taken.** The proposed single-network design omits the ProtBERT-based predictor and logistic score combiner. Accordingly, logistic coefficients and uncertainty versus an unweighted average are no longer properties of the proposed model. A compute profile exists for the earlier single-network site-input configuration; the final configuration's parameter count, runtime, inference cost, and GPU memory must be reported from its own run.

### 4. Independent training runs

**Response.** We agree that resampling saved predictions cannot measure retraining variability and that five outer folds are not five independent runs.

**Action taken.** We trained five predefined seeds (42, 123, 777, 2025, and 3407) and saved individual held-out predictions and mean and standard deviation for the single-network site-input model, a simplified control, and matched comparators. On the 5,888-site CLEAR-Lactyl test, that site-input configuration reached AUPRC 0.8896 +/- 0.0028 across seeds. These results do not automatically transfer to the newer masked-mean candidate; it requires its own final held-out evaluation if retained.

### 5. Fairness and completeness of comparators

**Response.** We agree that shared test rows alone do not make training procedures identical. Ensemble size and implementation adaptations must be disclosed.

**Action taken.** PCBert-Kla, adapted DeepKla and HybridKla, TransKla, and AttentionKla were retrained and scored on the locked split across five seeds. The saved evaluation identifies one network per seed for the single-network methods and HybridKla's intrinsic multi-network ensemble. Training settings, selection procedures, and adaptations are recorded in the experiment code and reports. The earlier statement that TransKla was in the manuscript was incorrect; the second revision must either include its matched comparison and discussion or correct that statement explicitly. AttentionKla supplies the CLEAR-Lactyl-associated comparator.

### 6. Conventional machine-learning baselines

**Response.** We agree that component ablations do not replace conventional feature-based comparisons.

**Action taken.** We evaluated regularized logistic regression and histogram gradient boosting on mean-pooled ProtBERT embeddings, the 27 descriptors, CKSAAP, their specified combinations, and a separate frozen-ESM2 feature set. Hyperparameters were selected on development data; validation and held-out predictions and settings were saved. These results must be presented as feature-based controls, not as architectural ablations of the final model.

### 7. External validation and local similarity

**Response.** We agree that a protein-grouped split from one source cannot establish cross-study generalization, and full-protein homology filtering does not rule out locally similar windows.

**Action taken.** We screened a separate KlaDB study cohort against all CLEAR-Lactyl partitions by accession, full-protein homology, and exact 51-residue windows. The resulting full cohort has 2,990 sites, including 244 positives; frozen CLEAR-trained models were evaluated on it. We also computed each CLEAR held-out window's maximum local similarity to training windows and stratified predictive results by similarity band. Release hashes, negative-label rules, split manifests, and screening parameters are documented. The KlaDB results are presented as a separately sourced sensitivity analysis with their provenance limitations, not as proof of unrestricted cross-study generalization.

### 8. Realistic imbalance and score interpretation

**Response.** We agree that precision on a nearly balanced test does not predict screening precision at lower prevalence.

**Action taken.** We evaluated the 1:5 KlaDB study cohort (244 positives, 1,220 putative negatives) and the full eligible cohort (244 positives, 2,746 putative negatives). Frozen-score analyses report precision at ranks 25, 50, and 100; recall and realized precision at validation-selected high-precision thresholds; and Brier score and calibration-bin summaries. The targeted precision did not transfer to KlaDB. We therefore refer to model outputs as *prediction scores*, not calibrated lactylation probabilities.

### 9. ProtBERT depth and optimization

**Response.** We agree that the prior depth comparison could not establish an intrinsic advantage of four ProtBERT layers over all deeper or differently optimized configurations.

**Action taken.** The proposed single-network architecture does not use ProtBERT, so the earlier depth table is not evidence for its design. The frozen full-protein ESM2 encoder is identified explicitly as a feature extractor; we do not claim that freezing is superior to ESM2 fine-tuning. The final manuscript must remove obsolete ProtBERT-depth conclusions and report the actual selected architecture and computational protocol.

### 10. Descriptor definitions and reproducibility

**Response.** We agree that the previous Table 2 reference and the incomplete sentence in our response were errors. Public code alone is insufficient for direct reuse.

**Action taken.** The 27-descriptor definitions, order, Biopython operations, and train-only scaling are documented in `FEATURES.md` for the feature-based comparators. The proposed single-network architecture no longer uses that descriptor branch or a ten-model logistic ensemble. Split manifests, seeds, scripts, and per-site predictions exist; we have **not** verified a public, versioned release of final checkpoints, fitted preprocessing objects, and an example inference command. The response and availability statement must not claim those artifacts are public until the release is complete.

We appreciate the reviewer's insistence that architectural and generalization claims match the evidence. The completed experiments materially strengthen the revision, while the remaining manuscript alignment and artifact-release checks are necessary before this working draft can serve as a submission response.

Sincerely,

The authors
