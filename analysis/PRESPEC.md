# Pre-specification (written 2026-11-27 before the full run was inspected)

Only the 18-second test run (1 repeat, tiny settings) had been seen when this was written.

## Question
Can feature selection be made independent of which radiologist drew the mask, and does that help a model generalise from one reader's masks to the other reader's?

## Primary endpoint (one comparison, no multiplicity correction needed)
Set ALL5 and the single source ADC are NOT chosen post hoc: the primary set is **ALL5 (all five sources)**, model **LR**, 3 x 5-fold patient-grouped CV.
Outcome: AUC on **Mask 2 of independent-pair lesions** (the 48 lesions in 24 patients where the readers really differ), model fitted without the test patients.
Contrast: strategy **ICC_soft** (new, below) versus **M1_only**; 95% patient-cluster bootstrap CI of the AUC difference.
Success = CI excludes 0 in favour of ICC_soft. Anything else is reported as no demonstrated benefit.

## Secondary endpoints (descriptive, reported with CIs, no claims of significance)
1. The same contrast for every source and combination, both models, and for the other strategies (ICC_filter at 0.50/0.75/0.90, Mask_average, Augment_both, Shift_harmonised, CrossMask_stable, ICC_filter+Augment).
2. Selection independence: Jaccard overlap of the selected features when reader roles are swapped.
3. Cross-reader prediction agreement on independent pairs (Spearman and class agreement of predictions made from Mask 1 and Mask 2 of the same lesion).
4. Effect of MRI source: ICC and reader-variance share by source and feature family; cluster structure per source against the PC-permuted null.
5. Nested variance components (patient, lesion within patient, reader, residual) per feature: share of variance attributable to the reader.

## New method to be tested (ICC_soft)
Instead of a hard ICC cut-off, every candidate feature's univariate score |AUC - 0.5| is multiplied by its training-patient ICC(2,1) clipped to [0, 1]; the top features (K = 10, Spearman-pruned at 0.9) are kept. ICC is estimated only on the training patients' independent pairs. Rationale: a hard threshold discards informative moderately-reproducible features and ignores how much signal a feature carries; the weight trades reproducibility against signal.

## Rules
- No outcome, set, model or threshold is added or dropped after seeing results.
- Chance level comes from the patient-level label-permutation null.
- If nothing beats M1_only with a CI excluding 0, the paper reports a negative result.

---
# Addendum 2026-11-27 (before any result from the new data was inspected)
The analysis moves from the old LIFEx tables to features re-extracted with PyRadiomics from the radiologist-verified aligned masks (see extraction/).
- **Cohort:** the 106 lesions whose Mask 2 exists in the original Mask 2 folder (105 files + the P13 lesion). The other 25 lesions (patients 41-50) have no Mask 2 and are excluded from every reader comparison.
- **Independent pairs:** non-identical masks with Dice > 0.1 (69 lesions). The 36 voxel-identical pairs (patients 1-4 and 17-24) stay in the cohort and are flagged. The P13 pair (Dice 0, left/right conflict) is excluded.
- **Labels:** BI-RADS of the breast (INFO.xlsx); 3 left-breast lesions of P3 take the label of the companion study's table (0) because INFO.xlsx has no entry; P8 and P38 have no label and enter the agreement analysis only.
- **Primary endpoint unchanged:** ALL5, LR, ICC_soft versus M1_only, AUC on Mask 2 of independent-pair lesions, patient-cluster bootstrap CI. The feature set is the 107 PyRadiomics features per source (535 in ALL5).

---
# Addendum 2 (2026-11-27, requested by the study team; written before this run)
Final analysis set = **independent lesions only**: real, non-identical Mask 2 with Dice > 0.1 (69 lesions). The 36 identical-mask lesions, the 25 lesions without a Mask 2 and the zero-overlap patient 13 lesion are excluded from every analysis. All agreement, structure and prediction analyses use this set; training and testing both use only these lesions. The primary endpoint and all strategies are unchanged. The results on the 105-lesion set (RESULTS_SUMMARY.md) are kept as a sensitivity analysis.

---
# Addendum 3 (2026-11-28): reproducible feature clusters as model input (written before the analysis was run)
Endpoint wording: low vs high BI-RADS suspicion (not histology). Cohort: the 69 independent lesions (67 labelled), same folds and models as the main analysis.
**Method (all inside each training fold):** (1) keep features with training-fold ICC >= tau (0.75 or 0.90); (2) cluster the kept features by average-linkage hierarchical clustering on 1 - |Spearman rho| of the Mask 1 training z-scores, cut at distance 0.30; (3) one score per cluster, either the sign-aligned mean of the z-scored members ("mean") or the member with the highest training ICC ("best"); (4) rank clusters by |AUC - 0.5|, keep the top 10, fit logistic regression or extra trees on Mask 1, evaluate on Mask 2 and Mask 1 of the held-out patients. Reference strategies: Mask 1 only and feature-level ICC filters (same folds).
**Primary endpoint (one comparison):** ALL5, logistic regression, "mean" clusters with tau = 0.75 vs Mask 1 only, AUC on Mask 2, 95% patient-cluster bootstrap CI. Success = CI excludes 0 in favour of clusters.
**Secondary (descriptive):** all other source sets/models/variants; cross-reader Spearman agreement of predictions; mean ICC of the model inputs on held-out lesions; adjusted Rand index between feature clusterings built from Mask 1 and from Mask 2; number and composition (sources) of clusters on the full independent set.
Chance level stays the patient-label permutation null of the main analysis. A null result will be reported as such.

---
# Addendum 4 (2026-12-01): genuine second-reader masks recovered (written before features of the new masks were analysed)
The original second-reader files were found (folders by radiologist). Reader 1 (old Mask 1) = Nazari folder, byte-identical to the old Mask 1 originals; reader 2 = Mirzaiee folder (130 of 131 lesions). Raw masks were aligned with the same rule that reproduces the verified Mask 1 alignment (Dice 1.000 on all 131 lesions): flip z, crop or pad to the image slice count, copy image geometry. Features were extracted with identical PyRadiomics settings.
- **New analysis set:** the 130 lesions with a reader-2 mask; excluded as non-independent or unmatched: 2 voxel-identical lesions (patient 1 lesion 3, patient 17 lesion 2) and 1 lesion with no overlap (patient 18). Expected independent set about 127 lesions from 49 patients.
- **The earlier analyses (69 lesions) are superseded as main results and kept as a sensitivity analysis**, because they used a partial second-reader set that was incomplete and partly copies of reader 1.
- **All pre-specified endpoints stay unchanged and are re-run once on the new set:** (1) primary: ALL5, logistic regression, ICC-weighted vs Mask 1 only, AUC on Mask 2 (addendum 1/2 wording), and (2) cluster primary: ALL5, logistic regression, mean clusters at ICC >= 0.75 vs Mask 1 only (addendum 3). Secondary analyses, chance level and rules are as before.
