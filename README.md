# breast-mri-radiomics-reader-agreement
# Segmentation Dependence in Multiparametric Breast MRI Radiomics

Study code for *Segmentation Dependence in Multiparametric Breast MRI Radiomics — Feature Reproducibility, Prediction Agreement, and Cross-Reader Model Performance*.

This retrospective study asks whether filtering radiomic features for inter-reader agreement makes feature selection, predictions, and model performance less dependent on who draws the lesion mask. Two radiologists independently segmented breast lesions evaluated on five MRI sources: pre-contrast DCE-T1, the first two post-contrast DCE-T1 phases, T2-weighted STIR, and ADC. The final analysis included 127 lesions from 48 patients, with 125 lesions labeled for supervised modeling. The endpoint was breast-level BI-RADS suspicion (1–3 versus 4–5). Histopathology was outside the scope of this endpoint.

## What the study found

- Mean feature ICC(2,1) ranged from 0.91 to 0.94 across sources.
- Training-fold ICC filtering at 0.75–0.90 increased mean cross-reader prediction agreement (Spearman correlation from 0.71 to 0.90). Selected features still showed limited overlap when reader roles were swapped (Jaccard index 0.19–0.52).
- In the prespecified all-source logistic regression comparison, ICC-weighted selection changed cross-reader AUC by +0.010 (95% CI −0.093 to +0.109) versus the Mask 1 baseline. The corresponding comparison for reproducible feature clusters yielded −0.018 (95% CI −0.135 to +0.095).

## Repository layout

| Directory | Contents |
| --- | --- |
| [preprocessing](preprocessing/) | Mask mapping and alignment, geometry checks, and overlap-based lesion pairing |
| [feature_extraction](feature_extraction/) | PyRadiomics extraction and assembly of lesion metadata and feature tables |
| [analysis](analysis/) | Agreement atlas, nested variance components, label-free structure, patient-grouped cross-validation, permutation benchmarks, and reproducible feature clusters |
| [figures](figures/) | Cohort flow, mask examples, and figures generated from analysis tables |
| [manuscript_tools](manuscript_tools/) | Word manuscript assembly, bibliography, captions, and document checks |

[The analysis plan](analysis/PRESPEC.md) records the primary comparisons and the dated cohort amendments. Its earlier cohort counts refer to earlier mask sets.

## Environments and inputs

The original workflow used Python 3.9 for extraction with `pyradiomics==3.1.0`, SimpleITK, NumPy, pandas, and nibabel. Preprocessing also uses SciPy, and reading the Excel label file requires openpyxl. Analysis used Python 3.13 with NumPy, pandas, SciPy, scikit-learn, statsmodels, and Matplotlib. Manuscript assembly additionally uses python-docx, lxml, and latex2mathml. Word is used for equation conversion.

This is a code-only snapshot. Reproducing the study requires separate access to the MRI, masks, and labels for extraction, or to the study-specific feature and metadata tables for analysis. Consult the article's data availability statement for access. Several scripts contain workstation-specific absolute Windows paths. Set their input, output, and module paths before running, and adapt Windows path concatenations if using another operating system.

## Reproduction workflow

1. **Prepare the paired masks.** Use the mapping and alignment scripts in `preprocessing/`. Run the geometry checks and generate `aligned_mask_pair_comparison.csv` with `mask_compare_aligned.py`. Preserve the reader-2 alignment report as `aligned_reader2_report.csv`. The main analysis keeps aligned, non-identical pairs with Dice greater than 0.10.
2. **Extract features and build the study tables.** Point the extraction script's image path at the NIfTI data and set `MASK_ROOT` to the directory containing `Aligned-Mask1/` and `Aligned-Mask2/`. Both readers use the same source-specific bin widths, calculated as intensity range divided by 64, and 1 mm isotropic resampling. Configure `EXT`, `INFO`, and `OLD` in `build_dataset.py` for the pairing report, BI-RADS workbook, and legacy label CSV.

   ```bash
   python feature_extraction/extract_features.py --out study_inputs/features_both
   python feature_extraction/build_dataset.py --features study_inputs/features_both --out study_inputs/dataset131
   ```

3. **Run the main analysis.** Set `EXT` in `analysis/run_analysis_v2.py` to the input directory containing `dataset131/cohort_meta.csv`, `dataset131/features_meta.csv`, `features_both/pyradiomics_long_rows.csv`, and `aligned_reader2_report.csv`. Set `OLD` to the root containing `Mask1/Pre_M1.csv` for the legacy label lookup. Update or remove the workstation-specific module search path so Python uses the bundled `pipeline.py` and `extend.py`.

   ```bash
   python analysis/run_analysis_v2.py --out results/main --seed 42
   ```

   The default stages run feature agreement (A), label-free structure (B), supervised cross-reader evaluation (C), permutation benchmarks (P), variance decomposition (D), and additional selection strategies (E). Stage B reads the agreement atlas produced by stage A. Supervised evaluation groups folds by patient and estimates the ICC filters and weights on training patients.

4. **Evaluate reproducible feature clusters and generate figures.** Set `RA_MODULE` to the included `run_analysis_v2` module, then run the cluster analysis. `--quick` is available on both analysis entry points and reduces computation for a smoke run. Use the full settings for study results. Point the figure scripts at the relevant reports and results before running them.

   ```bash
   RA_MODULE=run_analysis_v2 python analysis/cluster_features.py --out results/clusters
   ```
