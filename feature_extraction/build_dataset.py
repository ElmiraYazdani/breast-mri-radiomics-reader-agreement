"""Build the 131-lesion two-reader dataset from the PyRadiomics long table (read-only inputs).

* lesion key = P{patient}_S{S}_{side}, named after the Mask 1 file
* Mask 2 is matched to Mask 1 by best voxel overlap (Hungarian, from aligned_mask_pair_comparison.csv), never by lesion number
* label = BI-RADS of the lesion's breast: 1 for BI-RADS 4-5, 0 for 1-3 (INFO.xlsx, Sheet2 columns LR / LL; only those columns are read)
* identical flag = Mask 1 and Mask 2 voxel-identical
Outputs go to <out>: cohort_meta.csv, wide_mask1.csv, wide_mask2.csv, features_meta.csv, build_report.json
"""
import argparse, json, os, re
import numpy as np, pandas as pd

EXT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
INFO = r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\INFO.xlsx"
OLD = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin"
SEQS = ["Pre", "Post1", "Post2", "T2", "ADC"]
DISC_CLASSES = {"glcm", "glrlm", "glszm", "gldm", "ngtdm"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rep = {}
    long = pd.read_csv(os.path.join(a.features, "pyradiomics_long_rows.csv"))
    rep["rows"] = len(long); rep["rows_with_error"] = int(long["error"].notna().sum()) if "error" in long.columns else 0
    comp = pd.read_csv(os.path.join(EXT, "aligned_mask_pair_comparison.csv"))
    comp["key"] = comp.m1_name.str.replace(r"^M1_S(\d+)_P(\d+)_([LR]).*", lambda m: f"P{m.group(2)}_S{m.group(1)}_{m.group(3)}", regex=True)
    comp["m2_name"] = comp.best_match_name
    rep["lesions"] = len(comp); rep["patients"] = int(comp.patient.nunique())
    # labels from INFO.xlsx (only PAT ID, LR, LL are used)
    s2 = pd.read_excel(INFO, sheet_name="Sheet2", usecols=["PAT ID", "LR", "LL"])
    lab = {}
    for _, r in s2.iterrows():
        p = int(str(r["PAT ID"]).replace("P", ""))
        lab[(p, "R")] = r["LR"]; lab[(p, "L")] = r["LL"]
    comp["label"] = [lab.get((p, s), np.nan) for p, s in zip(comp.patient, comp.side1)]
    rep["lesions_without_label"] = int(comp.label.isna().sum())
    # cross-check against the old LIFEx CSVs (same lesion key, Mask 1, Pre sheet)
    old = pd.read_csv(os.path.join(OLD, "Mask1", "Pre_M1.csv"), encoding="utf-8-sig")
    old["key"] = old.INFO_NameOfRoi.str.replace(r"^M1_S(\d+)_P(\d+)_([LR]).*", lambda m: f"P{m.group(2)}_S{m.group(1)}_{m.group(3)}", regex=True)
    j = comp.merge(old[["key", "Lable"]], on="key", how="inner")
    rep["label_check_vs_old_csv"] = dict(n=int(len(j)), agree=int((j.label == j.Lable).sum()))
    comp["identical"] = comp.identical_voxels.fillna(False).astype(bool)
    comp["dice"] = comp.best_match_dice
    comp[["key", "patient", "side1", "idx1", "m1_name", "m2_name", "best_match_side", "label", "identical", "dice", "vox1", "vox2"]].to_csv(os.path.join(a.out, "cohort_meta.csv"), index=False)
    # wide matrices
    feat_cols = [c for c in long.columns if c.startswith("original_")]
    long = long[long.get("error", pd.Series(index=long.index, dtype=object)).isna()] if "error" in long.columns else long
    long["name"] = long.mask_name
    for mk, namecol in ((1, "m1_name"), (2, "m2_name")):
        parts = []
        for s in SEQS:
            d = long[(long.seq == s) & (long["mask"] == mk)].drop_duplicates("name").set_index("name")
            d = d.reindex(comp[namecol].values)[feat_cols]
            d.index = comp.key.values; d.columns = [f"{s}__{c}" for c in d.columns]; parts.append(d)
        w = pd.concat(parts, axis=1)
        w["pid"] = comp.patient.values; w["label"] = comp.label.values
        w.to_csv(os.path.join(a.out, f"wide_mask{mk}.csv"))
        rep[f"mask{mk}_lesions_with_all_five_sources"] = int(w[[c for c in w.columns if "__" in c]].notna().all(axis=1).sum())
    rep["features_per_source"] = len(feat_cols)
    meta = pd.DataFrame({"key": [f"{s}__{c}" for s in SEQS for c in feat_cols]})
    meta["seq"] = meta.key.str.split("__").str[0]; meta["feature"] = meta.key.str.split("__", n=1).str[1]
    meta["fam"] = meta.feature.str.split("_").str[1]
    meta["family"] = meta.fam.map({"shape": "Shape", "firstorder": "FirstOrder", "glcm": "GLCM", "glrlm": "GLRLM", "glszm": "GLSZM", "gldm": "GLDM", "ngtdm": "NGTDM"})
    meta["discretised"] = meta.fam.isin(DISC_CLASSES) | meta.feature.str.contains("firstorder_(Entropy|Uniformity)")
    meta.to_csv(os.path.join(a.out, "features_meta.csv"), index=False)
    rep["identical_pairs"] = int(comp.identical.sum()); rep["non_identical_pairs"] = int((~comp.identical).sum())
    rep["pairs_dice_lt_0.3"] = comp[comp.dice < 0.3][["key", "dice"]].values.tolist()
    rep["label_counts"] = comp.label.value_counts(dropna=False).to_dict()
    json.dump(rep, open(os.path.join(a.out, "build_report.json"), "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str)[:2500])


if __name__ == "__main__":
    main()
