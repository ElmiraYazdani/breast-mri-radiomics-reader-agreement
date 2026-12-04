"""Analysis set with the genuine second reader (Mirzaiee masks, 130 lesions).  build() has the interface of run_analysis.build().
python run_analysis_v2.py --out <dir> [--quick] [--stages A,B,C,P,D,E]
"""
import argparse, json, os, sys, warnings
import numpy as np, pandas as pd

KR = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\kaggle_runs\2026-11-27_seg-independent-radiomics\src"
EXT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
OLD = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin"
sys.path.insert(0, KR); sys.path.insert(0, EXT)
import pipeline as P, extend as E  # noqa
warnings.filterwarnings("ignore")
SEQS = ["Pre", "Post1", "Post2", "T2", "ADC"]


def build(independent_only=True):
    meta_c = pd.read_csv(os.path.join(EXT, "dataset131", "cohort_meta.csv"))            # keys + labels from INFO.xlsx (same keys as reader 1 files)
    rep = pd.read_csv(os.path.join(EXT, "aligned_reader2_report.csv"))
    rep["key"] = [f"P{p}_S{s}_{sd}" for p, s, sd in zip(rep.patient, rep.S1, rep.side)]
    rep = rep.set_index("key")
    old = pd.read_csv(os.path.join(OLD, "Mask1", "Pre_M1.csv"), encoding="utf-8-sig")
    old["key"] = old.INFO_NameOfRoi.str.replace(r"^M1_S(\d+)_P(\d+)_([LR]).*", lambda m: f"P{m.group(2)}_S{m.group(1)}_{m.group(3)}", regex=True)
    lab_old = dict(zip(old.key, old.Lable))
    meta_c["label_final"] = meta_c.label
    miss = meta_c.label_final.isna() & meta_c.key.str.startswith("P3_")
    meta_c.loc[miss, "label_final"] = meta_c.loc[miss, "key"].map(lab_old)
    cm = meta_c.set_index("key")
    cm["status"] = rep.status.reindex(cm.index); cm["dice2"] = rep.dice_vs_reader1.reindex(cm.index); cm["ident2"] = rep.identical_to_reader1.reindex(cm.index).fillna(False).astype(bool)
    has = cm.status == "aligned"
    keep = has & (cm.dice2 > 0.1) & (~cm.ident2 if independent_only else True)
    cm = cm[keep]
    fm = pd.read_csv(os.path.join(EXT, "dataset131", "features_meta.csv")); fm["family"] = fm.family.fillna("Other")
    long = pd.read_csv(os.path.join(EXT, "features_both", "pyradiomics_long_rows.csv"))        # one fresh PyRadiomics run, both masks, identical settings
    long = long[long["error"].isna()] if "error" in long.columns else long
    long["key"] = long.mask_name.str.replace(r"^M[12]_S(\d+)_P(\d+)_([LR]).*", lambda m: f"P{m.group(2)}_S{m.group(1)}_{m.group(3)}", regex=True)
    feat_cols = [c for c in long.columns if c.startswith("original_")]
    def wide_for(mk):
        parts = []
        for s_ in SEQS:
            d = long[(long.seq == s_) & (long["mask"] == mk)].drop_duplicates("key").set_index("key")[feat_cols]; d.columns = [f"{s_}__{c}" for c in d.columns]; parts.append(d)
        return pd.concat(parts, axis=1)
    w1, w2 = wide_for(1), wide_for(2)
    feats = [c for c in fm.key if c in w1.columns and c in w2.columns]
    ok = []
    for c in feats:
        a, b = w1.loc[cm.index, c], w2.reindex(cm.index)[c]
        if a.notna().sum() > 20 and b.notna().sum() > 20 and a.std() > 0 and b.std() > 0: ok.append(c)
    fm = fm[fm.key.isin(ok)].reset_index(drop=True)
    wide = {}
    for m, w in ((1, w1), (2, w2)):
        x = w.reindex(cm.index)[list(fm.key)].copy(); x["pid"] = cm.patient.values; x["label"] = cm.label_final.values; wide[m] = x
    ident = pd.Series(cm.ident2.values, index=cm.index)
    pair_all = list(cm.index); lab_ok = [k for k in pair_all if not np.isnan(wide[1].at[k, "label"])]
    info = dict(lesions_with_reader2=int(has.sum()), lesions_in_analysis=len(pair_all), patients=int(cm.patient.nunique()), identical=int(ident.sum()), independent=int((~ident).sum()),
                labelled=len(lab_ok), label_counts={str(k): int(v) for k, v in wide[1].loc[lab_ok, "label"].value_counts().items()}, features_per_source=int(fm[fm.seq == "Pre"].shape[0]), features_total=len(fm),
                dice_median=float(cm.dice2.median()), dice_q25=float(cm.dice2.quantile(.25)), dice_q75=float(cm.dice2.quantile(.75)))
    return wide, pair_all, lab_ok, ident, fm, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--quick", action="store_true"); ap.add_argument("--stages", default="A,B,C,P,D,E"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    wide, pair_all, lab_ok, ident, meta, info = build(True)
    json.dump(info, open(os.path.join(a.out, "cohort_info.json"), "w"), indent=1); print("COHORT", json.dumps(info))
    P.env_report(a.out)
    S = set(a.stages.split(",")); rng = np.random.default_rng(a.seed); q = a.quick; atlas = None
    wl = {m: wide[m].loc[lab_ok] for m in (1, 2)}
    if "A" in S: atlas = P.stage_agreement(wide, pair_all, ident, meta, a.out, 50 if q else 1000, rng)
    if "B" in S:
        if atlas is None: atlas = pd.read_csv(os.path.join(a.out, "agreement_atlas.csv"))
        P.stage_structure(wl, meta, atlas, a.out, B=10 if q else 100, H=20 if q else 100, rng=rng)
    if "C" in S: P.stage_supervised(wl, lab_ok, ident, meta, a.out, reps=1 if q else 3, B=50 if q else 500, K=10, rng=rng, models=("LR",) if q else ("LR", "ET"))
    if "P" in S: P.permutation_baseline(wl, lab_ok, ident, meta, a.out, B=5 if q else 100, K=10, rng=rng, sets=("ALL5",) if q else ("ALL5", "ADC+Post1+Pre"))
    if "D" in S: E.stage_variance_components(wide, pair_all, ident, meta, a.out, q)
    if "E" in S: E.stage_new_strategies(wl, lab_ok, ident, meta, a.out, reps=1 if q else 3, B=50 if q else 1000, rng=rng, models=("LR",) if q else ("LR", "ET"))
    print("ALL DONE")


if __name__ == "__main__":
    main()
