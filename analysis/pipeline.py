#!/usr/bin/env python
"""Segmentation-independent radiomics pipeline (v2), two readers x five MRI sources.

Stages
  QC    load the ten exports, repair the ADC Mask 1 header shift, match lesions, flag identical vs independent masks
  A     reader-agreement atlas per source x feature family (ICC(2,1) with patient-cluster bootstrap CI, CCC, Bland-Altman, variance components)
  B     effect of the MRI source on phenotype structure (PCA, Ward, patient-grouped consensus PAC, PC-permuted null)
  C     supervised cross-mask evaluation of segmentation-independent feature-selection strategies, per MRI source / combination,
        with every data-dependent step (ICC filter, harmonisation offsets, feature ranking) fitted INSIDE the training patients only

Run:  python pipeline.py --data /kaggle/input/<dataset> --out /kaggle/working/results [--quick]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import socket
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

SEQ = ["Pre", "Post1", "Post2", "T2", "ADC"]
DISCRETISED_FAMILIES = {"INTENSITY-HISTOGRAM", "GLCM", "GLRLM", "GLSZM", "NGTDM"}
SETS = {
    "Pre": ["Pre"], "Post1": ["Post1"], "Post2": ["Post2"], "T2": ["T2"], "ADC": ["ADC"],
    "ADC+Post1+Pre": ["ADC", "Post1", "Pre"], "DCE3": ["Pre", "Post1", "Post2"], "ALL5": SEQ,
}


# ------------------------------------------------------------------------------------------------ environment proof
def env_report(out):
    info = dict(hostname=socket.gethostname(), platform=platform.platform(), python=sys.version.split()[0],
                cpu_count=os.cpu_count(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        info["cpu_model"] = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        info["cpu_model"] = platform.processor()
    for lib in ("numpy", "pandas", "scipy", "sklearn"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            pass
    print("ENVIRONMENT", json.dumps(info))
    json.dump(info, open(os.path.join(out, "env.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------ loading + QC
def find_file(root, mask, seq):
    pat = re.compile(rf"^{seq}[_-]M{mask}\.csv$", re.I)
    for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        if pat.match(os.path.basename(p)):
            return p
    raise FileNotFoundError(f"{seq} mask {mask} not found under {root}")


def fam_of(col):
    if col.startswith("LOCAL_INTENSITY_HISTOGRAM"):
        return "LOCAL_INTENSITY_HISTOGRAM"
    return col.split("_")[0]


def smallest(lab):
    c = np.bincount(lab)
    return int(c[c > 0].min())


def read_export(root, mask, seq):
    df = pd.read_csv(find_file(root, mask, seq), encoding="utf-8-sig")
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    df["key"] = df["INFO_NameOfRoi"].str.replace(r"^M[12]_", "", regex=True)
    df["pid"] = df["INFO_NameOfRoi"].str.extract(r"_P(\d+)_")[0].astype(int)
    return df.set_index("key")


def feature_cols(df):
    return [c for c in df.columns if c not in ("INFO_PatientName", "INFO_NameOfRoi", "Lable", "pid")]


def repair_adc_mask1(adc1, adc2, pre1, pre2, qc):
    """ADC Mask 1 header carries one extra leading field, so every value sits under the previous feature name.
    Values are positionally aligned with the ADC Mask 2 header; relabel them and verify on identical-mask lesions."""
    f1, f2 = feature_cols(adc1), feature_cols(adc2)
    qc["adc_m1_header_shift"] = {"first_header": f1[0], "n_cols_m1": len(f1), "n_cols_m2": len(f2)}
    if f1[0] == f2[0]:
        qc["adc_m1_header_shift"]["repaired"] = False
        return adc1
    assert len(f1) == len(f2), "cannot relabel ADC M1: different feature counts"
    fixed = adc1.rename(columns=dict(zip(f1, f2)))
    # verification: on identical-mask lesions the non-discretised ADC features must match Mask 2 exactly
    vc, vol = "MORPHOLOGICAL_voxelsCounting(IBSI:No)[#vx]", "MORPHOLOGICAL_Volume(IBSI:RNU0)[cm3]"
    ident = [k for k in pre1.index.intersection(pre2.index)
             if np.isclose(pre1.at[k, vc], pre2.at[k, vc]) and np.isclose(pre1.at[k, vol], pre2.at[k, vol])
             and k in fixed.index and k in adc2.index]
    nd = [c for c in f2 if fam_of(c) in ("MORPHOLOGICAL", "INTENSITY-BASED")]
    frac = float(np.mean([np.isclose(fixed.loc[ident, c].astype(float).values, adc2.loc[ident, c].astype(float).values, rtol=1e-6).mean() > 0.9 for c in nd]))
    qc["adc_m1_header_shift"].update(repaired=True, n_identical_lesions_used=len(ident), share_nondiscretised_features_matching_after_relabel=frac)
    assert frac > 0.9, f"ADC M1 relabel failed verification ({frac:.2f})"
    return fixed


def load_all(root, qc):
    raw = {(m, s): read_export(root, m, s) for m in (1, 2) for s in SEQ}
    raw[(1, "ADC")] = repair_adc_mask1(raw[(1, "ADC")], raw[(2, "ADC")], raw[(1, "Pre")], raw[(2, "Pre")], qc)
    qc["rows"] = {f"M{m}_{s}": int(len(raw[(m, s)])) for (m, s) in raw}
    qc["nan_cells"] = {f"M{m}_{s}": int(raw[(m, s)][feature_cols(raw[(m, s)])].isna().sum().sum()) for (m, s) in raw}
    # common feature list per source
    feats = {}
    for s in SEQ:
        c1, c2 = feature_cols(raw[(1, s)]), feature_cols(raw[(2, s)])
        feats[s] = [c for c in c1 if c in set(c2)]
        qc.setdefault("features_per_source", {})[s] = {"m1": len(c1), "m2": len(c2), "common": len(feats[s])}
    wide = {}
    for m in (1, 2):
        keys = set.intersection(*[set(raw[(m, s)].index) for s in SEQ])
        parts = []
        for s in SEQ:
            d = raw[(m, s)].loc[sorted(keys), feats[s]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            d.columns = [f"{s}__{c}" for c in d.columns]
            parts.append(d)
        w = pd.concat(parts, axis=1)
        w["pid"] = raw[(m, "Pre")].loc[w.index, "pid"].values
        w["label"] = raw[(m, "Pre")].loc[w.index, "Lable"].astype(int).values
        wide[m] = w
        qc[f"lesions_all5_mask{m}"] = int(len(w)); qc[f"patients_mask{m}"] = int(w.pid.nunique())
    pair = sorted(set(wide[1].index) & set(wide[2].index))
    qc["paired_lesions_all5"] = len(pair)
    qc["label_mismatch_between_masks"] = int((wide[1].loc[pair, "label"].values != wide[2].loc[pair, "label"].values).sum())
    vc, vol = "Pre__MORPHOLOGICAL_voxelsCounting(IBSI:No)[#vx]", "Pre__MORPHOLOGICAL_Volume(IBSI:RNU0)[cm3]"
    ident = pd.Series({k: bool(np.isclose(wide[1].at[k, vc], wide[2].at[k, vc]) and np.isclose(wide[1].at[k, vol], wide[2].at[k, vol])) for k in pair})
    pid = wide[1].loc[pair, "pid"]
    qc["identical_mask_pairs"] = int(ident.sum()); qc["independent_pairs"] = int((~ident).sum())
    qc["patients_identical"] = int(pid[ident].nunique()); qc["patients_independent"] = int(pid[~ident].nunique())
    qc["patients_with_both_types"] = int(len(set(pid[ident]) & set(pid[~ident])))
    ratio = (wide[2].loc[ident[~ident].index, vol] / wide[1].loc[ident[~ident].index, vol])
    qc["independent_volume_ratio_M2_over_M1"] = dict(median=float(ratio.median()), q25=float(ratio.quantile(.25)), q75=float(ratio.quantile(.75)))
    # discretisation check (ADC grey-level ceiling)
    col = "INTENSITY-HISTOGRAM_IntensityHistogramMaximumGreyLevel(IBSI:3NCY)[Intensity]"
    qc["max_grey_level_median"] = {f"M{m}_{s}": float(raw[(m, s)][col].median()) for m in (1, 2) for s in ("T2", "ADC", "Pre")}
    qc["share_at_64_ADC_M2"] = float((raw[(2, "ADC")][col] == 64).mean())
    meta = pd.DataFrame({"key": [f"{s}__{c}" for s in SEQ for c in feats[s]]})
    meta["seq"] = meta.key.str.split("__").str[0]; meta["feature"] = meta.key.str.split("__", n=1).str[1]
    meta["fam"] = meta.feature.map(fam_of)
    meta["family"] = meta.fam.map(lambda f: "Intensity" if f in ("INTENSITY-BASED", "INTENSITY-HISTOGRAM", "LOCAL_INTENSITY_HISTOGRAM") else f.capitalize() if f == "MORPHOLOGICAL" else f)
    meta["family"] = meta.family.replace({"Morphological": "Morphological"})
    meta["discretised"] = meta.fam.isin(DISCRETISED_FAMILIES)
    qc["n_discretised_per_source"] = int(meta[meta.seq == "Pre"].discretised.sum())
    return wide, pair, ident, meta


# ------------------------------------------------------------------------------------------------ agreement statistics
def icc21_matrix(X1, X2):
    """ICC(2,1) for each column; X1, X2: N x F arrays without NaN."""
    N = X1.shape[0]
    m1, m2 = X1.mean(0), X2.mean(0)
    gm = (m1 + m2) / 2
    rowm = (X1 + X2) / 2
    SSR = 2 * ((rowm - gm) ** 2).sum(0)
    SSC = N * ((m1 - gm) ** 2 + (m2 - gm) ** 2)
    SST = ((X1 - gm) ** 2).sum(0) + ((X2 - gm) ** 2).sum(0)
    SSE = SST - SSR - SSC
    MSR, MSC, MSE = SSR / (N - 1), SSC, SSE / (N - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        icc = (MSR - MSE) / (MSR + MSE + 2 * (MSC - MSE) / N)
        total = (MSR - MSE) / 2 + (MSC - MSE) / N + MSE
        reader_share = ((MSC - MSE) / N + MSE) / total
    return icc, reader_share


def ccc_matrix(X1, X2):
    m1, m2 = X1.mean(0), X2.mean(0)
    v1, v2 = X1.var(0), X2.var(0)
    cov = ((X1 - m1) * (X2 - m2)).mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * cov / (v1 + v2 + (m1 - m2) ** 2)


def fill_median(a, b):
    both = np.vstack([a, b])
    med = np.nanmedian(both, axis=0)
    med = np.where(np.isnan(med), 0, med)
    a2, b2 = np.where(np.isnan(a), med, a), np.where(np.isnan(b), med, b)
    return a2, b2


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); prev = 1.0
    for rank, i in zip(range(n, 0, -1), o[::-1]):
        prev = min(prev, p[i] * n / rank); adj[i] = prev
    return adj


def stage_agreement(wide, pair, ident, meta, out, B, rng):
    ind_keys = [k for k in pair if not ident[k]]
    all_keys = list(pair)
    cols = list(meta.key)
    res = {}
    for name, keys in (("independent", ind_keys), ("all", all_keys)):
        X1, X2 = fill_median(wide[1].loc[keys, cols].values.astype(float), wide[2].loc[keys, cols].values.astype(float))
        icc, rshare = icc21_matrix(X1, X2)
        res[name] = (X1, X2, icc, rshare)
    X1, X2, icc, rshare = res["independent"]
    pids = wide[1].loc[ind_keys, "pid"].values
    upids = np.unique(pids)
    idx_by_p = {p: np.where(pids == p)[0] for p in upids}
    boot = np.empty((B, len(cols)))
    for b in range(B):
        samp = rng.choice(upids, size=len(upids), replace=True)
        ii = np.concatenate([idx_by_p[p] for p in samp])
        boot[b], _ = icc21_matrix(X1[ii], X2[ii])
    lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    d = X2 - X1
    pw = np.array([stats.wilcoxon(d[:, j]).pvalue if np.any(d[:, j] != 0) else 1.0 for j in range(d.shape[1])])
    atlas = meta[["key", "seq", "feature", "family", "discretised"]].copy()
    atlas["n_pairs_independent"] = len(ind_keys)
    atlas["icc_independent"] = icc; atlas["icc_ci_lo"] = lo; atlas["icc_ci_hi"] = hi
    atlas["icc_all_pairs"] = res["all"][2]
    atlas["ccc_independent"] = ccc_matrix(X1, X2)
    atlas["reader_variance_share"] = rshare
    mean_abs = np.abs((X1 + X2) / 2).mean(0)
    atlas["median_rel_shift_M2_minus_M1"] = np.median(d, axis=0) / np.where(mean_abs == 0, np.nan, mean_abs)
    atlas["wilcoxon_p"] = pw; atlas["wilcoxon_p_bh"] = bh(pw)
    atlas.to_csv(os.path.join(out, "agreement_atlas.csv"), index=False)
    grp = atlas.groupby(["seq", "family"])
    summ = grp.agg(n_features=("icc_independent", "size"), mean_icc_ind=("icc_independent", "mean"), median_icc_ind=("icc_independent", "median"),
                   pct_point_ge_075=("icc_independent", lambda s: 100 * np.mean(s >= .75)), pct_lowerCI_ge_075=("icc_ci_lo", lambda s: 100 * np.mean(s >= .75)),
                   pct_ge_090=("icc_independent", lambda s: 100 * np.mean(s >= .90)), mean_icc_all_pairs=("icc_all_pairs", "mean"),
                   mean_reader_share=("reader_variance_share", "mean"), pct_shift_sig=("wilcoxon_p_bh", lambda s: 100 * np.mean(s < .05))).round(3)
    summ.to_csv(os.path.join(out, "agreement_summary_seq_family.csv"))
    sq = atlas.groupby("seq").agg(mean_icc_ind=("icc_independent", "mean"), median_icc_ind=("icc_independent", "median"),
                                   pct_point_ge_075=("icc_independent", lambda s: 100 * np.mean(s >= .75)), pct_lowerCI_ge_075=("icc_ci_lo", lambda s: 100 * np.mean(s >= .75)),
                                   mean_icc_all=("icc_all_pairs", "mean")).round(3)
    dq = atlas.groupby(["seq", "discretised"]).agg(mean_icc_ind=("icc_independent", "mean"), pct_point_ge_075=("icc_independent", lambda s: 100 * np.mean(s >= .75))).round(3)
    sq.to_csv(os.path.join(out, "agreement_summary_by_source.csv")); dq.to_csv(os.path.join(out, "agreement_summary_discretised.csv"))
    print("AGREEMENT by source\n", sq.to_string())
    return atlas


# ------------------------------------------------------------------------------------------------ preprocessing helpers
def prune_spearman(R, order, thr=0.90):
    """Greedy: walk features in 'order' (best first) and keep one if |rho| with all kept < thr. R = rank-transformed matrix."""
    kept = []
    C = np.corrcoef(R[:, order].T)
    for a, j in enumerate(order):
        if all(abs(C[a, order.index(k)]) < thr for k in kept) if kept else True:
            kept.append(j)
    return kept


def rank_auc(X, y):
    """Univariate AUC of every column (rank-based, vectorised)."""
    r = stats.rankdata(X, axis=0)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


class Prep:
    """Median impute -> drop near-constant -> z-score, fitted on training rows."""

    def fit(self, X):
        self.med = np.nanmedian(X, axis=0); self.med = np.where(np.isnan(self.med), 0, self.med)
        Xi = np.where(np.isnan(X), self.med, X)
        self.sd = Xi.std(0); self.keep = self.sd > 1e-8
        self.mu = Xi.mean(0); self.sd = np.where(self.sd < 1e-8, 1, self.sd)
        return self

    def transform(self, X):
        Xi = np.where(np.isnan(X), self.med, X)
        return (Xi - self.mu) / self.sd


def select_features(Z, y, cand_mask, k, sign_ref=None):
    """Rank candidates by |AUC - .5|, greedy Spearman prune at 0.9, keep top k. Returns column indices."""
    auc = rank_auc(Z, y)
    score = np.abs(auc - 0.5)
    score[~cand_mask] = -1
    order = [j for j in np.argsort(-score) if score[j] > -1][:150]
    R = stats.rankdata(Z[:, order], axis=0)
    C = np.corrcoef(R.T)
    kept = []
    for a in range(len(order)):
        if all(abs(C[a, b]) < 0.9 for b in kept):
            kept.append(a)
        if len(kept) >= k:
            break
    return [order[a] for a in kept]


def make_model(name, seed):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    if name == "LR":
        return LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)
    return ExtraTreesClassifier(n_estimators=300, max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1)


# ------------------------------------------------------------------------------------------------ stage B: structure by modality
def pac_patient(T, pids, k, H, f, rng):
    from scipy.cluster.hierarchy import linkage, fcluster
    n = len(T); up = np.unique(pids)
    cnt = np.zeros((n, n)); tog = np.zeros((n, n))
    idx_by_p = {p: np.where(pids == p)[0] for p in up}
    for _ in range(H):
        sp = rng.choice(up, size=max(2, int(round(f * len(up)))), replace=False)
        ii = np.concatenate([idx_by_p[p] for p in sp])
        lab = fcluster(linkage(T[ii], "ward"), k, criterion="maxclust")
        same = (lab[:, None] == lab[None, :]).astype(float)
        cnt[np.ix_(ii, ii)] += 1; tog[np.ix_(ii, ii)] += same
    with np.errstate(divide="ignore", invalid="ignore"):
        M = np.where(cnt > 0, tog / cnt, 0)
    iu = np.triu_indices(n, 1)
    return float(np.mean((M[iu] > 0.1) & (M[iu] < 0.9)))


def ward_labels(T, k):
    from scipy.cluster.hierarchy import linkage, fcluster
    return fcluster(linkage(T, "ward"), k, criterion="maxclust") - 1


def scores_for(Xs, var=0.8):
    from sklearn.decomposition import PCA
    Z = Prep().fit(Xs).transform(Xs)
    p = PCA().fit(Z)
    q = max(3, int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), var) + 1))
    return p.transform(Z)[:, :q], p.explained_variance_ratio_[:q]


def stage_structure(wide, meta, atlas, out, B, H, rng):
    from sklearn.metrics import silhouette_score
    rows = []
    stable_keys = set(atlas.loc[atlas.icc_ci_lo >= 0.75, "key"])
    stable_keys_pt = set(atlas.loc[atlas.icc_independent >= 0.75, "key"])
    w = wide[1]; y = w.label.values; pids = w.pid.values
    for name, seqs in SETS.items():
        for universe in ("all", "stable_pointICC"):
            cols = [c for c in meta.key if c.split("__")[0] in seqs and (universe == "all" or c in stable_keys_pt)]
            if len(cols) < 6:
                continue
            X = w[cols].values.astype(float)
            prep = Prep().fit(X); Z = prep.transform(X)[:, prep.keep]
            R = stats.rankdata(Z, axis=0); order = list(range(Z.shape[1]))
            C = np.abs(np.corrcoef(R.T)); kept = []
            for j in order:
                if not kept or C[j, kept].max() < 0.9:
                    kept.append(j)
            Zk = Z[:, kept]
            T, vr = scores_for(Zk * 1.0)
            r = dict(set=name, universe=universe, n_features_in=len(cols), n_features_pruned=len(kept), n_pcs=T.shape[1], var_explained=float(vr.sum()))
            for k in range(2, 7):
                lab = ward_labels(T, k)
                r[f"S_k{k}"] = float(silhouette_score(T, lab)); r[f"smallest_k{k}"] = smallest(lab)
            for k in range(2, 6):
                r[f"PACpat_k{k}"] = pac_patient(T, pids, k, H, 0.8, rng)
            kbest = min(range(2, 6), key=lambda k: r[f"PACpat_k{k}"]); r["k_best_PAC"] = kbest
            pc1 = T[:, 0]
            r["PC1_skew"] = float(stats.skew(pc1)); n = len(pc1); g1 = stats.skew(pc1); g2 = stats.kurtosis(pc1)
            r["PC1_bimodality_coef"] = float((g1 ** 2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))
            lab2 = ward_labels(T, 2)
            tab = pd.crosstab(lab2, y)
            r["fisher_p_label_k2"] = float(stats.fisher_exact(tab.values)[1]) if tab.shape == (2, 2) else np.nan
            # PC-permuted null on k=2
            s_null, p_null, small = [], [], []
            for _ in range(B):
                Tn = np.column_stack([rng.permutation(T[:, j]) for j in range(T.shape[1])])
                lab = ward_labels(Tn, 2)
                s_null.append(silhouette_score(Tn, lab) if len(set(lab)) == 2 else np.nan)
                p_null.append(pac_patient(Tn, pids, 2, max(20, H // 2), 0.8, rng)); small.append(smallest(lab))
            r["null_S_mean"] = float(np.nanmean(s_null)); r["p_S_vs_PCperm"] = float((1 + np.sum(np.array(s_null) >= r["S_k2"])) / (B + 1))
            r["null_PAC_mean"] = float(np.mean(p_null)); r["p_PAC_vs_PCperm"] = float((1 + np.sum(np.array(p_null) <= r["PACpat_k2"])) / (B + 1))
            r["null_smallest_median"] = float(np.median(small))
            rows.append(r); print("STRUCTURE", name, universe, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("n_features_pruned", "S_k2", "PACpat_k2", "k_best_PAC", "p_PAC_vs_PCperm", "p_S_vs_PCperm", "smallest_k2")})
    pd.DataFrame(rows).to_csv(os.path.join(out, "structure_by_modality.csv"), index=False)
    # share of variance by source in the all-source PCA
    cols = list(meta.key); X = w[cols].values.astype(float)
    prep = Prep().fit(X); Z = prep.transform(X)[:, prep.keep]; keepcols = np.array(cols)[prep.keep]
    p = PCA_fit(Z)
    seq_of = np.array([c.split("__")[0] for c in keepcols])
    contrib = pd.DataFrame({f"PC{i+1}": [float((p.components_[i][seq_of == s] ** 2).sum()) for s in SEQ] for i in range(5)}, index=SEQ).round(3)
    contrib.to_csv(os.path.join(out, "pc_loading_share_by_source.csv"))


def PCA_fit(Z):
    from sklearn.decomposition import PCA
    return PCA(n_components=min(10, Z.shape[1])).fit(Z)


# ------------------------------------------------------------------------------------------------ stage C: supervised cross-mask evaluation
STRATS = ["M1_only", "M2_only", "ICC_filter", "Mask_average", "Augment_both", "Shift_harmonised", "CrossMask_stable", "ICC_filter+Augment"]


def run_fold(strategy, model_name, X1, X2, y, ident_flag, tr, te, cols_mask, k, seed, icc_thr=0.75, fit=True):
    """Return dict with test predictions for Mask1 and Mask2 rows and the selected feature index set."""
    pred = {}
    ind_tr = tr[~ident_flag[tr]]                       # independent pairs among training lesions (ICC / offsets are estimated here only)
    cand = np.ones(X1.shape[1], bool) & cols_mask
    A1, A2 = X1[tr], X2[tr]
    ytr = y[tr]
    transform2 = lambda X: X
    if strategy in ("ICC_filter", "ICC_filter+Augment"):
        if len(ind_tr) >= 6:
            a, b = fill_median(X1[ind_tr], X2[ind_tr])
            icc, _ = icc21_matrix(a, b)
            cand = cand & (np.nan_to_num(icc, nan=-1) >= icc_thr)
        if cand.sum() < 3:
            cand = cols_mask.copy()
    if strategy in ("Shift_harmonised",):
        off = np.nanmedian(X2[ind_tr] - X1[ind_tr], axis=0) if len(ind_tr) >= 6 else np.zeros(X1.shape[1])
        off = np.where(np.isnan(off), 0, off)
        transform2 = lambda X, off=off: X - off
    # training matrix
    if strategy == "M1_only":
        Xtr, ytr_ = X1[tr], y[tr]
    elif strategy == "M2_only":
        Xtr, ytr_ = X2[tr], y[tr]
    elif strategy == "ICC_filter":
        Xtr, ytr_ = X1[tr], y[tr]
    elif strategy == "Mask_average":
        Xtr, ytr_ = np.nanmean(np.stack([X1[tr], X2[tr]]), axis=0), y[tr]
    else:   # augmentation family: stack both masks, but identical-mask lesions only once
        keep2 = ~ident_flag[tr]
        X2u = transform2(X2[tr])[keep2]
        Xtr = np.vstack([X1[tr], X2u]); ytr_ = np.concatenate([y[tr], y[tr][keep2]])
    prep = Prep().fit(Xtr)
    Ztr = prep.transform(Xtr)
    cand = cand & prep.keep
    if strategy == "CrossMask_stable":
        p1 = Prep().fit(X1[tr]); p2 = Prep().fit(X2[tr])
        a1 = rank_auc(p1.transform(X1[tr]), y[tr]); a2 = rank_auc(p2.transform(X2[tr]), y[tr])
        agree = np.sign(a1 - .5) == np.sign(a2 - .5)
        score = np.minimum(np.abs(a1 - .5), np.abs(a2 - .5)); score[~agree] = 0
        order = [j for j in np.argsort(-score) if cand[j] and score[j] > 0][:150]
        if len(order) < 3:
            order = [j for j in np.argsort(-np.abs(rank_auc(Ztr, ytr_) - .5)) if cand[j]][:150]
        R = stats.rankdata(Ztr[:, order], axis=0); C = np.corrcoef(R.T); kept = []
        for a in range(len(order)):
            if all(abs(C[a, b]) < 0.9 for b in kept): kept.append(a)
            if len(kept) >= k: break
        sel = [order[a] for a in kept]
    else:
        sel = select_features(Ztr, ytr_, cand, k)
    if not fit:
        return None, None, sel
    mdl = make_model(model_name, seed).fit(Ztr[:, sel], ytr_)
    ev1 = prep.transform(X1[te])[:, sel]
    ev2 = prep.transform(transform2(X2[te]))[:, sel]
    p1 = mdl.predict_proba(ev1)[:, 1]; p2 = mdl.predict_proba(ev2)[:, 1]
    if strategy == "Mask_average":
        pav = mdl.predict_proba(prep.transform(np.nanmean(np.stack([X1[te], X2[te]]), axis=0))[:, sel])[:, 1]
        p1 = p2 = pav
    return p1, p2, sel


def auc_safe(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else np.nan


def cluster_boot_auc_diff(y, pid, pa, pb, B, rng):
    up = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in up}; d = []
    for _ in range(B):
        ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if len(set(y[ii])) == 2:
            d.append(auc_safe(y[ii], pa[ii]) - auc_safe(y[ii], pb[ii]))
    d = np.array(d); return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def stage_supervised(wide, pair, ident, meta, out, reps, B, K, rng, models=("LR", "ET")):
    from sklearn.model_selection import StratifiedGroupKFold
    keys = list(pair)
    w1, w2 = wide[1].loc[keys], wide[2].loc[keys]
    y = w1.label.values; pid = w1.pid.values
    ident_flag = np.array([bool(ident[k]) for k in keys])
    rows, boots, stab = [], [], []
    for set_name, seqs in SETS.items():
        cols = [c for c in meta.key if c.split("__")[0] in seqs]
        X1 = w1[cols].values.astype(float); X2 = w2[cols].values.astype(float)
        cmask = np.ones(len(cols), bool)
        for model_name in models:
            oof = {s: {"p1": np.zeros((reps, len(y))), "p2": np.zeros((reps, len(y)))} for s in STRATS}
            jacc = {s: [] for s in STRATS}
            for rep in range(reps):
                skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
                for tr, te in skf.split(X1, y, pid):
                    for s in STRATS:
                        p1, p2, sel = run_fold(s, model_name, X1, X2, y, ident_flag, tr, te, cmask, K, seed=rep, icc_thr=0.75)
                        oof[s]["p1"][rep, te] = p1; oof[s]["p2"][rep, te] = p2
                        # selection independence of the reader roles: repeat the selection with Mask1 and Mask2 swapped
                        _, _, sel_sw = run_fold(s, model_name, X2, X1, y, ident_flag, tr, te, cmask, K, seed=rep, icc_thr=0.75, fit=False)
                        jacc[s].append(len(set(sel) & set(sel_sw)) / max(1, len(set(sel) | set(sel_sw))))
            base1 = oof["M1_only"]["p1"].mean(0); base2 = oof["M1_only"]["p2"].mean(0)
            for s in STRATS:
                p1 = oof[s]["p1"].mean(0); p2 = oof[s]["p2"].mean(0)
                rep_auc1 = [auc_safe(y, oof[s]["p1"][r]) for r in range(reps)]; rep_auc2 = [auc_safe(y, oof[s]["p2"][r]) for r in range(reps)]
                ind = ~ident_flag
                row = dict(set=set_name, model=model_name, strategy=s, n_lesions=len(y), n_patients=len(set(pid)),
                           AUC_mask1=np.mean(rep_auc1), AUC_mask2=np.mean(rep_auc2), AUC_mask2_sd_over_repeats=np.std(rep_auc2),
                           AUC_gap_abs=abs(np.mean(rep_auc1) - np.mean(rep_auc2)),
                           AUC_mask2_independent_pairs=auc_safe(y[ind], p2[ind]), AUC_mask1_independent_pairs=auc_safe(y[ind], p1[ind]),
                           pred_corr_M1_M2_independent=float(stats.spearmanr(p1[ind], p2[ind])[0]) if ind.sum() > 3 else np.nan,
                           class_agreement_M1_M2_independent=float(np.mean((p1[ind] >= .5) == (p2[ind] >= .5))) if ind.sum() else np.nan,
                           selection_jaccard_reader_swap=float(np.mean(jacc[s])))
                rows.append(row)
                if s != "M1_only":
                    for tag, a, b in (("mask2", p2, base2), ("mask1", p1, base1)):
                        m, lo, hi = cluster_boot_auc_diff(y, pid, a, b, B, rng)
                        boots.append(dict(set=set_name, model=model_name, strategy=s, vs="M1_only", test_on=tag, auc_diff=m, ci_lo=lo, ci_hi=hi))
            print("SUPERVISED", set_name, model_name, [(r["strategy"], round(r["AUC_mask1"], 3), round(r["AUC_mask2"], 3), round(r["selection_jaccard_reader_swap"], 2)) for r in rows[-len(STRATS):]])
    pd.DataFrame(rows).to_csv(os.path.join(out, "supervised_cross_mask.csv"), index=False)
    pd.DataFrame(boots).to_csv(os.path.join(out, "supervised_bootstrap_diffs.csv"), index=False)


def permutation_baseline(wide, pair, ident, meta, out, B, K, rng, sets=("ALL5", "ADC+Post1+Pre")):
    """Chance level: shuffle labels across PATIENTS and repeat the M1_only pipeline (LR)."""
    from sklearn.model_selection import StratifiedGroupKFold
    keys = list(pair); w1, w2 = wide[1].loc[keys], wide[2].loc[keys]
    y0 = w1.label.values; pid = w1.pid.values; ident_flag = np.array([bool(ident[k]) for k in keys])
    up = np.unique(pid); plabel = {p: y0[pid == p].max() for p in up}
    rows = []
    for set_name in sets:
        cols = [c for c in meta.key if c.split("__")[0] in SETS[set_name]]
        X1 = w1[cols].values.astype(float); X2 = w2[cols].values.astype(float); cmask = np.ones(len(cols), bool)
        aucs = []
        for b in range(B):
            perm = dict(zip(up, rng.permutation([plabel[p] for p in up]))); y = np.array([perm[p] for p in pid])
            p1 = np.zeros(len(y)); ok = True
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=b).split(X1, y, pid):
                if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                    ok = False; break
                p, _, _ = run_fold("M1_only", "LR", X1, X2, y, ident_flag, tr, te, cmask, K, seed=b)
                p1[te] = p
            if ok: aucs.append(auc_safe(y, p1))
        rows.append(dict(set=set_name, n_perm=len(aucs), null_AUC_mean=float(np.mean(aucs)), null_AUC_sd=float(np.std(aucs)), null_AUC_q95=float(np.percentile(aucs, 95))))
    pd.DataFrame(rows).to_csv(os.path.join(out, "supervised_permutation_null.csv"), index=False)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="tiny settings to test the code path")
    ap.add_argument("--stages", default="QC,A,B,C,P")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env_report(a.out)
    S = set(a.stages.split(","))
    rng = np.random.default_rng(a.seed)
    qc = {}
    wide, pair, ident, meta = load_all(a.data, qc)
    json.dump(qc, open(os.path.join(a.out, "qc_report.json"), "w"), indent=1)
    print("QC", json.dumps({k: v for k, v in qc.items() if k not in ("rows", "nan_cells", "features_per_source")}, default=str)[:1500])
    # cleaned analysis tables (ADC header repaired) for reuse
    for m in (1, 2):
        wide[m].to_csv(os.path.join(a.out, f"cleaned_wide_mask{m}.csv"))
    pd.Series(ident).rename("identical_mask").to_csv(os.path.join(a.out, "pair_flags.csv"))
    B_boot = 50 if a.quick else 1000
    t0 = time.time()
    atlas = None
    if "A" in S:
        atlas = stage_agreement(wide, pair, ident, meta, a.out, B_boot, rng); print("stage A done", round(time.time() - t0), "s")
    if "B" in S:
        if atlas is None:
            atlas = pd.read_csv(os.path.join(a.out, "agreement_atlas.csv"))
        stage_structure(wide, meta, atlas, a.out, B=10 if a.quick else 100, H=20 if a.quick else 100, rng=rng); print("stage B done", round(time.time() - t0), "s")
    if "C" in S:
        stage_supervised(wide, pair, ident, meta, a.out, reps=1 if a.quick else 3, B=50 if a.quick else 500, K=10, rng=rng, models=("LR",) if a.quick else ("LR", "ET")); print("stage C done", round(time.time() - t0), "s")
    if "P" in S:
        permutation_baseline(wide, pair, ident, meta, a.out, B=5 if a.quick else 100, K=10, rng=rng, sets=("ALL5",) if a.quick else ("ALL5", "ADC+Post1+Pre")); print("stage P done", round(time.time() - t0), "s")
    print("FINISHED", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
