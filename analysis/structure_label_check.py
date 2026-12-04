"""Robustness check of the k=2 cluster vs label association (lesions share patients/breasts): patient-cluster bootstrap and one-lesion-per-patient Fisher."""
import os, sys, numpy as np, pandas as pd
from scipy import stats
KR = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\kaggle_runs\2026-11-27_seg-independent-radiomics\src"; EXT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
sys.path.insert(0, KR); sys.path.insert(0, EXT)
import pipeline as P, run_analysis_v2 as RA
wide, pair_all, lab_ok, ident, meta, info = RA.build(True)
w = wide[1].loc[lab_ok]; y = w.label.values.astype(int); pid = w.pid.values; rng = np.random.default_rng(7); rows = []
for name in ("Post2", "T2", "ADC", "DCE3", "Post1", "Pre"):
    seqs = P.SETS[name]; cols = [c for c in meta.key if c.split("__")[0] in seqs]
    X = w[cols].values.astype(float); prep = P.Prep().fit(X); Z = prep.transform(X)[:, prep.keep]
    R = stats.rankdata(Z, axis=0); C = np.abs(np.corrcoef(R.T)); kept = []
    for j in range(Z.shape[1]):
        if not kept or C[j, kept].max() < 0.9: kept.append(j)
    T, _ = P.scores_for(Z[:, kept] * 1.0); lab = P.ward_labels(T, 2)
    small = 0 if (lab == 0).sum() <= (lab == 1).sum() else 1; g = (lab == small).astype(int)
    tab = pd.crosstab(g, y); p_naive = stats.fisher_exact(tab.values)[1]
    up = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in up}; rd = []
    for _ in range(2000):
        ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))]); gg, yy = g[ii], y[ii]
        if gg.sum() > 0 and (1 - gg).sum() > 0: rd.append(yy[gg == 1].mean() - yy[gg == 0].mean())
    ps = []
    for _ in range(200):
        pick = np.array([rng.choice(idx[p]) for p in up]); t2 = pd.crosstab(g[pick], y[pick])
        if t2.shape == (2, 2): ps.append(stats.fisher_exact(t2.values)[1])
    rows.append(dict(set=name, n_small=int(g.sum()), n_large=int((1 - g).sum()), prop_high_small=float(y[g == 1].mean()), prop_high_large=float(y[g == 0].mean()),
                     naive_fisher_p=float(p_naive), risk_diff=float(np.mean(rd)), rd_ci_lo=float(np.percentile(rd, 2.5)), rd_ci_hi=float(np.percentile(rd, 97.5)), one_per_patient_median_p=float(np.median(ps)), one_per_patient_share_p_lt_005=float(np.mean(np.array(ps) < .05))))
pd.DataFrame(rows).round(3).to_csv("analysis_v2_full/structure_label_robustness.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
