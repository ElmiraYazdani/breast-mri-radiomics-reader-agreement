#!/usr/bin/env python
"""Extension stages (pre-specified in PRESPEC.md).
  D  nested variance components per feature (patient / lesion within patient / reader / residual) on independent pairs
  E  new strategy ICC_soft and ICC threshold sensitivity (0.50 / 0.75 / 0.90), primary confirmatory contrast
Uses the loaders and helpers of pipeline.py.  Run: python extend.py --data <folder with Mask1, Mask2> --out <results dir> [--quick]
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402

warnings.filterwarnings("ignore")
STR = ["M1_only", "ICC_soft", "ICC_0.50", "ICC_0.75", "ICC_0.90"]


# ------------------------------------------------------------------ stage D
def _vc_one(args):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    j, df = args
    try:
        m = smf.mixedlm("value ~ reader", df, groups=df["patient"], re_formula="1", vc_formula={"lesion": "0 + C(lesion)"})
        r = m.fit(reml=True, method="lbfgs", maxiter=200)
        v_pat = float(r.cov_re.iloc[0, 0]); v_les = float(r.vcomp[0]); v_res = float(r.scale)
        beta = float(r.fe_params["reader"]); v_read = beta ** 2 / 4.0
        tot = v_pat + v_les + v_res + v_read
        return j, dict(var_patient=v_pat / tot, var_lesion=v_les / tot, var_reader_shift=v_read / tot, var_residual=v_res / tot,
                       reader_effect_z=beta, reader_effect_p=float(r.pvalues["reader"]), converged=bool(r.converged))
    except Exception as e:  # noqa
        return j, dict(var_patient=np.nan, var_lesion=np.nan, var_reader_shift=np.nan, var_residual=np.nan, reader_effect_z=np.nan, reader_effect_p=np.nan, converged=False)


def stage_variance_components(wide, pair, ident, meta, out, quick):
    from joblib import Parallel, delayed
    ind = [k for k in pair if not ident[k]]
    cols = list(meta.key)[: (40 if quick else None)]
    A = wide[1].loc[ind, cols].astype(float); Bm = wide[2].loc[ind, cols].astype(float)
    pat = wide[1].loc[ind, "pid"].values
    tasks = []
    for j, c in enumerate(cols):
        both = np.concatenate([A[c].values, Bm[c].values])
        med = np.nanmedian(both); sd = np.nanstd(both)
        if not np.isfinite(sd) or sd < 1e-12:
            continue
        a = np.where(np.isnan(A[c].values), med, A[c].values); b = np.where(np.isnan(Bm[c].values), med, Bm[c].values)
        df = pd.DataFrame(dict(value=np.concatenate([(a - med) / sd, (b - med) / sd]), reader=np.r_[np.zeros(len(a)), np.ones(len(b))],
                               patient=np.r_[pat, pat], lesion=np.r_[np.arange(len(a)), np.arange(len(a))]))
        tasks.append((j, df))
    res = Parallel(n_jobs=-1)(delayed(_vc_one)(t) for t in tasks)
    rows = []
    for j, d in res:
        rows.append(dict(key=cols[j], **d))
    vc = meta.merge(pd.DataFrame(rows), on="key", how="inner")
    vc.to_csv(os.path.join(out, "variance_components_nested.csv"), index=False)
    s = vc.groupby(["seq", "family"])[["var_patient", "var_lesion", "var_reader_shift", "var_residual"]].mean().round(3)
    s["pct_reader_effect_sig"] = vc.groupby(["seq", "family"]).reader_effect_p.apply(lambda x: 100 * np.mean(x < 0.05)).round(1)
    s["n"] = vc.groupby(["seq", "family"]).size()
    s.to_csv(os.path.join(out, "variance_components_summary.csv"))
    bs = vc.groupby("seq")[["var_patient", "var_lesion", "var_reader_shift", "var_residual"]].mean().round(3)
    bs.to_csv(os.path.join(out, "variance_components_by_source.csv"))
    print("VARIANCE COMPONENTS by source\n", bs.to_string(), "\nconverged share", float(vc.converged.mean()))


# ------------------------------------------------------------------ stage E
def select_w(Ztr, y, cand, weight, k):
    auc = P.rank_auc(Ztr, y)
    score = np.abs(auc - 0.5) * weight
    score[~cand] = -1
    order = [j for j in np.argsort(-score) if score[j] > -1][:150]
    R = stats.rankdata(Ztr[:, order], axis=0); C = np.corrcoef(R.T); kept = []
    for a in range(len(order)):
        if all(abs(C[a, b]) < 0.9 for b in kept):
            kept.append(a)
        if len(kept) >= k:
            break
    return [order[a] for a in kept]


def fold_pred(strategy, model_name, X1, X2, y, ident_flag, tr, te, K, seed):
    prep = P.Prep().fit(X1[tr]); Ztr = prep.transform(X1[tr])
    cand = prep.keep.copy(); weight = np.ones(X1.shape[1])
    if strategy != "M1_only":
        ind_tr = tr[~ident_flag[tr]]
        if len(ind_tr) >= 6:
            a, b = P.fill_median(X1[ind_tr], X2[ind_tr])
            icc, _ = P.icc21_matrix(a, b); icc = np.nan_to_num(icc, nan=0.0)
            if strategy == "ICC_soft":
                weight = np.clip(icc, 0, 1)
            else:
                thr = float(strategy.split("_")[1]); c2 = cand & (icc >= thr)
                if c2.sum() >= 3:
                    cand = c2
    sel = select_w(Ztr, y[tr], cand, weight, K)
    mdl = P.make_model(model_name, seed).fit(Ztr[:, sel], y[tr])
    return mdl.predict_proba(prep.transform(X1[te])[:, sel])[:, 1], mdl.predict_proba(prep.transform(X2[te])[:, sel])[:, 1], sel


def boot_diff(y, pid, pa, pb, B, rng):
    up = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in up}; d = []
    for _ in range(B):
        ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if len(set(y[ii])) == 2:
            d.append(P.auc_safe(y[ii], pa[ii]) - P.auc_safe(y[ii], pb[ii]))
    d = np.array(d)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d <= 0))


def stage_new_strategies(wide, pair, ident, meta, out, reps, B, rng, models):
    from sklearn.model_selection import StratifiedGroupKFold
    keys = list(pair); w1, w2 = wide[1].loc[keys], wide[2].loc[keys]
    y = w1.label.values; pid = w1.pid.values; flag = np.array([bool(ident[k]) for k in keys]); ind = ~flag
    rows, contr = [], []
    for set_name, seqs in P.SETS.items():
        cols = [c for c in meta.key if c.split("__")[0] in seqs]
        X1 = w1[cols].values.astype(float); X2 = w2[cols].values.astype(float)
        for mdl in models:
            oof = {s: {"p1": np.zeros((reps, len(y))), "p2": np.zeros((reps, len(y)))} for s in STR}
            jac = {s: [] for s in STR}
            for rep in range(reps):
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X1, y, pid):
                    for s in STR:
                        p1, p2, sel = fold_pred(s, mdl, X1, X2, y, flag, tr, te, 10, rep)
                        oof[s]["p1"][rep, te] = p1; oof[s]["p2"][rep, te] = p2
                        _, _, sel2 = fold_pred(s, "LR", X2, X1, y, flag, tr, te, 10, rep) if mdl == "LR" else (None, None, sel)
                        jac[s].append(len(set(sel) & set(sel2)) / max(1, len(set(sel) | set(sel2))))
            for s in STR:
                p1 = oof[s]["p1"].mean(0); p2 = oof[s]["p2"].mean(0)
                rows.append(dict(set=set_name, model=mdl, strategy=s,
                                 AUC_mask1_all=P.auc_safe(y, p1), AUC_mask2_all=P.auc_safe(y, p2),
                                 AUC_mask1_independent=P.auc_safe(y[ind], p1[ind]), AUC_mask2_independent=P.auc_safe(y[ind], p2[ind]),
                                 pred_spearman_independent=float(stats.spearmanr(p1[ind], p2[ind])[0]),
                                 class_agreement_independent=float(np.mean((p1[ind] >= .5) == (p2[ind] >= .5))),
                                 selection_jaccard_reader_swap=float(np.mean(jac[s])) if jac[s] else np.nan))
                if s != "M1_only":
                    b2 = oof["M1_only"]["p2"].mean(0)
                    m, lo, hi, pone = boot_diff(y[ind], pid[ind], p2[ind], b2[ind], B, rng)
                    contr.append(dict(set=set_name, model=mdl, strategy=s, vs="M1_only", outcome="AUC Mask2, independent pairs", diff=m, ci_lo=lo, ci_hi=hi, boot_share_leq0=pone))
            print("NEW", set_name, mdl, [(r["strategy"], round(r["AUC_mask2_independent"], 3)) for r in rows[-len(STR):]])
    pd.DataFrame(rows).to_csv(os.path.join(out, "new_strategies_cross_mask.csv"), index=False)
    pd.DataFrame(contr).to_csv(os.path.join(out, "new_strategies_contrasts.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--stages", default="D,E"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed); qc = {}
    wide, pair, ident, meta = P.load_all(a.data, qc)
    S = set(a.stages.split(","))
    if "D" in S:
        stage_variance_components(wide, pair, ident, meta, a.out, a.quick)
    if "E" in S:
        stage_new_strategies(wide, pair, ident, meta, a.out, reps=1 if a.quick else 3, B=50 if a.quick else 1000, rng=rng, models=("LR",) if a.quick else ("LR", "ET"))
    print("EXTENSION FINISHED")


if __name__ == "__main__":
    main()
