"""Reproducible feature clusters as ML input (pre-specified in PRESPEC.md, addendum 3).
python cluster_features.py --out <dir> [--quick]
"""
import argparse, os, sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

EXT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
KR = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\kaggle_runs\2026-11-27_seg-independent-radiomics\src"
sys.path.insert(0, KR); sys.path.insert(0, EXT)
import importlib
import pipeline as P, extend as E  # noqa
RA = importlib.import_module(os.environ.get("RA_MODULE", "run_analysis"))
from sklearn.metrics import adjusted_rand_score
warnings.filterwarnings("ignore")
THR = 0.30
K = 10
STRATS = ["M1_only", "ICC_0.75", "ICC_0.90", "Cluster_noICC_mean", "Cluster_mean_0.75", "Cluster_mean_0.90", "Cluster_best_0.75", "Cluster_best_0.90"]


def feat_cluster(Z, thr=THR):
    if Z.shape[1] == 1:
        return np.array([1])
    R = stats.rankdata(Z, axis=0); C = np.corrcoef(R.T); C = np.nan_to_num(C, nan=0.0)
    D = 1 - np.abs(C); np.fill_diagonal(D, 0); D = (D + D.T) / 2
    return fcluster(linkage(squareform(D, checks=False), "average"), t=thr, criterion="distance")


def cluster_defs(Z, labels, icc, mode):
    """Return list of (member_idx, signs) per cluster, or ('best', idx)."""
    defs = []
    for c in np.unique(labels):
        mem = np.where(labels == c)[0]
        if mode == "best":
            defs.append((np.array([mem[np.argmax(icc[mem])]]), np.array([1.0])))
        elif len(mem) == 1:
            defs.append((mem, np.array([1.0])))
        else:
            u, s, vt = np.linalg.svd(Z[:, mem] - Z[:, mem].mean(0), full_matrices=False)
            sg = np.sign(vt[0]); sg[sg == 0] = 1
            defs.append((mem, sg))
    return defs


def scores(Z, defs):
    return np.column_stack([(Z[:, m] * s).mean(1) for m, s in defs])


def fold_cluster(strategy, model, X1, X2, y, tr, te, seed):
    prep = P.Prep().fit(X1[tr]); Z1tr, Z1te, Z2te = prep.transform(X1[tr]), prep.transform(X1[te]), prep.transform(X2[te])
    a, b = P.fill_median(X1[tr], X2[tr]); icc, _ = P.icc21_matrix(a, b); icc = np.nan_to_num(icc, nan=0.0)
    cand = prep.keep.copy()
    if strategy.startswith("Cluster_") and not strategy.startswith("Cluster_noICC"):
        tau = float(strategy.split("_")[-1]); c2 = cand & (icc >= tau)
        if c2.sum() >= 5: cand = c2
    mode = "best" if "best" in strategy else "mean"
    idx = np.where(cand)[0]
    lab = feat_cluster(Z1tr[:, idx])
    defs = [(idx[m], s) for m, s in cluster_defs(Z1tr[:, idx], lab, icc[idx], mode)]
    S1tr, S1te, S2te = scores(Z1tr, defs), scores(Z1te, defs), scores(Z2te, defs)
    auc = P.rank_auc(S1tr, y[tr]); sel = list(np.argsort(-np.abs(auc - 0.5))[:K])
    mdl = P.make_model(model, seed).fit(S1tr[:, sel], y[tr])
    p1, p2 = mdl.predict_proba(S1te[:, sel])[:, 1], mdl.predict_proba(S2te[:, sel])[:, 1]
    # reader-swap clustering reproducibility: same candidate features clustered from Mask 2 training data
    prep2 = P.Prep().fit(X2[tr]); Z2tr_ = prep2.transform(X2[tr])
    lab2 = feat_cluster(Z2tr_[:, idx])
    ari = adjusted_rand_score(lab, lab2) if len(idx) > 2 else np.nan
    # ICC of the model inputs on held-out lesions
    if len(te) >= 5:
        i_in, _ = P.icc21_matrix(*P.fill_median(S1te[:, sel], S2te[:, sel])); inp_icc = float(np.nanmean(i_in))
    else:
        inp_icc = np.nan
    return p1, p2, dict(n_clusters=len(defs), ari_swap=ari, input_icc=inp_icc)


def fold_feature(strategy, model, X1, X2, y, tr, te, seed):
    p1, p2, sel = E.fold_pred(strategy, model, X1, X2, y, np.zeros(len(y), bool), tr, te, K, seed)
    prep = P.Prep().fit(X1[tr])
    f1, f2 = prep.transform(X1[te])[:, sel], prep.transform(X2[te])[:, sel]
    inp = float(np.nanmean(P.icc21_matrix(*P.fill_median(f1, f2))[0])) if len(te) >= 5 else np.nan
    return p1, p2, dict(n_clusters=np.nan, ari_swap=np.nan, input_icc=inp)


def run(out, quick):
    from sklearn.model_selection import StratifiedGroupKFold
    wide, pair_all, lab_ok, ident, meta, info = RA.build(True)
    wl = {m: wide[m].loc[lab_ok] for m in (1, 2)}
    keys = list(lab_ok); y = wl[1].label.values.astype(int); pid = wl[1].pid.values; rng = np.random.default_rng(42)
    reps = 1 if quick else 3; models = ("LR",) if quick else ("LR", "ET"); B = 50 if quick else 1000
    rows, boots = [], []
    for set_name, seqs in P.SETS.items():
        cols = [c for c in meta.key if c.split("__")[0] in seqs]
        X1 = wl[1][cols].values.astype(float); X2 = wl[2][cols].values.astype(float)
        for mdl in models:
            oof = {s: {"p1": np.zeros((reps, len(y))), "p2": np.zeros((reps, len(y)))} for s in STRATS}; extra = {s: [] for s in STRATS}
            for rep in range(reps):
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X1, y, pid):
                    for s in STRATS:
                        f = fold_cluster if s.startswith("Cluster_") else fold_feature
                        p1, p2, ex = f(s, mdl, X1, X2, y, tr, te, rep)
                        oof[s]["p1"][rep, te] = p1; oof[s]["p2"][rep, te] = p2; extra[s].append(ex)
            base2 = oof["M1_only"]["p2"].mean(0)
            for s in STRATS:
                p1, p2 = oof[s]["p1"].mean(0), oof[s]["p2"].mean(0)
                ex = pd.DataFrame(extra[s])
                rows.append(dict(set=set_name, model=mdl, strategy=s, AUC_mask1=P.auc_safe(y, p1), AUC_mask2=P.auc_safe(y, p2),
                                 pred_spearman=float(stats.spearmanr(p1, p2)[0]), mean_input_icc=float(ex.input_icc.mean()),
                                 mean_n_clusters=float(ex.n_clusters.mean()) if ex.n_clusters.notna().any() else np.nan, mean_ari_swap=float(ex.ari_swap.mean()) if ex.ari_swap.notna().any() else np.nan))
                if s != "M1_only":
                    m, lo, hi, _ = E.boot_diff(y, pid, p2, base2, B, rng)
                    boots.append(dict(set=set_name, model=mdl, strategy=s, vs="M1_only", diff=m, ci_lo=lo, ci_hi=hi))
            print("CLUSTER", set_name, mdl, [(r["strategy"], round(r["AUC_mask2"], 3)) for r in rows[-len(STRATS):]], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "cluster_cv_results.csv"), index=False)
    pd.DataFrame(boots).to_csv(os.path.join(out, "cluster_contrasts.csv"), index=False)
    # descriptive composition on the full independent set (ICC >= 0.75), per sequence set
    comp = []
    for set_name, seqs in P.SETS.items():
        cols = [c for c in meta.key if c.split("__")[0] in seqs]
        X1 = wide[1].loc[pair_all, cols].values.astype(float); X2 = wide[2].loc[pair_all, cols].values.astype(float)
        a, b = P.fill_median(X1, X2); icc, _ = P.icc21_matrix(a, b); icc = np.nan_to_num(icc, nan=0.0)
        pr1, pr2 = P.Prep().fit(X1), P.Prep().fit(X2); keep = pr1.keep & pr2.keep & (icc >= 0.75); idx = np.where(keep)[0]
        l1 = feat_cluster(pr1.transform(X1)[:, idx]); l2 = feat_cluster(pr2.transform(X2)[:, idx])
        seqarr = np.array([cols[i].split("__")[0] for i in idx]); famarr = np.array([meta.set_index("key").loc[cols[i], "family"] for i in idx])
        multi = np.mean([len(set(seqarr[l1 == c])) > 1 for c in np.unique(l1)]) if len(seqs) > 1 else np.nan
        comp.append(dict(set=set_name, features_icc075=len(idx), clusters_mask1=len(np.unique(l1)), clusters_mask2=len(np.unique(l2)), ari_mask1_vs_mask2=adjusted_rand_score(l1, l2),
                         share_clusters_multi_source=multi, mean_cluster_size=len(idx) / max(1, len(np.unique(l1))), singleton_share=float(np.mean(np.bincount(l1)[1:] == 1))))
    pd.DataFrame(comp).to_csv(os.path.join(out, "cluster_composition_full.csv"), index=False)
    print("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); run(a.out, a.quick)
