"""Compare aligned Mask1/Mask2 (read-only): match by patient+side, then by best overlap."""
import os, re, glob, hashlib, itertools
import numpy as np, nibabel as nib, pandas as pd
from scipy.optimize import linear_sum_assignment
R = r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\Aligned-Masks1,2-Left_right"
OUT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
def parse(p):
    m = re.match(r"M([12])_S(\d+)_P(\d+)_([LR])", os.path.basename(p)); return int(m.group(3)), int(m.group(2)), m.group(4)
def load(p):
    n = nib.load(p); return np.asanyarray(n.dataobj) > 0, n.affine
rows = []; swaps = []
for pid in range(1, 51):
    f1 = sorted(glob.glob(os.path.join(R, "Aligned-Mask1", f"P{pid}", "*"))); f2 = sorted(glob.glob(os.path.join(R, "Aligned-Mask2", f"P{pid}", "*")))
    if not f1 and not f2: continue
    m1 = [(parse(p), p) for p in f1]; m2 = [(parse(p), p) for p in f2]
    A = [load(p) for _, p in m1]; B = [load(p) for _, p in m2]
    D = np.zeros((len(A), len(B)))
    for i, (a, aa) in enumerate(A):
        for j, (b, ab) in enumerate(B):
            if a.shape == b.shape:
                D[i, j] = 2 * (a & b).sum() / max(1, a.sum() + b.sum())
    # index matching
    for i, ((k1, p1), (a, aa)) in enumerate(zip(m1, A)):
        j_idx = next((j for j, (k2, _) in enumerate(m2) if k2[1] == k1[1]), None)
        j_side = [j for j, (k2, _) in enumerate(m2) if k2[2] == k1[2]]
        r = dict(patient=pid, m1_name=os.path.basename(p1), side1=k1[2], idx1=k1[1], vox1=int(a.sum()))
        if j_idx is not None:
            r.update(index_match_name=os.path.basename(m2[j_idx][1]), index_match_side=m2[j_idx][0][2], index_match_dice=D[i, j_idx], index_match_same_side=m2[j_idx][0][2] == k1[2])
        rows.append(r)
    ri, ci = linear_sum_assignment(-D)
    for i, j in zip(ri, ci):
        rows_i = [r for r in rows if r["patient"] == pid and r["m1_name"] == os.path.basename(m1[i][1])][0]
        rows_i.update(best_match_name=os.path.basename(m2[j][1]), best_match_side=m2[j][0][2], best_match_dice=D[i, j],
                      identical_voxels=bool(A[i][0].shape == B[j][0].shape and np.array_equal(A[i][0], B[j][0])),
                      bytes_equal=hashlib.md5(open(m1[i][1], "rb").read()).hexdigest() == hashlib.md5(open(m2[j][1], "rb").read()).hexdigest(),
                      vox2=int(B[j][0].sum()), best_same_side=m2[j][0][2] == m1[i][0][2])
d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "aligned_mask_pair_comparison.csv"), index=False)
print("lesions mask1:", len(d), "patients:", d.patient.nunique())
print("index-matched pairs on different side:", int((d.index_match_same_side == False).sum()), "| patients:", sorted(d[d.index_match_same_side == False].patient.unique()))
print("best-overlap matching != index matching:", int((d.best_match_name.str.replace("M2", "M1", regex=False).str[:-0 or None] != d.m1_name).sum()))
print("identical voxels (best match):", int(d.identical_voxels.sum()), "| patients:", d[d.identical_voxels].patient.nunique(), "| bytes equal:", int(d.bytes_equal.sum()))
ni = d[~d.identical_voxels]
print("non-identical n", len(ni), "Dice(best match) quantiles 5/25/50/75/95:", ni.best_match_dice.quantile([.05, .25, .5, .75, .95]).round(3).tolist(), "| min", round(ni.best_match_dice.min(), 3))
print("Dice<0.3 after best matching:", d[d.best_match_dice < 0.3][["patient", "m1_name", "best_match_name", "best_match_dice"]].values.tolist())
print("identical patient list:", sorted(d[d.identical_voxels].patient.unique()))
