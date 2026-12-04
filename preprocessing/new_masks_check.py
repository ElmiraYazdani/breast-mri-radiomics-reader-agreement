import os, hashlib, glob, re, pandas as pd, numpy as np, nibabel as nib
N = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction\new_masks"
B = r"D:\Research-ongoing\Breast-Dr-Beigi\Masks\MASKS"
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
def files(root):
    return [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs]
n1 = files(os.path.join(N, "mask1")); n2 = files(os.path.join(N, "mask2"))
o1 = files(os.path.join(B, "Masks")); o2 = files(os.path.join(B, "Mask2"))
print("new mask1", len(n1), "| new mask2", len(n2), "| old Masks", len(o1), "| old Mask2", len(o2))
print("non-nifti new mask1:", [os.path.basename(p) for p in n1 if not p.endswith(".nii.gz")][:5], "| new mask2:", [os.path.basename(p) for p in n2 if not p.endswith(".nii.gz")][:5])
h = lambda L: {md5(p): os.path.basename(p) for p in L}
H1n, H2n, H1o, H2o = h(n1), h(n2), h(o1), h(o2)
print("distinct hashes: new1", len(H1n), "new2", len(H2n), "old1", len(H1o), "old2", len(H2o))
print("new mask1 files byte-equal to an old Mask1 file:", sum(k in H1o for k in H1n), "of", len(H1n))
print("new mask2 files byte-equal to an old Mask2 file:", sum(k in H2o for k in H2n), "of", len(H2n), "| to an old Mask1 file:", sum(k in H1o for k in H2n))
print("new mask2 files byte-equal to a NEW mask1 file:", sum(k in H1n for k in H2n), "of", len(H2n))
print("old Mask2 files NOT in new mask2:", sorted(set(H2o[k] for k in H2o if k not in H2n)))
print("new mask2 files NOT in old Mask2:", sorted(set(H2n[k] for k in H2n if k not in H2o)))
# duplicates inside new mask2
from collections import Counter
c = Counter(md5(p) for p in n2); print("duplicate files inside new mask2:", [H2n[k] for k, v in c.items() if v > 1])
names1 = sorted(os.path.basename(p) for p in n1); names2 = sorted(os.path.basename(p) for p in n2)
print("example names mask1:", names1[:6], "| mask2:", names2[:6])
