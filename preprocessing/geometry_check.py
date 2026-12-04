import os, re, glob
import numpy as np, nibabel as nib, pandas as pd
D = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\DATA"
M = r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\Aligned-Masks1,2-Left_right"
OUT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
def img(kind, p):
    pats = {"Pre": f"pre/Pre_D_P{p}.nii*", "Post1": f"post/Post_D1_P{p}.nii*", "Post2": f"post/Post_D2_P{p}.nii*", "T2": f"T2_Resampled/T2_P{p}.nii*", "ADC": f"ADC_Resampled/ADC_P{p}.nii*"}
    h = glob.glob(os.path.join(D, pats[kind]));
    return h[0] if h else None
rows = []
for p in range(1, 51):
    r = dict(patient=p); ref = None
    for k in ("Pre", "Post1", "Post2", "T2", "ADC"):
        f = img(k, p)
        if f is None: r[k] = "missing"; continue
        n = nib.load(f); r[k] = str(n.shape); r[k + "_vox"] = tuple(np.round(n.header.get_zooms()[:3], 3)); 
        if ref is None: ref = n
        r[k + "_same_grid_as_first"] = bool(n.shape == ref.shape and np.allclose(n.affine, ref.affine, atol=1e-3))
    ms = glob.glob(os.path.join(M, "Aligned-Mask1", f"P{p}", "*")) + glob.glob(os.path.join(M, "Aligned-Mask2", f"P{p}", "*"))
    shapes = set(); ok = []
    for f in ms:
        n = nib.load(f); shapes.add(n.shape); ok.append(bool(ref is not None and n.shape == ref.shape and np.allclose(n.affine, ref.affine, atol=1e-3)))
    r["n_masks"] = len(ms); r["masks_on_pre_grid"] = int(sum(ok)); r["mask_shapes"] = str(sorted(shapes))
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "geometry_check.csv"), index=False)
print("patients", len(d))
for k in ("Pre", "Post1", "Post2", "T2", "ADC"):
    print(k, "missing:", int((d[k] == "missing").sum()), "| same grid as first image:", int(d.get(k + "_same_grid_as_first", pd.Series(dtype=bool)).sum()), "| unique shapes:", d[k].nunique())
print("masks total", int(d.n_masks.sum()), "| on Pre grid:", int(d.masks_on_pre_grid.sum()))
print(d[d.masks_on_pre_grid < d.n_masks][["patient", "Pre", "n_masks", "masks_on_pre_grid", "mask_shapes"]].head(12).to_string())
print("example patient 1:", d.iloc[0][["Pre", "Post1", "T2", "ADC", "Pre_vox", "T2_vox", "ADC_vox", "mask_shapes"]].to_dict())
