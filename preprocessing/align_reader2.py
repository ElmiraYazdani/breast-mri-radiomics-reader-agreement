"""Align the second reader's (Mirzaiee) raw masks exactly as the Mask 1 masks were aligned:
flip z, crop/pad to the image slice count, take the image geometry. Read-only on sources; writes to aligned_reader2/."""
import os, re, glob, json
import numpy as np, nibabel as nib, pandas as pd
R = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\DATA\masks"
IMG = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\DATA\pre"
AL1 = r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\Aligned-Masks1,2-Left_right\Aligned-Mask1"
OUT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction\aligned_reader2\Aligned-Mask2"
d = pd.read_csv("new_masks_name_map.csv")
import shutil, tempfile
def load(path):
    if path.lower().endswith((".nii", ".nii.gz")): return nib.load(path)
    tmp = os.path.join(tempfile.mkdtemp(), "m.nii.gz"); shutil.copy(path, tmp); img = nib.load(tmp); img.get_fdata(); return img
def find(folder, name):
    for dp, _, fs in os.walk(folder):
        if name in fs: return os.path.join(dp, name)
# manual pairing of the one renamed file (patient 17: 'BL1' vs 'BL')
d.loc[d.nazari_file == "hagherisetare.BL1.nii.gz", "mirzaiee_file"] = "hagherisetare.BL.nii.gz"
rows = []
for _, r in d.iterrows():
    p, S = int(r.patient), int(r.S1)
    side = os.path.basename(glob.glob(os.path.join(AL1, f"P{p}", f"M1_S{S}_P{p}_*"))[0]).split("_")[3][0]
    rec = dict(patient=p, S1=S, side=side, nazari_file=r.nazari_file, mirzaiee_file=r.mirzaiee_file)
    if not isinstance(r.mirzaiee_file, str):
        rec["status"] = "no second-reader file"; rows.append(rec); continue
    fr = find(os.path.join(R, "mirzaiee masks"), r.mirzaiee_file); fn = find(os.path.join(R, "nazari masks"), r.nazari_file)
    a = load(fr); n = load(fn); A = np.asanyarray(a.dataobj) > 0
    rec["raw_shape_same_as_reader1"] = bool(a.shape == n.shape)
    img = nib.load(glob.glob(os.path.join(IMG, f"Pre_D_P{p}.nii*"))[0]); nz = img.shape[2]
    X = A[:, :, ::-1]
    if X.shape[:2] != img.shape[:2]:
        rec["status"] = "in-plane shape differs"; rows.append(rec); continue
    O = np.zeros(img.shape, np.uint8); k = min(nz, X.shape[2]); O[:, :, :k] = X[:, :, :k]
    od = os.path.join(OUT, f"P{p}"); os.makedirs(od, exist_ok=True)
    nib.save(nib.Nifti1Image(O, img.affine, img.header), os.path.join(od, f"M2_S{S}_P{p}_{side}.nii.gz"))
    rec.update(status="aligned", vox_raw=int(A.sum()), vox_aligned=int(O.sum()), cropped_voxels=int(A.sum() - O.sum()))
    B1 = np.asanyarray(nib.load(glob.glob(os.path.join(AL1, f"P{p}", f"M1_S{S}_P{p}_*"))[0]).dataobj) > 0
    rec["dice_vs_reader1"] = float(2 * (B1 & (O > 0)).sum() / max(1, B1.sum() + O.sum())); rec["identical_to_reader1"] = bool(np.array_equal(B1, O > 0))
    rows.append(rec)
t = pd.DataFrame(rows); t.to_csv("aligned_reader2_report.csv", index=False)
print(t.status.value_counts().to_dict())
a = t[t.status == "aligned"]
print("raw shape same as reader 1:", int(a.raw_shape_same_as_reader1.sum()), "of", len(a), "| identical to reader 1:", int(a.identical_to_reader1.sum()), "| patients:", a.patient.nunique())
print("Dice vs reader 1: median %.3f, IQR %.3f-%.3f, min %.3f, <0.3: %d" % (a.dice_vs_reader1.median(), a.dice_vs_reader1.quantile(.25), a.dice_vs_reader1.quantile(.75), a.dice_vs_reader1.min(), int((a.dice_vs_reader1 < .3).sum())))
print("lesions that lost voxels to cropping:", int((a.cropped_voxels > 0).sum()))
print(t[t.status != "aligned"][["patient", "S1", "status"]].to_string(index=False))
print(a[a.dice_vs_reader1 < 0.5][["patient", "S1", "side", "dice_vs_reader1"]].to_string(index=False))
