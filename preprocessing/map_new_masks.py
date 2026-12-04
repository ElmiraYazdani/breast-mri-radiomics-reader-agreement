"""Map the new reader folders (Nazari = old Mask 1 originals, Mirzaiee = second reader) to lesion keys. Read-only."""
import os, re, hashlib, pandas as pd
R = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\DATA\masks"
B = r"D:\Research-ongoing\Breast-Dr-Beigi\Masks"
AL = r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\Aligned-Masks1,2-Left_right"
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
def files(r): return [os.path.join(dp, f) for dp, _, fs in os.walk(r) for f in fs if "nii" in f.lower()]
def norm(p):
    n = os.path.basename(p).lower(); n = re.sub(r"\(\d+\)", "", n); n = re.sub(r"\.?nii(\.gz)?\.?$", "", n); n = re.sub(r"\.?nii(\.gz)?$", "", n)
    return re.sub(r"[^a-z0-9]", "", n)
naz = {norm(p): p for p in files(os.path.join(R, "nazari masks"))}; mir = {norm(p): p for p in files(os.path.join(R, "mirzaiee masks"))}
print("nazari", len(naz), "| mirzaiee", len(mir), "| common normalised names", len(set(naz) & set(mir)), "| only nazari", len(set(naz) - set(mir)), "| only mirzaiee", len(set(mir) - set(naz)))
# Nazari file -> (patient, S) through the arranged Mask1 bytes
arr = {md5(os.path.join(B, "Arranged", "Mask1", f)): f for f in os.listdir(os.path.join(B, "Arranged", "Mask1"))}
rows = []
for k, p in naz.items():
    h = md5(p); a = arr.get(h)
    if a is None: rows.append(dict(name_norm=k, patient=None)); continue
    m = re.match(r"M1_S(\d+)_P(\d+)", a); rows.append(dict(name_norm=k, patient=int(m.group(2)), S1=int(m.group(1)), nazari_file=os.path.basename(p)))
d = pd.DataFrame(rows); print("Nazari files mapped to arranged Mask1 (patient,S):", int(d.patient.notna().sum()), "of", len(d))
d["mirzaiee_file"] = d.name_norm.map(lambda k: os.path.basename(mir[k]) if k in mir else None)
print("Nazari lesions with a same-name Mirzaiee file:", int(d.mirzaiee_file.notna().sum()))
um = sorted(set(mir) - set(naz)); un = d[d.mirzaiee_file.isna()]
print("unmatched Mirzaiee names (normalised) ->", len(um)); print("unmatched Nazari lesions ->", len(un))
d.to_csv("new_masks_name_map.csv", index=False)
print("patients of unmatched Nazari lesions:", sorted(un.patient.dropna().astype(int).unique().tolist()))
