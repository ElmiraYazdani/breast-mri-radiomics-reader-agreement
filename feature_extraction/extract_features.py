"""PyRadiomics extraction for both readers' aligned masks, five MRI sources.  Read-only on the source data.

Settings (identical for both masks and all lesions):
  * 64-level absolute discretisation per sequence: fixed bin width = (global max - global min) / 64 using the bounds in min_max_val.xlsx
    (LIFEx 'absolute' discretisation of the companion study), so Mask 1 and Mask 2 can never get different grey-level mappings
  * resampling to 1 x 1 x 1 mm (B-spline image, nearest-neighbour mask handled by PyRadiomics), 3D texture, no intensity normalisation
    (raw intensities are needed for the fixed bounds)
Usage:  python extract_features.py --out <dir> [--patients 1,2] [--workers 12]
"""
import argparse, glob, os, re, sys, time, json, warnings, logging
import numpy as np, pandas as pd
import SimpleITK as sitk
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
D = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\DATA"
M = os.environ.get("MASK_ROOT", r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\Aligned-Masks1,2-Left_right")
BOUNDS = {"Pre": (0, 876), "Post1": (0, 1383), "Post2": (0, 1383), "T2": (0, 1556), "ADC": (0, 3649)}
SEQS = ["Pre", "Post1", "Post2", "T2", "ADC"]


def image_path(seq, p):
    pats = {"Pre": f"pre/Pre_D_P{p}.nii*", "Post1": f"post/Post_D1_P{p}.nii*", "Post2": f"post/Post_D2_P{p}.nii*",
            "T2": f"T2_Resampled/T2_P{p}.nii*", "ADC": f"ADC_Resampled/ADC_P{p}.nii*"}
    h = glob.glob(os.path.join(D, pats[seq]))
    return h[0] if h else None


def mask_list(p):
    out = []
    for mk in (1, 2):
        for f in sorted(glob.glob(os.path.join(M, f"Aligned-Mask{mk}", f"P{p}", "*"))):
            m = re.match(r"M([12])_S(\d+)_P(\d+)_([LR])", os.path.basename(f))
            out.append(dict(mask=mk, S=int(m.group(2)), side=m.group(4), path=f, name=os.path.basename(f)))
    return out


def task(args):
    p, seq = args
    from radiomics import featureextractor, setVerbosity
    setVerbosity(40)
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    lo, hi = BOUNDS[seq]
    settings = dict(binWidth=(hi - lo) / 64.0, resampledPixelSpacing=[1, 1, 1], interpolator="sitkBSpline", label=1, correctMask=True,
                    normalize=False, force2D=False, minimumROIDimensions=2, minimumROISize=1, geometryTolerance=1e-3, preCrop=True)
    ex = featureextractor.RadiomicsFeatureExtractor(**settings)
    ex.disableAllFeatures()
    for c in ("shape", "firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"):
        ex.enableFeatureClassByName(c)
    path = image_path(seq, p)
    rows = []
    if path is None:
        return [dict(patient=p, seq=seq, error="image missing")]
    img = sitk.ReadImage(path)
    img = sitk.Cast(img, sitk.sitkFloat32)
    for m in mask_list(p):
        r = dict(patient=p, seq=seq, mask=m["mask"], S=m["S"], side=m["side"], mask_name=m["name"])
        try:
            mk = sitk.ReadImage(m["path"])
            mk = sitk.Cast(mk > 0, sitk.sitkUInt8)
            img_use = img
            if mk.GetSize() != img.GetSize():
                # only patient 8 Post2 (87 slices, 1.62 mm) differs from its mask grid: resample the image onto the mask grid (same physical extent/origin)
                img_use = sitk.Resample(img, mk, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                r["image_resampled_to_mask_grid"] = True
            res = ex.execute(img_use, mk)
            for k, v in res.items():
                if k.startswith("diagnostics_"):
                    if k in ("diagnostics_Mask-original_VoxelNum", "diagnostics_Mask-resampled_VoxelNum", "diagnostics_Mask-original_VolumeNum"):
                        r[k] = float(v)
                    continue
                r[k] = float(v)
        except Exception as e:
            r["error"] = repr(e)[:200]
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--patients", default="all"); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seqs", default=",".join(SEQS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pats = list(range(1, 51)) if a.patients == "all" else [int(x) for x in a.patients.split(",")]
    jobs = [(p, s) for p in pats for s in a.seqs.split(",")]
    t0 = time.time(); allrows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, rows in enumerate(pool.map(task, jobs, chunksize=1), 1):
            allrows += rows
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(a.out, "pyradiomics_long_rows.csv"), index=False)
    err = df[df.get("error", pd.Series(dtype=object)).notna()] if "error" in df.columns else df.iloc[0:0]
    print("rows", len(df), "errors", len(err), "| seconds", round(time.time() - t0))
    if len(err):
        print(err[["patient", "seq", "mask", "mask_name", "error"]].head(10).to_string())
    import radiomics
    json.dump(dict(pyradiomics=radiomics.__version__, bounds=BOUNDS, python=sys.version.split()[0], jobs=len(jobs)), open(os.path.join(a.out, "extraction_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
