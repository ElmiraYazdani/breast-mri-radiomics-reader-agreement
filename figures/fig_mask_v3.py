"""Figure 2 (v3): agreement of the two readers' masks in the independent analysis set."""
import glob, os
import numpy as np, pandas as pd, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EX = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
OUT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\figures"
AL1 = r"D:\Research-ongoing\Breast-Dr-Beigi\0Final FIles\Aligned-Masks1,2-Left_right\Aligned-Mask1"


def make():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    t = pd.read_csv(EX + r"\aligned_reader2_report.csv")
    t = t[(t.status == "aligned") & (t.dice_vs_reader1 > 0.1) & (~t.identical_to_reader1.fillna(False).astype(bool))]
    v1 = [int((np.asanyarray(nib.load(glob.glob(os.path.join(AL1, f"P{p}", f"M1_S{s}_P{p}_*"))[0]).dataobj) > 0).sum()) for p, s in zip(t.patient, t.S1)]
    ratio = pd.Series(t.vox_aligned.values / np.array(v1)); d = t.dice_vs_reader1
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].hist(d, bins=np.arange(0.0, 1.01, 0.05), color="#2F6FD0", edgecolor="white")
    ax[0].axvline(d.median(), color="k", ls="--", lw=1)
    ax[0].text(d.median() - .01, ax[0].get_ylim()[1] * .92, f"median {d.median():.2f}", ha="right", fontsize=7.5)
    ax[0].set_xlabel("Dice overlap, reader 1 vs reader 2"); ax[0].set_ylabel("Lesions")
    ax[0].set_title(f"a  Overlap of the two readers (n = {len(d)})", loc="left", fontsize=8.5, fontweight="bold")
    ax[1].hist(np.log2(ratio), bins=np.linspace(-2, 2.5, 19), color="#E8651F", edgecolor="white")
    ax[1].axvline(0, color="grey", lw=1); ax[1].axvline(np.log2(ratio.median()), color="k", ls="--", lw=1)
    ax[1].set_xticks(np.log2([0.25, 0.5, 1, 2, 4])); ax[1].set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax[1].set_xlabel("Volume ratio, reader 2 / reader 1"); ax[1].set_ylabel("Lesions")
    ax[1].set_title(f"b  Volume ratio (median {ratio.median():.2f})", loc="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT + r"\Fig2_mask_agreement.png", dpi=300, facecolor="white"); plt.close(fig)
    return len(d), round(float(d.median()), 3), round(float(d.quantile(.25)), 3), round(float(d.quantile(.75)), 3), round(float(ratio.median()), 3), round(float((ratio > 1).mean()), 3)


if __name__ == "__main__":
    print("mask stats", make())
