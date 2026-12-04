"""Figure 1: study flow (CONSORT-style: main column with exclusion boxes at the side). Arial."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\figures\Fig1_flow_v2.png"
PAL = {"grey": ("#EEF1F5", "#5B6770"), "blue": ("#E6EEF9", "#2F6FD0"), "orange": ("#FDEEE6", "#D9622B"), "green": ("#E7F3EA", "#2E8B57")}


def make():
    plt.rcParams["font.family"] = "Arial"
    fig, ax = plt.subplots(figsize=(7.2, 8.4))
    ax.set_xlim(0, 100); ax.set_ylim(-2, 122); ax.axis("off")

    def box(x, y, w, h, title, lines, kind, big=None):
        fc, ec = PAL[kind]
        ax.add_patch(FancyBboxPatch((x + 0.5, y - 0.6), w, h, boxstyle="round,pad=0.25,rounding_size=1.4", fc="#00000012", ec="none", zorder=1))   # soft shadow
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.4", fc=fc, ec=ec, lw=1.4, zorder=2))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=9, fontweight="bold", color="#1B1B1B", zorder=3)
        top = y + h - 5.6
        if big:
            ax.text(x + w / 2, top, big, ha="center", va="top", fontsize=13, fontweight="bold", color=ec, zorder=3); top -= 4.6
        ax.text(x + w / 2, top, "\n".join(lines), ha="center", va="top", fontsize=7.8, linespacing=1.35, color="#2B2B2B", zorder=3)

    def arrow(x1, y1, x2, y2, color="#4A4A4A"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0), zorder=4)

    MX, MW = 13, 46            # main column
    SX, SW = 66, 32            # side (exclusion) column
    mid = MX + MW / 2
    # main column boxes
    box(MX, 103, MW, 16, "Lesions with masks", ["50 patients, five MRI sources", "reader 1 and reader 2 masks on the image grid"], "grey", big="131 lesions")
    box(MX, 77, MW, 16, "Second-reader mask available", ["original files of the second radiologist"], "blue", big="130 lesions")
    box(MX, 51, MW, 16, "Masks differ between the readers", ["reader 2 outline differs from reader 1"], "blue", big="128 lesions")
    box(MX, 25, MW, 18, "Independent lesions analyzed", ["48 patients; Dice overlap median 0.77", "125 with a BI-RADS label (59 low, 66 high)"], "green", big="127 lesions")
    # side exclusion boxes (aligned with the arrows)
    box(SX, 89, SW, 17, "Excluded", ["no second-reader file", "(patient 13)"], "orange", big="1")
    box(SX, 63, SW, 17, "Excluded", ["voxel-identical masks", "(patients 1 and 17)"], "orange", big="2")
    box(SX, 38, SW, 17, "Excluded", ["no overlap between readers", "(patient 18)"], "orange", big="1")
    # main arrows + branches to exclusion boxes
    for yt, yb, ys in ((103, 93, 98), (77, 67, 72), (51, 43, 47.5)):
        arrow(mid, yt, mid, yb)
        ax.plot([mid, SX - 0.4], [ys, ys], color="#4A4A4A", lw=1.3, zorder=3)
    for ys in (97, 71, 45):
        pass
    # horizontal arrow heads into the exclusion boxes
    arrow(SX - 3.5, 98, SX, 98); arrow(SX - 3.5, 72, SX, 72); arrow(SX - 3.5, 47.5, SX, 47.5)
    # fan-out to the three analyses
    ax.plot([mid, mid], [25, 21.5], color="#4A4A4A", lw=1.3, zorder=3)
    ax.plot([17, 83], [21.5, 21.5], color="#4A4A4A", lw=1.3, zorder=3)
    for cx in (17, 50, 83):
        arrow(cx, 21.5, cx, 18.4)
    box(1, 1, 32, 17, "A  Reader agreement", ["ICC(2,1), patient-level bootstrap", "variance components", "by source and feature family"], "green")
    box(34.5, 1, 31, 17, "B  Structure", ["PCA, Ward, grouped consensus", "permuted-component null", "per source and combination"], "green")
    box(67, 1, 32, 17, "C  Selection strategies", ["training-fold ICC filters,", "ICC-weighted score vs Mask 1 only", "cross-reader AUC and agreement"], "green")
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make(); print("saved")
