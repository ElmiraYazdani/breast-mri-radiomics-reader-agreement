"""Figures for the rewritten article (independent-only analysis). Reads CSVs only."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

EX = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\extraction"
AN = EX + r"\analysis_v2_full"
OUT = r"D:\Research-ongoing\Breast 2-Beigi\Results_Mobin\Article2_Draft\figures"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
SEQ = ["Pre", "Post1", "Post2", "T2", "ADC"]
SETS = ["Pre", "Post1", "Post2", "T2", "ADC", "ADC+Post1+Pre", "DCE3", "ALL5"]
STRAT = ["M1_only", "ICC_0.50", "ICC_0.75", "ICC_0.90", "ICC_soft"]
LAB = {"M1_only": "Mask 1\nonly", "ICC_0.50": "ICC\n≥ 0.50", "ICC_0.75": "ICC\n≥ 0.75", "ICC_0.90": "ICC\n≥ 0.90", "ICC_soft": "ICC\nsoft"}


def heat(ax, M, rows, cols, fmt="{:.2f}", cmap="viridis", vmin=None, vmax=None, title=None, xl=None):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    mid = (np.nanmin(M) + np.nanmax(M)) / 2 if vmin is None else (vmin + vmax) / 2
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7, color="white" if M[i, j] < mid else "black")
    if title: ax.set_title(title, fontsize=8.5, fontweight="bold")
    for s in ax.spines.values(): s.set_visible(False)
    return im


# ---------------------------------------------------------------- Fig 1: flow
def fig_flow():
    fig, ax = plt.subplots(figsize=(7.2, 6.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    C = {"g": ("#F2F2F2", "#7F7F7F"), "b": ("#E8F0FB", "#2F6FD0"), "o": ("#FDEDE5", "#E8651F"), "k": ("#E9F5EC", "#2E8B57")}
    def box(x, y, w, h, t, lines, k="g", fs=7.2):
        fc, ec = C[k]; ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.1", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h - 1.6, t, ha="center", va="top", fontsize=fs + .8, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.2, "\n".join(lines), ha="center", va="top", fontsize=fs, linespacing=1.25)
    def arr(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
    box(20, 86, 60, 13, "Aligned, radiologist-verified masks", ["131 lesions, 50 patients, five MRI sources", "both readers' masks on the image grid"])
    box(2, 62, 30, 17, "No Mask 2 (excluded)", ["25 lesions, patients 41–50", "Mask 1 copied in as Mask 2"], "o")
    box(36, 62, 28, 17, "Mask 2 available", ["106 lesions", "(original Mask 2 files)"], "b")
    box(68, 62, 30, 17, "Identical (excluded)", ["36 lesions, 12 patients", "Mask 2 = Mask 1 (copied)"], "o")
    arr(50, 86, 17, 79.6); arr(50, 86, 50, 79.6); 
    box(20, 38, 60, 17, "Independent lesions", ["70 lesions with different masks; 1 dropped", "(no overlap, left/right conflict)", "69 lesions, 29 patients, Dice median 0.76", "67 with a BI-RADS label"], "b")
    arr(50, 62, 50, 55.4)
    box(2, 14, 30, 20, "A  Reader agreement", ["ICC(2,1), patient bootstrap CI", "variance components", "by source and family"], "k")
    box(36, 14, 28, 20, "B  Structure", ["PCA, Ward, grouped consensus", "(PAC), PC-permuted null", "per source and combination"], "k")
    box(68, 14, 30, 20, "C  Selection strategies", ["train-fold ICC filter, ICC", "weighted score, Mask 1 only;", "cross-reader AUC, agreement,", "selection overlap"], "k")
    arr(50, 38, 17, 34.4); arr(50, 38, 50, 34.4); arr(50, 38, 83, 34.4)
    fig.savefig(OUT + r"\Fig1_flow_v2.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- Fig 2: mask agreement
# ---------------------------------------------------------------- Fig 3: ICC heatmaps
def fig_icc():
    s = pd.read_csv(AN + r"\agreement_summary_seq_family.csv")
    fam = ["Shape", "FirstOrder", "GLCM", "GLDM", "GLRLM", "GLSZM", "NGTDM"]
    a = s.pivot(index="family", columns="seq", values="mean_icc_ind").loc[fam, SEQ].values
    b = s.pivot(index="family", columns="seq", values="pct_lowerCI_ge_075").loc[fam, SEQ].values
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    heat(ax[0], a, fam, SEQ, "{:.2f}", "viridis", 0.7, 1.0, "a  Mean ICC(2,1)")
    heat(ax[1], b, fam, SEQ, "{:.0f}", "viridis", 20, 100, "b  % features with lower 95% CI ≥ 0.75")
    fig.tight_layout(); fig.savefig(OUT + r"\Fig3_icc_heatmap.png", dpi=300, facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- Fig 4: variance components
def fig_var():
    v = pd.read_csv(AN + r"\variance_components_by_source.csv").set_index("seq").loc[SEQ]
    parts = [("var_patient", "Patient", "#4C72B0"), ("var_lesion", "Lesion within patient", "#55A868"), ("var_reader_shift", "Reader shift", "#C44E52"), ("var_residual", "Reader × lesion residual", "#DD8452")]
    fig, ax = plt.subplots(figsize=(5.6, 2.8)); left = np.zeros(len(SEQ))
    for k, n, col in parts:
        ax.barh(SEQ, v[k].values * 100, left=left, label=n, color=col, edgecolor="white")
        for i, (l, w) in enumerate(zip(left, v[k].values * 100)):
            if w > 5: ax.text(l + w / 2, i, f"{w:.0f}", ha="center", va="center", color="white", fontsize=7)
        left += v[k].values * 100
    ax.invert_yaxis(); ax.set_xlabel("Share of total variance (%)"); ax.set_xlim(0, 100)
    ax.legend(ncol=2, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout(); fig.savefig(OUT + r"\Fig4_variance_components.png", dpi=300, facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- Fig 5: AUC heatmaps with chance
def fig_auc():
    a = pd.read_csv(AN + r"\new_strategies_cross_mask.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for i, m in enumerate(["LR", "ET"]):
        M = a[a.model == m].pivot(index="set", columns="strategy", values="AUC_mask2_independent").loc[SETS, STRAT].values
        heat(ax[i], M, SETS, [LAB[s] for s in STRAT], "{:.2f}", "RdYlBu", 0.2, 0.8, ("a  Logistic regression" if m == "LR" else "b  Extra trees") + ": AUC on Mask 2")
    fig.text(0.5, -0.01, "Chance (patient-label permutation): mean 0.49, 95th percentile 0.67 (all five sources); 0.50 and 0.66 (ADC+Post1+Pre)", ha="center", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + r"\Fig5_auc_strategies.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- Fig 6: agreement of predictions + selection overlap
def fig_agree():
    a = pd.read_csv(AN + r"\new_strategies_cross_mask.csv"); a = a[a.model == "LR"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
    M = a.pivot(index="set", columns="strategy", values="pred_spearman_independent").loc[SETS, STRAT].values
    heat(ax[0], M, SETS, [LAB[s] for s in STRAT], "{:.2f}", "viridis", 0.5, 1.0, "a  Agreement of predictions (Spearman)")
    J = a.pivot(index="set", columns="strategy", values="selection_jaccard_reader_swap").loc[SETS, STRAT].values
    heat(ax[1], J, SETS, [LAB[s] for s in STRAT], "{:.2f}", "viridis", 0.0, 0.7, "b  Overlap of selected features (Jaccard)")
    fig.tight_layout(); fig.savefig(OUT + r"\Fig6_agreement_overlap.png", dpi=300, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
     fig_icc(); fig_var(); fig_auc(); fig_agree(); print("figures done")
