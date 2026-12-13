"""Paper figures 1, 2 and 4: pipeline diagram, ablation chart, F1 box plot. Local CPU, from saved CSVs only.
Writes report/figures/. Usage: python scripts/make_figures_overview.py   (run from the repository folder)
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import f1_score

OUT, R = "report/figures", "results"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---------- 1. pipeline diagram ----------
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(-0.5, 101.5); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, text, fill="#ffffff", dashed=False, size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec="#777777", lw=0.9,
                                ls=(0, (4, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.9, shrinkA=0, shrinkB=0))
backbones = [("ConvNeXt-Small 384\nfine-tuned", "#cce3fd"), ("ConvNeXt-Tiny 512\nfine-tuned", "#cce3fd"),
             ("ConvNeXt-Tiny 384\nfine-tuned", "#cce3fd"), ("DINOv2 ViT-B 448\nfrozen", "#f0f0f0"),
             ("ConvNeXt-B 384\nfrozen", "#f0f0f0")]
ys = [50, 39, 28, 17, 6]
box(0, 26, 11, 12, "FracAtlas\nX-ray")
for (name, fill), y in zip(backbones, ys):
    box(16, y, 21, 8.6, name, fill, size=6.8)
    arrow(11, 32, 16, y + 4.3)
    box(40, y, 15, 8.6, "feature selection\n(optional)", dashed=True, size=6.2)
    box(58, y, 19, 8.6, "head: 3 MLPs + LR\ntemperature scaled", size=6.2)
    arrow(37, y + 4.3, 40, y + 4.3); arrow(55, y + 4.3, 58, y + 4.3); arrow(77, y + 4.3, 80, 32)
box(80, 25, 9, 14, "equal\naverage\nof logits", size=6.6)
box(91.5, 25, 9.5, 14, "scale\nagain,\nthreshold", size=6.6)
arrow(89, 32, 91.5, 32)
save(fig, "pipeline_diagram")

# ---------- 2. ablation chart ----------
def row(path, **sel):
    d = pd.read_csv(f"{R}/{path}")
    for k, v in sel.items(): d = d[d[k] == v]
    assert len(d) == 1, (path, sel); return d.iloc[0]
s2 = "03_fracatlas-better-model/step2_selection_and_eval_better_v2/better_results/summary.csv"
fresh = pd.read_csv(f"{R}/13_fracatlas-fresh-b/fresh_runs_all10_combined_a_and_b.csv"); fresh = fresh[fresh.method == "avg:all5 nested uc"]
assert len(fresh) == 10
steps = [("1. ConvNeXt-Tiny\n+ RFE", row(s2, feature_set="ft_convnext_t", method="RFE")),
         ("2. First\nensemble", row("04_fracatlas-first-ensemble-local/step3_ensemble_all_features/ensemble_summary.csv", method="wavg:ft+dino+cnb")),
         ("3. Tiny +\nUC-Boruta", row("06_fracatlas-ensemble-uc/step5_ensemble_3_models_ensemble_uc_v1/ensemble_uc/ensemble_summary.csv", method="uc:ft_convnext_t")),
         ("4. 3-model\nensemble", row("06_fracatlas-ensemble-uc/step5_ensemble_3_models_ensemble_uc_v1/ensemble_uc/ensemble_summary.csv", method="wavg:uc:ft+dino+cnb")),
         ("5. 5-model\nensemble", row("08_fracatlas-ens5/step7_final_ensemble_5_models_ens5_v2/ens5/ens5_summary.csv", method="avg:uc:all5")),
         ("Clean: nested,\n10 new splits", dict(f1=fresh.f1.mean(), f1_sd=fresh.f1.std(), ece=fresh.ece.mean()))]
table = pd.DataFrame([dict(step=n.replace("\n", " "), f1=round(s["f1"] * 100, 2), f1_sd=round(s["f1_sd"] * 100, 2),
                           ece=round(float(s["ece"]), 4)) for n, s in steps])
table.to_csv(f"{OUT}/ablation_data.csv", index=False)
x = np.arange(len(steps))
fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
def dots(ax, vals, err, ref, fmt, reflabel):
    ax.axhline(ref, color=ORANGE, lw=1.4, ls=(0, (4, 3))); ax.axvline(4.5, color="#bbbbbb", lw=0.8)
    for sel, marker, face in [(x[:5], "o", BLUE), (x[5:], "D", "white")]:
        ax.errorbar(sel, vals[sel], yerr=None if err is None else err[sel], fmt=marker, color=BLUE, mfc=face, ms=6, capsize=3, lw=1.2)
    for i, v in enumerate(vals):
        ax.annotate(fmt.format(v), (i, v), textcoords="offset points", xytext=(8, 7 if abs(v - ref) < 0.05 else 0), va="center", fontsize=7.5)
    ax.text(5.55, ref, reflabel, ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
dots(a, table.f1.values, table.f1_sd.values, 92.29, "{:.2f}", "reported 92.29")
a.set_ylabel("Weighted F1 (%)"); a.set_ylim(91.4, 94.5)
dots(b, table.ece.values, None, 0.0435, "{:.3f}", "reported 0.0435")
b.set_ylabel("ECE"); b.set_ylim(0, 0.052)
b.set_xticks(x, [n for n, _ in steps], fontsize=7.5); b.set_xlim(-0.4, 5.6)
fig.tight_layout(); save(fig, "ablation_chart")

# ---------- 4. box plot of F1 over the 30 splits ----------
P1 = pd.read_csv(f"{R}/16_fracatlas-figure-data/check5_figure_data/figdata/part1_probs.csv.gz")
P2 = pd.read_csv(f"{R}/16_fracatlas-figure-data/check5_figure_data/figdata/part2_probs.csv")
def per_split(d, col):
    return np.array([f1_score(g.y, (g[col] >= 0.5).astype(int), average="weighted") * 100 for _, g in d.groupby("run")])
groups = [("Paper's setup:\nEffNetB0 +\nNeuroBoruta", per_split(P2[P2.method == "NeuroBoruta"], "p__A"), "#d9d9d9"),
          ("DINOv2\nfrozen", per_split(P1, "dinov2_b__B"), "#cce3fd"),
          ("ConvNeXt-B\nfrozen", per_split(P1, "convnext_b__B"), "#cce3fd"),
          ("Tiny 384\nfine-tuned", per_split(P1, "ft_convnext_t__B"), "#cce3fd"),
          ("Tiny 512\nfine-tuned", per_split(P1, "ft_convnext_t512__B"), "#cce3fd"),
          ("Small 384\nfine-tuned", per_split(P1, "ft_convnext_s__B"), "#cce3fd"),
          ("5-model\naverage", per_split(P1, "ensemble5__B"), "#84b9f3")]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
bp = ax.boxplot([g[1] for g in groups], patch_artist=True, widths=0.55, medianprops=dict(color=INK, lw=1.4),
                flierprops=dict(marker="o", ms=3, mec=MUTED))
for patch, (_, _, c) in zip(bp["boxes"], groups): patch.set_facecolor(c); patch.set_edgecolor("#555555")
ax.axhline(92.29, color=ORANGE, lw=1.4, ls=(0, (4, 3)))
ax.text(1.0, 92.45, "reported 92.29", ha="center", va="bottom", fontsize=7.5, color=MUTED)
ax.set_xticks(range(1, len(groups) + 1), [g[0] for g in groups], fontsize=7.5)
ax.set_ylabel("Weighted F1 (%), 30 splits, threshold 0.5"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, "f1_boxplot")
pd.DataFrame([dict(model=g[0].replace("\n", " "), run=i, f1=round(v, 3)) for g in groups for i, v in enumerate(g[1])]
             ).to_csv(f"{OUT}/f1_boxplot_data.csv", index=False)
print(table.to_string(index=False))
for g in groups: print(g[0].replace("\n", " "), round(g[1].mean(), 2), "splits above 92.29:", int((g[1] > 92.29).sum()))
