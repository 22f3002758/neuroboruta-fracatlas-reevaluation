"""Paper figures from the per-image predictions of fracatlas-figure-data (v12). Runs locally, CPU.
Writes report/figures/: reliability diagrams, confusion matrices and bootstrap confidence intervals.
Usage: python scripts/make_figures.py   (run from the repository folder)
"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

SRC = "results/16_fracatlas-figure-data/check5_figure_data/figdata"; OUT = "report/figures"; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

P1 = pd.read_csv(f"{SRC}/part1_probs.csv.gz"); P2 = pd.read_csv(f"{SRC}/part2_probs.csv")
M1 = pd.read_csv(f"{SRC}/part1_temps.csv")
paper = P2[P2.method == "NeuroBoruta"]

def ece(y, p):
    pred = (p >= 0.5).astype(int); conf = np.maximum(p, 1 - p); idx = np.minimum((conf * 10).astype(int), 9); e = 0.0
    for b in range(10):
        m = idx == b
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e
def mean_ece(d, col): return np.mean([ece(g.y.values, g[col].values) for _, g in d.groupby("run")])

# ---------- reliability diagrams ----------
def bins(d, col):
    p, y = d[col].values, d.y.values; conf = np.maximum(p, 1 - p); ok = (p >= 0.5).astype(int) == y
    idx = np.minimum((conf * 10).astype(int), 9)
    return pd.DataFrame([dict(bin=b, n=int((idx == b).sum()), conf=conf[idx == b].mean(), acc=ok[idx == b].mean())
                         for b in range(5, 10) if (idx == b).any()])
panels = [("(a) Our 5-model average", P1, "ensemble5__A", "ensemble5__B"),
          ("(b) Paper's setup: EffNetB0 + NeuroBoruta", paper, "p__A", "p__B")]
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
table = []
for k, (title, d, ca, cb) in enumerate(panels):
    top, bot = ax[0, k], ax[1, k]
    top.plot([0.5, 1], [0.5, 1], color=MUTED, lw=1, ls=(0, (4, 3)), label="perfect calibration", zorder=1)
    for col, colour, marker, name, off in [(ca, ORANGE, "s", "no scaling", -0.011), (cb, BLUE, "o", "temperature scaled", 0.011)]:
        b = bins(d, col); e = mean_ece(d, col)
        top.plot(b.conf, b.acc, color=colour, marker=marker, ms=5, lw=2, mec="white", mew=0.8, label=f"{name} (ECE {e:.3f})", zorder=3)
        bot.bar(0.55 + 0.1 * (b.bin - 5) + off, b.n / b.n.sum() * 100, width=0.02, color=colour)
        table.append(b.assign(panel=title, version=name))
    top.set_title(title, fontsize=9, loc="left"); top.set_xlim(0.5, 1); top.set_ylim(0.4, 1.005)
    top.grid(color=GRID, lw=0.6); top.legend(frameon=False, fontsize=7.5, loc="lower right")
    bot.set_xlabel("Confidence"); bot.set_ylim(0, 100); bot.grid(axis="y", color=GRID, lw=0.6); bot.set_axisbelow(True)
ax[0, 0].set_ylabel("Accuracy"); ax[1, 0].set_ylabel("Share of\npredictions (%)")
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{OUT}/reliability_diagrams.{ext}", dpi=300)
plt.close(fig)
pd.concat(table).to_csv(f"{OUT}/reliability_diagrams_data.csv", index=False)

# ---------- confusion matrices (mean counts per test split) ----------
def confusion(d, col, thr=0.5):
    out = []
    for r, g in d.groupby("run"):
        t = thr[r] if isinstance(thr, pd.Series) else thr
        pred = (g[col].values >= t).astype(int); y = g.y.values
        out.append([[((y == i) & (pred == j)).sum() for j in (0, 1)] for i in (0, 1)])
    return np.mean(out, axis=0)
thr_c = M1[M1.model == "ensemble5"].set_index("run").threshold_C
cms = [("Ours, threshold 0.5", confusion(P1, "ensemble5__B")),
       ("Ours, tuned threshold", confusion(P1, "ensemble5__B", thr_c)),
       ("Paper setup, threshold 0.5", confusion(paper, "p__A"))]
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"])
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
rows = []
for a, (title, cm) in zip(ax, cms):
    pct = cm / cm.sum(1, keepdims=True) * 100
    a.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{pct[i, j]:.1f}%\n{cm[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                   color="white" if pct[i, j] > 60 else INK)
            rows.append(dict(matrix=title, true=["normal", "fractured"][i], predicted=["normal", "fractured"][j],
                             mean_count=round(cm[i, j], 1), row_percent=round(pct[i, j], 2)))
    a.set_xticks([0, 1], ["Normal", "Fractured"]); a.set_yticks([0, 1], ["Normal", "Fractured"])
    a.set_title(title, fontsize=9); a.set_xlabel("Predicted"); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
ax[0].set_ylabel("True")
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"{OUT}/confusion_matrices.{ext}", dpi=300)
plt.close(fig)
pd.DataFrame(rows).to_csv(f"{OUT}/confusion_matrices_data.csv", index=False)

# ---------- 95% confidence intervals: bootstrap over IMAGES, metric averaged over the 30 splits ----------
def stats(y, p, thr, w):
    pred = p >= thr; pos = y == 1
    tp, fn = w[pos & pred].sum(), w[pos & ~pred].sum(); fp, tn = w[~pos & pred].sum(), w[~pos & ~pred].sum()
    f1p = 2 * tp / (2 * tp + fp + fn); f1n = 2 * tn / (2 * tn + fn + fp); n = tp + fn + fp + tn
    return [((tp + fn) * f1p + (tn + fp) * f1n) / n, (tp + tn) / n, tp / (tp + fn), tn / (tn + fp),
            roc_auc_score(y, p, sample_weight=w)]
NAMES = ["weighted F1", "accuracy", "sensitivity", "specificity", "AUROC"]
def interval(d, col, thr=0.5, B=1000, seed=42):
    splits = [(g.row.values, g.y.values, g[col].values, thr[r] if isinstance(thr, pd.Series) else thr)
              for r, g in d.groupby("run")]
    n = int(d.row.max()) + 1; rng = np.random.default_rng(seed)
    point = np.mean([stats(y, p, t, np.ones(len(y))) for _, y, p, t in splits], 0)
    boot = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, n, n), minlength=n)
        boot.append(np.mean([stats(y, p, t, mult[i].astype(float)) for i, y, p, t in splits], 0))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi
rows = []
for name, d, col, thr in [("Ours: 5-model average, threshold 0.5", P1, "ensemble5__B", 0.5),
                          ("Ours: 5-model average, tuned threshold", P1, "ensemble5__B", thr_c),
                          ("Ours: ConvNeXt-Small alone, threshold 0.5", P1, "ft_convnext_s__B", 0.5),
                          ("Paper's setup: EfficientNetB0 + NeuroBoruta", paper, "p__A", 0.5),
                          ("Paper's setup: EfficientNetB0 + all features", P2[P2.method == "AllFeatures"], "p__A", 0.5)]:
    point, lo, hi = interval(d, col, thr)
    for m, v, l, h in zip(NAMES, point, lo, hi):
        rows.append(dict(model=name, metric=m, value=round(v * 100, 2), ci_low=round(l * 100, 2), ci_high=round(h * 100, 2)))
    print(name, " | ".join(f"{m} {v * 100:.2f} [{l * 100:.2f}, {h * 100:.2f}]" for m, v, l, h in zip(NAMES, point, lo, hi)), flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/confidence_intervals.csv", index=False)
for title, cm in cms: print(title, np.round(cm, 1).tolist())
