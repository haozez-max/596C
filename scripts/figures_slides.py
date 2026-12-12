"""Slide figures for the final presentation (figures/slides/*.png|pdf|svg).

Each figure defends one claim of the talk:
  main       - plain deep models trail the SVM; CNN + small-rotation augmentation matches it (test and CV)
  ablation   - with gravity removed from the input, the CNN beats the simple-feature SVM
  rotation   - rotating the sensor breaks standard models; the orientation-invariant CNN is flat
  placement  - moving the sensor to another body part breaks every model (PAMAP2, backup slide)
  confusion  - remaining errors are Sitting <-> Standing (backup slide)
  data_window, data_classes - what one UCI HAR window looks like, and how many windows each class has (data slide)

Colours follow the proposal deck: UW purple for the configuration each figure argues for, greys for the SVMs,
and purple / teal / orange for body acceleration / total acceleration / angular velocity.

Metric everywhere: accuracy (%) on people never seen in training.
Run:  PYTHONPATH=<nature-figure scripts dir> .venv/bin/python scripts/figures_slides.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from audit_panel_alignment import require_matplotlib_panel_alignment

sys.path.insert(0, ".")
from har.data import CLASSES

R, OUT = Path("results"), Path("figures/slides")
OUT.mkdir(parents=True, exist_ok=True)

# Slide figures: sized in inches at 150 px/in of the 1920 x 1080 slide canvas, so 14 pt ~ 24 px on the slide at the planned display widths.
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.titlesize": 15,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

INK, INK2, RULE = "#17202B", "#4A5260", "#D5D9DF"
HERO = "#4B2E83"          # the configuration each figure argues for (UW purple, as in the proposal deck)
DEEP = "#A898CB"          # other deep models (same purple family, lighter)
DEEP_TEXT = "#6E5A9C"     # DEEP when it has to be read as text
DEEP_MID = "#7B62B0"      # a second deep variant when one is needed
SIG = {"body": "#4B2E83", "total": "#23786F", "gyro": "#D08A1E"}  # signal colours of the proposal deck
SVM = "#6B6B6B"           # hand-crafted-feature baseline (neutral)
SVM_DARK = "#2E2E2E"


def on_cell(rgba):
    """Text colour for a value drawn on a heatmap cell: whichever of white / INK contrasts more."""
    def lum(c):
        c = np.array(c[:3], float)
        c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    L, Lw, Li = lum(rgba), 1.0, lum(mpl.colors.to_rgb(INK))
    return "white" if (Lw + 0.05) / (L + 0.05) > (L + 0.05) / (Li + 0.05) else INK


def read(path):
    return [json.loads(l) for l in open(path)]


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def acc(rs, angle="0"):
    v = 100 * np.array([r["eval"][angle]["acc"] for r in rs])
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def panel_label(ax, s):
    ax.text(0, 1.03, s, transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom", ha="left", color=INK)


def style(ax):
    ax.tick_params(colors=INK2, length=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def save(fig, name, multi):
    if multi:
        require_matplotlib_panel_alignment(fig, json_out=str(OUT / f"{name}.alignment.json"), tolerance_pt=1.5,
                                           gutter_tolerance_pt=1.5, strict=True, **multi)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", transparent=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)


rows = read(R / "uci_dl.jsonl") + read(R / "uci_svm.jsonl")
G = group(rows, "model", "input", "aug")
svm561 = json.load(open(R / "svm561.json"))
cv_dl, cv_svm = json.load(open(R / "cv_confirm.json")), json.load(open(R / "cv_confirm_svm.json"))
src = {}  # source data for every plotted value, written to figures/slides/source_data.json

# ====================================================================== main
MAIN = [  # label, test (mean, sd, n), cv (mean, sd) or None, colour
    ("SVM, 561 official features", (100 * svm561["linear"]["acc"], 0, 1),
     (100 * cv_svm["SVM561_linear"]["acc"], 100 * cv_svm["SVM561_linear"]["acc_sd"]), SVM_DARK),
    ("SVM, 225 simple features", acc(G["SVM", "BGT", "none"]),
     (100 * cv_svm["SVMsimple_BGT"]["acc"], 100 * cv_svm["SVMsimple_BGT"]["acc_sd"]), SVM),
    ("MLP", acc(G["MLP", "BGT", "none"]), None, DEEP),
    ("LSTM", acc(G["LSTM", "BGT", "none"]), None, DEEP),
    ("GRU", acc(G["GRU", "BGT", "none"]), None, DEEP),
    ("1D-CNN", acc(G["CNN", "BGT", "none"]), (100 * cv_dl["BGT_none"]["acc"], 100 * cv_dl["BGT_none"]["acc_sd"]), DEEP),
    ("1D-CNN + rotation aug (≤30°)", acc(G["CNN", "BGT", "rot30"]),
     (100 * cv_dl["BGT_rot30"]["acc"], 100 * cv_dl["BGT_rot30"]["acc_sd"]), HERO),
]
src["main"] = [{"label": l, "test_mean": t[0], "test_sd": t[1], "test_n_seeds": t[2],
                "cv_mean": c[0] if c else None, "cv_sd": c[1] if c else None} for l, t, c, _ in MAIN]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.6, 4.1), sharey=True, gridspec_kw={"wspace": 0.16})
ys = np.arange(len(MAIN))
for ax, which in ((axa, "test"), (axb, "cv")):
    ref = MAIN[0][1][0] if which == "test" else MAIN[0][2][0]
    ax.axvline(ref, color=SVM_DARK, lw=1, ls=(0, (4, 3)), zorder=1)
    for y, (lab, t, c, col) in zip(ys, MAIN):
        v = t if which == "test" else c
        if v is None:
            ax.text(85.4, y, "not run", va="center", ha="left", fontsize=14, color="#9AA1AC")
            continue
        mu, sd = v[0], v[1]
        hero = col == HERO
        ax.errorbar(mu, y, xerr=sd if sd else None, fmt="D" if hero else "o", ms=10 if hero else 8, color=col,
                    ecolor=col, elinewidth=1.6, capsize=3.5, mec="white", mew=1.2, zorder=3)
        right = mu >= ref - 1e-9  # label on the side away from the SVM reference line
        ax.text(mu + (1 if right else -1) * (max(sd, 0.25) + 0.3), y, f"{mu:.1f}", ha="left" if right else "right",
                va="center", fontsize=14, color=HERO if hero else INK, fontweight="bold" if hero else "normal")
    ax.set_xlim(85, 100)
    ax.set_xticks([85, 90, 95, 100])
    ax.set_ylim(len(MAIN) - 0.4, -0.75)
    style(ax)
axa.set_yticks(ys, [m[0] for m in MAIN])
for t, m in zip(axa.get_yticklabels(), MAIN):
    t.set_color(HERO if m[3] == HERO else INK)
    t.set_fontweight("bold" if m[3] == HERO else "normal")
axb.tick_params(axis="y", length=0)
axa.set_xlabel("Accuracy (%), mean ± s.d., 5 seeds")
axb.set_xlabel("Accuracy (%), mean ± s.d., 3 folds")
panel_label(axa, "a")
panel_label(axb, "b")
axa.text(0.07, 1.03, "Test set: 9 unseen people", transform=axa.transAxes, fontsize=15, va="bottom", color=INK)
axb.text(0.09, 1.03, "CV within 21 training people", transform=axb.transAxes, fontsize=15, va="bottom",
         color=INK)
save(fig, "main", {"panel_ids": ["a", "b"], "axes": [axa, axb]})

# ====================================================================== ablation (paired SVM vs CNN per input)
ABL = [("T", "Total acc"), ("BT", "Body + total acc"), ("GT", "Gyro + total acc"), ("BGT", "All 9 channels"),
       ("B", "Body acc"), ("G", "Gyro"), ("BG", "Body acc + gyro"), ("INV", "Orientation-invariant (4 ch)")]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ypos = [0, 1, 2, 3, 4.9, 5.9, 6.9, 7.9]
src["ablation"] = []
for y, (spec, lab) in zip(ypos, ABL):
    s, _, _ = acc(G["SVM", spec, "none"])
    c, csd, n = acc(G["CNN", spec, "none"])
    src["ablation"].append({"input": spec, "svm": s, "cnn_mean": c, "cnn_sd": csd, "cnn_n_seeds": n})
    ax.plot([s, c], [y, y], color=RULE, lw=4, solid_capstyle="round", zorder=1)
    ax.plot(s, y, "o", ms=9, color=SVM, mec="white", mew=1.2, zorder=3)
    ax.errorbar(c, y, xerr=csd, fmt="D", ms=9, color=HERO, ecolor=HERO, elinewidth=1.4, capsize=3, mec="white",
                mew=1.2, zorder=4)
    d = c - s
    ax.text(104.2, y, f"{d:+.1f}".replace("-", "\u2212"), va="center", ha="right", fontsize=14, clip_on=False,
            color=HERO if d > 0 else INK2, fontweight="bold" if d > 3 else "normal")
ax.set_yticks(ypos, [l for _, l in ABL])
ax.set_ylim(8.5, -1.5)
ax.set_xlim(75, 100.5)
ax.set_xticks([75, 80, 85, 90, 95, 100])
for x in [80, 85, 90, 95, 100]:
    for y0, y1 in ((-0.4, 3.4), (4.75, 8.4)):
        ax.plot([x, x], [y0, y1], color=RULE, lw=0.8, zorder=0)
ax.axhline(3.95, color=INK2, lw=0.6, xmin=0, xmax=1)
ax.text(75.4, -0.75, "Input keeps gravity", fontsize=14, color=INK2, fontweight="bold", va="center")
ax.text(75.4, 4.35, "Gravity removed", fontsize=14, color=INK2, fontweight="bold", va="center")
ax.text(104.2, -0.75, "CNN − SVM", fontsize=14, color=INK2, ha="right", va="center", clip_on=False)
ax.plot([], [], "o", ms=9, color=SVM, mec="white", label="SVM, simple features")
ax.plot([], [], "D", ms=9, color=HERO, mec="white", label="1D-CNN (mean ± s.d., 5 seeds)")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.27), ncol=2, fontsize=14, handletextpad=0.3, columnspacing=1.6)
ax.set_xlabel("Accuracy on 9 unseen people (%)")
style(ax)
for t, (spec, _) in zip(ax.get_yticklabels(), ABL):
    t.set_color(HERO if spec == "INV" else INK)
    t.set_fontweight("bold" if spec == "INV" else "normal")
save(fig, "ablation", None)

# ====================================================================== rotation
ANG = [0, 15, 30, 45, 60, 90, 120, 150, 180]
CURVES = [  # key, label, colour, line style, width
    (("CNN", "INV", "none"), "1D-CNN, invariant input", HERO, "-", 3.0),
    (("SVM", "BGT", "rotfull"), "SVM + any-angle aug", SVM_DARK, "-", 1.8),
    (("CNN", "BGT", "rotfull"), "1D-CNN + any-angle aug", DEEP_MID, "-", 1.8),
    (("SVM", "BGT", "none"), "SVM, standard", SVM, (0, (5, 3)), 1.8),
    (("CNN", "BGT", "none"), "1D-CNN, standard", DEEP, (0, (5, 3)), 1.8),
]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.axhline(100 / 6, color=INK2, lw=0.8, ls=":")
ax.text(2, 100 / 6 - 1.5, "chance (16.7%)", fontsize=14, color=INK2, va="top")
src["rotation"] = {}
ends = []
for key, lab, col, ls, lw in CURVES:
    rs = G[key]
    m = np.array([acc(rs, str(a))[0] for a in ANG])
    sd = np.array([acc(rs, str(a))[1] for a in ANG])
    src["rotation"][lab] = {"angle": ANG, "mean": m.tolist(), "sd": sd.tolist(), "n_seeds": len(rs)}
    if len(rs) > 1:
        ax.fill_between(ANG, m - sd, m + sd, color=col, alpha=0.18, lw=0)
    ax.plot(ANG, m, color=col, ls=ls, lw=lw, marker="o", ms=4.5 if lw < 3 else 6, zorder=3)
    ends.append((m[-1], lab, col, lw))
for y, lab, col, lw in ends:
    ax.text(184, y, f"{lab}", va="center", ha="left", fontsize=14, color=col if col != DEEP else DEEP_TEXT,
            fontweight="bold" if lw >= 3 else "normal")
ax.axvline(90, color=RULE, lw=0.8, zorder=0)
ax.set_xticks([0, 30, 60, 90, 120, 150, 180], [f"{a}°" for a in [0, 30, 60, 90, 120, 150, 180]])
ax.set_xlim(0, 180)
ax.set_ylim(0, 100)
ax.set_xlabel("Rotation applied to every test window (random axis)")
ax.set_ylabel("Accuracy (%)")
ax.grid(axis="y", color=RULE, lw=0.8)
ax.set_axisbelow(True)
style(ax)
save(fig, "rotation", None)

# ====================================================================== placement (PAMAP2)
prow = read(R / "pamap2_dl.jsonl") + read(R / "pamap2_svm.jsonl")
PG = group(prow, "model", "input", "train_on")
PL, TRAIN = ["hand", "chest", "ankle"], ["hand", "chest", "ankle", "all"]
PNAME = {"hand": "Wrist", "chest": "Chest", "ankle": "Ankle", "all": "All three"}
PAN = [("SVM", "BGT", "SVM, all 9 channels"), ("CNN", "BGT", "1D-CNN, all 9 channels"),
       ("CNN", "INV", "1D-CNN, invariant input")]
cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "purples", [(0, "#F4F2F8"), (0.45, "#C4B8DE"), (0.7, "#7E66B3"), (1, HERO)])
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), gridspec_kw={"wspace": 0.12})
src["placement"] = {}
for k, (ax, (mdl, spec, title)) in enumerate(zip(axes, PAN)):
    M = np.array([[100 * np.mean([r["eval"][te]["acc"] for r in PG[mdl, spec, tr]]) for te in PL] for tr in TRAIN])
    src["placement"][title] = {"train_rows": TRAIN, "test_cols": PL, "acc": M.round(2).tolist(), "n_folds": 3}
    Mi = np.insert(M, 3, np.nan, axis=0)  # masked spacer row before the pooled row
    yedges = np.array([0, 1, 2, 3, 3.35, 4.35]) - 0.5
    ax.pcolormesh(np.arange(4) - 0.5, yedges, np.ma.masked_invalid(Mi), cmap=cmap, vmin=0, vmax=100)
    yc = [0, 1, 2, 3.35]
    for i, tr in enumerate(TRAIN):
        for j in range(3):
            v = M[i, j]
            ax.text(j, yc[i], f"{v:.0f}", ha="center", va="center", fontsize=15,
                    color=on_cell(cmap(v / 100)), fontweight="bold" if (i == j or i == 3) else "normal")
    for j in range(3):  # outline the same-placement cells
        ax.add_patch(mpl.patches.Rectangle((j - 0.5, j - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xticks(range(3), [PNAME[p] for p in PL])
    ax.xaxis.tick_top()
    ax.set_yticks(yc, [PNAME[t] for t in TRAIN] if k == 0 else [""] * 4)
    ax.tick_params(length=0, colors=INK2, labelsize=14)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(4.35 - 0.5, -0.5)
    panel_label(ax, "abc"[k])
    ax.texts[-1].set_y(1.13)
    ax.text(0.08, 1.13, title, transform=ax.transAxes, fontsize=15, va="bottom", color=INK)
    if k == 0:
        ax.text(-0.6, -0.5, "Tested on", ha="right", va="bottom", fontsize=14, color=INK2, fontstyle="italic")
axes[0].set_ylabel("Trained on", color=INK2, fontstyle="italic")
save(fig, "placement", {"panel_ids": ["a", "b", "c"], "axes": list(axes), "require_panel_labels": False})

# ====================================================================== confusion (backup)
cm_svm = np.array(svm561["linear"]["cm"], float)
cm_cnn = np.sum([r["eval"]["0"]["cm"] for r in G["CNN", "BGT", "rot30"]], axis=0).astype(float)
SHORT = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"wspace": 0.08})
src["confusion"] = {}
for k, (ax, (title, cm)) in enumerate(zip(axes, [("SVM, 561 official features", cm_svm),
                                                ("1D-CNN + rotation aug (≤30°), 5 seeds pooled", cm_cnn)])):
    c = 100 * cm / cm.sum(1, keepdims=True)
    src["confusion"][title] = c.round(2).tolist()
    ax.imshow(c, cmap=cmap, vmin=0, vmax=100)
    for i in range(6):
        for j in range(6):
            if i == j or c[i, j] >= 2:
                ax.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=14,
                        color=on_cell(cmap(c[i, j] / 100)), fontweight="bold" if i != j else "normal")
    ax.add_patch(mpl.patches.Rectangle((2.5, 2.5), 2, 2, fill=False, ec="#C0392B", lw=2))
    ax.set_xticks(range(6), ["Walk", "Up", "Down", "Sit", "Stand", "Lie"])
    ax.set_yticks(range(6), SHORT if k == 0 else [""] * 6)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    panel_label(ax, "ab"[k])
    ax.text(0.08, 1.03, title, transform=ax.transAxes, fontsize=15, va="bottom", color=INK)
axes[0].set_ylabel("True activity", color=INK2)
fig.text(0.5, 0.0, "Predicted activity  (row-normalised %, cells below 2% left blank)", ha="center", fontsize=14,
         color=INK2)
save(fig, "confusion", {"panel_ids": ["a", "b"], "axes": list(axes)})

# ====================================================================== data slide: one real window
from har.data import load as load_uci  # noqa: E402

D = load_uci()
w_idx = int(np.flatnonzero(D["ytr"] == 0)[40])  # a walking window from the training set
W = D["Xtr"][w_idx]  # [128, 9]: body acc 0:3, gyro 3:6, total acc 6:9
LANES = [("Body acc.", "body", slice(0, 3)), ("Total acc.", "total", slice(6, 9)), ("Angular vel.", "gyro", slice(3, 6))]
t = np.arange(128) / 50.0
fig, ax = plt.subplots(figsize=(3.7, 2.9))
y0, ticks, src["data_window"] = 0.0, [], {"subject": int(D["str"][w_idx]), "class": "Walking", "channels": {}}
for g, (name, key, sl) in enumerate(LANES):
    for a, axis in enumerate("xyz"):
        x = W[:, sl][:, a]
        z = (x - x.mean()) / (x.std() + 1e-9)
        yc = y0 + a * 1.0
        ax.axhline(yc, color=RULE, lw=0.8, zorder=0)
        ax.plot(t, yc - 0.32 * z, color=SIG[key], lw=1.6)
        ticks.append((yc, axis))
        src["data_window"]["channels"][f"{name} {axis}"] = x.round(5).tolist()
    ax.text(-0.43, y0 + 1.0, name, ha="right", va="center", fontsize=14, color=INK, transform=ax.transData)
    y0 += 3.0 + 0.55
ax.set_yticks([y for y, _ in ticks], [a for _, a in ticks])
ax.set_ylim(y0 - 0.55 + 0.05 - 0.4, -0.6)
ax.set_xlim(0, 2.56)
ax.set_xticks([0, 1.28, 2.56], ["0 s", "1.28 s", "2.56 s"])
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
style(ax)
save(fig, "data_window", None)

# ====================================================================== data slide: windows per class
y_all = np.concatenate([D["ytr"], D["yte"]])
counts = np.bincount(y_all, minlength=6)
src["data_classes"] = dict(zip(CLASSES, counts.tolist()))
NAMES = ["Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Lying"]
fig, ax = plt.subplots(figsize=(3.3, 2.9))
yp = [0, 1, 2, 3.9, 4.9, 5.9]
for k, (y, n) in enumerate(zip(yp, counts)):
    ax.barh(y, n, height=0.62, color="#3D4654" if k < 3 else "#9AA0A6")
    ax.text(n + 40, y, f"{n:,}", va="center", ha="left", fontsize=14, color=INK)
ax.text(0, -0.95, "Dynamic", fontsize=14, color=INK2, fontweight="bold", va="center")
ax.text(0, 2.95, "Static", fontsize=14, color=INK2, fontweight="bold", va="center")
ax.set_yticks(yp, NAMES)
ax.set_ylim(6.4, -1.4)
ax.set_xlim(0, 2450)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="y", length=0)
style(ax)
save(fig, "data_classes", None)

json.dump(src, open(OUT / "source_data.json", "w"), indent=1)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
