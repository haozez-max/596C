"""Summarise results/*.jsonl into tables (results/summary.md) and slide figures (figures/*.png)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from har.data import CLASSES

R, FIG = Path("results"), Path("figures")
FIG.mkdir(exist_ok=True)

# ---- style: one color per model across every figure (validated categorical slots 1-5)
MODELS = ["SVM", "MLP", "CNN", "LSTM", "GRU"]
LABEL = {"SVM": "SVM (simple feats)", "MLP": "MLP", "CNN": "1D-CNN", "LSTM": "LSTM", "GRU": "GRU"}
COLOR = {"SVM": "#257de0", "MLP": "#f47230", "CNN": "#00b894", "LSTM": "#f2a600", "GRU": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
INPUT_LABEL = {"B": "Body acc", "G": "Gyro", "T": "Total acc", "BG": "Body acc + Gyro", "BT": "Body + Total acc",
               "GT": "Gyro + Total acc", "BGT": "All 9 channels", "INV": "Orientation-invariant (4 ch)"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def ms(vals, pct=True):
    v = np.array(vals) * (100 if pct else 1)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def fmt(vals):
    m, s = ms(vals)
    return f"{m:.1f} ± {s:.1f}" if s else f"{m:.1f}"


rows = read(R / "uci_dl.jsonl") + read(R / "uci_svm.jsonl")
G = group(rows, "model", "input", "aug")
svm561 = json.load(open(R / "svm561.json"))
md = []

# ============================================================== 1. main comparison (all 9 channels)
md += ["## 1. UCI HAR main comparison (all 9 channels, clean test set, 9 unseen subjects)", "",
       "| Model | Accuracy (%) | Macro-F1 (%) | Params | Train time (s) | Runs |", "|---|---|---|---|---|---|"]
for k in ["linear", "rbf"]:
    r = svm561[k]
    md.append(f"| SVM, official 561 features ({k}) | {100 * r['acc']:.1f} | {100 * r['f1']:.1f} | – | "
              f"{r['train_time']:.1f} | 1 |")
main = {}
for m in MODELS:
    rs = G.get((m, "BGT", "none"), [])
    if not rs:
        continue
    acc, f1 = [r["eval"]["0"]["acc"] for r in rs], [r["eval"]["0"]["f1"] for r in rs]
    main[m] = (acc, f1)
    params = rs[0].get("params", rs[0].get("n_features", "–"))
    params = f"{params:,}" if m != "SVM" else f"{rs[0]['n_features']} features"
    md.append(f"| {LABEL[m]} | {fmt(acc)} | {fmt(f1)} | {params} | {np.mean([r['train_time'] for r in rs]):.1f} | {len(rs)} |")
md.append("")

if main:
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ref = 100 * svm561["linear"]["f1"]
    pts = [(m, ms(main[m][1]), "o") for m in MODELS if m in main]
    rs = G.get(("CNN", "BGT", "rot30"), [])
    if rs:
        pts.append(("CNN_rot30", ms([r["eval"]["0"]["f1"] for r in rs]), "D"))
    ax.axvline(ref, color=INK2, ls=(0, (6, 4)), lw=1.5, zorder=2)
    for i, (m, (mu, sd), mk) in enumerate(pts):
        ax.errorbar(mu, i, xerr=sd, fmt=mk, ms=9 if mk == "o" else 8, color=COLOR[m.split("_")[0]], ecolor=INK2,
                    elinewidth=1.5, capsize=4, mec="white", mew=2, zorder=3)
        x = mu + max(sd, 0.3) + 0.4
        if mu < ref and ref - x < 1.2:  # keep the label clear of the reference line
            x = ref + 0.35
        ax.text(x, i, f"{mu:.1f}", va="center", color=INK, fontsize=11)
    ax.text(ref - 0.25, len(pts) - 0.45, f"SVM, 561 official features: {ref:.1f}", ha="right", va="bottom",
            color=INK2, fontsize=10)
    ax.set_yticks(range(len(pts)), [LABEL.get(m, "1D-CNN + rotation aug (≤30°)") for m, _, _ in pts])
    ax.set_ylim(-0.6, len(pts) - 0.1)
    ax.invert_yaxis()
    ax.set_xlim(80, 100)
    ax.set_xlabel("Macro-F1 on unseen test subjects (%), mean ± SD over 5 seeds")
    ax.grid(axis="y", visible=False)
    ax.set_title("Deep models reach the hand-crafted SVM only with rotation augmentation", loc="left")
    fig.savefig(FIG / "fig1_main.png")
    plt.close(fig)

# ============================================================== 2. confusion matrices
def norm_cm(cms):
    cm = np.sum(cms, axis=0).astype(float)
    return cm / cm.sum(1, keepdims=True)


cm_sets = [("SVM, 561 official features", np.array(svm561["linear"]["cm"]))]
for m in ["CNN", "SVM"]:
    rs = G.get((m, "BGT", "none"), [])
    if rs:
        cm_sets.append(({"CNN": "1D-CNN, all 9 channels", "SVM": "SVM, simple features"}[m], np.sum([r["eval"]["0"]["cm"] for r in rs], axis=0)))
if len(cm_sets) > 1:
    fig, axes = plt.subplots(1, len(cm_sets), figsize=(4.6 * len(cm_sets), 4.4))
    for ax, (title, cm) in zip(axes, cm_sets):
        c = cm / cm.sum(1, keepdims=True)
        ax.imshow(c, cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if c[i, j] >= 0.005:
                    ax.text(j, i, f"{100 * c[i, j]:.0f}", ha="center", va="center", fontsize=10,
                            color="white" if c[i, j] > 0.55 else INK)
        ax.set_xticks(range(6), CLASSES, rotation=40, ha="right")
        ax.set_yticks(range(6), CLASSES if ax is axes[0] else [""] * 6)
        ax.grid(False)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    fig.suptitle("Remaining errors are Sitting ↔ Standing (row-normalised %)", x=0.02, ha="left",
                 fontweight="bold", color=INK)
    fig.savefig(FIG / "fig2_confusion.png")
    plt.close(fig)
    md += ["## 2. Sitting/Standing confusion (row-normalised, %)", ""]
    for title, cm in cm_sets:
        c = cm / cm.sum(1, keepdims=True)
        md.append(f"- {title}: Sitting→Standing {100 * c[3, 4]:.1f}%, Standing→Sitting {100 * c[4, 3]:.1f}%, "
                  f"all other off-diagonal mass {100 * (c.sum() - np.trace(c) - c[3, 4] - c[4, 3]) / 6:.1f}% per class")
    md.append("")

# ============================================================== 3. input ablation
inputs = ["B", "G", "T", "BG", "BT", "GT", "BGT", "INV"]
avail = [m for m in MODELS if any(G.get((m, s, "none")) for s in inputs)]
if avail:
    md += ["## 3. Input ablation: macro-F1 (%) on clean test set, mean ± SD over seeds", "",
           "| Input | " + " | ".join(LABEL[m] for m in avail) + " |", "|---" * (len(avail) + 1) + "|"]
    H = np.full((len(inputs), len(avail)), np.nan)
    for i, s in enumerate(inputs):
        cells = []
        for j, m in enumerate(avail):
            rs = G.get((m, s, "none"), [])
            if rs:
                f1 = [r["eval"]["0"]["f1"] for r in rs]
                H[i, j] = ms(f1)[0]
                cells.append(fmt(f1))
            else:
                cells.append("–")
        md.append(f"| {INPUT_LABEL[s]} | " + " | ".join(cells) + " |")
    md.append("")
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.imshow(H, cmap="Blues", vmin=40, vmax=100, aspect="auto")
    for i in range(len(inputs)):
        for j in range(len(avail)):
            if not np.isnan(H[i, j]):
                ax.text(j, i, f"{H[i, j]:.1f}", ha="center", va="center", fontsize=11,
                        color="white" if H[i, j] > 82 else INK)
    ax.set_xticks(range(len(avail)), [LABEL[m] for m in avail])
    ax.set_yticks(range(len(inputs)), [f"{INPUT_LABEL[s]}  ({'4' if s == 'INV' else 3 * len(s)} ch)"
                                       if s != "INV" else INPUT_LABEL[s] for s in inputs])
    ax.xaxis.tick_top()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Input ablation: macro-F1 (%) on unseen subjects", loc="left", pad=28)
    fig.savefig(FIG / "fig3_ablation.png")
    plt.close(fig)

# ============================================================== 4. rotation robustness
ANG = ["0", "15", "30", "45", "60", "90", "120", "150", "180"]
regimes = [("BGT", "none", "Standard training"), ("BGT", "rot30", "+ rotation aug (≤30°)"),
           ("BGT", "rotfull", "+ rotation aug (any angle)"), ("INV", "none", "Orientation-invariant input")]
have = [(s, a, t) for s, a, t in regimes if any(G.get((m, s, a)) for m in MODELS)]
if have:
    md += ["## 4. Orientation robustness: accuracy (%) when every test window is rotated by θ", "",
           "| Model | Training | " + " | ".join(f"{a}°" for a in ANG) + " | static @0° | dynamic @0° | static @90° | dynamic @90° |",
           "|---" * (len(ANG) + 6) + "|"]
    fig, axes = plt.subplots(1, len(have), figsize=(4.0 * len(have), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (s, a, title) in zip(axes, have):
        for m in MODELS:
            rs = G.get((m, s, a), [])
            if not rs:
                continue
            curve = np.array([[r["eval"][x]["acc"] for x in ANG] for r in rs]) * 100
            mu = curve.mean(0)
            ax.plot([int(x) for x in ANG], mu, color=COLOR[m], lw=2, marker="o", ms=4.5, mec="white", mew=1,
                    label=LABEL[m], solid_capstyle="round")
            st0 = ms([r["eval"]["0"]["acc_static"] for r in rs])[0]
            dy0 = ms([r["eval"]["0"]["acc_dynamic"] for r in rs])[0]
            st90 = ms([r["eval"]["90"]["acc_static"] for r in rs])[0]
            dy90 = ms([r["eval"]["90"]["acc_dynamic"] for r in rs])[0]
            md.append(f"| {LABEL[m]} | {title} | " + " | ".join(f"{v:.1f}" for v in mu) +
                      f" | {st0:.1f} | {dy0:.1f} | {st90:.1f} | {dy90:.1f} |")
        ax.axhline(100 / 6, color=INK2, ls=(0, (6, 4)), lw=1.5)
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xticks([0, 45, 90, 135, 180])
        ax.set_xlabel("Test-time rotation θ (degrees)")
        ax.set_ylim(0, 100)
    axes[-1].text(180, 100 / 6 + 2, "chance (1 in 6)", ha="right", color=INK2, fontsize=10)
    axes[0].set_ylabel("Accuracy on unseen subjects (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.14), fontsize=11)
    fig.suptitle("Rotating the phone breaks every model trained on raw axes", x=0.01, ha="left",
                 fontweight="bold", color=INK, y=1.02)
    fig.savefig(FIG / "fig4_rotation.png")
    plt.close(fig)
    md.append("")

    # static vs dynamic split at 0 and 90 deg for the 1D-CNN
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    labels, xs = [], np.arange(len(have))
    w = 0.18
    for k, (cls, ang, col, nm) in enumerate([("acc_dynamic", "0", "#257de0", "Dynamic, 0°"),
                                             ("acc_dynamic", "90", "#84b9f3", "Dynamic, 90°"),
                                             ("acc_static", "0", "#f47230", "Static, 0°"),
                                             ("acc_static", "90", "#f9b48a", "Static, 90°")]):
        vals = []
        for s, a, _ in have:
            rs = G.get(("CNN", s, a), [])
            vals.append(ms([r["eval"][ang][cls] for r in rs])[0] if rs else np.nan)
        b = ax.bar(xs + (k - 1.5) * (w + 0.02), vals, w, color=col, label=nm, zorder=3)
        for x, v in zip(xs + (k - 1.5) * (w + 0.02), vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xs, [t.replace(" (", "\n(").replace("Orientation-invariant input", "Orientation-\ninvariant input")
                       for _, _, t in have], fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("1D-CNN accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=10)
    ax.set_title("At 90°, the standard CNN loses even dynamic activities; invariant input keeps both", loc="left", fontsize=12)
    fig.savefig(FIG / "fig5_static_dynamic.png")
    plt.close(fig)

# ============================================================== 5. PAMAP2 placements
prow = read(R / "pamap2_dl.jsonl") + read(R / "pamap2_svm.jsonl")
if prow:
    PG = group(prow, "model", "input", "train_on")
    PL, TR = ["hand", "chest", "ankle"], ["hand", "chest", "ankle", "all"]
    md += ["## 5. PAMAP2 (8 subjects, 3 subject-grouped folds): accuracy (%) by train → test placement", ""]
    for spec in ["BGT", "INV"]:
        md += [f"### Input: {INPUT_LABEL[spec]}", "",
               "| Model | Trained on | " + " | ".join(f"test {p}" for p in PL) + " | mean off-placement |",
               "|---" * 6 + "|"]
        for m in MODELS:
            for t in TR:
                rs = PG.get((m, spec, t), [])
                if not rs:
                    continue
                accs = [ms([r["eval"][p]["acc"] for r in rs])[0] for p in PL]
                off = np.mean([a for p, a in zip(PL, accs) if p != t]) if t != "all" else np.nan
                md.append(f"| {LABEL[m]} | {t} | " + " | ".join(f"{a:.1f}" for a in accs) +
                          f" | {'' if np.isnan(off) else f'{off:.1f}'} |")
        md.append("")

    show = [m for m in ["SVM", "CNN", "GRU"] if PG.get((m, "BGT", "chest"))]
    if show:
        fig, axes = plt.subplots(2, len(show), figsize=(3.7 * len(show), 7.4), gridspec_kw={"hspace": 0.3})
        axes = np.array(axes).reshape(2, len(show))
        for r_i, spec in enumerate(["BGT", "INV"]):
            for c_i, m in enumerate(show):
                ax = axes[r_i, c_i]
                M = np.full((4, 3), np.nan)
                for i, t in enumerate(TR):
                    rs = PG.get((m, spec, t), [])
                    for j, p in enumerate(PL):
                        if rs:
                            M[i, j] = ms([r["eval"][p]["acc"] for r in rs])[0]
                ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
                for i in range(4):
                    for j in range(3):
                        if not np.isnan(M[i, j]):
                            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=11,
                                    color="white" if M[i, j] > 55 else INK,
                                    fontweight="bold" if (TR[i] == PL[j]) else "normal")
                ax.set_xticks(range(3), [p.capitalize() for p in PL] if r_i == 1 else [""] * 3)
                ax.set_yticks(range(4), [t.capitalize() if t != "all" else "All 3" for t in TR] if c_i == 0 else [""] * 4)
                ax.grid(False)
                ax.set_title(f"{LABEL[m]}\n{'all 9 ch' if spec == 'BGT' else 'invariant 4 ch'}", fontsize=11)
                if r_i == 1:
                    ax.set_xlabel("Tested on")
            axes[r_i, 0].set_ylabel("Trained on")
        fig.suptitle("PAMAP2: a model trained at one body location fails at the others (accuracy %)",
                     x=0.01, ha="left", fontweight="bold", color=INK)
        fig.savefig(FIG / "fig6_pamap2.png")
        plt.close(fig)

cv_dl, cv_svm = R / "cv_confirm.json", R / "cv_confirm_svm.json"
if cv_dl.exists() and cv_svm.exists():
    a, b = json.load(open(cv_dl)), json.load(open(cv_svm))
    md += ["## 6. Check without the test set: 3-fold subject CV on the 21 training subjects", "",
           "Legacy SD covers three folds for SVM and six fold/seed runs for CNN. It does not measure person-to-person spread.", "",
           "| Model | CV accuracy (%) | CV macro-F1 (%) |", "|---|---|---|"]
    for k, nm in [("SVM561_linear", "SVM, official 561 features"), ("SVMsimple_BGT", "SVM, simple features (all 9 ch)"),
                  ("SVMsimple_INV", "SVM, simple features (invariant 4 ch)")]:
        md.append(f"| {nm} | {100*b[k]['acc']:.1f} ± {100*b[k]['acc_sd']:.1f} | {100*b[k]['f1']:.1f} ± {100*b[k]['f1_sd']:.1f} |")
    for k, nm in [("BGT_none", "1D-CNN (all 9 ch)"), ("BGT_rot30", "1D-CNN + rotation aug ≤30°"), ("INV_none", "1D-CNN (invariant 4 ch)")]:
        md.append(f"| {nm} | {100*a[k]['acc']:.1f} ± {100*a[k]['acc_sd']:.1f} | {100*a[k]['f1']:.1f} ± {100*a[k]['f1_sd']:.1f} |")
    md.append("")

(R / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ============================================================== 6. inference cost
import torch
import torch.nn as nn
from har.models import build


def macs(model, c_in=9, L=128):
    """Multiply-accumulates per window, counted analytically with forward hooks."""
    total = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv1d):
            total[0] += out.shape[-1] * mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, nn.Linear):
            total[0] += mod.in_features * mod.out_features
        elif isinstance(mod, (nn.LSTM, nn.GRU)):
            gates = 4 if isinstance(mod, nn.LSTM) else 3
            steps = inp[0].shape[1]
            for layer in range(mod.num_layers):
                i = mod.input_size if layer == 0 else mod.hidden_size
                total[0] += steps * gates * (i + mod.hidden_size) * mod.hidden_size

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear, nn.LSTM, nn.GRU))]
    with torch.no_grad():
        model.eval()(torch.zeros(1, L, c_in))
    for h in hs:
        h.remove()
    return total[0]


if (R / "cost.json").exists():
    cost = json.load(open(R / "cost.json"))
    md += ["## 7. Inference cost per 2.56 s window (CPU, 1 thread, batch 1)", "",
           "| Model | Macro-F1 (%) | Stored parameters | MACs / window | CPU latency (ms) |", "|---|---|---|---|---|"]
    s561 = cost["SVM561_linear"]
    md.append(f"| SVM, 561 official features (linear) | {100 * svm561['linear']['f1']:.1f} | {s561['params']:,} | "
              f"{561 * 6:,} + feature extraction | {s561['cpu_ms_per_window_excl_features']:.2f} + feature extraction |")
    sv = cost["SVM"]
    md.append(f"| SVM, simple features (RBF) | {ms(main['SVM'][1])[0]:.1f} | {sv['stored_values']:,} "
              f"({sv['n_support_vectors']} support vectors × 225) | ≈{sv['stored_values']:,} + features | "
              f"{sv['cpu_ms_per_window']:.2f} (incl. features) |")
    for m in ["MLP", "CNN", "LSTM", "GRU"]:
        c = cost[m]
        md.append(f"| {LABEL[m]} | {ms(main[m][1])[0]:.1f} | {c['params']:,} | {macs(build(m, 9)):,} | "
                  f"{c['cpu_ms_per_window']:.2f} |")
    md.append("")
    (R / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-8:]))
