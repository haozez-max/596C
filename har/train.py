"""Training / evaluation for the deep models and the SVM baselines."""
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from . import features as feat
from .data import DYNAMIC, STATIC
from .models import build, n_params
from .transforms import augment_np, derive, n_channels, random_rotations, rotate

AUG_DEG = {"none": None, "rot30": 30.0, "rotfull": 180.0}


def metrics(y, p):
    cm = confusion_matrix(y, p, labels=range(6))
    st, dy = np.isin(y, STATIC), np.isin(y, DYNAMIC)
    return {
        "acc": float(accuracy_score(y, p)),
        "f1": float(f1_score(y, p, average="macro")),
        "f1_per_class": f1_score(y, p, average=None, labels=range(6)).tolist(),
        "acc_static": float((p[st] == y[st]).mean()),
        "acc_dynamic": float((p[dy] == y[dy]).mean()),
        "cm": cm.tolist(),
    }


# ----------------------------------------------------------------------------- deep models
class Trained:
    def __init__(self, model, spec, mu, sd, device):
        self.model, self.spec, self.mu, self.sd, self.device = model, spec, mu, sd, device

    @torch.no_grad()
    def predict(self, X, bs=1024):
        self.model.eval()
        out = []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(self.device)
            inp = (derive(xb, self.spec) - self.mu) / self.sd
            out.append(self.model(inp).argmax(-1).cpu())
        return torch.cat(out).numpy()


def train_dl(name, Xtr, ytr, spec="BGT", aug="none", seed=0, epochs=40, bs=64, lr=1e-3, wd=1e-4,
             device="cuda", log_every=0, X_val=None, y_val=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    max_deg = AUG_DEG[aug]

    # per-channel normalisation statistics, computed on (augmented) training inputs
    Xn = augment_np(Xtr, max_deg, seed) if max_deg else Xtr
    with torch.no_grad():
        d = derive(torch.from_numpy(Xn), spec)
        mu = d.mean((0, 1)).to(device)
        sd = d.std((0, 1)).clamp_min(1e-6).to(device)

    X = torch.from_numpy(Xtr).to(device)
    y = torch.from_numpy(ytr).to(device)
    model = build(name, n_channels(spec), length=Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(X) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device, generator=gen)
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb = X[idx]
            if max_deg:
                xb = rotate(xb, random_rotations(len(xb), max_deg=max_deg, generator=gen, device=device))
            inp = (derive(xb, spec) - mu) / sd
            loss = loss_fn(model(inp), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if log_every and ((ep + 1) % log_every == 0 or ep == epochs - 1):
            msg = f"  ep {ep + 1:3d} loss {tot / len(X):.4f}"
            if X_val is not None:
                tr = Trained(model, spec, mu, sd, device)
                m = metrics(y_val, tr.predict(X_val))
                history.append({"epoch": ep + 1, "loss": tot / len(X), "val_acc": m["acc"], "val_f1": m["f1"]})
                msg += f"  val acc {m['acc']:.4f} f1 {m['f1']:.4f}"
            print(msg, flush=True)
    train_time = time.time() - t0
    return Trained(model, spec, mu, sd, device), {"params": n_params(model), "train_time": train_time,
                                                  "history": history}


# ----------------------------------------------------------------------------- SVMs
def _fit_svm(Ftr, ytr, Fva, yva, Fall, yall, grid, kernel="rbf"):
    """Pick C on the validation subjects, then refit on all training subjects."""
    scores = {}
    for C in grid:
        clf = _svm(kernel, C).fit(Ftr, ytr)
        scores[C] = f1_score(yva, clf.predict(Fva), average="macro")
    best = max(scores, key=scores.get)
    t0 = time.time()
    clf = _svm(kernel, best).fit(Fall, yall)
    return clf, {"C": best, "val_f1_by_C": {str(k): float(v) for k, v in scores.items()},
                 "train_time": time.time() - t0}


def _svm(kernel, C):
    if kernel == "linear":
        return make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=20000))
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale"))


def svm_561(D, tr_mask, va_mask):
    """Reference: the official 561 hand-crafted UCI features."""
    out = {}
    for kernel, grid in [("linear", [0.01, 0.1, 1.0]), ("rbf", [1, 10, 100])]:
        clf, info = _fit_svm(D["Ftr"][tr_mask], D["ytr"][tr_mask], D["Ftr"][va_mask], D["ytr"][va_mask],
                             D["Ftr"], D["ytr"], grid, kernel)
        info.update(metrics(D["yte"], clf.predict(D["Fte"])))
        out[kernel] = info
    return out


def svm_simple(D, tr_mask, va_mask, spec="BGT", aug="none", n_aug_copies=2, seed=0):
    """Simple features + RBF SVM. Returns the fitted classifier and info."""
    max_deg = AUG_DEG[aug]
    Xall, yall = D["Xtr"], D["ytr"]

    def expand(X, y, s):
        if not max_deg:
            return X, y
        Xs = [X] + [augment_np(X, max_deg, s + k) for k in range(n_aug_copies)]
        return np.concatenate(Xs), np.concatenate([y] * (1 + n_aug_copies))

    Xtr, ytr = expand(Xall[tr_mask], yall[tr_mask], seed)
    Xa, ya = expand(Xall, yall, seed + 100)
    Ftr, Fva, Fa = feat.extract(Xtr, spec), feat.extract(Xall[va_mask], spec), feat.extract(Xa, spec)
    clf, info = _fit_svm(Ftr, ytr, Fva, yall[va_mask], Fa, ya, [1, 10, 100])
    info["n_features"] = int(Fa.shape[1])
    return clf, info
