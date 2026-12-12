"""Hyper-parameter sanity check on held-out *training* subjects (test set untouched)."""
import json, sys, torch
sys.path.insert(0, ".")
from har.data import load, val_split
from har.train import train_dl
torch.backends.cudnn.benchmark = True
D = load(); tr, va = val_split(D["str"])
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 60
out = {}
for name in ["MLP", "CNN", "LSTM", "GRU"]:
    print(f"== {name}", flush=True)
    _, info = train_dl(name, D["Xtr"][tr], D["ytr"][tr], epochs=epochs, log_every=5,
                       X_val=D["Xtr"][va], y_val=D["ytr"][va])
    print(f"   params {info['params']}  time {info['train_time']:.1f}s", flush=True)
    out[name] = info
json.dump(out, open("results/sanity_val.json", "w"), indent=1)
