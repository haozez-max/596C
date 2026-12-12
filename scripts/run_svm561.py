import json, sys
sys.path.insert(0, ".")
from har.data import load, val_split
from har.train import svm_561
D = load(); tr, va = val_split(D["str"])
res = svm_561(D, tr, va)
for k, v in res.items():
    print(k, "C", v["C"], "val", v["val_f1_by_C"], "test acc %.4f f1 %.4f" % (v["acc"], v["f1"]), "train %.1fs" % v["train_time"])
json.dump(res, open("results/svm561.json", "w"), indent=1)
