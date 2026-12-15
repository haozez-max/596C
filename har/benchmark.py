"""CPU timings on single preprocessed sensor windows. Never time synthetic weights."""

import platform
import time

import numpy as np
import torch
from sklearn import __version__ as sklearn_version

from .features import extract
from .transforms import derive


def benchmark(model, x, spec, n=300):
    """Time independent stages and the actual composed call, after warm-up."""

    def measure(fn):
        times = []
        for i in range(n + 20):
            sample = x[i % len(x) : i % len(x) + 1]
            start = time.perf_counter_ns()
            fn(sample)
            if i >= 20:
                times.append((time.perf_counter_ns() - start) / 1e6)
        return dict(zip(("median_ms", "p95_ms"), map(float, np.percentile(times, [50, 95]))))

    result = dict(
        samples=n,
        machine=platform.machine(),
        system=platform.system(),
        torch=str(torch.__version__),
        sklearn=sklearn_version,
    )
    if spec == "561":
        result["classifier_only"] = measure(model.predict)
        return result
    if hasattr(model, "named_steps"):

        def prepare(a):
            return extract(a, spec)

        classify = model.predict  # includes the fitted scaler
    else:
        from copy import deepcopy

        net = deepcopy(model.model).cpu().eval()
        mu, sd = model.mu.cpu(), model.sd.cpu()

        def prepare(a):
            return (derive(torch.from_numpy(a), spec) - mu) / sd

        def classify(a):
            return net(a).argmax(-1).numpy()

    with torch.inference_mode():
        result["preprocess"] = measure(prepare)
        prepared = prepare(x[:1])
        result["classify"] = measure(lambda _: classify(prepared))
        result["total"] = measure(lambda a: classify(prepare(a)))
    return result
