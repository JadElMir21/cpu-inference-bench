import time
import numpy as np

def bench(fn, warmup=10, runs=50, batch=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        times.append(time.perf_counter() - s)
    t = np.array(times) * 1000
    return {"mean_ms": float(t.mean()),
            "p50_ms": float(np.percentile(t, 50)),
            "p95_ms": float(np.percentile(t, 95)),
            "img_per_s": float(batch * 1000 / t.mean())}