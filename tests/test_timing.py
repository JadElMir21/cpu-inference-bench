from timing import bench

def test_bench_returns_all_stats():
    r = bench(lambda: sum(range(1000)), warmup=2, runs=5)
    assert {"mean_ms", "p50_ms", "p95_ms", "img_per_s"} <= set(r)

def test_bench_values_are_consistent():
    r = bench(lambda: sum(range(1000)), warmup=2, runs=20, batch=8)
    assert r["mean_ms"] > 0
    assert r["p50_ms"] <= r["p95_ms"]
    assert abs(r["img_per_s"] - 8 * 1000 / r["mean_ms"]) < 1e-6