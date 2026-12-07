import torch, torchvision
import time, numpy as np
import onnxruntime as ort, json, platform

model = torchvision.models.resnet18(weights="DEFAULT").eval()
BATCH = 8
x = torch.randn(BATCH, 3, 224, 224) # batch of BATCH random images

with torch.inference_mode():
    out = model(x)
print(out.shape) # torch.Size([BATCH, 1000]) -> 1000 classes

torch.onnx.export(model, x, "resnet18.onnx", input_names=["in"], output_names=["out"])
print("exported")


def bench(fn, warmup=10, runs=50):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        times.append(time.perf_counter() - s)
    t = np.array(times) * 1000 #ms

    return {"mean_ms": float(t.mean()),
            "p50_ms": float(np.percentile(t, 50)),
            "p95_ms": float(np.percentile(t, 95)),
            "img_per_s": float(BATCH * 1000 / t.mean())}

def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()

results = {"cpu": cpu_name(), "batch": BATCH, "torch": {}, "onnx": {}}
xn = x.numpy()

for n in [1, 2, 4, 8, 16]:
    torch.set_num_threads(n)
    with torch.inference_mode():
        results["torch"][n] = bench(lambda: model(x))

    so = ort.SessionOptions()
    so.intra_op_num_threads = n
    sess = ort.InferenceSession("resnet18.onnx", so)
    results["onnx"][n] = bench(lambda: sess.run(None, {"in": xn}))

    print(f"{n} threads | torch {results['torch'][n]['mean_ms']:.1f} ms"
          f" | onnx {results['onnx'][n]['mean_ms']:.1f} ms")

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)