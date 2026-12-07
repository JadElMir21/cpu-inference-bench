import torch, torchvision
import onnxruntime as ort, json, platform
from timing import bench

model = torchvision.models.resnet18(weights="DEFAULT").eval()
BATCH = 8
x = torch.randn(BATCH, 3, 224, 224) # batch of BATCH random images

with torch.inference_mode():
    out = model(x)
print(out.shape) # torch.Size([BATCH, 1000]) -> 1000 classes

torch.onnx.export(model, x, "resnet18.onnx", input_names=["in"], output_names=["out"])
print("exported")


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
        results["torch"][n] = bench(lambda: model(x), batch=BATCH)

    so = ort.SessionOptions()
    so.intra_op_num_threads = n
    sess = ort.InferenceSession("resnet18.onnx", so)
    results["onnx"][n] = bench(lambda: sess.run(None, {"in": xn}), batch=BATCH)

    print(f"{n} threads | torch {results['torch'][n]['mean_ms']:.1f} ms"
          f" | onnx {results['onnx'][n]['mean_ms']:.1f} ms")

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)