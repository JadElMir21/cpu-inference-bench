# CPU inference benchmark: PyTorch vs ONNX Runtime

Measures how fast ResNet-18 runs on the CPU with PyTorch and with ONNX Runtime, and how each one scales with the number of threads.

## Setup

- **Model:** torchvision ResNet-18 (pretrained weights), exported to ONNX
- **Input:** random tensor, batch of 8 images at 3×224×224
- **Method:** 10 warm-up runs, then 50 timed runs per configuration; the table reports the mean
- **Machine:** AMD Ryzen 7 5800H (8 cores, 16 threads), Linux under WSL2

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision onnx onnxscript onnxruntime matplotlib numpy
python bench.py   # writes results.json (and resnet18.onnx)
python plot.py    # writes results.png
```

## Results

| threads | torch ms/batch | torch img/s | onnx ms/batch | onnx img/s |
|---|---|---|---|---|
| 1 | 357.7 | 22 | 249.6 | 32 |
| 2 | 228.3 | 35 | 136.3 | 59 |
| 4 | 150.0 | 53 | 92.9 | 86 |
| 8 | 130.8 | 61 | 77.7 | 103 |
| 16 | 150.1 | 53 | 63.8 | 125 |

![Throughput and scaling](results.png)

## Findings

- **ONNX Runtime is faster at every thread count:** about 1.4× at 1 thread and about 1.7× at 8 threads.
- **Neither scales close to linearly.** At 8 threads PyTorch is about 2.7× faster than at 1 thread, and ONNX Runtime about 3.2×. For a small model at batch 8 on a laptop CPU, memory bandwidth limits speed more than core count does.
- **Going from 8 to 16 threads (into SMT/hyperthreads) hurts PyTorch and helps ONNX Runtime.** This happened in every run, but the size of the effect varies a lot (see below).

## Noise

The machine is a laptop running Linux under WSL2, so other processes, power management and CPU boost clocks all affect timings. To check the 8 → 16 thread result, I re-ran just those two configurations three more times:

| run | torch 8 → 16 threads | onnx 8 → 16 threads |
|---|---|---|
| original | −13% | +21% |
| re-run 1 | −16% | +23% |
| re-run 2 | −14% | +14% |
| re-run 3 | −37% | +10% |

The direction is consistent: PyTorch always got slower and ONNX Runtime always got faster. The size of the change is not. It ranges from −13% to −37% for PyTorch and from +10% to +23% for ONNX Runtime. The 8-thread timings themselves also moved by more than 10% between runs (PyTorch 129–145 ms, ONNX Runtime 78–85 ms). Treat the percentages in the tables as rough, and compare only differences much larger than about 10–15%.
