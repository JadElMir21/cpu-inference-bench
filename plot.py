import json, matplotlib.pyplot as plt
r = json.load(open("results.json"))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k in ["torch", "onnx"]:
    th = [int(t) for t in r[k]]
    ax[0].plot(th, [r[k][str(t)]["img_per_s"] for t in th], marker="o", label=k)
    base = r[k]["1"]["mean_ms"]
    ax[1].plot(th, [base / r[k][str(t)]["mean_ms"] for t in th], marker="o", label=k)
ax[1].plot(th, th, "--", color="gray", label="ideal")
ax[0].set(xlabel="threads", ylabel="images/s", title="Throughput")
ax[1].set(xlabel="threads", ylabel="speedup vs 1 thread", title="Scaling")
for a in ax: a.legend(); a.grid()
fig.suptitle(f"ResNet-18, batch {r.get('batch', 1)} — {r['cpu']}")
plt.tight_layout(); plt.savefig("results.png", dpi=120)