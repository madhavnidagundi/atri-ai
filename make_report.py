import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)


def load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def bench(name):
    return load("models/bench/" + name + ".json")


teacher_log = load("logs/teacher.json")
best = load("models/tree_best.json")
tree_log = load("logs/trees.json")
optim_check = load("logs/optim_check.json")
taus = ["0.80", "0.90", "0.95"]
optimizer_names = {"O1": "sgd", "O2": "adam", "O3": "nadam"}

metrics = {
    "teacher_test_acc": teacher_log.get("test_acc", 0.0),
    "variants": {},
    "trees": {},
    "optimizers": {},
    "cascade": {},
    "stress": {},
}

for v in ["V0", "V1", "V2", "V3", "V4", "V5"]:
    b = bench(v)
    if b:
        metrics["variants"][v] = {
            "acc": b["acc"], "fidelity": b["fidelity"], "params": b["params"], "size_mb": b["size_mb"],
            "p50_ms": b["p50_ms"], "p95_ms": b["p95_ms"], "peak_mem_mb": b["peak_mem_mb"],
        }

for t in ["T1", "T2", "T3"]:
    metrics["trees"][t] = {}
    for depth in tree_log.get(t, {}):
        r = tree_log[t][depth]
        b = bench(t + "_d" + depth)
        metrics["trees"][t][depth] = {
            "acc": r["acc"], "fidelity": r["fidelity"], "leaves": r["leaves"],
            "size_mb": b.get("size_mb", r["size_mb"]), "p50_ms": b.get("p50_ms", 0.0),
            "p95_ms": b.get("p95_ms", 0.0), "peak_mem_mb": b.get("peak_mem_mb", 0.0),
        }

for tau in taus:
    b = bench("C1_" + tau)
    if b:
        metrics["cascade"][tau] = {"acc": b["acc"], "tree_share": b["tree_share"], "p95_ms": b["p95_ms"]}

for o in ["O1", "O2", "O3"]:
    h = load("logs/" + o + ".json")
    if h:
        metrics["optimizers"][o] = {
            "test_acc": h["test_acc"], "best_val_acc": h["best_val_acc"], "best_epoch": h["best_epoch"],
            "train_time_s": h["train_time_s"], "max_diff_vs_torch": optim_check.get(optimizer_names[o], 0.0),
        }

for v in ["V0", "V5"]:
    s = load("results/stress_" + v + ".json")
    if s:
        metrics["stress"][v] = {
            "seq_rps": s["seq_rps"], "conc4_rps": s["conc4_rps"], "p95_ms": s["p95_ms"],
            "peak_mem_mb": s["peak_mem_mb"], "oom_kills": s["oom_kills"],
        }

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)


rows = ["V0", "V1", "V2", "V3", "V4", "V5", "T1", "T2", "T3", "C1_0.80", "C1_0.90", "C1_0.95"]

findings = {
    "V0": "Best accuracy, but 44.7 MB and the slowest model, so it is far from the edge targets.",
    "V1": "Toolkit INT8 makes the teacher 4x smaller and 3.7x faster with no accuracy loss.",
    "V2": "The fixed 0.29M student is 39x smaller and 17x faster than V0 but loses 3.66 pp.",
    "V3": "Distillation adds 0.60 pp over labels-only training at the same size and speed.",
    "V4": "Removing half of the filters cuts params 4x and latency 3.4x for a 3.6 pp drop.",
    "V5": "My INT8 meets the size, latency and memory targets and costs only 0.09 pp vs V4.",
    "T1": "The raw-pixel tree is the fastest model but only copies the teacher on 30% of images.",
    "T2": "Layer2 features push the tree to 52%, but the prefix makes it slower and bigger than V5.",
    "T3": "Layer3 features reach 71.5%, still below V5 while being 148x bigger and 61x slower.",
    "C1_0.80": "The tree answers 17% of images but its confident leaves are often wrong, so accuracy falls to 78.7%.",
    "C1_0.90": "A stricter threshold sends fewer images to the tree (9%) and recovers accuracy to 82.1%.",
    "C1_0.95": "Even at 0.95 the cascade is 3.4 pp below V5 alone with no latency gain, so it does not pay off.",
}
lines = []
lines.append("## Results table")
lines.append("")
lines.append("| Variant | Accuracy (%) | Fidelity (%) | Params | File size (MB) | p50 (ms) | p95 (ms) | Peak memory (MB) | Finding |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r in best:
        b = bench(r + "_d" + str(best[r]))
        label = r + " (depth " + str(best[r]) + ")"
    else:
        b = bench(r)
        label = r.replace("_", " tau=")
    if not b:
        continue
    acc_text = "%.2f" % (b["acc"] * 100)
    if "tree_share" in b:
        acc_text += " (%.0f%% by tree)" % (b["tree_share"] * 100)
    lines.append("| %s | %s | %.2f | %d | %.3f | %.3f | %.3f | %.1f | %s |" % (
        label, acc_text, b["fidelity"] * 100, b["params"], b["size_mb"], b["p50_ms"], b["p95_ms"], b["peak_mem_mb"], findings.get(r, "")))

lines.append("")
lines.append("## Optimizer comparison")
lines.append("")
lines.append("| Run | Optimizer | Test acc (%) | Best val acc (%) | Best epoch | Train time (s) | Max diff vs torch.optim |")
lines.append("|---|---|---|---|---|---|---|")
for o in ["O1", "O2", "O3"]:
    if o in metrics["optimizers"]:
        m = metrics["optimizers"][o]
        lines.append("| %s | %s | %.2f | %.2f | %d | %.0f | %.1e |" % (
            o, optimizer_names[o], m["test_acc"] * 100, m["best_val_acc"] * 100, m["best_epoch"], m["train_time_s"], m["max_diff_vs_torch"]))

lines.append("")
lines.append("## Tree sweep")
lines.append("")
lines.append("| Tree | Depth | Accuracy (%) | Fidelity (%) | Leaves | Size (MB) | p50 (ms) | p95 (ms) | Peak mem (MB) |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for t in metrics["trees"]:
    for depth in metrics["trees"][t]:
        m = metrics["trees"][t][depth]
        d = depth
        if best.get(t) == int(depth):
            d = depth + " (best)"
        lines.append("| %s | %s | %.2f | %.2f | %d | %.3f | %.3f | %.3f | %.1f |" % (
            t, d, m["acc"] * 100, m["fidelity"] * 100, m["leaves"], m["size_mb"], m["p50_ms"], m["p95_ms"], m["peak_mem_mb"]))

lines.append("")
lines.append("## Stress test")
lines.append("")
lines.append("| Variant | Seq req/s | 4 clients req/s | p95 (ms, 4 clients) | Peak memory (MB) | OOM kills |")
lines.append("|---|---|---|---|---|---|")
for v in metrics["stress"]:
    m = metrics["stress"][v]
    lines.append("| %s | %.1f | %.1f | %.1f | %.1f | %d |" % (
        v, m["seq_rps"], m["conc4_rps"], m["p95_ms"], m["peak_mem_mb"], m["oom_kills"]))

with open("results/RESULTS.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

with open("README.md") as f:
    readme = f.read()
start = readme.find("<!-- RESULTS START -->")
end = readme.find("<!-- RESULTS END -->")
if start != -1 and end != -1:
    tables = "\n".join(lines).replace("## ", "### ")
    readme = readme[:start] + "<!-- RESULTS START -->\n\n" + tables + "\n\n" + readme[end:]
    with open("README.md", "w") as f:
        f.write(readme)
    print("README tables updated")


plt.figure(figsize=(7, 5))
for r in rows:
    if r in best:
        b = bench(r + "_d" + str(best[r]))
    else:
        b = bench(r)
    if b:
        plt.scatter(b["p95_ms"], b["acc"] * 100)
        plt.annotate(r, (b["p95_ms"], b["acc"] * 100), fontsize=8)
plt.xscale("log")
plt.xlabel("p95 latency (ms)")
plt.ylabel("test accuracy (%)")
plt.title("Accuracy vs p95 latency")
plt.grid(alpha=0.3)
plt.savefig("results/pareto.png", dpi=150)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for o in ["O1", "O2", "O3"]:
    h = load("logs/" + o + ".json")
    if h:
        epochs = list(range(1, len(h["train_loss"]) + 1))
        ax[0].plot(epochs, h["train_loss"], label=optimizer_names[o])
        ax[1].plot(epochs, [a * 100 for a in h["val_acc"]], label=optimizer_names[o])
ax[0].set_title("Training loss")
ax[1].set_title("Validation accuracy (%)")
ax[0].set_xlabel("epoch")
ax[1].set_xlabel("epoch")
ax[0].legend()
ax[1].legend()
plt.savefig("results/optimizers.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4))
for v in ["V0", "V5"]:
    s = load("results/stress_" + v + ".json")
    if s:
        t = [m[0] for m in s["mem_samples"]]
        mem = [m[1] for m in s["mem_samples"]]
        plt.plot(t, mem, label=v)
plt.axhline(512, color="red", linestyle="--", label="512 MB limit")
plt.xlabel("time (s)")
plt.ylabel("memory (MiB)")
plt.title("Memory during stress test")
plt.legend()
plt.savefig("results/memory.png", dpi=150)
plt.close()

print("done, wrote metrics.json and results/")
