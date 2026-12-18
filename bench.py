import os
import sys
import json
import time

import numpy as np
import psutil

from runtime import load_variant, preprocess, get_param_count, MODEL_DIR


def get_peak_memory():
    if os.path.exists("/sys/fs/cgroup/memory.peak"):
        with open("/sys/fs/cgroup/memory.peak") as f:
            return int(f.read().strip()) / (1024 * 1024)
    if os.path.exists("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        with open("/sys/fs/cgroup/memory/memory.max_usage_in_bytes") as f:
            return int(f.read().strip()) / (1024 * 1024)
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / (1024 * 1024)
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--variant":
        print("usage: python bench.py --variant V5")
        return
    variant = sys.argv[2]

    try:
        psutil.Process().cpu_affinity([0])
    except Exception:
        pass

    test_x = np.load(MODEL_DIR + "/data/test_x.npy", mmap_mode="r")
    test_y = np.load(MODEL_DIR + "/data/test_y.npy")
    teacher_preds = np.load(MODEL_DIR + "/data/teacher_test_pred.npy")

    model = load_variant(variant)

    preds = []
    for i in range(len(test_x)):
        x = preprocess(test_x[i])
        p = model.proba(x)
        preds.append(int(np.argmax(p)))
    preds = np.array(preds)
    acc = float((preds == test_y).mean())
    fid = float((preds == teacher_preds).mean())

    tree_share = None
    if variant.startswith("C1_"):
        tree_share = model.tree_count / model.total

    inputs = []
    for i in range(1000):
        inputs.append(preprocess(test_x[i]))

    for i in range(100):
        model.proba(inputs[i])

    times = []
    for x in inputs:
        start = time.perf_counter()
        model.proba(x)
        end = time.perf_counter()
        times.append((end - start) * 1000)

    size = 0
    for f in model.files:
        size += os.path.getsize(f)

    result = {
        "variant": variant,
        "acc": acc,
        "fidelity": fid,
        "params": get_param_count(variant),
        "size_mb": size / 1e6,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_mem_mb": get_peak_memory(),
    }
    if tree_share is not None:
        result["tree_share"] = tree_share

    print(json.dumps(result, indent=2))
    os.makedirs(MODEL_DIR + "/bench", exist_ok=True)
    with open(MODEL_DIR + "/bench/" + variant + ".json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
