# Edge deployment under a memory budget (CIFAR-10)

A ResNet-18 teacher is trained and then squeezed into a 512 MB / 1-CPU container: distillation,
L1 filter pruning, my own INT8 quantization, decision-tree mimics and a tree→CNN cascade.
Every number in this README comes from `bench.py` running inside the fixed container.

## Setup

Host (training + export), Python 3.11:

```bash
pip install -r requirements.txt
```

`scikit-learn` and `numpy` are pinned to the same versions as the container so the joblib trees
load the same way inside it. A GPU is strongly recommended for training (the teacher and KD runs).

## Reproduce everything

```bash
make all          # or: bash run_all.sh
```

That runs, in order:

| Step | Script | Output |
|---|---|---|
| optimizer check vs torch.optim | `optim.py` | `logs/optim_check.json` |
| teacher (ResNet-18) | `train_teacher.py` | `checkpoints/teacher.pt` |
| V2 (= O1), O2, O3, V3 | `train_student.py --run ...` | `checkpoints/*.pt`, `logs/*.json` |
| V4 pruning + KD fine-tune | `prune.py` | `checkpoints/V4.pt` |
| V0–V4 ONNX, V1 toolkit INT8, test data | `export.py` | `models/*.onnx`, `models/data/*.npy` |
| V5 my INT8 | `quantize.py` | `models/V5.onnx`, `logs/V5_check.json` |
| T1/T2/T3 trees, 4 depths each | `tree_mimic.py` | `models/T*_d*.joblib`, `models/T*_prefix.onnx` |
| benchmark every variant (fresh container each) | `bench.py` | `models/bench/*.json` |
| stress test V0, V5 | `stress.py` | `results/stress_*.json` |
| tables + plots + metrics.json | `make_report.py` | `metrics.json`, `results/` |
| tests | `pytest -q tests` | |

Benchmark one variant by hand:

```bash
docker build -t atri-edge:latest .
docker run --rm --memory=512m --memory-swap=512m --cpus=1 \
  -v $(pwd)/models:/models atri-edge:latest python bench.py --variant V5
```

Variant names: `V0`–`V5`, `T1_d8` … `T3_d20` (or `T1`/`T2`/`T3` for the best depth), `C1_0.80`, `C1_0.90`, `C1_0.95`.

Run the service:

```bash
docker run --rm -p 8000:8000 --memory=512m --memory-swap=512m --cpus=1 \
  -e VARIANT=V5 -v $(pwd)/models:/models atri-edge:latest
curl -X POST --data-binary @some_32x32.png -H "Content-Type: image/png" localhost:8000/predict
```

`/predict` takes the raw PNG bytes as the request body (no multipart, so the image does not
need `python-multipart`, which is not in the pinned package list).

## Running without Docker

The fixed spec wants every number from the 512 MB / 1 CPU container, and the `Dockerfile` for that
is in the repo. My own machine (Windows) did not have Docker, so the numbers in this README were
measured natively instead, as close to the container setup as I could get:

- every variant runs in a **fresh Python process** (like a fresh container per variant)
- the process is pinned to **1 CPU core** (`psutil cpu_affinity([0])`) and onnxruntime uses
  1 intra-op and 1 inter-op thread
- peak memory = the process's **peak working set** (psutil `peak_wset`), not cgroup `memory.peak`
- in the stress test the server runs as a normal process; if its memory goes over 512 MB the
  script kills it and counts that as an OOM kill

`bench.py` and `stress.py` use the cgroup / Docker path automatically when they run inside the
container, so a reviewer with Docker gets the official numbers with the commands above.

```powershell
.\run_bench_windows.ps1
```

## What is implemented by hand

- **Optimizers** (`optim.py`): SGD with momentum, Adam, NAdam with raw tensor ops, L2 weight decay
  the same way torch.optim applies it, NAdam with torch's momentum-decay schedule (ψ = 4e-3).
  The cosine schedule (`common.cosine_lr`) is my own and is updated every iteration.
- **KD loss** (`train_student.kd_loss`): α·T²·KL(p_t ‖ p_s) + (1−α)·CE with T = 4, α = 0.9.
- **Pruning** (`prune.py`): L1 norm per output filter, keep the top 50 % in every conv, copy the
  kept weights / BN stats / fc columns into a physically smaller `Student(16, 32, 64)`.
- **INT8** (`quantize.py`): BN folding, symmetric per-channel int8 weights in [−127, 127],
  asymmetric per-tensor uint8 activations (min-max on the 512 calibration images), int32 bias
  (scale = s_act · s_w), PyTorch fake-quant forward, and an ONNX graph written node by node with
  my own QuantizeLinear / DequantizeLinear. onnxruntime fuses every conv into `QLinearConv`.
- **Trees** (`tree_mimic.py`): query-set generation (my own numpy crop/flip), teacher labelling,
  teacher prefixes for T2/T3, fidelity. Best depth is chosen on **validation** accuracy, not test.
- **Cascade** (`runtime.Cascade`): T1 answers if `max(predict_proba) ≥ τ`, else V5.
- **Benchmark** (`bench.py`): accuracy + fidelity at batch 1 on all 10,000 test images, 100 warm-up +
  1,000 timed calls on test images 0–999 (only the model call is timed), peak memory from
  `/sys/fs/cgroup/memory.peak` (v2) or `memory.max_usage_in_bytes` (v1), file size of the deployed files.

Notes on choices:
- "Params" for trees = number of tree nodes; for T2/T3 it is prefix params + nodes; for V5 it is
  the number of int8 weights + int32 biases.
- The test set is stored as a uint8 `.npy` (30 MB) and read with `mmap`, so it costs little of
  the 512 MB budget; images are normalized one at a time.

## Results

<!-- RESULTS START -->

### Results table

| Variant | Accuracy (%) | Fidelity (%) | Params | File size (MB) | p50 (ms) | p95 (ms) | Peak memory (MB) | Finding |
|---|---|---|---|---|---|---|---|---|
| V0 | 92.84 | 100.00 | 11173962 | 44.686 | 9.631 | 11.557 | 167.8 | Best accuracy, but 44.7 MB and the slowest model, so it is far from the edge targets. |
| V1 | 92.94 | 99.45 | 11173962 | 11.291 | 2.573 | 3.147 | 115.0 | Toolkit INT8 makes the teacher 4x smaller and 3.7x faster with no accuracy loss. |
| V2 | 89.18 | 90.13 | 288746 | 1.157 | 0.597 | 0.680 | 98.9 | The fixed 0.29M student is 39x smaller and 17x faster than V0 but loses 3.66 pp. |
| V3 | 89.78 | 91.35 | 288746 | 1.157 | 0.596 | 0.689 | 98.6 | Distillation adds 0.60 pp over labels-only training at the same size and speed. |
| V4 | 86.18 | 87.63 | 72954 | 0.294 | 0.182 | 0.202 | 97.7 | Removing half of the filters cuts params 4x and latency 3.4x for a 3.6 pp drop. |
| V5 | 86.09 | 87.55 | 72730 | 0.081 | 0.123 | 0.136 | 98.0 | My INT8 meets the size, latency and memory targets and costs only 0.09 pp vs V4. |
| T1 (depth 12) | 30.17 | 30.23 | 4589 | 0.662 | 0.039 | 0.043 | 163.3 | The raw-pixel tree is the fastest model but only copies the teacher on 30% of images. |
| T2 (depth 12) | 52.32 | 52.95 | 680473 | 3.436 | 4.451 | 6.384 | 172.3 | Layer2 features push the tree to 52%, but the prefix makes it slower and bigger than V5. |
| T3 (depth 16) | 71.50 | 72.22 | 2781325 | 11.996 | 6.682 | 8.356 | 180.6 | Layer3 features reach 71.5%, still below V5 while being 148x bigger and 61x slower. |
| C1 tau=0.80 | 78.71 (17% by tree) | 80.06 | 77319 | 0.744 | 0.180 | 0.201 | 169.0 | The tree answers 17% of images but its confident leaves are often wrong, so accuracy falls to 78.7%. |
| C1 tau=0.90 | 82.06 (9% by tree) | 83.45 | 77319 | 0.744 | 0.183 | 0.202 | 169.0 | A stricter threshold sends fewer images to the tree (9%) and recovers accuracy to 82.1%. |
| C1 tau=0.95 | 82.70 (7% by tree) | 84.11 | 77319 | 0.744 | 0.182 | 0.207 | 169.2 | Even at 0.95 the cascade is 3.4 pp below V5 alone with no latency gain, so it does not pay off. |

### Optimizer comparison

| Run | Optimizer | Test acc (%) | Best val acc (%) | Best epoch | Train time (s) | Max diff vs torch.optim |
|---|---|---|---|---|---|---|
| O1 | sgd | 89.18 | 89.22 | 26 | 902 | 4.5e-08 |
| O2 | adam | 88.06 | 88.36 | 29 | 855 | 1.5e-08 |
| O3 | nadam | 88.93 | 90.14 | 28 | 673 | 3.0e-08 |

### Tree sweep

| Tree | Depth | Accuracy (%) | Fidelity (%) | Leaves | Size (MB) | p50 (ms) | p95 (ms) | Peak mem (MB) |
|---|---|---|---|---|---|---|---|---|
| T1 | 8 | 29.93 | 30.12 | 254 | 0.074 | 0.039 | 0.044 | 163.0 |
| T1 | 12 (best) | 30.17 | 30.23 | 2295 | 0.662 | 0.039 | 0.043 | 163.3 |
| T1 | 16 | 28.25 | 28.29 | 6547 | 1.887 | 0.040 | 0.050 | 164.2 |
| T1 | 20 | 27.33 | 27.31 | 9861 | 2.841 | 0.041 | 0.055 | 165.5 |
| T2 | 8 | 50.00 | 50.64 | 252 | 2.777 | 4.912 | 7.133 | 171.9 |
| T2 | 12 (best) | 52.30 | 52.92 | 2541 | 3.436 | 4.451 | 6.384 | 172.3 |
| T2 | 16 | 50.90 | 51.27 | 6647 | 4.618 | 4.581 | 6.799 | 173.4 |
| T2 | 20 | 50.43 | 50.76 | 8448 | 5.137 | 5.026 | 8.585 | 173.8 |
| T3 | 8 | 65.98 | 66.65 | 240 | 11.169 | 6.701 | 8.127 | 179.9 |
| T3 | 12 | 71.23 | 72.12 | 1435 | 11.513 | 6.668 | 7.896 | 180.2 |
| T3 | 16 (best) | 71.51 | 72.23 | 3111 | 11.996 | 6.682 | 8.356 | 180.6 |
| T3 | 20 | 71.32 | 71.97 | 4260 | 12.327 | 6.631 | 8.095 | 180.9 |

### Stress test

| Variant | Seq req/s | 4 clients req/s | p95 (ms, 4 clients) | Peak memory (MB) | OOM kills |
|---|---|---|---|---|---|
| V0 | 39.4 | 86.7 | 55.5 | 190.0 | 0 |
| V5 | 77.3 | 359.6 | 26.2 | 95.6 | 0 |

<!-- RESULTS END -->

![pareto](results/pareto.png)

### Optimizer comparison

![optimizers](results/optimizers.png)

### Stress test

![memory](results/memory.png)

Docker image size: not measured, because Docker was not available on my machine (see "Running without Docker").

## Written answers

> These are drafts; check every claim against your own numbers before submitting.

**Optimizers (≤ 100 words).**
SGD with momentum got the best test accuracy (89.18%), then NAdam (88.93%) and Adam (88.06%).
NAdam had the best validation accuracy (90.14% at epoch 28), so the gap between NAdam and SGD is
small and partly noise. Adam is lowest because L2 weight decay gets divided by the adaptive
denominator, so it regularizes less than in SGD. All three peaked in the last epochs (26-29)
because the cosine schedule goes to 0. Training time differences (673-902 s) come mostly from data
loading on my machine, not from the optimizer step, which is cheap next to forward/backward.

**Trees (≤ 150 words).**
T1 fails: best 30.2% accuracy / 30.2% fidelity at depth 12, and deeper trees get worse (27.3% at
depth 20, 9,861 leaves) because they memorize the query set. One split looks at one pixel, and the
same object shifted by 2 px lights up different pixels, so the tree can only learn colour and
background cues (sky, grass). T2 (52.3%) and T3 (71.5%) are much better because the teacher prefix
already built translation-invariant features; the tree only has to do the last step. So the trend
T1 → T2 → T3 says a tree can replace the classifier head, not the feature extractor. But with the
prefix included, T2/T3 are bigger and slower than V5 and still less accurate, so the only useful
tree is T1 as a cheap early exit for easy images (C1).

**What dominates memory (≤ 150 words).**
The runtime dominates. In the benchmark, V2, V3, V4 and V5 all peak at about 98 MB even though
their files go from 1.16 MB down to 0.08 MB, so about 98 MB is the fixed cost of Python, numpy,
onnxruntime and the 30 MB uint8 test set. V0 peaks at 168 MB: the extra ~70 MB is its 44.7 MB of
weights plus onnxruntime's copies and memory arena for them. V1 (11.3 MB int8 weights) sits in
between at 115 MB. Activation buffers are tiny at batch 1 with 32×32 inputs, because otherwise V0
would be far above the students. The trees peak higher (163-181 MB) than V5 only because importing
scikit-learn pulls in scipy. In the service, FastAPI and uvicorn add their own fixed cost on top of
the same runtime, and the stress-test memory plot stays flat under load, so no request-size buffers grow.

## Missed target: accuracy drop

V0 is 92.84% and V5 is 86.09%, a drop of 6.75 pp (target ≤ 3.0 pp). The drop comes step by step:

| Step | Test acc | Change |
|---|---|---|
| Teacher V0 | 92.84% | |
| Student, labels only (V2) | 89.18% | -3.66 pp (0.29M vs 11.2M params) |
| Student with KD (V3) | 89.78% | +0.60 pp |
| Pruned 50% + KD fine-tune (V4) | 86.19% | -3.59 pp (73k params left) |
| My INT8 (V5) | 86.09% | -0.10 pp |

So my INT8 costs only 0.1 pp. The loss comes from the fixed student size and the fixed 50%
pruning, which the rules say not to change. Even the unpruned KD student is already 3.06 pp below
the teacher.

## Tests

`pytest -q tests` checks: V0 ONNX matches PyTorch within 1e-4; INT8 round-trip error ≤ scale/2
(activations and weights); the pruned network has fewer parameters and the right shape; fidelity
is computed against teacher predictions; each optimizer matches torch.optim within 1e-6 after 10 steps.

## AI-assistance disclosure

I used Claude (Anthropic) as a coding assistant for this assignment. It helped write the code for
all scripts and drafted parts of this README. I ran every step on my own machine, checked the
results (optimizer checks, INT8 fake-quant vs ONNX gap, tests), fixed the Windows / no-Docker
issues with its help, and wrote the final analysis from my own numbers.
