## Results table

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

## Optimizer comparison

| Run | Optimizer | Test acc (%) | Best val acc (%) | Best epoch | Train time (s) | Max diff vs torch.optim |
|---|---|---|---|---|---|---|
| O1 | sgd | 89.18 | 89.22 | 26 | 902 | 4.5e-08 |
| O2 | adam | 88.06 | 88.36 | 29 | 855 | 1.5e-08 |
| O3 | nadam | 88.93 | 90.14 | 28 | 673 | 3.0e-08 |

## Tree sweep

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

## Stress test

| Variant | Seq req/s | 4 clients req/s | p95 (ms, 4 clients) | Peak memory (MB) | OOM kills |
|---|---|---|---|---|---|
| V0 | 39.4 | 86.7 | 55.5 | 190.0 | 0 |
| V5 | 77.3 | 359.6 | 26.2 | 95.6 | 0 |
