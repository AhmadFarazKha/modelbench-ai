# ModelBench AI — ONNX latency benchmark

> Measured on a shared cloud CPU (4 vCPU); a typical laptop CPU is usually faster. Warmup runs excluded; synthetic input tensor.

| Model | Size (MB) | Threads | Input | Mean (ms) | Median | p95 | FPS |
|---|---:|---:|---|---:|---:|---:|---:|
| buildvision-hazards-v0.3.onnx | 44.77 | 1 | 1x3x640x640 | 274.4 | 272.91 | 281.81 | 3.64 |
| buildvision-hazards-v0.3.onnx | 44.77 | 2 | 1x3x640x640 | 205.89 | 198.71 | 248.15 | 4.86 |
| buildvision-hazards-v0.3.onnx | 44.77 | 4 | 1x3x640x640 | 330.36 | 305.25 | 486.78 | 3.03 |

**Fastest: buildvision-hazards-v0.3.onnx at 2 threads — 205.9 ms mean, p95 248.2 ms, 4.9 FPS (1.33x vs 1 thread). Verdict: below real-time on this CPU — consider a smaller/nano model, frame stride, or GPU.**
