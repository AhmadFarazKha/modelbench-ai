# ModelBench AI — Honest ONNX Latency Benchmarking for Edge AI

**Will this model actually run in real time on your CPU?** ModelBench AI
answers with deployment-grade numbers: warmup excluded, mean / median / **p95**
(not just a flattering average), thread scaling, FPS, model size, and a plain
real-time verdict — plus JSON/Markdown reports and a chart you can paste into
a README or a client proposal.

Built by **Ahmad Faraz Khan** (AI Engineer — MLOps, Edge AI, Computer Vision),
part of a daily build-in-public AI project series.

![Benchmark chart](outputs/benchmark_chart.png)

## Verified demo results

Benchmarked a real YOLOv8s detector ONNX model
(`buildvision-hazards-v0.3.onnx`, 44.8 MB, input 1×3×640×640, 20 runs +
3 warmup per config) on a shared cloud CPU (4 vCPU):

| Threads | Mean | Median | p95 | FPS |
|---:|---:|---:|---:|---:|
| 1 | 274.4 ms | 272.9 ms | 281.8 ms | 3.6 |
| 2 | **205.9 ms** | 198.7 ms | 248.2 ms | **4.9** |
| 4 | 330.4 ms | 305.3 ms | 486.8 ms | 3.0 |

Full numbers: [`outputs/benchmark.json`](outputs/benchmark.json) ·
[`outputs/benchmark.md`](outputs/benchmark.md)

Honest reading: on this shared host, 2 threads beat 4 — thread contention on
oversubscribed vCPUs is real, and "more threads = faster" is exactly the
assumption this tool exists to test. Verdict for this model/host: below
real-time; use a nano model, frame stride, or a GPU for 25 FPS. A typical
laptop CPU is usually faster than this shared host — re-run on your target
hardware, that is the point.

![CLI output](outputs/cli_output.png)

Demo video: [`outputs/modelbench_demo.mp4`](outputs/modelbench_demo.mp4)

## Why percentiles

A detector that averages 40 ms but spikes to 300 ms at p95 will drop frames
and stutter a live feed. Deployment decisions need the tail, the thread
curve, and the model size together — ModelBench reports all three in one run.

## Architecture

```mermaid
flowchart LR
    A[ONNX model] --> B[Session per thread config<br/>ONNX Runtime CPU]
    B --> C[Warmup runs<br/>excluded]
    C --> D[Timed runs<br/>synthetic input tensor]
    D --> E[Mean / median / p95 / FPS]
    E --> F[JSON + Markdown report]
    E --> G[Chart PNG]
    E --> H[Real-time verdict]
```

## Quick start

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/modelbench-ai.git
cd modelbench-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m modelbench your_model.onnx --threads 1,2,4,8 --runs 30 --out-dir outputs\run
```

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/modelbench-ai.git
cd modelbench-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m modelbench your_model.onnx --threads 1,2,4 --runs 20
python scripts/run_demo.py your_model.onnx   # regenerates outputs/ demo assets
```

Dynamic-shape models: add `--size 640` to fix spatial dimensions. Any ONNX
model works — detection, classification, segmentation, embeddings.

## Tests

```bash
pip install pytest
python -m pytest tests -q   # 5 passed
```

Coverage: percentile math, timing summarisation/FPS, verdict selection and
speedup, real-time threshold, report writing.

## Limitations (honest)

- CPU provider only in v0.1; GPU/CoreML/DirectML providers are roadmap.
- Synthetic input tensor: measures model compute, not your pre/post-processing.
  Add your pipeline overhead for end-to-end FPS (RetailVision/VisionGuard
  READMEs show that pattern).
- Shared/virtualised CPUs give noisy tails — that noise is reported (p95),
  not hidden. Benchmark on the actual deployment device before committing.

## Roadmap

- Execution-provider comparison (CPU vs CUDA vs CoreML vs DirectML)
- Quantization comparison (FP32 vs FP16 vs INT8) with accuracy hooks
- Batch-size sweep, memory profiling, CI regression gate (fail if p95 regresses)

## Credits & licenses

- This code: MIT (see `LICENSE`), © 2026 Ahmad Faraz Khan.
- Demo model: `constructelligence/construction-site-safety-hazards` v0.3
  (AGPL-3.0 weights, not committed here) — benchmarked, not redistributed.
- Keywords: MLOps, Edge AI, ONNX Runtime, Model Optimization, Latency
  Benchmarking, Real-Time Inference, Computer Vision, Python, Deployment.
