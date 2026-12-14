"""Benchmark ONNX models the way deployment decisions need: warmup excluded,
percentiles not just means, thread scaling, model size, and a verdict."""
from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class BenchResult:
    model: str
    model_mb: float
    threads: int
    input_shape: list
    runs: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    fps: float

    def to_dict(self) -> dict:
        return asdict(self)


def percentile(values: list, pct: float) -> float:
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[rank]


def summarise_timings(timings_ms: list) -> dict:
    if not timings_ms:
        raise ValueError("no timings")
    mean = statistics.fmean(timings_ms)
    return {"runs": len(timings_ms), "mean_ms": round(mean, 2),
            "median_ms": round(statistics.median(timings_ms), 2),
            "p95_ms": round(percentile(timings_ms, 95), 2),
            "min_ms": round(min(timings_ms), 2),
            "max_ms": round(max(timings_ms), 2),
            "fps": round(1000 / mean, 2) if mean else 0.0}


def _dummy_input(session, size: int = None) -> dict:
    feeds = {}
    for inp in session.get_inputs():
        shape = []
        for dim in inp.shape:
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif size and len(shape) >= 2:
                shape.append(size)
            else:
                shape.append(1)
        dtype = np.float32 if "float" in inp.type else np.int64
        feeds[inp.name] = np.random.default_rng(42).random(shape).astype(dtype) \
            if dtype == np.float32 else np.zeros(shape, dtype=dtype)
    return feeds


def benchmark(model_path: str, threads: int = 4, runs: int = 20,
              warmup: int = 3, size: int = None) -> BenchResult:
    import onnxruntime as ort
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    feeds = _dummy_input(session, size)
    for _ in range(warmup):
        session.run(None, feeds)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, feeds)
        timings.append((time.perf_counter() - start) * 1000)
    stats = summarise_timings(timings)
    return BenchResult(model=path.name, model_mb=round(path.stat().st_size / 1e6, 2),
                       threads=threads,
                       input_shape=list(next(iter(feeds.values())).shape), **stats)


def thread_sweep(model_path: str, thread_counts=(1, 2, 4), runs: int = 20) -> list:
    return [benchmark(model_path, threads=t, runs=runs) for t in thread_counts]


def verdict(results: list) -> str:
    if not results:
        return "No results."
    best = min(results, key=lambda r: r.mean_ms)
    base = next((r for r in results if r.threads == 1), results[0])
    speedup = base.mean_ms / best.mean_ms if best.mean_ms else 0
    realtime = "real-time capable (>=25 FPS)" if best.fps >= 25 else \
        "below real-time on this CPU — consider a smaller/nano model, frame stride, or GPU"
    return (f"Fastest: {best.model} at {best.threads} threads — {best.mean_ms:.1f} ms mean, "
            f"p95 {best.p95_ms:.1f} ms, {best.fps:.1f} FPS ({speedup:.2f}x vs 1 thread). "
            f"Verdict: {realtime}.")
