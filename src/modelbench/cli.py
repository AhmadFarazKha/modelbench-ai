"""ModelBench AI CLI."""
from __future__ import annotations

import argparse
import json
import sys

from .bench import benchmark, thread_sweep, verdict
from .report import chart, write_reports


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="modelbench",
                                description="Benchmark ONNX model latency for edge deployment")
    p.add_argument("model", help="path to .onnx model")
    p.add_argument("--threads", default="1,2,4", help="comma-separated thread counts")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--size", type=int, default=None,
                   help="input size for dynamic-shape models")
    p.add_argument("--out-dir", default="outputs/run")
    p.add_argument("--note", default="")
    args = p.parse_args(argv)
    thread_counts = [int(t) for t in args.threads.split(",") if t.strip()]
    if len(thread_counts) == 1:
        results = [benchmark(args.model, threads=thread_counts[0],
                             runs=args.runs, size=args.size)]
    else:
        results = thread_sweep(args.model, thread_counts, runs=args.runs)
    paths = write_reports(results, args.out_dir, note=args.note)
    chart_path = chart(results, f"{args.out_dir}/benchmark_chart.png")
    print(json.dumps([r.to_dict() for r in results], indent=2))
    print(verdict(results))
    print(f"Reports: {paths}  Chart: {chart_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
