"""Report + chart rendering for benchmark results."""
from __future__ import annotations

import json
from pathlib import Path

from .bench import verdict

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def write_reports(results: list, out_dir: str, note: str = "") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"results": [r.to_dict() for r in results],
               "verdict": verdict(results), "note": note}
    (out / "benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = ["# ModelBench AI — ONNX latency benchmark", ""]
    if note:
        lines += [f"> {note}", ""]
    lines += ["| Model | Size (MB) | Threads | Input | Mean (ms) | Median | p95 | FPS |",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r.model} | {r.model_mb} | {r.threads} | "
                     f"{'x'.join(map(str, r.input_shape))} | {r.mean_ms} | "
                     f"{r.median_ms} | {r.p95_ms} | {r.fps} |")
    lines += ["", f"**{payload['verdict']}**", ""]
    (out / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(out / "benchmark.json"), "md": str(out / "benchmark.md")}


def chart(results: list, out_path: str, title: str = "ModelBench AI — latency by threads") -> str:
    from PIL import Image, ImageDraw, ImageFont

    def fnt(bold, size):
        try:
            return ImageFont.truetype(FONT if bold else FONT_R, size)
        except OSError:
            return ImageFont.load_default()

    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.text((48, 36), title, font=fnt(True, 34), fill=(230, 237, 243))
    if results:
        d.text((48, 84), f"{results[0].model} · {results[0].model_mb} MB · "
                         f"input {'x'.join(map(str, results[0].input_shape))} · CPU, warmup excluded",
               font=fnt(False, 20), fill=(139, 148, 158))
    peak = max((r.p95_ms for r in results), default=1) * 1.15
    chart_x, chart_y, chart_w, chart_h = 90, 150, 1080, 420
    d.line([(chart_x, chart_y + chart_h), (chart_x + chart_w, chart_y + chart_h)],
           fill=(48, 54, 61), width=2)
    slot = chart_w / max(len(results), 1)
    for i, r in enumerate(results):
        x = chart_x + i * slot + slot * 0.22
        bw = slot * 0.26
        for j, (value, color, label) in enumerate(
                [(r.mean_ms, (88, 166, 255), "mean"), (r.p95_ms, (210, 153, 34), "p95")]):
            bh = chart_h * value / peak
            bx = x + j * (bw + 8)
            d.rectangle([bx, chart_y + chart_h - bh, bx + bw, chart_y + chart_h], fill=color)
            d.text((bx - 4, chart_y + chart_h - bh - 30), f"{value:.0f}",
                   font=fnt(True, 20), fill=(230, 237, 243))
            d.text((bx, chart_y + chart_h + 12), label, font=fnt(False, 17),
                   fill=(139, 148, 158))
        d.text((x, chart_y + chart_h + 42), f"{r.threads} thread(s) · {r.fps:.1f} FPS",
               font=fnt(True, 20), fill=(201, 209, 217))
    d.text((48, H - 56), verdict(results)[:118], font=fnt(False, 19), fill=(88, 166, 255))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
