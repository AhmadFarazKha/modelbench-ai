"""Benchmark a real YOLOv8s ONNX detector (thread sweep) and build demo assets.

Uses the same openly licensed model as VisionGuard/RetailVision if present
locally; otherwise pass a model path:  python scripts/run_demo.py model.onnx
Outputs: outputs/benchmark.json/.md, benchmark_chart.png, cli_output.png,
modelbench_demo.mp4. Numbers are measured on the machine that runs this.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from modelbench.bench import thread_sweep, verdict  # noqa: E402
from modelbench.report import chart, write_reports  # noqa: E402

OUT = ROOT / "outputs"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
NOTE = ("Measured on a shared cloud CPU (4 vCPU); a typical laptop CPU is "
        "usually faster. Warmup runs excluded; synthetic input tensor.")


def find_model() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for candidate in (ROOT / "models" / "buildvision-hazards-v0.3.onnx",
                      ROOT.parent / "visionguard-ai" / "models" / "buildvision-hazards-v0.3.onnx"):
        if candidate.exists():
            return candidate
    raise SystemExit("Pass a model path: python scripts/run_demo.py <model.onnx>")


def cli_screenshot(results) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    def fnt(bold, size):
        try:
            return ImageFont.truetype(FONT if bold else FONT_R, size)
        except OSError:
            return ImageFont.load_default()
    lines = ["$ modelbench buildvision-hazards-v0.3.onnx --threads 1,2,4 --runs 20", ""]
    for r in results:
        lines.append(f"  {r.threads} thread(s): mean {r.mean_ms:.1f} ms  median {r.median_ms:.1f}  "
                     f"p95 {r.p95_ms:.1f}  ->  {r.fps:.1f} FPS")
    lines += ["", f"  {verdict(results)}"]
    img = Image.new("RGB", (1280, 460), (1, 4, 9))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1280, 44], fill=(22, 27, 34))
    d.text((20, 12), "ModelBench AI — real benchmark output", font=fnt(True, 19),
           fill=(230, 237, 243))
    import textwrap
    y = 70
    for line in lines:
        for wrapped in textwrap.wrap(line, 92) or [""]:
            d.text((24, y), wrapped, font=fnt(False, 19),
                   fill=(88, 166, 255) if wrapped.startswith("$") else (230, 237, 243))
            y += 30
    path = OUT / "cli_output.png"
    img.save(path)
    return path


def demo_video(chart_path: Path, cli_path: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    def fnt(bold, size):
        try:
            return ImageFont.truetype(FONT if bold else FONT_R, size)
        except OSError:
            return ImageFont.load_default()
    frames = OUT / "_frames"
    frames.mkdir(exist_ok=True)
    title = Image.new("RGB", (1280, 720), (13, 17, 23))
    d = ImageDraw.Draw(title)
    d.text((70, 230), "ModelBench AI", font=fnt(True, 64), fill=(230, 237, 243))
    d.text((70, 320), "Will this model run in real time on your CPU?", font=fnt(False, 32),
           fill=(88, 166, 255))
    d.text((70, 390), "Warmup excluded · mean / median / p95 · thread scaling · honest verdict",
           font=fnt(False, 24), fill=(139, 148, 158))
    slides = [title]
    for src in (chart_path, cli_path):
        im = Image.open(src).convert("RGB")
        canvas = Image.new("RGB", (1280, 720), (13, 17, 23))
        im.thumbnail((1280, 720))
        canvas.paste(im, ((1280 - im.width) // 2, (720 - im.height) // 2))
        slides.append(canvas)
    for i, slide in enumerate(slides):
        slide.save(frames / f"f{i:03d}.png")
    out = OUT / "modelbench_demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-framerate", "1/4", "-i", str(frames / "f%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", str(out)],
                   check=True, capture_output=True)
    for f in frames.glob("*.png"):
        f.unlink()
    frames.rmdir()
    return out


def main() -> int:
    OUT.mkdir(exist_ok=True)
    model = find_model()
    print(f"Benchmarking {model.name} ({model.stat().st_size / 1e6:.1f} MB) ...")
    results = thread_sweep(str(model), (1, 2, 4), runs=20)
    for r in results:
        print(f"  {r.threads} thread(s): mean {r.mean_ms:.1f} ms, p95 {r.p95_ms:.1f} ms, "
              f"{r.fps:.1f} FPS")
    print(verdict(results))
    write_reports(results, str(OUT), note=NOTE)
    chart_path = Path(chart(results, str(OUT / "benchmark_chart.png")))
    cli_path = cli_screenshot(results)
    video = demo_video(chart_path, cli_path)
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            print(f"  {p.name}: {p.stat().st_size / 1024:.0f} KB")
    print(f"video: {video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
