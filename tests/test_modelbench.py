import pytest

from modelbench.bench import BenchResult, percentile, summarise_timings, verdict
from modelbench.report import write_reports


def test_percentile():
    values = list(range(1, 101))
    assert percentile(values, 50) in (50, 51)
    assert percentile(values, 95) >= 95
    with pytest.raises(ValueError):
        percentile([], 95)


def test_summarise_timings():
    stats = summarise_timings([100.0, 110.0, 90.0, 100.0])
    assert stats["runs"] == 4
    assert stats["mean_ms"] == 100.0
    assert stats["fps"] == 10.0
    assert stats["min_ms"] == 90.0 and stats["max_ms"] == 110.0


def _result(threads, mean):
    return BenchResult(model="m.onnx", model_mb=10.0, threads=threads,
                       input_shape=[1, 3, 640, 640], runs=20, mean_ms=mean,
                       median_ms=mean, p95_ms=mean * 1.2, min_ms=mean * 0.9,
                       max_ms=mean * 1.3, fps=round(1000 / mean, 2))


def test_verdict_picks_fastest_and_speedup():
    text = verdict([_result(1, 400), _result(4, 200)])
    assert "4 threads" in text and "2.00x" in text
    assert "below real-time" in text


def test_verdict_realtime():
    assert "real-time capable" in verdict([_result(4, 20)])


def test_write_reports(tmp_path):
    paths = write_reports([_result(1, 400), _result(4, 200)], str(tmp_path),
                          note="test host")
    md = open(paths["md"], encoding="utf-8").read()
    assert "| m.onnx |" in md and "test host" in md
    assert "Fastest" in open(paths["json"], encoding="utf-8").read()
