"""Audit CPU sample hashes and Spark diagnostic publication on small logs."""

import json

import pytest

import staging_report as report


def logs(folder, config, rows):
    folder.mkdir()
    events = [
        {"kind": "run", "config": config},
        *rows,
        {"kind": "end", "step": 3, "mean_batch_ms": 2},
    ]
    (folder / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events))
    (folder / "gpu.jsonl").write_text('{"uuid":"local"}\n')
    return folder


def test_cpu_hashes(tmp_path):
    cfg = dict(mode="cpu-loader", count=4, batch=2)
    samples = [
        dict(kind="metric", epoch=i, samples=4, elapsed_s=0.004, last_two_sha256=str(i))
        for i in range(1, 4)
    ]
    first = logs(tmp_path / "numpy", cfg, samples)
    second = logs(tmp_path / "native", dict(cfg, native=True, workers=4), samples)
    assert report.cpu_report([first, second])["native"]["images_s"] == 1000
    samples[1]["last_two_sha256"] = "changed"
    third = logs(tmp_path / "other", cfg, samples)
    with pytest.raises(ValueError, match="sampled output"):
        report.cpu_report([first, third])


def test_diagnostics_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "activities", lambda *args: {"kernels_per_step": 8})
    first = logs(tmp_path / "baseline", dict(mode="ember", batch=2), [])
    second = logs(tmp_path / "changed", dict(mode="ember", batch=4), [])
    path = first / "diagnostics.jsonl"
    with pytest.raises(ValueError, match="workload"):
        report.profile_report([first, second], publish=True)
    assert not path.exists()
    report.profile_report([first], publish=True)
    assert json.loads(path.read_text())["kernels_per_step"] == 8
    with pytest.raises(ValueError, match="already exists"):
        report.profile_report([first], publish=True)
