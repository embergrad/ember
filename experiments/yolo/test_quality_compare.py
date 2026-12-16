"""Check interval accounting, schema validation and matched-prefix integrity."""

import hashlib
import json

import numpy as np
import pytest

from quality_compare import activities


def test_overlapping_activities(tmp_path):
    cfg = dict(batch=1, seed=42, count=3)
    order = np.random.default_rng([42, 1]).permutation(3)
    config = dict(
        **cfg,
        profile=True,
        warmup=1,
        steps=2,
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
    )

    def write(name, rows):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )

    write("gpu", [dict(uuid="example")])
    write(
        "metrics",
        [
            dict(kind="run", config=config),
            dict(step=2, traced=True, call_ns=(0, 13), fill_ns=[(0, 1), (8, 12)]),
            dict(step=3, traced=True, call_ns=(14, 31), fill_ns=[]),
            dict(kind="end"),
        ],
    )

    def activity(start, end, step):
        return dict(
            start_ns=start,
            end_ns=end,
            duration_ns=end - start,
            step_id=step,
            name="op",
            correlation_id=step,
            graph_id=step,
        )

    kernels = [activity(1, 11, 2), activity(6, 11, 2), activity(20, 30, 3)]
    copies = [activity(2, 7, 2), activity(15, 25, 3)]
    summary = dict(kind="summary", kernels=3, dropped=0, failed=False)
    write("trace", [*kernels, summary])
    write("memcpy", [*copies, dict(kind="summary", copies=2, dropped=0, failed=False)])
    report = activities(tmp_path, cfg, "example")
    assert report["graph_launches_per_step"] == 1
    assert report["kernel_union_ms_per_step"] == pytest.approx(10e-6)
    assert report["overlap_ms_per_step"] == pytest.approx(5e-6)
    assert report["uncovered_ms_per_step"] == pytest.approx(2e-6)
    assert report["staging_uncovered_ms_per_step"] == pytest.approx(0.5e-6)
    assert report["between_calls_uncovered_ms_per_step"] == pytest.approx(0.5e-6)
    with pytest.raises(ValueError, match="device"):
        activities(tmp_path, cfg, "different")
    write("trace", [*kernels, dict(summary, dropped=1)])
    with pytest.raises(ValueError, match="Invalid trace"):
        activities(tmp_path, cfg, "example")
