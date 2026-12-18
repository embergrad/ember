"""Cold-path registration and cache isolation for Spark-instrumented formulas."""

import ctypes
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import ember
from ember import _compile as code


def test_ordinary_formulas_emit_no_profiling_calls(monkeypatch):
    monkeypatch.setattr(code, "_spark_collector", None)
    monkeypatch.setattr(code, "_build", lambda source: source)

    def product(x, y):
        return x * y

    def pair(x, y):
        return x + y, x - y

    for fn in (product, pair):
        build = ember.compile(fn)._module(("x", "x"), False)
        assert "_spark" not in build
        assert build == ember.compile(fn, name="alias")._module(("x", "x"), False)


def test_registration_precedes_disk_lookup_and_names_are_data(monkeypatch):
    events = []
    ids = {}

    def register(label, length):
        assert len(label) == length
        events.append(label)
        return ids.setdefault(label, len(ids) + 100)

    collector = SimpleNamespace(spark_register_name=register)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: collector)
    monkeypatch.setattr(code, "_spark_collector", ("lib", "digest"))

    def lookup(source):
        events.append("lookup")
        return source

    monkeypatch.setattr(code, "_build", lookup)

    def pair(x, y):
        return x + y, x - y

    first = ember.compile(pair)
    args = (("x", "x"), False)
    source = first._module(*args)
    assert first._module(*args) is source
    assert events == [b"compile.pair", "lookup"]
    assert "_spark.push[100]()" in source and "finally:\n        _spark.pop()" in source
    assert ember.compile(pair)._module(*args) == source
    assert events == [b"compile.pair", "lookup"] * 2
    alias = 'μ"\n@NAME@'
    other = ember.compile(pair, name=alias)._module(*args)
    assert events[-2] == ("compile." + alias).encode()
    assert "_spark.push[101]()" in other and alias not in other
    tape = ember.compile(lambda x, y: x * y)._module(*args)
    assert events[-2] == b"compile.formula"
    assert tape.count("_spark.push[102]()") == tape.count("_spark.pop()") > 1


def test_unsupported_collector_or_rejected_label(monkeypatch):
    collector = SimpleNamespace()
    monkeypatch.setattr(ctypes, "CDLL", lambda path: collector)
    with pytest.raises(RuntimeError, match="spark_register_name"):
        code._register_formula("old", "test")
    collector.spark_register_name = lambda label, size: 0
    with pytest.raises(RuntimeError, match="rejected"):
        code._register_formula("new", "test")


def test_linker_inputs_partition_the_formula_cache(monkeypatch, tmp_path):
    import mojo.run

    calls = []

    def compiler(command, **kwargs):
        calls.append(command)
        raise RuntimeError("intercepted")

    monkeypatch.setattr(mojo.run, "subprocess_run_mojo", compiler)
    monkeypatch.setattr(code, "_library", lambda: (tmp_path, "same-sdk"))
    monkeypatch.setattr(code, "_cache_dir", lambda: tmp_path)
    for collector in [None, ("one.so", "a"), ("two.so", "a"), ("two.so", "b")]:
        monkeypatch.setattr(code, "_spark_collector", collector)
        with pytest.raises(RuntimeError, match="intercepted"):
            code._build("identical source")
        command = calls[-1]
        if collector:
            assert command[-3:] == ["EMBER_SPARK=1", "-Xlinker", collector[0]]
        else:
            assert "-Xlinker" not in command and "EMBER_SPARK=1" not in command
    assert len({command[1] for command in calls}) == 4


@pytest.mark.skipif(
    not code._spark_collector or not ember.gpu_count(),
    reason="requires a Spark-instrumented GPU target",
)
def test_tape_and_tuple_names_survive_a_fresh_process(tmp_path):
    for mode in ("cold", "cached"):
        trace = tmp_path / f"{mode}.jsonl"
        subprocess.run(
            [sys.executable, __file__, mode],
            env=dict(
                os.environ, SPARK_TRACE=str(trace), EMBER_COMPILE_CACHE=str(tmp_path)
            ),
            check=True,
        )
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        assert events[-1]["dropped"] == 0 and not events[-1]["failed"]
        # Forward and both contributions to the repeated input's gradient.
        assert sum(e.get("operation") == "compile.product" for e in events) == 3
        assert sum(e.get("operation") == "compile.momentum" for e in events) == 1


if __name__ == "__main__":
    # CUPTI collection is process-wide. Keep it out of the parent pytest run.
    if sys.argv[1] == "cached":
        import mojo.run

        def unexpected(*args, **kwargs):
            raise AssertionError("formula should have been loaded from disk")

        mojo.run.subprocess_run_mojo = unexpected

    @ember.compile
    def product(x, y):
        return x * y

    @ember.compile(name="momentum")
    def update(p, velocity, grad):
        next_velocity = 0.5 * velocity + grad
        return p - 0.25 * next_velocity, next_velocity

    def step():
        x = np.arange(1003, dtype=np.float32) % 17 - 8
        parameter = ember.nn.Parameter(x, device="gpu")
        tape = ember.autograd.Tape()
        v = tape.param(parameter)
        tape.backward(product(v, v).sum())
        np.testing.assert_array_equal(parameter.grad, 2 * x)
        velocity = ember.Tensor.zeros(x.shape, device="gpu")
        update(parameter, velocity, parameter.grad_tensor(), out=(parameter, velocity))
        np.testing.assert_array_equal(parameter.numpy(), 0.5 * x)
        np.testing.assert_array_equal(velocity.numpy(), 2 * x)

    step()
    collector = ctypes.CDLL(code._spark_collector[0])
    assert collector.spark_start() == 0
    try:
        step()
    finally:
        assert collector.spark_stop() == 0
