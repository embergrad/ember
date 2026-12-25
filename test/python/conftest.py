"""Skip gate for the Python suite.

A green run must not hide coverage it skipped. Every skip is checked
against what the run declared it may miss:

- ``EMBER_REQUIRE_GPU=1``: the run fails without a GPU, and GPU skips fail.
- ``EMBER_REQUIRE_TORCH=1``: the run fails without torch, and torch skips fail.
- ``EMBER_REQUIRE_ONNX=1``: require onnx and onnxruntime, including at collection.
- ``EMBER_OPTIM_TEST=1``: the run fails unless the native module was built
  with ``-D EMBER_OPTIM_TEST=1``, and the fault-injection tests may not skip.

Without these variables GPU, torch, ONNX and fault-injection skips are expected.
Any skip outside them and the reviewed list below fails the run.
"""

import importlib
import os
import re

import pytest

import ember


def _required(name):
    return os.environ.get(name, "") not in ("", "0")


REQUIRE_GPU = _required("EMBER_REQUIRE_GPU")
REQUIRE_TORCH = _required("EMBER_REQUIRE_TORCH")
REQUIRE_ONNX = _required("EMBER_REQUIRE_ONNX")
OPTIM_TEST = _required("EMBER_OPTIM_TEST")

FAULT_REASON = "requires -D EMBER_OPTIM_TEST=1"

# Tests that need the optimizer test build. Normal runs skip them; the
# flagged build in the stable gate runs them.
FAULT_TESTS = {
    "test_lr_scheduler.py::test_failed_constructor_is_optimizer_owned",
    "test_lr_scheduler.py::test_failed_scale_recovers_once",
    "test_lr_scheduler.py::test_failed_enqueue_recovery[SGD-1]",
    "test_lr_scheduler.py::test_failed_enqueue_recovery[Adam-1]",
    "test_lr_scheduler.py::test_failed_enqueue_recovery[Adam-2]",
    "test_lr_lambda.py::test_no_callback_on_recovery",
    "test_lr_plateau.py::test_failed_write_stages_history",
    "test_lr_sequential.py::test_failed_switch_preserves_both_children",
    "test_lr_onecycle.py::test_final_enqueue_failure_is_not_an_invalid_extrapolation",
}

# Reviewed skips that are expected in every run, as (test, reason) patterns.
REVIEWED = [
    # Needs a Spark-instrumented build; the Spark smoke jobs cover it.
    (
        r"test_compile_spark\.py::test_tape_and_tuple_names_survive_a_fresh_process$",
        r"requires a Spark-instrumented GPU target",
    ),
    # CPU variants of tests whose replay case only exists on the GPU.
    (r"\[(.*-)?cpu(-.*)?\]$", r"replays need a GPU"),
]


def pytest_sessionstart(session):
    problems = []
    if REQUIRE_GPU and ember.gpu_count() == 0:
        problems.append("EMBER_REQUIRE_GPU=1 but ember.gpu_count() == 0")
    if REQUIRE_TORCH:
        try:
            import torch  # noqa: F401
        except ImportError as error:
            problems.append(f"EMBER_REQUIRE_TORCH=1 but torch is missing: {error}")
    if REQUIRE_ONNX:
        for package in ("onnx", "onnxruntime"):
            try:
                importlib.import_module(package)
            except ImportError as error:
                problems.append(
                    f"EMBER_REQUIRE_ONNX=1 but {package} is missing: {error}"
                )
    if OPTIM_TEST and not hasattr(ember._ext.SGD, "_fail_after"):
        problems.append(
            "EMBER_OPTIM_TEST=1 but ember._ext lacks the optimizer test hooks"
        )
    if problems:
        pytest.exit("skip gate: " + "; ".join(problems), returncode=1)


def skip_problem(test, reason):
    """Return why a skip fails the gate, or None when it is expected."""
    if any(re.search(t, test) and re.search(r, reason) for t, r in REVIEWED):
        return None
    if FAULT_REASON in reason:
        if test not in FAULT_TESTS:
            return "fault-injection skip outside the reviewed list"
        return "EMBER_OPTIM_TEST=1 requires this test" if OPTIM_TEST else None
    if re.search(r"could not import 'torch'", reason):
        return "EMBER_REQUIRE_TORCH=1 requires torch" if REQUIRE_TORCH else None
    if match := re.search(r"could not import '(onnx|onnxruntime|onnxscript)'", reason):
        package = match[1]
        if package == "onnxscript" and not REQUIRE_TORCH:
            return None
        return f"EMBER_REQUIRE_ONNX=1 requires {package}" if REQUIRE_ONNX else None
    if re.search(r"\bGPU\b", reason):
        return "EMBER_REQUIRE_GPU=1 requires a GPU" if REQUIRE_GPU else None
    return "not an expected skip"


def _gate(report, test):
    if not report.skipped or hasattr(report, "wasxfail"):
        return
    reason = (
        report.longrepr[2]
        if isinstance(report.longrepr, tuple)
        else str(report.longrepr)
    )
    reason = reason.removeprefix("Skipped: ")
    problem = skip_problem(test, reason)
    if problem:
        report.outcome = "failed"
        report.longrepr = f"skip gate: {problem} (skip reason: {reason})"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    _gate(report, item.nodeid.rsplit("/", 1)[-1])


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    report = (yield).get_result()
    _gate(report, collector.nodeid.rsplit("/", 1)[-1])
