"""The skip gate in conftest.py fails runs that skip required coverage."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import ember

CONFTEST = Path(__file__).with_name("conftest.py")


def run_nested(tmp_path, body, **env):
    shutil.copy(CONFTEST, tmp_path / "conftest.py")
    (tmp_path / "test_case.py").write_text(
        f"import pytest\n\n\ndef test_case():\n    {body}\n"
    )
    full = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("EMBER_REQUIRE_") and k != "EMBER_OPTIM_TEST"
    }
    full.update(env)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
        cwd=tmp_path,
        env=full,
        capture_output=True,
        text=True,
    )


def test_hidden_gpu_fails_a_gpu_required_run(tmp_path):
    result = run_nested(
        tmp_path, "pass", CUDA_VISIBLE_DEVICES="", EMBER_REQUIRE_GPU="1"
    )
    assert result.returncode == 1, result.stdout
    assert (
        "EMBER_REQUIRE_GPU=1 but ember.gpu_count() == 0"
        in result.stdout + result.stderr
    )


def test_missing_torch_fails_a_torch_required_run(tmp_path):
    shim = tmp_path / "shim" / "torch"
    shim.mkdir(parents=True)
    (shim / "__init__.py").write_text(
        "raise ImportError(\"No module named 'torch'\")\n"
    )
    result = run_nested(
        tmp_path, "pass", PYTHONPATH=str(shim.parent), EMBER_REQUIRE_TORCH="1"
    )
    assert result.returncode == 1, result.stdout
    assert "EMBER_REQUIRE_TORCH=1 but torch is missing" in result.stdout + result.stderr


@pytest.mark.parametrize("package", ["onnx", "onnxruntime"])
def test_onnx_skip_requires_opt_in_to_fail(tmp_path, package):
    shim = tmp_path / f"{package}.py"
    shim.write_text(f"raise ModuleNotFoundError(\"No module named '{package}'\")\n")
    body = f"pytest.importorskip('{package}')"
    optional = run_nested(tmp_path, body)
    assert optional.returncode == 0 and "1 skipped" in optional.stdout, optional.stdout
    result = run_nested(tmp_path, body, EMBER_REQUIRE_ONNX="1")
    assert result.returncode == 1, result.stdout
    assert (
        f"EMBER_REQUIRE_ONNX=1 but {package} is missing"
        in result.stdout + result.stderr
    )


def test_gpu_skip_is_expected_only_without_requirement(tmp_path):
    body = 'pytest.skip("requires a GPU")'
    assert run_nested(tmp_path, body).returncode == 0
    if ember.gpu_count():
        result = run_nested(tmp_path, body, EMBER_REQUIRE_GPU="1")
        assert result.returncode == 1 and "skip gate" in result.stdout, result.stdout


def test_unreviewed_skip_fails(tmp_path):
    result = run_nested(tmp_path, 'pytest.skip("slow")')
    assert result.returncode == 1 and "not an expected skip" in result.stdout, (
        result.stdout
    )


def test_fault_skip_outside_the_list_fails(tmp_path):
    result = run_nested(tmp_path, 'pytest.skip("requires -D EMBER_OPTIM_TEST=1")')
    assert result.returncode == 1, result.stdout
    assert "fault-injection skip outside the reviewed list" in result.stdout
