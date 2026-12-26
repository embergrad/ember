"""Fresh installs whose first `import ember` sees no GPU must use it later.

Run with `make test-install`. These tests use the real Mojo compiler, its
importer and CUDA; test_backend_selection.py covers the rest with fakes.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

BUILD_LIMIT = 600  # seconds for an import that compiles Ember, at most twice
IMPORT_LIMIT = 30  # seconds for an import that does not
COUNT_LIMIT = 30  # seconds for the first gpu_count()

CODE = """
import json, time, warnings
start = time.perf_counter()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import ember
imported = time.perf_counter()
gpus = ember.gpu_count()
print(json.dumps(dict(
    gpus=gpus,
    build=getattr(ember._ext, "_gpu_build", lambda: None)(),
    file=ember._ext.__file__,
    import_s=round(imported - start, 2),
    count_s=round(time.perf_counter() - imported, 3),
    warned=[str(w.message) for w in caught if "Ember" in str(w.message)],
)))
"""


@pytest.fixture
def python(tmp_path):
    env = tmp_path / "env"
    subprocess.run(["uv", "venv", "-q", "--python", "3.12", env], check=True)
    command = ["uv", "pip", "install", "-q", "--python", env / "bin/python"]
    subprocess.run([*command, os.environ["EMBER_WHEEL"]], check=True)
    return env / "bin/python"


def start(python, hide=None, **extra):
    """Import Ember in a new process, without a GPU if `hide` is a value for
    CUDA_VISIBLE_DEVICES that hides them all."""
    skip = ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "VIRTUAL_ENV")
    env = {k: v for k, v in os.environ.items() if k not in skip} | extra
    if hide is not None:
        env["CUDA_VISIBLE_DEVICES"] = hide
        # Mojo's compiler asks NVML, which ignores that variable. An empty file
        # in place of the library hides the GPU from it, as in a container.
        empty = python.parent / "no-nvml"
        empty.mkdir(exist_ok=True)
        (empty / "libnvidia-ml.so.1").touch()
        paths = [str(empty), env.get("LD_LIBRARY_PATH")]
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, paths))
    pipe = subprocess.PIPE
    return subprocess.Popen(
        [python, "-c", CODE],
        env=env,
        cwd=python.parent,
        text=True,
        stdout=pipe,
        stderr=pipe,
    )


def finish(process, limit=BUILD_LIMIT):
    out, err = process.communicate(timeout=2 * BUILD_LIMIT)
    assert process.returncode == 0, err
    result = json.loads(out.splitlines()[-1])
    print(result)
    assert result["import_s"] < limit
    assert result["count_s"] < COUNT_LIMIT
    return result


def assert_cpu(result):
    assert result["gpus"] == 0 and not result["build"] and not result["warned"]


def assert_gpu(result):
    assert result["gpus"] >= 1 and result["build"] and not result["warned"]


def test_repaired_once_by_processes_started_together(python):
    assert_cpu(finish(start(python, "")))
    for process in [start(python) for _ in range(4)]:
        result = finish(process)
        assert_gpu(result)
    library = Path(result["file"])
    built = library.stat().st_mtime_ns
    assert list(library.parent.glob("*.so")) == [library]
    # The GPU build also serves a process without a GPU.
    hidden = finish(start(python, ""), IMPORT_LIMIT)
    assert hidden["gpus"] == 0 and hidden["build"] and not hidden["warned"]
    assert_gpu(finish(start(python), IMPORT_LIMIT))
    assert library.stat().st_mtime_ns == built


def test_first_import_with_device_minus_one(python):
    assert_cpu(finish(start(python, "-1")))
    assert_gpu(finish(start(python)))


needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores read-only directories"
)


@needs_permissions
def test_read_only_build_warns(python):
    first = finish(start(python, ""))
    assert_cpu(first)
    library = Path(first["file"])
    # The lock and the marker exist already, so make them read-only as well.
    for path in library.parent.iterdir():
        path.chmod(0o444)
    library.parent.chmod(0o555)
    try:
        result = finish(start(python))
    finally:
        library.parent.chmod(0o755)
    assert result["gpus"] == 0
    assert len(result["warned"]) == 1 and str(library) in result["warned"][0]


@needs_permissions
def test_read_only_package_is_repaired_in_the_modular_cache(python, tmp_path):
    (package,) = python.parent.parent.glob("lib/python*/site-packages/ember")
    cache = tmp_path / "modular"
    package.chmod(0o555)
    try:
        assert_cpu(finish(start(python, "", MODULAR_CACHE_DIR=str(cache))))
        result = finish(start(python, MODULAR_CACHE_DIR=str(cache)))
    finally:
        package.chmod(0o755)
    assert_gpu(result)
    assert Path(result["file"]).is_relative_to(cache)
