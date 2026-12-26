"""Backend selection without requiring a second compiler or compiling Ember."""

import functools
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import ember_backend as backend

# The SDK build whose generic maps Ember supports with Mojo 1.3.0.
SDK = "1.3.0+ember.1"


@pytest.fixture
def package(monkeypatch, tmp_path):
    root = tmp_path / "installed"
    (root / "ember/ops").mkdir(parents=True)
    (root / "ember/_ext.mojo").write_text("# original extension\n")
    (root / "ember/map_generic.mojo.in").write_text("# inferred callback\n")
    (root / "ember/ops/map.mojo").write_text(
        f"# preamble\n{backend._BEGIN}\n# generated body\n{backend._END}\n# footer\n"
    )
    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend, "_HERE", root)
    # Leave any selections made by other tests and their loaded modules intact.
    monkeypatch.setattr(backend, "select", functools.cache(backend.select.__wrapped__))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("MODULAR_MOJO_MAX_DRIVER_PATH", raising=False)
    monkeypatch.delenv("EMBER_MAP_BACKEND", raising=False)
    return root


@pytest.fixture
def supported():
    assert backend._SUPPORTED == {SDK}


def activate(monkeypatch, package, version, counts="3 2"):
    driver = package / "driver"
    driver.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "Mojo {version} (test)"\n'
        f'else echo "{counts}"\nfi\n'
    )
    driver.chmod(0o700)
    monkeypatch.setenv("MODULAR_MOJO_MAX_DRIVER_PATH", str(driver))


def test_install_alone_keeps_stock(package, supported, monkeypatch):
    monkeypatch.setenv("PATH", str(package))
    (package / "ember-mojo").touch()
    assert backend.select() == backend.Selection(package, False, "1.3.0", None)
    activate(monkeypatch, package, SDK)
    assert backend.select().root == package  # frozen until interpreter restart
    with pytest.raises(RuntimeError, match="Mojo driver changed"):
        backend.select().check_driver()


def test_prebuilt_extension_requires_explicit_rebuild(package, supported, monkeypatch):
    activate(monkeypatch, package, SDK)
    (package / "ember/_ext.so").touch()
    with pytest.raises(ImportError, match="prebuilt"):
        backend.extension(backend.select())


# Only the exact supported build selects generic maps; the Mojo 1.2.0 SDK, other
# 1.3.0 builds and the official compiler fall back to generated maps.
@pytest.mark.parametrize(
    "version",
    [None, "1.2.0+ember.5", "1.3.0", "1.3.0+ember.0", "1.3.0+ember.2", "1.3.0+ember.1.dev1"],
)
def test_unsupported_generic_rejected(package, monkeypatch, version):
    if version:
        activate(monkeypatch, package, version)
        selected = backend.select()
        assert not selected.generic and selected.root != package
        backend.select.cache_clear()
    monkeypatch.setenv("EMBER_MAP_BACKEND", "generic")
    with pytest.raises(ValueError, match="require"):
        backend.select()


def test_reject_invalid_or_incapable_driver(package, supported, monkeypatch):
    monkeypatch.setenv("EMBER_MAP_BACKEND", "typo")
    with pytest.raises(ValueError, match="EMBER_MAP_BACKEND"):
        backend.select()
    monkeypatch.setenv("EMBER_MAP_BACKEND", "auto")
    activate(monkeypatch, package, SDK, "2 3")
    with pytest.raises(ValueError, match="inference check"):
        backend.select()


def test_overlay_isolation_and_reuse(package, supported, monkeypatch):
    activate(monkeypatch, package, SDK)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    source = "ember/ops/map.mojo"
    original = (package / source).read_bytes()
    chosen = backend.select()
    assert chosen.generic and chosen.root != package
    transformed = (chosen.root / source).read_text()
    assert "# inferred callback" in transformed and "# footer" in transformed
    assert "# generated body" not in transformed
    backend.select.cache_clear()
    assert backend.select() == chosen
    monkeypatch.setenv("EMBER_MAP_BACKEND", "generated")
    backend.select.cache_clear()
    control = backend.select()
    assert not control.generic and control.root not in (package, chosen.root)
    assert (control.root / source).read_bytes() == original
    monkeypatch.setenv("EMBER_MAP_BACKEND", "generic")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    backend.select.cache_clear()
    masked = backend.select()
    assert masked.root != chosen.root
    (package / "ember/map_generic.mojo.in").write_text("# revised template\n")
    backend.select.cache_clear()
    assert backend.select().root != masked.root
    assert (package / source).read_bytes() == original


@pytest.mark.parametrize("sdk", [False, True])
def test_spark_prebuilt_identity(package, supported, monkeypatch, sdk):
    folder = package / "ember"
    binary = folder / "_ext.so"
    manifest = folder / "_ext.spark.json"
    sentinel = folder / ".spark-incomplete"
    library = package / "libspark.so"
    library.write_bytes(b"collector")
    if sdk:
        activate(monkeypatch, package, SDK)
    selected = backend.select()

    def compile_extension(command, *, check):
        assert check and command[0] == "build"
        assert command[1] == str(selected.root / "ember/_ext.mojo")
        assert command[command.index("-D") + 1] == "EMBER_SPARK=1"
        assert command[command.index("-Xlinker") + 1] == str(library)
        Path(command[-1]).write_bytes(b"instrumented")

    monkeypatch.setattr("mojo.run.subprocess_run_mojo", compile_extension)
    assert backend.instrumented_extension(selected) is None
    with pytest.raises(ValueError, match="staging"):
        backend.build_instrumented(library)
    sentinel.touch()
    backend.build_instrumented(library)
    with pytest.raises(FileExistsError):
        backend.build_instrumented(library)
    with pytest.raises(ImportError, match="Incomplete"):
        backend.instrumented_extension(selected)
    sentinel.unlink()
    assert backend.instrumented_extension(selected) == binary

    for path in (library, binary, manifest, folder / "ops/map.mojo"):
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ImportError):
            backend.instrumented_extension(selected)
        path.unlink()
        with pytest.raises(ImportError):
            backend.instrumented_extension(selected)
        path.write_bytes(original)
    assert backend.instrumented_extension(selected) == binary

    if sdk:
        monkeypatch.setenv("EMBER_MAP_BACKEND", "generated")
        backend.select.cache_clear()
        with pytest.raises(ImportError):
            backend.instrumented_extension(backend.select())
        monkeypatch.delenv("MODULAR_MOJO_MAX_DRIVER_PATH")
    else:
        activate(monkeypatch, package, SDK)
    backend.select.cache_clear()
    with pytest.raises(ImportError):
        backend.instrumented_extension(backend.select())

    manifest.unlink()
    binary.unlink()
    with pytest.raises(ImportError):
        backend.instrumented_extension(backend.select())


class Install:
    """An installed extension whose file holds "cpu" or "gpu" instead of code."""

    def __init__(self, folder, monkeypatch):
        self.library = folder / "_ext.hash-0123.so"
        self.library.write_text("cpu")
        self.visible, self.result, self.builds = False, "gpu", 0
        spec = SimpleNamespace(origin=str(self.library))
        monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: spec)
        monkeypatch.setattr(backend, "_gpu_visible", lambda: self.visible)
        monkeypatch.setattr("mojo.run.subprocess_run_mojo", self.build)

    def build(self, command, **_):
        self.builds += 1
        if self.result == "error":
            raise subprocess.CalledProcessError(1, "mojo", stderr=b"no space left")
        output = Path(command[command.index("-o") + 1])
        output.write_text("partial")
        time.sleep(0.1)
        output.write_text(self.result)

    def start(self, visible):
        """Import Ember in a new process: the loaded build and the warnings."""
        self.visible = visible
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            failure = backend.repair_cpu_build()
            loaded = self.library.read_text()
            if loaded == "cpu":
                backend.check_cpu_build(self.library, failure)
        return loaded, [str(w.message) for w in caught]


@pytest.fixture
def install(tmp_path, monkeypatch):
    return Install(tmp_path, monkeypatch)


def test_cpu_build_is_repaired_once_a_gpu_is_visible(install):
    assert install.start(visible=False) == ("cpu", [])
    assert install.start(visible=True) == ("gpu", [])
    assert install.start(visible=False) == ("gpu", [])
    assert install.start(visible=True) == ("gpu", [])
    assert install.builds == 1
    # Someone deletes the file, and the importer compiles it without a GPU.
    time.sleep(0.05)
    install.library.write_text("cpu")
    assert install.start(visible=False) == ("cpu", [])
    assert install.start(visible=True) == ("gpu", [])
    assert install.builds == 2


def test_unsupported_gpu_is_tried_once(install):
    install.result = "cpu"
    for _ in range(2):
        assert install.start(visible=False) == ("cpu", [])
        loaded, messages = install.start(visible=True)
        assert loaded == "cpu"
        assert len(messages) == 1 and "found no GPU it supports" in messages[0]
    assert install.builds == 1


def test_failed_repair_is_tried_once(install):
    install.result = "error"
    for _ in range(2):
        assert install.start(visible=False) == ("cpu", [])
        loaded, messages = install.start(visible=True)
        assert loaded == "cpu"
        assert len(messages) == 1 and "no space left" in messages[0]
        assert str(install.library) in messages[0]
    assert install.builds == 1


def test_unmarked_cpu_build_warns(install):
    loaded, messages = install.start(visible=True)
    assert loaded == "cpu"
    assert len(messages) == 1 and f"{install.library} was compiled" in messages[0]
    assert "Delete this file" in messages[0]
    assert install.builds == 0


def test_processes_started_together_repair_once(install):
    install.start(visible=False)
    install.visible = True
    with ThreadPoolExecutor(4) as pool:
        starts = [pool.submit(backend.repair_cpu_build) for _ in range(4)]
        while not all(start.done() for start in starts):
            assert install.library.read_text() in ("cpu", "gpu")
        assert [start.result() for start in starts] == [""] * 4
    assert install.builds == 1
    assert install.library.read_text() == "gpu"
