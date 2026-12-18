"""Backend selection without requiring a second compiler or compiling Ember."""

import functools

import pytest

import ember_backend as backend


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


def activate(monkeypatch, package, version, counts="3 2"):
    driver = package / "driver"
    driver.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "Mojo {version} (test)"\n'
        f'else echo "{counts}"\nfi\n'
    )
    driver.chmod(0o700)
    monkeypatch.setenv("MODULAR_MOJO_MAX_DRIVER_PATH", str(driver))


def test_install_alone_keeps_stock(package, monkeypatch):
    monkeypatch.setenv("PATH", str(package))
    (package / "ember-mojo").touch()
    assert backend.select() == backend.Selection(package, False, "1.2.0", None)
    activate(monkeypatch, package, "1.2.0+ember.5")
    assert backend.select().root == package  # frozen until interpreter restart
    with pytest.raises(RuntimeError, match="Mojo driver changed"):
        backend.select().check_driver()


def test_prebuilt_extension_requires_explicit_rebuild(package, monkeypatch):
    activate(monkeypatch, package, "1.2.0+ember.5")
    (package / "ember/_ext.so").touch()
    with pytest.raises(ImportError, match="prebuilt"):
        backend.extension(backend.select())


@pytest.mark.parametrize("version", [None, "1.2.0+ember.4"])
def test_unsupported_generic_rejected(package, monkeypatch, version):
    if version:
        activate(monkeypatch, package, version)
        selected = backend.select()
        assert not selected.generic and selected.root != package
        backend.select.cache_clear()
    monkeypatch.setenv("EMBER_MAP_BACKEND", "generic")
    with pytest.raises(ValueError, match="require"):
        backend.select()


def test_reject_invalid_or_incapable_driver(package, monkeypatch):
    monkeypatch.setenv("EMBER_MAP_BACKEND", "typo")
    with pytest.raises(ValueError, match="EMBER_MAP_BACKEND"):
        backend.select()
    monkeypatch.setenv("EMBER_MAP_BACKEND", "auto")
    activate(monkeypatch, package, "1.2.0+ember.5", "2 3")
    with pytest.raises(ValueError, match="inference check"):
        backend.select()


def test_overlay_isolation_and_reuse(package, monkeypatch):
    activate(monkeypatch, package, "1.2.0+ember.5")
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
