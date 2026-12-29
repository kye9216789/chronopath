import importlib.metadata
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

import chronopath as cp

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("first", ["import chronopath", "import chronopath.retime"])
def test_import_order(first):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            first
            + """
import chronopath
from chronopath import retime, retime_module as rt
import chronopath.retime
import chronopath.retime as r
from chronopath.retime import Profile, _grid
import importlib
import inspect

assert inspect.isfunction(retime)
assert chronopath.retime is retime is r is r.retime is rt.retime
assert rt is importlib.import_module("chronopath.retime")
assert rt._grid is _grid
assert r.Profile is Profile
for name in ("Profile", "RetimeResult", "RetimeStatus", "Diagnostics"):
    assert getattr(r, name) is getattr(rt, name)
""",
        ],
        check=True,
    )


def test_version():
    assert cp.__version__ == importlib.metadata.version("chronopath")
    for manifest in (ROOT / "Cargo.toml", ROOT / "bindings/Cargo.toml"):
        assert (
            tomllib.loads(manifest.read_text())["package"]["version"] == cp.__version__
        )
    project = tomllib.loads((ROOT / "bindings/pyproject.toml").read_text())["project"]
    assert project["version"] == cp.__version__


def test_source_version(monkeypatch, tmp_path):
    def missing(name):
        assert name == "chronopath"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    monkeypatch.setattr(
        cp, "__file__", str(ROOT / "bindings/python/chronopath/__init__.py")
    )
    assert cp._package_version() == cp.__version__
    monkeypatch.setattr(cp, "__file__", str(tmp_path / "python/chronopath/__init__.py"))
    assert cp._package_version() == "0+unknown"
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text('[project]\nname = "other"\nversion = "9.8.7"')
    assert cp._package_version() == "0+unknown"
    manifest.write_text('[project]\nname = "chronopath"\nversion = "9.8.7"')
    assert cp._package_version() == "9.8.7"
