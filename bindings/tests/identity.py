"""Verify the extension actually imported by the isolated interpreter."""
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

from chronopath import _native

wheel = Path(sys.argv[1])
loaded = Path(_native.__file__).resolve()
assert loaded.is_relative_to(Path(sys.prefix).resolve())
with ZipFile(wheel) as archive:
    assert archive.read('chronopath/' + loaded.name) == loaded.read_bytes()
print('wheel', sha256(wheel.read_bytes()).hexdigest())
print('loaded', sha256(loaded.read_bytes()).hexdigest(), loaded.name, _native.has_metal())
