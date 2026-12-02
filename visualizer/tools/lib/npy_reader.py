"""Read NumPy's .npy and .npz files with the standard library only: the engine's reader, given here.

The reader is the engine's module cells.records.spatial_replay_npy
(src/cells/records/spatial_replay_npy.py), beside the spatial replay contract's validator, which
reads a source package's .npz members with it. This file puts the repository's src on the path and
gives every name of that module as its own, so that the run adapters and the tests that import
`npy_reader` or `lib.npy_reader` read with the one reader. Standard library only: importing
cells.records loads neither NumPy nor JAX.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
SRC = str(Path(__file__).resolve().parents[3] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cells.records import spatial_replay_npy as _reader  # noqa: E402

globals().update({k: v for k, v in vars(_reader).items() if not k.startswith("__")})
