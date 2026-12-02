"""The names, limits and shared rules of the spatial replay contract, v2: the engine's table.

The table is the engine's module cells.records.spatial_replay_contract
(src/cells/records/spatial_replay_contract.py), beside the contract's validator. This file puts the
repository's src on the path and gives every name of that module as its own, so that the tools that
import `lib.replay_contract` read the one table (src/spatial/contract.js is the reader's copy, and a
test holds the two equal). Standard library only.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
SRC = str(Path(__file__).resolve().parents[3] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cells.records import spatial_replay_contract as _contract  # noqa: E402

globals().update({k: v for k, v in vars(_contract).items() if not k.startswith("__")})
