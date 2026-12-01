#!/usr/bin/env python3
"""Check a spatial replay package, v2, at either level: a command line over the engine's validator.

    python3 -I tools/check_replay_package.py FOLDER [FOLDER ...] [--json]
    python3 -I tools/check_replay_package.py --codes

The contract's one Python validator is the engine's module cells.records.spatial_replay_validate
(src/cells/records/spatial_replay_validate.py), where the recorder and the engine's tests import it
(SPECIFICATION.md, section 3.2; FOR_THE_LEAD.md, question 8). This file puts the repository's src on
the path, gives every name of that module as its own, so that the tools that import this file
(`import check_replay_package as checker`) find them all, and runs its main. Its options, exit
status and report are the module's. Standard library only: importing cells.records loads neither
NumPy nor JAX.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
SRC = str(Path(__file__).resolve().parents[2] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cells.records import spatial_replay_validate as _validator  # noqa: E402

globals().update({k: v for k, v in vars(_validator).items() if not k.startswith("__")})

if __name__ == "__main__":
    sys.exit(_validator.main())
