#!/usr/bin/env python3
"""Write a demonstration replay package: swimmers in a wide tank whose glucose spreads as fast as in water. Invented.

    python3 -I tools/make_demo_wide_tank.py FOLDER [--small]

Writes one source package into FOLDER/demo-wide-tank (or, with --small, FOLDER/demo-wide-tank-small, for the test),
the same bytes on every make: the demonstration swimmers' tool (tools/make_demo_swimmers.py) set for its world "wide"
(docs/spatial_replay_v2/DEMO_SWIMMERS.md, "Fields with depth"). Every number is invented but the rate the glucose
spreads at, a textbook figure; it is not a run of Cells' engine and not a result. Standard library only.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_demo_swimmers  # noqa: E402

if __name__ == "__main__":
    sys.exit(make_demo_swimmers.main(world="wide"))
