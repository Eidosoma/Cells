"""FR-61 and FR-62's restart across two processes under X2 (docs/ROTARY_LOAD_DESIGN.md §15), tier 3.

The rotary-load protocol's B3 and its TABLE.md §3's registered path: world C, world B's turned
rotor and pool on @3 alone (tests/unit/test_rotary_load_runs.py's world B without the compartments'
declaration, the form a registered run takes), runs under X2; its checkpoint at the breakpoint,
X2's record with it, is written to a snapshot and loaded in a second process, which compiles its
programs again, runs to the end and writes its final checkpoint. Its state and X2's record are the
whole run's, bit for bit. That rests on programs compiled again giving the same bits (one machine,
one thread, one build), which this row shows before the registration tag, as the protocol owes.
(In one process a restart is world B's row in test_rotary_load_runs.py, and X2's record across
one is its own tests'.) The end-of-run pairs give X2's pair for the energy ledger.

Its reason: the registered restart's path, owed by the protocol (B3). Its seconds: about 370 to
430, measured on one CPU beside other jobs, nearly all of it X2's compile in each process; so it is
in tier 3 (the lead's ruling of 29 November 2026), run weekly and deliberately before the
registration tag.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from cells.definitions.energy_check_spec import CHECK_ID
from cells.definitions.specs import parse_spec
from cells.execution.ledger_pairs import end_pairs
from cells.execution.runner import run
from cells.records.io import load_snapshot, write_snapshot
from tests.unit.test_rotary_load_runs import BREAK, same_state, world_b

ROOT = Path(__file__).resolve().parents[2]


def world_c():
    """World B's cell and pool on @3 alone, without the compartments' declaration: the form a
    registered run takes, and the smaller program for X2's two compiles."""
    raw = world_b()
    m = raw["model"]
    m["id"] = m.pop("inner_model")
    m.pop("operators")
    return raw


def with_x2(raw):
    out = copy.deepcopy(raw)
    out["execution"]["energy_check"] = {"check": CHECK_ID, "integration_error_cap": 2e-3}
    return out


SECOND_PROCESS = """
import sys
from pathlib import Path

from cells.execution.runner import run
from cells.records.io import load_snapshot, write_snapshot

root = Path(sys.argv[1])
saved = load_snapshot(root / "breakpoint")
result = run(saved.spec, saved.checkpoint)
write_snapshot(root / "final", result.spec, result.final)
print("done")
"""


def test_the_restart_across_two_processes_continues_bit_for_bit_with_its_x2_record(tmp_path):
    """World C (world B's turned rotor and pool on @3 alone) under X2, the protocol's B3: the
    registered path, the checkpoint at the breakpoint, X2's record with it, written to a snapshot
    and loaded in a second process that compiles its programs again, ends bit for bit where the
    whole run ends, X2's record included. (In one process a restart is world B's row above, and X2's
    record across one is its own tests'.) The end-of-run pairs give X2's pair for the energy
    ledger. One X2 compile in each process, both in the built-in registries, as the registered
    path's: about 370 to 430 s, nearly all of it the two compiles."""
    spec = parse_spec(with_x2(world_c()))
    whole = run(spec)
    checkpoint = whole.checkpoint_at(BREAK)
    pairs = end_pairs(whole)
    assert abs(pairs["energy"][0]) <= pairs["energy"][1]
    write_snapshot(tmp_path / "breakpoint", spec, checkpoint)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
    )
    done = subprocess.run(
        [sys.executable, "-B", "-c", SECOND_PROCESS, str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=1200, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-4000:]
    saved = load_snapshot(tmp_path / "final")
    assert saved.checkpoint.step_index == whole.final.step_index
    assert same_state(whole.final.state, saved.checkpoint.state)
    assert whole.final.energy_check.same(saved.checkpoint.energy_check)
    json.dumps(saved.checkpoint.energy_check.to_dict())  # A finite record, as stored.


def test_scheduled_bath_switch_beside_rotor_passes_step_doubled_x2():
    """FR-81 Arm 1a under step-doubled X2 across both scheduled bath switches, agreeing bit for bit
    with the non-X2 device-checked trajectory."""
    from tests.unit import test_rotary_load_runs as rlr

    spec_1a = parse_spec(rlr._world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012))
    _, _, res_1a = rlr.device_run(spec_1a)
    raw_1a_x2 = rlr._with_x2(rlr._world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012))
    res_1a_x2 = run(parse_spec(raw_1a_x2))
    assert res_1a_x2.final.energy_check.counted_q.size > 0
    assert same_state(res_1a.final.state, res_1a_x2.final.state)
