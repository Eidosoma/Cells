"""B5 of FR-3's milestone 1, the runner's arm: dt L > 1 is refused at run time (§4.2).

Criteria fixed before any code (/mnt/workspaces/Cells/site-occupancy-m1-20261115-01/HANDOFF.md):
a world whose binding rate makes h max L exceed 1/2 (dt L > 1) fails the runner, and the model's
own checked step refuses the step and returns its start state bit for bit; the same world with a
slower k_on is admitted by the checked step. This file holds the runner's refusal; the checked
step's arm is test_site_occupancy_stage_step.py (split from this file for the 90 s cap). One
compile: not tier 1.
"""

import jax
import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution.errors import NumericalError
from cells.execution.runner import run
from cells.execution.windows import WindowPolicy, iter_windows
from cells.records.io import load_snapshot, write_snapshot
from cells.registry.models import get_model
from tests.unit.test_liquid_routing_wash_form import (
    FR91_CAPACITY,
    _fr91_numpy_rollout,
    energy,
    fr91_ode_reference,
    fr91_world,
)
from validation.tissue import site_occupancy_fixtures as sfx
from validation.tissue import wash_schedule_fixtures as wfx

jax.config.update("jax_enable_x64", True)

DT = 1e-3


def world(k_on):
    # Free sites R ~ 8e-5 fmol in a 1 pL node: L_n = k_on R / V and L_R = k_on c; with c = 1e-3 mM
    # a k_on of 2e6 /mM/s gives dt L_R = 2.
    pops = [sfx.population("out", k_on=k_on, k_off=k_on * 1e-6)]
    return parse_spec(sfx.face_free_sites(pops, end=0.005, dt=DT))


def test_dt_L_above_one_is_refused_at_run_time():
    with pytest.raises(NumericalError):
        run(world(2e6))


def test_fr91_replacement_with_site_internalisation_compiled_and_restart(tmp_path):
    """FR-91 compiled CPU JAX qualification (one compiled 5-step window program, ~22 s added cold
    on one core, shared across wash-down, step-up, and exact-event-time checkpoint/restart; D224
    reason: exercises the compiled composite step, host ledger checks on every row, and bitwise
    checkpoint/restart parity right at t_ev):
    - Wash-down to low concentration and step-up replacement to higher concentration both run
      through the full compiled composite windowed runner;
    - Exact agreement with NumPy rollout and independent SciPy DOP853 ODE reference before and
      after t_ev = 0.05 s, < 1e-12 material and energy closure at every row;
    - Exact bit-for-bit checkpoint/restart parity when stopping and restarting right AT t_ev, both
      in-process and via on-disk snapshot, for wash-down and step-up."""
    policy = WindowPolicy(5, "checkpoints", "host")

    def run_all(spec, checkpoint=None):
        wins = list(iter_windows(spec, policy, checkpoint))
        times = np.concatenate(
            [np.asarray(wins[0].times, dtype=float)]
            + [np.asarray(w.times, dtype=float)[1:] for w in wins[1:]]
        )
        history = type(wins[0].history)(
            *(
                np.concatenate(
                    [np.asarray(getattr(wins[0].history, f))]
                    + [np.asarray(getattr(w.history, f))[1:] for w in wins[1:]]
                )
                for f in wins[0].history._fields
            )
        )
        return wins, times, history

    configs = (
        ("wash_down", dict(c0_mM=2e-3, theta0=0.6, c_in_mM=1e-7, fraction=0.9)),
        ("step_up", dict(c0_mM=5e-5, theta0=0.05, c_in_mM=5e-3, fraction=0.9)),
    )
    for name, cfg in configs:
        raw = fr91_world(**cfg)
        spec = parse_spec(raw)
        wins, times, h = run_all(spec)  # Full compiled CPU JAX rollout + host checks on every row.
        assert len(wins) == 2 and np.isclose(wins[0].final.time, 0.05), name
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
        k_ev = int(np.flatnonzero(np.isclose(times, 0.05))[0])
        s = list(spec.model.species_ids).index(wfx.TRACER)
        w = [c.id for c in spec.model.extracellular].index("well")
        c = [cell.id for cell in spec.model.cells].index("specimen")

        # Row at t_ev is strictly pre-event; next row has applied == 1.
        assert int(h.routing_events_applied[k_ev, 0]) == 0, name
        assert int(h.routing_events_applied[k_ev + 1, 0]) == 1, name
        assert float(h.routing_removed_fmol[k_ev, s, w]) == 0.0, name

        n_free = float(p.extracellular_amount_reference[s, w]) + h.extracellular_amount_increment[
            :, s, w
        ]
        n_cell = float(p.amount_reference[s, c]) + h.amount_increment[:, s, c]
        bound = float(p.site_bound_anchor_fmol[0]) + h.site_bound_increment_fmol[:, 0]
        free_sites = float(p.site_free_anchor_fmol[0]) + h.site_free_increment_fmol[:, 0]
        internalised = h.site_internalised_fmol[:, 0]
        bound_net = h.site_bound_net_fmol[:, 0]
        sink = h.routing_sink_fmol[:, s, 0]
        inlet = h.routing_inlet_supplied_fmol[:, s, 0]

        # Moiety, material conservation, and energy closure (< 1e-12) at EVERY row.
        assert np.max(np.abs(free_sites + bound - FR91_CAPACITY)) <= 1e-15, name
        total = n_free + bound + n_cell + sink - inlet
        assert np.max(np.abs(total - total[0])) <= 1e-12, name
        for k in range(times.size):
            row = model.STATE_TYPE(*(getattr(h, f)[k] for f in model.STATE_TYPE._fields))
            res, lim, _ = energy(spec, model, row, p, steps=max(k, 1))
            assert abs(res) <= lim and abs(res) <= 1e-12, (name, k, res, lim)

        # Compiled CPU JAX matches NumPy rollout to rounding and independent SciPy ODE reference.
        _, _, _, _, np_hist, _ = _fr91_numpy_rollout(raw)
        np_free = float(p.extracellular_amount_reference[s, w]) + np.asarray(
            np_hist.extracellular_amount_increment
        )[:, s, w]
        np_bound = float(p.site_bound_anchor_fmol[0]) + np.asarray(
            np_hist.site_bound_increment_fmol
        )[:, 0]
        np_cell = float(p.amount_reference[s, c]) + np.asarray(np_hist.amount_increment)[:, s, c]
        got = np.column_stack([n_free, bound, n_cell])
        np.testing.assert_allclose(
            got, np.column_stack([np_free, np_bound, np_cell]), rtol=1e-13, atol=1e-15
        )
        ref = fr91_ode_reference(times, c_cell_mM=1e-6, t_ev=0.05, **cfg)
        assert np.max(np.abs(got - ref)) <= 5e-7, (name, np.max(np.abs(got - ref)))

        # Post-event physics: wash-down dissociates, step-up binds, internalisation continues.
        assert internalised[k_ev] > 0.0 and internalised[-1] > internalised[k_ev], name
        assert n_cell[-1] > n_cell[k_ev] > n_cell[0], name
        if name == "wash_down":
            assert n_free[k_ev + 1] < 0.25 * n_free[k_ev]
            assert bound_net[-1] < bound_net[k_ev]
        else:
            assert n_free[k_ev + 1] > 20.0 * n_free[k_ev]
            assert bound[-1] > bound[k_ev] and bound_net[-1] > bound_net[k_ev]
            assert (internalised[-1] - internalised[k_ev]) > (internalised[k_ev] - internalised[0])

        # Exact bit-for-bit checkpoint/restart parity RIGHT AT t_ev (in-process and snapshot).
        ckpt = wins[0].final
        assert ckpt.step_index == k_ev and int(ckpt.state.routing_events_applied[0]) == 0, name
        assert float(ckpt.state.site_internalised_fmol[0]) > 0.0, name
        _, _, resumed_h = run_all(spec, ckpt)
        for field in h._fields:
            assert (
                getattr(resumed_h, field).tobytes()
                == getattr(h, field)[ckpt.step_index :].tobytes()
            ), (name, "in-process", field)
        if name == "wash_down":
            snap_dir = tmp_path / "fr91-ckpt"
            write_snapshot(snap_dir, spec, ckpt)
            loaded = load_snapshot(snap_dir)
            _, _, disk_h = run_all(loaded.spec, loaded.checkpoint)
            for field in h._fields:
                assert (
                    getattr(disk_h, field).tobytes()
                    == getattr(h, field)[ckpt.step_index :].tobytes()
                ), (name, "snapshot", field)
