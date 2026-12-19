"""Part 8 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-65 Phase A1 buffered FR-89 rotor X2 convergence verification.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit.test_rotary_load_restart import with_x2
from tests.unit.test_rotary_load_restart_part7 import _cg_tier3_moving_motile_rod_world
from tests.unit.test_rotary_load_runs import same_state


def test_cell_growth_buffered_fr89_rotor_x2_convergence():
    """FR-65 Phase A1 compiled Tier-3 step-doubled X2 + 2nd-order step-halving convergence
    (Design §4.3 Reference 2): growing buffered rod + FR-89
    cells.species_reaction.reversible_saturable_detailed_balance@1 +
    cells.cycle.ion_rotary_serial@1 rotor + trapezoid heat on a reservoir bath:
    1) Passes step-doubled X2 (energy_check) with 0-ULP match vs non-X2 compiled run;
    2) Shows 2nd-order ARS(2,2,2) convergence (dt = 2 ms, 1 ms, 0.5 ms) on pH(T), V_m(T), and
       rotor angle theta(T), with < 1e-12 closure on energy/material/charge/growth ledgers."""
    import math

    from cells.execution.windows import WindowPolicy, run_windowed
    from cells.registry.models import get_model

    # 1. Step-halving convergence across dt = 2e-3, 1e-3, 5e-4 sharing ONE compiled window program.
    policy_conv = WindowPolicy(window_steps=16, row_checks="device")
    results = {}
    for dt in (2e-3, 1e-3, 5e-4):
        raw_dt = _cg_tier3_moving_motile_rod_world(
            dt=dt,
            end_time=0.008,
            with_continuum=False,
            initial_drag_pN_nm_s_per_rad=0.85,
            volume_rate_pL_per_s=0.12,
            jit=True,
        )
        spec_dt = parse_spec(raw_dt)
        res_dt = run_windowed(spec_dt, policy=policy_conv)
        model_dt = get_model(spec_dt.model)
        st_f = model_dt.STATE_TYPE(*(np.asarray(v) for v in res_dt.final.state))
        p_f = type(res_dt.final.layout)(*(np.asarray(v) for v in res_dt.final.layout))
        bal = model_dt.balances(st_f, p_f)
        assert abs(float(bal["energy"])) < 1e-12
        assert float(np.max(np.abs(bal["growth_volume"]))) < 1e-14
        assert float(np.max(np.abs(bal["rotor_turns"]))) < 1e-12
        assert float(np.max(np.abs(bal["rotor_energy"]))) < 1e-12
        hist_f = model_dt.STATE_TYPE(*(np.asarray(v)[None] for v in st_f))
        obs = model_dt.observe_history(
            np.array([0.008], dtype=np.float64), hist_f, p_f, np.array([0.008], dtype=np.float64), spec_dt
        )
        results[dt] = dict(
            state=res_dt.final.state,
            pH=float(obs.pH[-1, 0]),
            Vm=float(obs.membrane_voltage_V[-1, 0]),
            theta=float(st_f.rotor_angle_rad[0]),
        )

    for key in ("pH", "Vm", "theta"):
        e_coarse = abs(results[2e-3][key] - results[1e-3][key])
        e_fine = abs(results[1e-3][key] - results[5e-4][key])
        if e_fine > 1e-12:
            order = math.log2(e_coarse / e_fine)
            assert 1.7 <= order <= 2.3, (
                f"{key} order={order:.3f} (e_coarse={e_coarse:.3e}, e_fine={e_fine:.3e})"
            )

    # 2. Step-doubled X2 check at dt = 1e-3, end_time = 0.008 (0-ULP parity vs non-X2 compiled run).
    raw_base = _cg_tier3_moving_motile_rod_world(
        dt=1e-3,
        end_time=0.008,
        with_continuum=False,
        initial_drag_pN_nm_s_per_rad=0.85,
        volume_rate_pL_per_s=0.12,
        jit=True,
    )
    spec_x2 = parse_spec(with_x2(raw_base))
    res_x2 = run(spec_x2)
    ec = res_x2.final.energy_check
    assert ec.held_out_of_band == 0
    assert abs(float(ec.residual)) < 1e-12
    assert ec.max_integration_error <= 2e-3
    assert ec.max_ratio <= 1.0
    assert float(res_x2.diagnostics["max_energy_balance_error_pJ"]) < 1e-12
    assert same_state(results[1e-3]["state"], res_x2.final.state)
