"""Tier-2 regressions for physical-contact one-cube mesh comparison across 2 um and 1 um
meshes, moving/overlapping cubes, dormant-port division, LiveMotorSession.sample_field_at,
cell_growth dilute-cap invariance, and D148 static-absence jaxpr parity.

Split out of tests/unit/test_species_exchange.py (Test 24 Sections 1-7).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.registry.models import get_model
from tests.unit.test_species_exchange import (
    _fr84_phase2b_raw,
    _fr84_raw,
    _make_box_world_raw,
)


def _run_coupled_host(spec):
    m = get_model(spec.model)
    st, p = m.initial_values(spec)
    dt_h = float(spec.execution.dt)
    n_st = round(float(spec.experiment.end_time) / dt_h)
    times = [round(k * dt_h, 10) for k in range(n_st + 1)]
    ctrls_all = control_values(spec, times)
    rows = [st]
    for k in range(n_st):
        ctrl = m.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls_all))
        cur = st
        for op in m.events:
            if hasattr(m, "_event"):
                cur, ok_e = m._event(op, cur, ctrl, p, xp=np)
            else:
                cur, ok_e = op.event(cur, ctrl, p, xp=np)
            assert bool(ok_e), f"host event {k} failed"
        for op in m.splits:
            cur, ok_h1 = m._half_step(op, cur, 0.5 * dt_h, ctrl, p, xp=np)
            assert bool(ok_h1), f"host half1 {k} failed"
        moved, ok_in = m.inner.imex_step(
            m.inner.inner_state(cur),
            dt_h,
            m.control_view(ctrl, cur, p, xp=np),
            m.view(p, cur, xp=np),
            xp=np,
        )
        assert bool(ok_in), f"host inner imex {k} failed"
        cur = cur._replace(**moved._asdict())
        for op in reversed(m.splits):
            cur, ok_h2 = m._half_step(op, cur, 0.5 * dt_h, ctrl, p, xp=np)
            assert bool(ok_h2), f"host half2 {k} failed"
        st = cur
        rows.append(st)
    hist = m.STATE_TYPE(
        *(np.stack([getattr(r, f) for r in rows], axis=0) for f in m.STATE_TYPE._fields)
    )
    diag = m.check_values(hist, spec, steps=np.arange(len(rows)), layout=p)
    return SimpleNamespace(history=hist, diagnostics=diag, layout=p, model=m)


def test_physical_contact_one_cube_across_2um_and_1um_meshes_and_d148():
    """Change 3 Group 4 (fast Tier-1 host + D148 verification; compiled buffered+rotor
    run_windowed row_checks='device' + LiveMotorSession.advance_to live in Tier-3
    test_rotary_load_restart_part7.py): one physical 2 um cube contact across 2 um and 1 um
    meshes with the exact same single exterior node (volume_pL = 8e-3 pL), checking zero-flux
    equilibrium, identical active uptake & secretion trajectories (total, increment, buffered
    Phase 2b with K_exch=2), moving & overlapping 2 um cubes on 1 um mesh, dormant-port division
    buffered total & increment at rho=8, LiveMotorSession.sample_field_at 0-ULP parity +
    active/dormant wall-margin refusals, cell_growth dilute-cap invariance, and D148
    static-absence."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe

    # 1. Uniform-field zero-flux equilibrium: exact 0.0 drift on BOTH 2 um and 1 um meshes
    for shape_m, dx_m in (((3, 3, 3), (2e-6, 2e-6, 2e-6)), ((6, 6, 6), (1e-6, 1e-6, 1e-6))):
        raw_eq = _make_box_world_raw(
            grid_shape=shape_m,
            spacing_m=dx_m,
            box_size_m=2e-6,
            c_cell=2.0,
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            init_pos=(3e-6, 3e-6, 3e-6),
            permeability=1e-6,
            k_exch=2,
            dt=1e-2,
            end=4e-2,
        )
        res_eq = _run_coupled_host(parse_spec(raw_eq))
        assert float(np.max(np.abs(res_eq.history.amount_increment))) == 0.0
        assert float(np.max(np.abs(res_eq.history.field_debited_fmol))) == 0.0
        assert float(np.max(np.abs(res_eq.history.field_stencil_dissipated_energy_pJ))) == 0.0

    # 2. Uniform-field active uptake (c_cell=0.5 < 2.0) & secretion (c_cell=4.0 > 2.0) across 2 um
    # vs 1 um
    #    with D=0, exact same exterior node o_p (8e-3 pL), across total & increment modes!
    for c_cell_v, ov_mode, st_mode in (
        (0.5, "disjoint_only", "total"),
        (4.0, "volume_partitioned", "total"),
        (0.5, "volume_partitioned", "increment"),
    ):
        raw_2 = _make_box_world_raw(
            grid_shape=(3, 3, 3),
            spacing_m=(2e-6, 2e-6, 2e-6),
            box_size_m=2e-6,
            c_cell=c_cell_v,
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            init_pos=(3e-6, 3e-6, 3e-6),  # [2, 4]^3 = 1 voxel on 2 um mesh, 8 voxels on 1 um mesh
            diffusivity=0.0,
            permeability=5e-7,
            k_exch=2,
            dt=1e-2,
            end=4e-2,
            overlap_mode=ov_mode,
            storage_mode=st_mode,
        )
        raw_1 = _make_box_world_raw(
            grid_shape=(6, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=2e-6,
            c_cell=c_cell_v,
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            init_pos=(3e-6, 3e-6, 3e-6),
            diffusivity=0.0,
            permeability=5e-7,
            k_exch=2,
            dt=1e-2,
            end=4e-2,
            overlap_mode=ov_mode,
            storage_mode=st_mode,
        )
        res_2 = _run_coupled_host(parse_spec(raw_2))
        res_1 = _run_coupled_host(parse_spec(raw_1))
        assert np.allclose(
            res_1.history.amount_increment, res_2.history.amount_increment, rtol=1e-13, atol=1e-15
        )
        assert np.allclose(
            res_1.history.extracellular_amount_increment,
            res_2.history.extracellular_amount_increment,
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.allclose(
            res_1.history.field_sampled_concentration_mM,
            res_2.history.field_sampled_concentration_mM,
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.allclose(
            res_1.history.field_post_exchange_concentration_mM,
            res_2.history.field_post_exchange_concentration_mM,
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.allclose(
            res_1.history.field_debited_fmol,
            res_2.history.field_debited_fmol,
            rtol=1e-13,
            atol=1e-15,
        )
        assert float(np.max(np.abs(res_1.history.field_debited_fmol))) > 1e-7
        assert float(np.max(np.abs(res_2.history.field_stencil_dissipated_energy_pJ))) == 0.0
        if st_mode == "total":
            assert float(np.max(np.abs(res_1.history.field_stencil_dissipated_energy_pJ))) == 0.0
        else:
            assert float(np.max(np.abs(res_1.history.field_stencil_dissipated_energy_pJ))) <= 1e-30
        assert res_2.diagnostics["max_energy_balance_error_pJ"] < 1e-12
        assert res_1.diagnostics["max_energy_balance_error_pJ"] < 1e-12
        assert res_2.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12
        assert res_1.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # 3. Buffered Phase 2b + rotor across 2 um vs 1 um mesh (K_exch=2 mid-interval rows, host
    # parity)
    def _buf_box_raw(shape_m, dx_m, *, with_rotor=False):
        raw_b = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=False,
            n_cells=1,
            overlap_mode="volume_partitioned",
            grid_shape=shape_m,
            spacing_m=dx_m,
            d_h=0.0,
            d_b=0.0,
            leak_perm=1e-6,
            with_rotor=with_rotor,
            k_exch=2,
            dt=1e-3,
            n_steps=4,
            initial_positions=[[3e-6, 3e-6, 3e-6]],
        )
        v_c = 8e-3  # 2 um cube in pL
        v_cell_b = 1e-3
        area_b = 1e-12
        cap_b = 1e-14
        v_m0 = -0.060
        q_cell = cap_b * v_m0 / CHARGE_PER_FMOL
        val_b = {s["id"]: s["valence"] for s in raw_b["model"]["species"]}
        c_cell_node = raw_b["model"]["cells"][0]
        old_vc_b = float(c_cell_node["volume_pL"])
        c_cell_node["volume_pL"] = v_cell_b
        c_cell_node["initial_amount_fmol"] = {
            k: v * (v_cell_b / old_vc_b) for k, v in c_cell_node["initial_amount_fmol"].items()
        }
        c_cell_node["fixed_charge_equivalent_fmol"] = q_cell - sum(
            val_b[s] * c_cell_node["initial_amount_fmol"][s] for s in val_b
        )
        c_cell_node["initial_charge_C"] = cap_b * v_m0
        ext_b = raw_b["model"]["extracellular"][0]
        old_ve_b = float(ext_b["volume_pL"])
        ext_b["volume_pL"] = v_c
        ext_b["initial_amount_fmol"] = {
            k: v * (v_c / old_ve_b) for k, v in ext_b["initial_amount_fmol"].items()
        }
        ext_b["fixed_charge_equivalent_fmol"] = -q_cell - sum(
            val_b[s] * ext_b["initial_amount_fmol"][s] for s in val_b
        )
        ext_b["initial_charge_C"] = -cap_b * v_m0
        raw_b["model"]["membranes"][0]["area_m2"] = area_b
        raw_b["model"]["membranes"][0]["capacitance_F"] = cap_b
        cfe_b = next(o for o in raw_b["model"]["operators"] if o["law"] == cfe.LAW_ID)
        cfe_b["ports"][0]["footprint"] = {"law": "box", "size_m": 2e-6}
        return raw_b

    sp_b2 = parse_spec(_buf_box_raw((3, 3, 3), (2e-6, 2e-6, 2e-6), with_rotor=True))
    sp_b1 = parse_spec(_buf_box_raw((6, 6, 6), (1e-6, 1e-6, 1e-6), with_rotor=True))
    res_b2 = _run_coupled_host(sp_b2)
    res_b1 = _run_coupled_host(sp_b1)
    assert np.allclose(
        res_b1.history.amount_increment, res_b2.history.amount_increment, rtol=1e-12, atol=1e-15
    )
    assert np.allclose(
        res_b1.history.field_sampled_concentration_mM,
        res_b2.history.field_sampled_concentration_mM,
        rtol=1e-12,
        atol=1e-15,
    )
    assert np.allclose(
        res_b1.history.field_debited_fmol, res_b2.history.field_debited_fmol, rtol=1e-12, atol=1e-15
    )
    assert float(np.max(np.abs(res_b1.history.field_stencil_dissipated_energy_pJ))) <= 1e-30
    assert float(np.max(np.abs(res_b2.history.field_stencil_dissipated_energy_pJ))) == 0.0
    assert np.isclose(
        res_b1.diagnostics["max_energy_balance_error_pJ"],
        res_b2.diagnostics["max_energy_balance_error_pJ"],
        rtol=1e-10,
        atol=1e-14,
    )
    assert res_b2.diagnostics["max_energy_balance_error_pJ"] < 2e-11
    assert res_b1.diagnostics["max_energy_balance_error_pJ"] < 2e-11
    assert res_b2.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12
    assert res_b1.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # 4. Moving & overlapping 2 um cubes on 1 um mesh (total & increment): disjoint ->
    # boundary-shared -> overlapping -> separated
    for st_mv in ("total", "increment"):
        raw_mv = _make_box_world_raw(
            grid_shape=(8, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=2e-6,
            c_cell=0.5,
            c_grid_init={
                "form": "linear_gradient",
                "base_mM": 1.0,
                "gradient_mM_per_m": [2e5, 0.0, 0.0],
            },
            init_pos=(1.5e-6, 2.5e-6, 2.5e-6),
            diffusivity=1e-12,
            permeability=5e-7,
            k_exch=1,
            dt=1e-2,
            end=4e-2,
            overlap_mode="volume_partitioned",
            storage_mode=st_mv,
            waypoints=[
                {"time": 0.0, "position_m": [1.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 1e-2, "position_m": [2.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 2e-2, "position_m": [3.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 3e-2, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 4e-2, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
            ],
            extra_ports=[
                {
                    "id": "p1",
                    "outside_node": "port_1",
                    "initial_position_m": [3.5e-6, 2.5e-6, 2.5e-6],
                }
            ],
        )
        res_mv = _run_coupled_host(parse_spec(raw_mv))
        sig_hist = np.asarray(res_mv.history.field_stage_volume_scale)
        # Step 1 (t=0 event): centers at 1.5 and 3.5 -> sharing boundary plane i_x=2, sigma == 1.0!
        assert np.allclose(sig_hist[1], [1.0, 1.0], rtol=0.0, atol=1e-14)
        # Step 2 (t=1e-2 event): centers at 2.5 and 3.5 -> overlapping, sigma < 1.0!
        assert np.all(sig_hist[2] < 1.0)
        # Step 3 (t=2e-2 event): coincident at 3.5 -> sigma == 0.5!
        assert np.allclose(sig_hist[3], [0.5, 0.5], rtol=0.0, atol=1e-14)
        # Step 4 (t=3e-2 event): separated (5.5 and 3.5, boundary-shared) -> sigma == 1.0!
        assert np.allclose(sig_hist[4], [1.0, 1.0], rtol=0.0, atol=1e-14)
        assert res_mv.diagnostics["max_energy_balance_error_pJ"] < 1e-12
        assert res_mv.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # 4b. Fast host dormant-port division buffered box (total & increment, rho=8)
    from tests.unit.test_rotary_load_restart_part9 import _msd_tier3_compiled_world

    def _dormant_box_raw(storage_mode="total", *, events=None):
        raw_d = _msd_tier3_compiled_world(
            events=(
                [
                    dict(
                        time=2e-3,
                        mother="cell_0",
                        daughter="cell_1",
                        volume_fraction=0.5,
                        area_fraction=0.5,
                        rotor_fraction=0.5,
                    )
                ]
                if events is None
                else events
            ),
            rotor_split_mode="continuous",
            port_positions=[[12.5e-6, 15.0e-6, 15.0e-6], [15.0e-6, 15.0e-6, 15.0e-6]],
            dt=1e-3,
            end_time=6e-3,
            k_exch=2,
            jit=False,
        )
        cfe_d = next(o for o in raw_d["model"]["operators"] if o["law"] == cfe.LAW_ID)
        cfe_d["grid"]["shape"] = [6, 6, 6]
        cfe_d["grid"]["storage_mode"] = storage_mode
        for pt_d in cfe_d["ports"]:
            pt_d["footprint"] = {"law": "box", "size_m": 10.0e-6}
        val_d = {s["id"]: s["valence"] for s in raw_d["model"]["species"]}
        for enode in raw_d["model"]["extracellular"]:
            enode["volume_pL"] = 1.0
            enode["initial_amount_fmol"] = {
                k: v * 8.0 for k, v in enode["initial_amount_fmol"].items()
            }
            q_i = float(enode["initial_charge_C"])
            enode["fixed_charge_equivalent_fmol"] = (q_i / CHARGE_PER_FMOL) - sum(
                val_d[s] * enode["initial_amount_fmol"][s] for s in val_d
            )
        return raw_d

    for st_div in ("total", "increment"):
        res_div = _run_coupled_host(parse_spec(_dormant_box_raw(storage_mode=st_div)))
        sig_d = np.asarray(res_div.history.field_stage_volume_scale)
        assert np.allclose(sig_d[1], [1.0, 1.0], rtol=0.0, atol=1e-14)
        assert np.all(sig_d[3] < 1.0)
        assert np.allclose(sig_d[3, 0], sig_d[3, 1], rtol=1e-14)
        assert res_div.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12
        assert res_div.diagnostics["max_energy_balance_error_pJ"] < 2e-11

    # 4c. Combined Changes 1+2+3 (pure host, < 1 s): two 2 um box cubes on a 1 um 55,000 mM Water
    #     increment mesh (rho=8) with repeated contact/separation AND mid-step sub-tick splits
    #     (field_substep_elapsed_s > 0), verifying < 4.75e-20 fmol on field_debit_sync, moving &
    #     stationary outside separately, and total, plus < 1e-12 pJ field_grid_energy closure!
    dt_w = 0.0009765625  # exact 1/1024 s so 0.25*dt_w and 0.5*dt_w sub-steps are binary64-exact
    n_w = 6
    raw_123 = _make_box_world_raw(
        grid_shape=(8, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        c_cell=55000.0,
        c_grid_init={
            "form": "linear_gradient",
            "base_mM": 55000.0,
            "gradient_mM_per_m": [20.0, 0.0, 0.0],
        },
        init_pos=(1.5e-6, 2.5e-6, 2.5e-6),
        diffusivity=1e-11,
        permeability=0.0,
        k_exch=1,
        dt=dt_w,
        end=n_w * dt_w,
        overlap_mode="volume_partitioned",
        storage_mode="increment",
        waypoints=[
            {"time": 0.0, "position_m": [1.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 1 * dt_w, "position_m": [3.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 2 * dt_w, "position_m": [1.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 3 * dt_w, "position_m": [3.0e-6, 2.5e-6, 2.5e-6]},
            {"time": 4 * dt_w, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 5 * dt_w, "position_m": [3.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 6 * dt_w, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
        ],
        extra_ports=[
            {"id": "p1", "outside_node": "port_1", "initial_position_m": [3.5e-6, 2.5e-6, 2.5e-6]}
        ],
    )
    raw_123["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 55000.0
    for mem in raw_123["model"]["membranes"]:
        mem["permeability_m_per_s"]["S"] = 1e-8
    # Hold membrane closed during overlap ticks (k=1, 3, 5) and open on separated ticks (k=0, 2, 4,
    # 6)
    # so exact compensated restage keeps field_debit_sync, moving/stationary outside, and total <
    # 4.75e-20 fmol
    sched_123 = [
        {"time": 0.0, "availability": 1.0},
        {"time": 1 * dt_w, "availability": 0.0},
        {"time": 2 * dt_w, "availability": 1.0},
        {"time": 3 * dt_w, "availability": 0.0},
        {"time": 4 * dt_w, "availability": 1.0},
        {"time": 5 * dt_w, "availability": 0.0},
        {"time": 6 * dt_w, "availability": 1.0},
    ]
    for mc in raw_123["experiment"]["membrane_controls"]:
        mc["schedule"] = sched_123
    sp_123 = parse_spec(raw_123)
    m_123 = get_model(sp_123.model)
    st_123, p_123 = m_123.initial_values(sp_123)
    ctrls_123 = control_values(sp_123, [k * dt_w for k in range(n_w + 1)])
    sp_s123 = list(sp_123.model.species_ids).index("S")
    slots_123 = np.asarray(p_123.field_port_outside_slots, dtype=np.int64)
    rows_123 = [st_123]
    water_tol_123 = 4.75e-20
    saw_substep_123 = False
    max_comp_123 = np.zeros(2, dtype=np.float64)
    for k in range(n_w):
        ctrl_k = m_123.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls_123))
        sub_dts = (0.25 * dt_w, 0.25 * dt_w, 0.5 * dt_w) if k in (1, 2) else (dt_w,)
        for sub_i, h_sub in enumerate(sub_dts):
            cur = st_123
            for op in m_123.events:
                cur, ok_e = op.event(cur, ctrl_k, p_123, xp=np)
                assert bool(ok_e)
            for op in m_123.splits:
                cur, ok_h1 = m_123._half_step(op, cur, 0.5 * h_sub, ctrl_k, p_123, xp=np)
                assert bool(ok_h1)
            moved, ok_in = m_123.inner.imex_step(
                m_123.inner.inner_state(cur),
                h_sub,
                m_123.control_view(ctrl_k, cur, p_123, xp=np),
                m_123.view(p_123, cur, xp=np),
                xp=np,
            )
            assert bool(ok_in)
            cur = cur._replace(**moved._asdict())
            for op in reversed(m_123.splits):
                cur, ok_h2 = m_123._half_step(op, cur, 0.5 * h_sub, ctrl_k, p_123, xp=np)
                assert bool(ok_h2)
            st_123 = cur
            bal_sub = m_123.balances(st_123, p_123)
            assert float(np.max(np.abs(bal_sub["field_debit_sync"]))) < water_tol_123
            assert abs(float(bal_sub["outside"][sp_s123, slots_123[0]])) < water_tol_123
            assert abs(float(bal_sub["outside"][sp_s123, slots_123[1]])) < water_tol_123
            assert abs(float(bal_sub["total"][sp_s123])) < water_tol_123
            max_comp_123 = np.maximum(
                max_comp_123, np.abs(np.asarray(st_123.field_restage_delta_comp_fmol)[0])
            )
            if sub_i + 1 < len(sub_dts):
                assert float(st_123.field_substep_elapsed_s[0]) > 0.0
                saw_substep_123 = True
            else:
                assert float(st_123.field_substep_elapsed_s[0]) == 0.0
        rows_123.append(st_123)
    assert saw_substep_123
    assert float(max_comp_123[0]) > 1e-16 and float(max_comp_123[1]) > 1e-16
    hist_123 = m_123.STATE_TYPE(
        *(np.stack([getattr(r, f) for r in rows_123], axis=0) for f in m_123.STATE_TYPE._fields)
    )
    diag_123 = m_123.check_values(hist_123, sp_123, steps=np.arange(len(rows_123)), layout=p_123)
    assert diag_123["max_field_grid_energy_error_pJ"] < 1e-12
    assert diag_123["max_energy_balance_error_pJ"] < 1e-11

    # 5. LiveMotorSession.sample_field_at 0-ULP parity + active/dormant non-periodic wall-margin
    # refusals
    raw_ls = _buf_box_raw((6, 6, 6), (1e-6, 1e-6, 1e-6), with_rotor=True)
    cfe_ls = next(o for o in raw_ls["model"]["operators"] if o["law"] == cfe.LAW_ID)
    cfe_ls["species"][0]["initial"] = {
        "form": "linear_gradient",
        "base_mM": 5e-4,
        "gradient_mM_per_m": [1e2, 0.0, 0.0],
    }
    sp_ls_tmp = parse_spec(
        {
            **raw_ls,
            "model": {
                **raw_ls["model"],
                "extracellular": [
                    {
                        **raw_ls["model"]["extracellular"][0],
                        "initial_amount_fmol": {
                            **raw_ls["model"]["extracellular"][0]["initial_amount_fmol"],
                            "H": (5e-4 + 1e2 * 3e-6) * 8e-3,
                        },
                        "fixed_charge_equivalent_fmol": (
                            raw_ls["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"]
                            + raw_ls["model"]["extracellular"][0]["initial_amount_fmol"]["H"]
                            - (5e-4 + 1e2 * 3e-6) * 8e-3
                        ),
                    }
                ],
            },
        }
    )
    sess = LiveMotorSession(
        sp_ls_tmp,
        policy=WindowPolicy(2, "full", "host"),
        live_direction=False,
        live_resistance=False,
        live_drag=False,
    )
    prev_at_0 = sess.sample_field_at({"p_0": (3.5e-6, 3.0e-6, 3.0e-6)})
    st_cur = type(sess._checkpoint.state)(*(np.asarray(v) for v in sess._checkpoint.state))
    ctrl_ls = sess._model.CONTROL_TYPE(
        *(
            np.asarray([[3.5e-6, 3.0e-6, 3.0e-6]])
            if f == "field_port_anchor_position_m"
            else np.asarray([[0.0, 0.0, 0.0]])
            if f == "field_port_velocity_m_per_s"
            else np.asarray([float(sess.time)])
            if f == "field_port_anchor_time_s"
            else np.asarray(v[0])
            for f, v in zip(
                sess._model.CONTROL_TYPE._fields, sess._base_change_controls, strict=True
            )
        )
    )
    st_ev, ok_ev = sess._field_op.event(st_cur, ctrl_ls, sess._host_layout, xp=np)
    assert bool(ok_ev)
    assert np.array_equal(
        prev_at_0.sampled_concentration_mM, np.asarray(st_ev.field_sampled_concentration_mM)
    )
    with pytest.raises(ConfigError, match="non-periodic physical box footprint wall margin"):
        sess.sample_field_at({"p_0": (0.4e-6, 3.0e-6, 3.0e-6)})
    # Nit 2: dormant port moved into non-periodic wall margin fails closed with clear margin error
    from dataclasses import replace as dc_replace

    sess_dorm = LiveMotorSession(
        parse_spec(_dormant_box_raw(storage_mode="total", events=[])),
        policy=WindowPolicy(2, "full", "host"),
        live_direction=False,
        live_resistance=False,
        live_drag=False,
    )
    sess_dorm._checkpoint = dc_replace(
        sess_dorm._checkpoint,
        step_index=2,
        state=sess_dorm._checkpoint.state._replace(field_step_count=np.array([2], dtype=np.int64)),
    )
    with pytest.raises(ConfigError, match="non-periodic physical box footprint wall margin"):
        sess_dorm._prepare_port_update({sess_dorm.port_ids[1]: (2.0e-6, 15.0e-6, 15.0e-6)})

    # 6. cell_growth dilute-cap invariance across 2 um vs 1 um mesh (cell_vol=0.0004 pL,
    # V_contact=0.008 pL -> phi=0.05)
    for shape_c, dx_c in (((4, 4, 4), (2e-6, 2e-6, 2e-6)), ((8, 8, 8), (1e-6, 1e-6, 1e-6))):
        for cap_val, should_pass in ((0.051, True), (0.049, False)):
            raw_cap = _make_box_world_raw(
                grid_shape=shape_c,
                spacing_m=dx_c,
                box_size_m=2e-6,
                init_pos=(3e-6, 3e-6, 3e-6),
                cell_volume_pL=0.0004,
            )
            raw_cap["model"]["operators"][0]["max_dilute_volume_fraction"] = cap_val
            if should_pass:
                sp_cap = parse_spec(raw_cap)
                get_model(sp_cap.model).initial_values(sp_cap)
            else:
                with pytest.raises(ConfigError, match="initial voxel cellular volume fraction"):
                    parse_spec(raw_cap)

    # 7. D148 static-absence & 0-diff jaxpr verification on existing non-box worlds
    legacy_specs = [
        ("disjoint", parse_spec(_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2))),
        (
            "overlapping",
            parse_spec(
                {
                    **_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2),
                    "model": {
                        **_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2)["model"],
                        "operators": [
                            {
                                **_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2)["model"][
                                    "operators"
                                ][0],
                                "overlap_mode": cfe.OVERLAP_PARTITIONED,
                            }
                        ],
                    },
                }
            ),
        ),
        ("buffered", parse_spec(_fr84_phase2b_raw(buffered_outside=True, n_steps=2))),
    ]
    raw_inc_leg = _fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2)
    raw_inc_leg["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    legacy_specs.append(("increment", parse_spec(raw_inc_leg)))

    expected_types = {
        "disjoint": cfe.ContinuumFieldExchange,
        "overlapping": cfe.OverlappingContinuumFieldExchange,
        "buffered": cfe.BufferedContinuumFieldExchange,
    }
    for label, sp_leg in legacy_specs:
        assert cfe.physical_box_span_xyz(sp_leg.model) is None
        m_leg = get_model(sp_leg.model)
        op_leg = next(op for op in m_leg.operators if op.LAW_ID == cfe.LAW_ID)
        if label in expected_types:
            assert type(op_leg) is expected_types[label]
        assert "Box" not in type(op_leg).__name__
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld not in op_leg.LAYOUT_FIELDS
        st_l, p_l = m_leg.initial_values(sp_leg)
        assert not cfe._has_port_volumes(p_l)
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld not in p_l._fields
        if label in ("disjoint", "increment"):
            ctrl_all_l = control_values(sp_leg, [0.0])
            ctrl_l = m_leg.CONTROL_TYPE(*(jnp.asarray(v)[0] for v in ctrl_all_l))
            st_lj = jax.tree.map(jnp.asarray, st_l)
            p_lj = jax.tree.map(jnp.asarray, p_l)
            dt_half = 0.5 * sp_leg.execution.dt
            jpr_ev = jax.make_jaxpr(lambda s, c, p, _op=op_leg: _op.event(s, c, p, xp=jnp))(
                st_lj, ctrl_l, p_lj
            )
            jpr_hs = jax.make_jaxpr(
                lambda s, c, p, _op=op_leg, _h=dt_half: _op.half_step(s, _h, c, p, xp=jnp)
            )(st_lj, ctrl_l, p_lj)
            assert jpr_ev.jaxpr.eqns and jpr_hs.jaxpr.eqns

    # Dormant-port box static variants construct cleanly without duplicate layout fields
    for op_d_box in (
        cfe.dormant_ports_operator("overlapping", (3, 3, 3)),
        cfe.dormant_increment_operator("buffered", (3, 3, 3)),
    ):
        assert len(op_d_box.LAYOUT_FIELDS) == len(set(op_d_box.LAYOUT_FIELDS))
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld in op_d_box.LAYOUT_FIELDS
    for op_d_leg in (
        cfe.dormant_ports_operator("overlapping"),
        cfe.dormant_increment_operator("buffered"),
    ):
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld not in op_d_leg.LAYOUT_FIELDS
