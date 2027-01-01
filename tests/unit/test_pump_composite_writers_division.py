"""Tier-2 regressions for cells.operator.moving_slot_division@1 Reference 4a/4b conservation,
zero-transfer exterior conservation, dormant-slot isolation, and planted failures.

Split out of tests/unit/test_pump_composite_writers.py.
"""

import jax
import pytest

from cells.definitions.specs import parse_spec
from cells.registry.models import get_model
from tests.unit.test_pump_composite_writers import (
    _cg_host_rollout,
    _msd_phase2b_world,
)


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def test_moving_slot_division_reference4a_4b_and_zero_transfer_conservation():
    """Design §4.3 Reference 4a (symmetric f=a=0.5), Reference 4b (asymmetric f=0.4, a=0.6 vs
    closed-form unmixing work), and zero-transfer two-2-fmol-voxels exterior conservation
    control."""
    import math

    import numpy as np

    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.laws.electrochemistry import R as R_GAS
    from cells.models import pump_composite_adapter as adapter
    from cells.numerics import continuum_grid as cg
    from cells.operators import moving_slot_division as msd_op

    # --- Reference 4a: Symmetric split (f = a = 0.5) on buffered charged cell + channels + Phase 2b
    # grid.
    raw_4a = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        with_channels=True,
        events=[
            dict(
                time=0.002,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.5,
                area_fraction=0.5,
            )
        ],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    spec_4a = parse_spec(raw_4a)
    model_4a = get_model(spec_4a.model)
    st0_4a, p_4a = model_4a.initial_values(spec_4a)
    # Apply exact division event directly on t=0 state to measure exact pre->post split invariance!
    st_pre_4a = st0_4a
    v_pre_4a = model_4a.view(p_4a, st_pre_4a, xp=np)
    phi_pre_4a = adapter.node_potentials(st_pre_4a, v_pre_4a, xp=np)
    vm_pre_4a = float(adapter.patch_voltages(phi_pre_4a, v_pre_4a, xp=np)[0])
    payload_4a = msd_op.DivisionEventPayload(
        mother_idx=0,
        daughter_idx=1,
        volume_fraction=0.5,
        area_fraction=0.5,
        rotor_fraction=0.5,
        do_divide=True,
    )
    st_post_4a, ok_4a = msd_op.apply_division_event(st_pre_4a, p_4a, payload_4a, xp=np)
    assert bool(ok_4a)
    # Exact bitwise 0.0 intracellular unmixing work and zero division heat (H_div = 0.0).
    assert msd_op.OPERATOR.HEAT_FIELDS == ()
    # Check exact V_m1 == V_m2 == V_m_mother (< 1e-13 V) and Q_c + Q_o == 0 (< 1e-25 C).
    v_post_4a = model_4a.view(p_4a, st_post_4a, xp=np)
    phi_post_4a = adapter.node_potentials(st_post_4a, v_post_4a, xp=np)
    vm_post_4a = np.asarray(adapter.patch_voltages(phi_post_4a, v_post_4a, xp=np), dtype=np.float64)
    assert abs(float(vm_post_4a[0]) - vm_pre_4a) < 1e-13
    assert abs(float(vm_post_4a[1]) - vm_pre_4a) < 1e-13
    z_col = np.asarray(p_4a.valence, dtype=np.float64)
    qc_4a = np.asarray(v_post_4a.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_post_4a.amount_increment), axis=0
    )
    qo_4a = np.asarray(v_post_4a.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_col * np.asarray(st_post_4a.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_4a + qo_4a))) < 1e-25
    # Exact intracellular material conservation n'_m + n'_d == n_m and channel gate inheritance.
    n_pre_m = np.asarray(p_4a.amount_reference[:, 0] + st_pre_4a.amount_increment[:, 0])
    n_post_m = np.asarray(p_4a.amount_reference[:, 0] + st_post_4a.amount_increment[:, 0])
    n_post_d = np.asarray(p_4a.amount_reference[:, 1] + st_post_4a.amount_increment[:, 1])
    np.testing.assert_allclose(n_post_m + n_post_d, n_pre_m, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(
        np.asarray(st_post_4a.channel_gate[:, 1]), np.asarray(st_post_4a.channel_gate[:, 0])
    )
    # Exact pH invariance across buffer speciation (< 1e-14 pH units).
    h_obs_pre = model_4a.observe_history(
        np.array([0.0]),
        model_4a.STATE_TYPE(*(np.asarray(v)[None] for v in st_pre_4a)),
        p_4a,
        np.array([0.0]),
        spec_4a,
    )
    h_obs_post = model_4a.observe_history(
        np.array([0.0]),
        model_4a.STATE_TYPE(*(np.asarray(v)[None] for v in st_post_4a)),
        p_4a,
        np.array([0.0]),
        spec_4a,
    )
    assert abs(float(h_obs_post.pH[0, 0]) - float(h_obs_pre.pH[0, 0])) < 1e-14
    assert abs(float(h_obs_post.pH[0, 1]) - float(h_obs_pre.pH[0, 0])) < 1e-14
    # Full rollout across exchange boundary division passes every ledger (< 1e-12 pJ).
    st_end_4a, p_end_4a, _ = _cg_host_rollout(spec_4a, observe=False)
    bal_4a = model_4a.balances(st_end_4a, p_end_4a)
    assert abs(float(bal_4a["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_4a["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_4a["division_material_split"]))) < 1e-14
    assert float(np.max(np.abs(bal_4a["division_geometry_split"]))) < 1e-14

    # --- Reference 4b: Asymmetric split (f = 0.4, a = 0.6) vs independent closed-form unmixing
    # work.
    raw_4b = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        mismatch_carriers=[{"species": "K", "weight": 0.5}, {"species": "Cl", "weight": 0.5}],
        events=[
            dict(
                time=0.002,
                mother="cell_0",
                daughter="cell_1",
                volume_fraction=0.4,
                area_fraction=0.6,
            )
        ],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    spec_4b = parse_spec(raw_4b)
    model_4b = get_model(spec_4b.model)
    st0_4b, p_4b = model_4b.initial_values(spec_4b)
    payload_4b = msd_op.DivisionEventPayload(
        mother_idx=0,
        daughter_idx=1,
        volume_fraction=0.4,
        area_fraction=0.6,
        rotor_fraction=0.6,
        do_divide=True,
    )
    st_post_4b, ok_4b = msd_op.apply_division_event(st0_4b, p_4b, payload_4b, xp=np)
    assert bool(ok_4b)

    # Independent closed-form calculation of Delta F_cell,unmix + Delta F_ext,ci:
    temp_K = float(p_4b.temperature)
    rt = 1e-3 * R_GAS * temp_K
    q_m = float(p_4b.initial_cell_charge_C[0])
    f_val, a_val = 0.4, 0.6
    dq_mis = (a_val - f_val) * q_m
    df_cell_ref = 0.0
    for s_idx, z_s, w_s in ((0, 1.0, 0.5), (1, -1.0, 0.5)):
        n_s = float(p_4b.amount_reference[s_idx, 0])
        dn_s = w_s * dq_mis / (z_s * CHARGE_PER_FMOL)
        nm_new = f_val * n_s + dn_s
        nd_new = (1.0 - f_val) * n_s - dn_s
        df_cell_ref += rt * (
            nm_new * math.log1p(dn_s / (f_val * n_s))
            + nd_new * math.log1p(-dn_s / ((1.0 - f_val) * n_s))
        )
    assert df_cell_ref > 0.0
    ci_row = int(p_4b.division_counter_ion_row)
    ci_z = float(p_4b.division_counter_ion_valence)
    delta_ci = -(1.0 - a_val) * q_m / (ci_z * CHARGE_PER_FMOL)
    v_o = float(p_4b.extracellular_volume[0])
    n_ci_m = float(p_4b.extracellular_amount_reference[ci_row, 0])
    n_ci_d = float(p_4b.extracellular_amount_reference[ci_row, 1])
    df_ext_ref = float(
        cg.ideal_dF_endpoints_pJ(n_ci_m, n_ci_m - delta_ci, v_o, temp_K, xp=np)
        + cg.ideal_dF_endpoints_pJ(n_ci_d, n_ci_d + delta_ci, v_o, temp_K, xp=np)
    )
    w_ref_4b = df_cell_ref + df_ext_ref
    w_eng_4b = float(st_post_4b.division_split_work_pJ[0])
    assert abs(w_eng_4b - w_ref_4b) < 1e-13

    # Verify V_m1 == V_m2 == V_m_mother and Q_c + Q_o == 0 for asymmetric split too!
    v_post_4b = model_4b.view(p_4b, st_post_4b, xp=np)
    phi_post_4b = adapter.node_potentials(st_post_4b, v_post_4b, xp=np)
    vm_post_4b = np.asarray(adapter.patch_voltages(phi_post_4b, v_post_4b, xp=np), dtype=np.float64)
    assert abs(float(vm_post_4b[0]) - (-0.060)) < 1e-13
    assert abs(float(vm_post_4b[1]) - (-0.060)) < 1e-13
    st_end_4b, p_end_4b, _ = _cg_host_rollout(spec_4b, observe=False)
    bal_4b = model_4b.balances(st_end_4b, p_end_4b)
    assert abs(float(bal_4b["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_4b["charge"]))) < 1e-25

    # --- Zero-transfer two-2-fmol-voxels boundary conservation control (physical exterior == 4.0
    # fmol).
    # V_vox = (10 um)^3 = 1.0 pL, 2 voxels -> 2.0 mM => 2.0 fmol per voxel => 4.0 fmol total grid!
    dx_zt = 1e-5
    raw_zt = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        v_m0=0.0,
        spacing_m=dx_zt,
        grid_shape=(2, 1, 1),
        buffered_v1=False,
        with_continuum=True,
        with_electrolyte=False,
        neutral_conc_mM=2.0,
        port_positions=[
            [0.5 * dx_zt, 0.5 * dx_zt, 0.5 * dx_zt],
            [1.5 * dx_zt, 0.5 * dx_zt, 0.5 * dx_zt],
        ],
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    spec_zt = parse_spec(raw_zt)
    st_zt, p_zt, _ = _cg_host_rollout(spec_zt, observe=False)
    # Physical exterior inventory at boundary = sum(3D grid) == 4.0 fmol (exact 0-ULP match to
    # initial grid total, never double-counting staged copies!).
    grid_total_s = float(np.sum(st_zt.field_amount_fmol[0]))
    grid_init_s = float(np.sum(p_zt.field_initial_amount_fmol[0]))
    assert grid_total_s == grid_init_s
    assert abs(grid_total_s - 4.0) <= 1e-14
    assert float(np.sum(st_zt.field_interval_uptake_fmol)) == 0.0
    # Active cells + physical exterior == initial active cell + 4.0 fmol exact.
    s_row = list(spec_zt.model.species_ids).index("S")
    act_cells_s = float(np.sum(p_zt.amount_reference[s_row] + st_zt.amount_increment[s_row]))
    assert abs(act_cells_s - float(p_zt.amount_reference[s_row, 0])) < 1e-15

    # --- Blocker 1 regression: q_fix_m == 0.0 with electroneutral dormant slot q_fix_d0 != 0.0.
    raw_qf = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=0.0,
        buffered_v1=False,
        with_electrolyte=True,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.004,
    )
    c1_qf = raw_qf["model"]["cells"][1]
    c1_qf["initial_amount_fmol"]["Cl"] = 100.0 * c1_qf["volume_pL"]
    c1_qf["fixed_charge_equivalent_fmol"] = -40.0 * c1_qf["volume_pL"]
    c1_qf["initial_charge_C"] = 0.0
    spec_qf = parse_spec(raw_qf)
    m_qf = get_model(spec_qf.model)
    st0_qf, p_qf = m_qf.initial_values(spec_qf)
    st1_qf, ok_qf = msd_op.apply_division_event(
        st0_qf,
        p_qf,
        msd_op.DivisionEventPayload(0, 1, 0.5, 0.5, 0.5, True),
        xp=np,
    )
    assert bool(ok_qf)
    v1_qf = m_qf.view(p_qf, st1_qf, xp=np)
    qc_qf = np.asarray(v1_qf.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        np.asarray(p_qf.valence, dtype=np.float64) * np.asarray(st1_qf.amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_qf))) < 1e-25
    st_qf_end, p_qf_end, _ = _cg_host_rollout(spec_qf, observe=False)
    bal_qf = m_qf.balances(st_qf_end, p_qf_end)
    assert float(np.max(np.abs(bal_qf["charge"]))) < 1e-25
    assert abs(float(bal_qf["energy"])) < 1e-12

    # --- Blocker 3 regression: 4x2x2 (16-voxel) 140 mM K+ buffered trilinear grid + growth +
    #     moving_slot_division@1 under storage_mode="increment" (overlapping daughters).
    from cells.operators import continuum_field_exchange as cfe_op

    dx_inc = 1e-5
    pos_inc = [1.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc]
    raw_inc = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        v_m0=-0.060,
        buffered_v1=True,
        with_channels=True,
        volume_rate=0.05,
        grid_shape=(4, 2, 2),
        port_positions=[pos_inc, pos_inc],
        port_trajectories={
            "p_0": [
                dict(time=0.0, position_m=pos_inc),
                dict(time=0.002, position_m=pos_inc),
                dict(time=0.006, position_m=[1.2 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc]),
            ],
            "p_1": [
                dict(time=0.0, position_m=pos_inc),
                dict(time=0.002, position_m=pos_inc),
                dict(time=0.006, position_m=[1.8 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc]),
            ],
        },
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    for op in raw_inc["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["storage_mode"] = "increment"
            for pt in op["ports"]:
                pt["footprint"] = dict(law="trilinear")
    spec_inc = parse_spec(raw_inc)
    m_inc = get_model(spec_inc.model)
    assert any(
        type(o).__name__ == "DormantIncrementBufferedContinuumFieldExchange"
        for o in m_inc.operators
    )
    st_inc, p_inc, _ = _cg_host_rollout(spec_inc, observe=False)
    bal_inc = m_inc.balances(st_inc, p_inc)
    assert abs(float(bal_inc["field_grid_energy"])) < 1e-12
    assert abs(float(bal_inc["energy"])) < 1e-12
    # sigma: 1.0 -> 0.5 restages ~70 fmol of 140 mM K+ (~6.75e-9 C; 1 ULP ~ 1.5e-24 C).
    assert float(np.max(np.abs(bal_inc["charge"]))) < 1e-23
    assert float(np.max(np.abs(bal_inc["division_material_split"]))) < 1e-14
    v_inc = m_inc.view(p_inc, st_inc, xp=np)
    z_inc = np.asarray(p_inc.valence, dtype=np.float64)
    qc_inc = np.asarray(v_inc.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_inc * np.asarray(st_inc.amount_increment), axis=0
    )
    qo_inc = np.asarray(v_inc.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
        z_inc * np.asarray(st_inc.extracellular_amount_increment), axis=0
    )
    assert float(np.max(np.abs(qc_inc + qo_inc))) < 1e-23

    # --- General cells.binding.rapid_binding@1 multi-ligand (H, Mg, ATP) + increment continuum.
    from cells.kinds import proton_buffer as pb_kind

    c0_rb = 1000.0
    k_h_rb = c0_rb * 10.0 ** (-6.5)
    k_mg_rb = c0_rb * 10.0 ** (-4.0)
    h0_c, mg0_c, atp0_c = 1e-4, 1.0, 5.0
    den_c = 1.0 + h0_c / k_h_rb + mg0_c / k_mg_rb
    h_tot_c = h0_c + atp0_c * (h0_c / k_h_rb) / den_c
    mg_tot_c = mg0_c + atp0_c * (mg0_c / k_mg_rb) / den_c
    h0_o, mg0_o, atp0_o = 3e-4, 1.5, 2.0
    den_o = 1.0 + h0_o / k_h_rb + mg0_o / k_mg_rb
    h_tot_o = h0_o + atp0_o * (h0_o / k_h_rb) / den_o
    mg_tot_o = mg0_o + atp0_o * (mg0_o / k_mg_rb) / den_o
    v_vox_rb = float(1e15 * (dx_inc**3))
    rb_val = {"K": 1, "Cl": -1, "H": 1, "Mg": 2, "ATP": -4}
    rb_c = {"K": 140.0, "Cl": 120.0, "H": h_tot_c, "Mg": mg_tot_c, "ATP": atp0_c}
    rb_o = {"K": 140.0, "Cl": 140.0, "H": h_tot_o, "Mg": mg_tot_o, "ATP": atp0_o}
    raw_rb = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=False,
        with_electrolyte=True,
        volume_rate=0.04,
        grid_shape=(2, 1, 1),
        port_positions=[
            [0.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
            [1.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
        ],
        events=[dict(time=0.001, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
        k_exch=1,
        dt=1e-3,
        end_time=0.002,
    )
    raw_rb["model"]["species"] = [
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="Mg", valence=2, standard_mu_RT=0.0),
        dict(
            id="ATP",
            valence=-4,
            standard_mu_RT=0.0,
            forms=[
                dict(id="HATP", counts=dict(H=1), standard_mu_RT=math.log(k_h_rb / c0_rb)),
                dict(id="MgATP", counts=dict(Mg=1), standard_mu_RT=math.log(k_mg_rb / c0_rb)),
            ],
        ),
    ]
    for ci, cell_d in enumerate(raw_rb["model"]["cells"]):
        vi = cell_d["volume_pL"]
        qi = cell_d["initial_charge_C"]
        cell_d["initial_amount_fmol"] = {s: rb_c[s] * vi for s in rb_val}
        cell_d["fixed_charge_equivalent_fmol"] = (qi / CHARGE_PER_FMOL) - sum(
            rb_val[s] * cell_d["initial_amount_fmol"][s] for s in rb_val
        )
        ex_d = raw_rb["model"]["extracellular"][ci]
        ex_d["initial_amount_fmol"] = {s: rb_o[s] * v_vox_rb for s in rb_val}
        ex_d["fixed_charge_equivalent_fmol"] = (ex_d["initial_charge_C"] / CHARGE_PER_FMOL) - sum(
            rb_val[s] * ex_d["initial_amount_fmol"][s] for s in rb_val
        )
        raw_rb["model"]["membranes"][ci]["permeability_m_per_s"] = dict.fromkeys(rb_val, 0.0)
    raw_rb["model"][pb_kind.MODEL_KEY] = [
        dict(
            read_id=pb_kind.GENERAL_READ_ID,
            ligand_rows=["H", "Mg"],
            proton_row="H",
            binders={"cell_0": ["ATP"], "cell_1": ["ATP"], "port_0": ["ATP"], "port_1": ["ATP"]},
            k_on_per_mM_s={"ATP": {"H": 1e7, "Mg": 1e5}},
        )
    ]
    for op in raw_rb["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["storage_mode"] = "increment"
            op["species"] = [
                dict(
                    id="H",
                    diffusivity_m2_per_s=1.6e-9,
                    initial=dict(form="uniform", concentration_mM=h_tot_o),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="Mg",
                    diffusivity_m2_per_s=5e-10,
                    initial=dict(form="uniform", concentration_mM=mg_tot_o),
                    catalogue=None,
                    evidence=None,
                ),
                dict(
                    id="ATP",
                    diffusivity_m2_per_s=0.0,
                    initial=dict(form="uniform", concentration_mM=atp0_o),
                    catalogue=None,
                    evidence=None,
                ),
            ]
    raw_rb["execution"]["material_balance_atol_fmol"] = dict.fromkeys(rb_val, 1e-12)
    spec_rb = parse_spec(raw_rb)
    st_rb, p_rb, obs_rb = _cg_host_rollout(spec_rb, observe=True)
    m_rb = get_model(spec_rb.model)
    bal_rb = m_rb.balances(st_rb, p_rb)
    assert abs(float(bal_rb["energy"])) < 1e-12
    assert float(np.max(np.abs(bal_rb["charge"]))) < 1e-25
    assert abs(float(bal_rb["field_grid_energy"])) < 1e-12
    free_end = np.asarray(obs_rb.free_ligand_mM)[-1]
    assert abs(float(free_end[0, 0] - free_end[0, 1])) < 1e-15
    assert abs(float(free_end[1, 0] - free_end[1, 1])) < 1e-14

    # --- N_max = 4 simultaneous divisions (0->1 at t=0.002; 0->2 and 1->3 simultaneously at
    # t=0.004).
    pos4 = [
        [0.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
        [1.5 * dx_inc, 0.5 * dx_inc, 0.5 * dx_inc],
        [0.5 * dx_inc, 1.5 * dx_inc, 0.5 * dx_inc],
        [1.5 * dx_inc, 1.5 * dx_inc, 0.5 * dx_inc],
    ]
    raw_n4 = _msd_phase2b_world(
        n_slots=4,
        n_init=1,
        v_cell=4e-3,
        area_m2=2e-11,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        with_rotor=True,
        rotor_count=4,
        rotor_split_mode="integer",
        volume_rate=0.05,
        port_positions=pos4,
        events=[
            dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5),
            dict(time=0.004, mother="cell_0", daughter="cell_2", volume_fraction=0.5),
            dict(time=0.004, mother="cell_1", daughter="cell_3", volume_fraction=0.5),
        ],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    for op in raw_n4["model"]["operators"]:
        if op["law"] == cfe_op.LAW_ID:
            op["grid"]["storage_mode"] = "increment"
    spec_n4 = parse_spec(raw_n4)
    st_n4, p_n4, _ = _cg_host_rollout(spec_n4, observe=False)
    m_n4 = get_model(spec_n4.model)
    bal_n4 = m_n4.balances(st_n4, p_n4)
    assert [int(x) for x in st_n4.division_active_cell_mask] == [1, 1, 1, 1]
    assert [int(x) for x in st_n4.division_event_count] == [2, 2, 1, 1]
    assert [float(x) for x in m_n4.view(p_n4, st_n4, xp=np).rotor_count] == [1.0, 1.0, 1.0, 1.0]
    assert abs(float(bal_n4["energy"])) < 1e-12
    assert abs(float(bal_n4["field_grid_energy"])) < 1e-12
    assert float(np.max(np.abs(bal_n4["charge"]))) < 1e-25
    assert float(np.max(np.abs(bal_n4["rotor_turns"]))) < 1e-12

    # Exact float64 integer motor-allocation floor across NumPy & compiled CPU JAX (no +1e-12 hack):
    # N=4, share=nextafter(0.5, 0.0) -> (1, 3); N=2, allow_nonmotile=False -> refused (0, 2);
    # N=2, allow_nonmotile=True -> (0, 2); N=4, share=nextafter(1.0, 0.0) -> (3, 1);
    # N=3, share=1/3 -> refused (exact Fraction(1/3)*3 < 1); N=2**53 exact floor.
    import jax
    import jax.numpy as jnp

    st_r0, p_r0 = m_n4.initial_values(spec_n4)
    jit_div = jax.jit(lambda s, p_arg, pl: msd_op.apply_division_event(s, p_arg, pl, xp=jnp))
    below_half = math.nextafter(0.5, 0.0)
    below_one = math.nextafter(1.0, 0.0)
    for n_rot, share, allow_nm, expected in (
        (4.0, below_half, False, (1.0, 3.0)),
        (2.0, below_half, False, None),
        (2.0, below_half, True, (0.0, 2.0)),
        (4.0, below_one, False, (3.0, 1.0)),
        (3.0, 1.0 / 3.0, False, None),
    ):
        rc_arr = np.asarray(p_r0.rotor_count, dtype=np.float64).copy()
        rc_arr[0] = n_rot
        p_case = p_r0._replace(
            rotor_count=rc_arr,
            division_allow_nonmotile_daughter=np.asarray(allow_nm, dtype=bool),
        )
        pl_case = msd_op.DivisionEventPayload(
            mother_idx=0,
            daughter_idx=1,
            volume_fraction=0.5,
            area_fraction=0.5,
            rotor_fraction=share,
            do_divide=True,
        )
        st_np_r, ok_np_r = msd_op.apply_division_event(st_r0, p_case, pl_case, xp=np)
        st_jx_r, ok_jx_r = jit_div(
            jax.tree.map(jnp.asarray, st_r0),
            jax.tree.map(jnp.asarray, p_case),
            jax.tree.map(jnp.asarray, pl_case),
        )
        for st_out, ok_out in ((st_np_r, bool(ok_np_r)), (st_jx_r, bool(ok_jx_r))):
            if expected is None:
                assert not ok_out
                assert [int(x) for x in st_out.division_active_cell_mask] == [1, 0, 0, 0]
            else:
                assert ok_out
                rc_post = np.asarray(p_case.rotor_count) + np.asarray(
                    st_out.division_rotor_count_increment
                )
                assert (float(rc_post[0]), float(rc_post[1])) == expected
    big_n = float(2**53)
    big_np = msd_op._exact_product_floor(np.float64(big_n), np.float64(below_half), xp=np)
    assert float(big_np) == float(2**52 - 1)
    assert float(
        jax.jit(lambda a, b: msd_op._exact_product_floor(a, b, xp=jnp))(
            jnp.asarray(big_n, dtype=jnp.float64), jnp.asarray(below_half, dtype=jnp.float64)
        )
    ) == float(2**52 - 1)


def test_moving_slot_division_dormant_isolation_and_planted_failures():
    """Design §4.3 dormant-slot 0-ULP 1-of-4 vs 1-of-1 isolation + Planted Failures 2 and 4."""
    import numpy as np

    from cells.execution.errors import NumericalError
    from cells.numerics import continuum_grid as cg
    from cells.operators import moving_slot_division as msd_op

    # --- 1. 0-ULP 1-active-of-4 vs 1-active-of-1 isolation (dormant ports sit on the EXACT same
    #        voxel as active port p_0; masking must keep sigma_0 == 1.0 and 0-ULP bitwise parity!).
    dx = 1e-5
    pos_same = [0.5 * dx, 0.5 * dx, 0.5 * dx]
    raw_1 = _msd_phase2b_world(
        n_slots=1,
        n_init=1,
        v_cell=4e-3,
        v_m0=-0.060,
        spacing_m=dx,
        buffered_v1=True,
        with_channels=True,
        volume_rate=0.05,
        port_positions=[pos_same],
        events=[],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    raw_4 = _msd_phase2b_world(
        n_slots=4,
        n_init=1,
        v_cell=4e-3,
        v_m0=-0.060,
        spacing_m=dx,
        buffered_v1=True,
        with_channels=True,
        volume_rate=0.05,
        port_positions=[pos_same, pos_same, pos_same, pos_same],
        events=[],
        k_exch=2,
        dt=1e-3,
        end_time=0.006,
    )
    spec_1, spec_4 = parse_spec(raw_1), parse_spec(raw_4)
    st_1, p_1, _ = _cg_host_rollout(spec_1, observe=False)
    st_4, p_4, _ = _cg_host_rollout(spec_4, observe=False)

    # Bitwise 0-ULP identity on active slot 0 & 3D grid across 3 full exchange intervals!
    assert (
        np.asarray(st_4.field_amount_fmol).tobytes() == np.asarray(st_1.field_amount_fmol).tobytes()
    )
    assert float(st_4.field_stage_volume_scale[0]) == float(st_1.field_stage_volume_scale[0]) == 1.0
    assert (
        np.asarray(st_4.amount_increment[:, 0]).tobytes()
        == np.asarray(st_1.amount_increment[:, 0]).tobytes()
    )
    assert (
        np.asarray(st_4.extracellular_amount_increment[:, 0]).tobytes()
        == np.asarray(st_1.extracellular_amount_increment[:, 0]).tobytes()
    )
    assert float(st_4.growth_volume_increment_pL[0]) == float(st_1.growth_volume_increment_pL[0])
    assert (
        np.asarray(st_4.field_debited_fmol[:, 0]).tobytes()
        == np.asarray(st_1.field_debited_fmol[:, 0]).tobytes()
    )
    assert (
        np.asarray(st_4.field_diff_dissipated_energy_pJ).tobytes()
        == np.asarray(st_1.field_diff_dissipated_energy_pJ).tobytes()
    )
    assert float(st_4.field_stencil_dissipated_energy_pJ[0]) == float(
        st_1.field_stencil_dissipated_energy_pJ[0]
    )
    # Dormant slots 1, 2, 3 remain bitwise 0.0 everywhere.
    assert np.all(np.asarray(st_4.amount_increment[:, 1:]) == 0.0)
    assert np.all(np.asarray(st_4.extracellular_amount_increment[:, 1:]) == 0.0)
    assert np.all(np.asarray(st_4.field_stage_in_amount_fmol[:, 1:]) == 0.0)
    assert np.all(np.asarray(st_4.field_anchored_weights[1:, :]) == 0.0)
    assert np.all(np.asarray(st_4.field_stage_volume_scale[1:]) == 1.0)

    # --- 2. Planted Failure 2: missing exterior counter-ion plate split trips charge ledger!
    raw_pf2 = _msd_phase2b_world(
        n_slots=2,
        n_init=1,
        v_cell=4e-3,
        cap_F=2e-13,
        v_m0=-0.060,
        buffered_v1=True,
        events=[dict(time=0.002, mother="cell_0", daughter="cell_1", volume_fraction=0.5)],
    )
    spec_pf2 = parse_spec(raw_pf2)
    model_pf2 = get_model(spec_pf2.model)
    st0_pf2, p_pf2 = model_pf2.initial_values(spec_pf2)
    payload_pf2 = msd_op.DivisionEventPayload(
        mother_idx=0,
        daughter_idx=1,
        volume_fraction=0.5,
        area_fraction=0.5,
        rotor_fraction=0.5,
        do_divide=True,
    )
    st_bad_pf2, ok_pf2 = msd_op.apply_division_event(
        st0_pf2, p_pf2, payload_pf2, xp=np, include_ext_plate_split=False
    )
    assert bool(ok_pf2)
    bal_pf2 = model_pf2.balances(st_bad_pf2, p_pf2)
    q_expected_err = abs(0.5 * float(p_pf2.initial_cell_charge_C[0]))  # 6e-15 C
    assert abs(float(bal_pf2["charge"][2])) > 0.99 * q_expected_err
    assert abs(float(bal_pf2["charge"][3])) > 0.99 * q_expected_err
    with pytest.raises((NumericalError, AssertionError)):
        model_pf2.check_values(st_bad_pf2, spec_pf2, steps=[1], layout=p_pf2)

    # --- 3. Planted Failure 4: unmasked dormant-port stencil leak breaks 1-of-4 vs 1-of-1
    # invariance!
    idx_raw = np.zeros((4, 1), dtype=np.int64)
    w_raw = np.ones((4, 1), dtype=np.float64)
    sig_unmasked, wvox_unmasked = cg.compute_overlap_partitions(idx_raw, w_raw, 8, xp=np)
    assert float(wvox_unmasked[0]) == 4.0
    assert float(sig_unmasked[0]) == 0.25  # 75% distortion vs true sigma_0 == 1.0!
    w_masked = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    sig_masked, wvox_masked = cg.compute_overlap_partitions(idx_raw, w_masked, 8, xp=np)
    assert float(wvox_masked[0]) == 1.0 and float(sig_masked[0]) == 1.0
