"""Part 4 of rotary-load / coupled-rotor Tier-3 suite (sharded from test_rotary_load_restart.py):
FR-84 Phase 2b overlapping buffered multi-route continuum device restart, permutation, and view.
Kept in its own Tier-3 file so every shard finishes comfortably under the 1,800 s weekly
Tier-3 per-file cap and low RAM peak.
"""

from cells.definitions.specs import parse_spec


def test_continuum_field_exchange_phase2b_overlapping_multiroute_device_restart_perm_and_view(
    tmp_path, monkeypatch
):
    """FR-84 Phase 2b compiled 2-cell overlapping buffered multi-route world (Tier 3):
    two moving cells under closure.gauge_references=['port_0', 'port_1'] sharing buffered
    continuum voxels (cells.binding.rapid_binding@1, facilitated D_H = 16 D_B, nearest and
    trilinear footprints) with 4 routes on each shared exterior port
    (cells.route.proton_constant_field_leak@2 + cells.cycle.proton_coupled_atp_synthase_stoichiometric@1
    + cells.cycle.ion_rotary_serial@1 with cells.heat.trapezoid_nonnegative@1 + neutral S permeation).
    Verifies n_ledgers <= 31, row_checks='device' bitwise parity, two-plate capacitance
    (Q_c + Q_o <= 1e-26 C, |Q_o + C V_m| <= 1e-25 C, 0.0 C moving restage shift, zero electrode
    charge/work), < 1e-12 pJ closure on mid-interval and boundary rows, bitwise checkpoint restart
    from mid-interval (0.003 s) and boundary (0.006 s), 0-ULP reversed-enumeration invariance, and
    run_view metadata export."""
    import copy
    import math

    import numpy as np

    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import (
        proton_coupled_atp_synthase_stoichiometric as atp_synthase,
    )
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.records import run_view
    from cells.records.io import write_run
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _fr84_phase2b_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows

    dx = 1e-5
    ln10 = math.log(10.0)
    init_pos = [[1.5 * dx, 0.5 * dx, 0.5 * dx], [1.5 * dx, 0.5 * dx, 0.5 * dx]]
    traj = {
        "p_0": [
            {"time": 0.0, "position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx]},
            {"time": 0.008, "position_m": [2.2 * dx, 0.5 * dx, 0.5 * dx]},
        ],
        "p_1": [
            {"time": 0.0, "position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx]},
            {"time": 0.008, "position_m": [0.8 * dx, 0.5 * dx, 0.5 * dx]},
        ],
    }

    def _build_world(fp_law: str):
        raw = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=True,
            n_cells=2,
            overlap_mode="volume_partitioned",
            grid_shape=(4, 1, 1),
            spacing_m=(dx, dx, dx),
            h_free_ext_mM=1e-4,
            b_ext_mM=1.0,
            pk_b=7.0,
            k_on_ext=1e9,
            gradient_h=(1e3, 0.0, 0.0),
            gradient_b=(5e2, 0.0, 0.0),
            d_h=1.6e-9,
            d_b=1e-10,
            with_rotor=True,
            footprint_law=fp_law,
            k_exch=2,
            dt=1e-3,
            n_steps=8,
            initial_positions=init_pos,
            trajectories=traj,
            max_lj_V=1e-3,
        )
        raw["execution"]["jit"] = True
        m = raw["model"]
        # Upgrade B to cells.binding.rapid_binding@1 monoprotic forms and add ATP/ADP/Pi + neutral S
        for sp in m["species"]:
            if sp["id"] == "B":
                sp.pop("protonated_standard_mu_RT")
                sp["forms"] = [dict(id="HB", counts={"H": 1}, valence=0, standard_mu_RT=-7.0 * ln10)]
        m["species"].extend([
            dict(id="ATP", valence=-4, standard_mu_RT=-22.0),
            dict(id="ADP", valence=-3, standard_mu_RT=-10.0),
            dict(id="Pi", valence=-2, standard_mu_RT=-5.0),
            dict(id="S", valence=0, standard_mu_RT=0.0),
        ])
        add_z = dict(ATP=-4, ADP=-3, Pi=-2, S=0)
        for node in (*m["cells"], *m["extracellular"]):
            is_cell = node["id"].startswith("cell_")
            concs = dict(ATP=5.0, ADP=0.5, Pi=5.0, S=0.5) if is_cell else dict(ATP=1e-6, ADP=1e-6, Pi=1e-6, S=2.0)
            for sid, c_val in concs.items():
                amt = c_val * node["volume_pL"]
                node["initial_amount_fmol"][sid] = amt
                node["fixed_charge_equivalent_fmol"] -= add_z[sid] * amt
        for mem in m["membranes"]:
            mem["permeability_m_per_s"].update(dict.fromkeys(add_z, 0.0))
        raw["execution"]["material_balance_atol_fmol"].update(dict.fromkeys(add_z, 1e-10))
        m[proton_buffer.MODEL_KEY] = [
            {
                "read_id": proton_buffer.GENERAL_READ_ID,
                "ligand_rows": ["H"],
                "binders": {"cell_0": ["B"], "cell_1": ["B"], "port_0": ["B"], "port_1": ["B"]},
                "k_on_per_mM_s": {"B": {"H": 1e9}},
                "proton_row": "H",
            }
        ]
        for r in m[passive_routes.MODEL_KEY]:
            r["law"] = "cells.route.proton_constant_field_leak@2"
        for i in range(2):
            m[passive_routes.MODEL_KEY].append(
                {"id": f"s_perm_{i}", "patch": f"mem_{i}", "law": "cells.route.passive_neutral_permeation@1", "species": "S", "permeability_m_per_s": 5e-7}
            )
            m[transporter.MODEL_KEY]["populations"].append(
                {
                    "id": f"hpump_{i}",
                    "host": f"mem_{i}",
                    "law": atp_synthase.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-7,
                    "roles": {"H": "H", "ATP": "ATP", "ADP": "ADP", "Pi": "Pi"},
                    "parameters": {"n_H": 3, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 1.0},
                    "held_rows": [],
                    "one_way": True,
                }
            )
            raw["experiment"]["transporter_controls"].append(
                {"transporter_id": f"hpump_{i}", "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
        m["operators"][0]["species"].append(
            {"id": "S", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": 2.0}, "catalogue": None, "evidence": None}
        )
        return raw

    for fp_law in ("nearest", "trilinear"):
        raw = _build_world(fp_law)
        spec = parse_spec(raw)
        model = get_model(spec.model)
        n_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
        assert n_checks <= 31

        dev_win = windows(spec, 3, "device")
        assert any(w.row_checks.decided_by == "device" for w in dev_win)
        if fp_law == "trilinear":
            host_win = windows(spec, 3, "host")
            assert_same_windows(host_win, dev_win)

        _, p = model.initial_values(spec)
        z = np.asarray(p.valence).reshape(-1, 1)
        cap = np.asarray(p.membrane_capacitance)
        assert np.allclose(np.asarray(dev_win[0].history.field_stage_volume_scale[1]), 0.5)
        for w in dev_win:
            vm_by_t = {
                round(float(t), 10): v
                for t, v in zip(w.observations.times, np.asarray(w.observations.membrane_voltage_V), strict=True)
            }
            assert vm_by_t
            for k in range(len(w.times)):
                row = model.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
                bal = model.balances(row, p)
                assert abs(float(bal["energy"])) < 1e-12
                assert abs(float(bal["field_grid_energy"])) < 1e-12
                assert float(np.max(np.abs(bal["field_debit_sync"]))) <= 1e-14
                qc = np.asarray(p.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                    z * np.asarray(row.amount_increment), axis=0
                )
                qo = np.asarray(p.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                    z * np.asarray(row.extracellular_amount_increment), axis=0
                )
                assert float(np.max(np.abs(qc + qo))) <= 1e-26
                tk = round(float(w.times[k]), 10)
                if tk in vm_by_t:
                    assert float(np.max(np.abs(qo + cap * vm_by_t[tk]))) <= 1e-25
                assert float(np.max(np.abs(row.electrode_charge_transferred_C))) == 0.0
                assert float(np.max(np.abs(row.electrode_work_pJ))) == 0.0

        f_dev = dev_win[-1].final.state
        dn_g = np.asarray(f_dev.field_restage_delta_fmol)
        dn_bg = np.asarray(f_dev.field_counter_ion_restage_delta_fmol)
        assert np.all(np.abs(dn_bg) > 0.0)
        assert float(np.max(np.abs(CHARGE_PER_FMOL * (np.sum(np.asarray(p.field_species_valence)[:, None] * dn_g, axis=0) + float(p.field_counter_ion_valence) * dn_bg)))) <= 1e-28

        if fp_law == "trilinear":
            # Bitwise checkpoint restart from mid-interval (0.003 s) and boundary (0.006 s)
            for w in dev_win:
                if round(float(w.final.time), 6) in (0.003, 0.006):
                    rest = windows(spec, 3, "device", w.final)
                    f_rest = rest[-1].final.state
                    for a, b in zip(f_dev, f_rest, strict=True):
                        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

            # Exact 0-ULP bitwise reversed-enumeration permutation invariance (reuses compiled device graph!)
            raw_rev = copy.deepcopy(raw)
            m_rev = raw_rev["model"]
            m_rev["cells"] = list(reversed(m_rev["cells"]))
            m_rev["extracellular"] = list(reversed(m_rev["extracellular"]))
            m_rev["membranes"] = list(reversed(m_rev["membranes"]))
            m_rev["closure"]["gauge_references"] = list(reversed(m_rev["closure"]["gauge_references"]))
            m_rev["operators"][0]["ports"] = list(reversed(m_rev["operators"][0]["ports"]))
            rev_win = windows(parse_spec(raw_rev), 3, "device")
            assert np.array_equal(
                np.asarray(f_dev.field_amount_fmol),
                np.asarray(rev_win[-1].final.state.field_amount_fmol),
            )

            # run_view metadata write + validation
            monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
            write_run(
                tmp_path / "fr84_phase2b_view",
                dev_win[0],
                view=run_view.Request({"label": "fr84-2b"}),
            )
            view_txt = (tmp_path / "fr84_phase2b_view" / "view.json").read_text()
            assert "field_counter_ion_restage_delta_fmol" in view_txt
            assert "field_max_lj_potential_V" in view_txt
