"""O2 third declared runnable molecular machine: `cells.machine.quinol_oxidase@1`
(docs/O2_DECLARED_MACHINES_DESIGN.md; docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.3).

Seconds and reason (D224): ~40-47 s cold on 3 CPUs (`taskset -c 20-22`; ~144 s pinned single-core
on CPU 20 under concurrent Lane B + Track 1 load; tier 2 alongside `test_atp_synthase_machine.py`
and `test_bacterial_flagellar_motor_machine.py`). Runs 1 compiled
`cells.model.resolved_pump_tissue@3` window program (`ecoli_cytochrome_bo3`, `n_H=8`,
`trapezoid_heat=True`, `one_way=True`) with `row_checks='device'` reused across forward
respiration, exact thermodynamic stall, reverse regime, and bitwise checkpoint restart; 1 compiled
`cells.execution.runner.run` execution of `cells.model.resolved_pump_composite@1` on electroneutral
`tbrucei_alternative_oxidase` (`n_H=0`, `reservoir_outside=True`, verifying strict
`Delta V_m == 0`); plus host-NumPy probes and `CompositeModel` buffered proton checks across all 4
`stoichiometry_only` biological reference preparations (`ecoli_cytochrome_bo3`,
`ecoli_cytochrome_bd1`, `mtb_cytochrome_bd` with menaquinol potential override,
`tbrucei_alternative_oxidase`), both proton-buffer modes (`cells.binding.rapid_binding@1` and
`cells.kind.rapid_proton_buffer@1`), held O2 boundary work, 1 M <-> 1 mM standard-state invariance,
default-pH helper/builder consistency, and fail-closed refusals. Verifies 0-infra-edit O2 scaling
across 3 declared machines with unchanged existing manifests.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import MODEL_ID as COMPOSITE_MODEL_ID
from cells.definitions.pump_composite_spec import CompositeModel, projection
from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.execution import runner
from cells.kinds import transporter
from cells.laws.electrochemistry import F, R
from cells.machines import atp_synthase
from cells.machines import bacterial_flagellar_motor as bfm
from cells.machines import quinol_oxidase as qox
from cells.records.io import load_snapshot, write_snapshot
from cells.registry import declarations
from cells.registry import machines as machine_registry
from cells.registry.models import get_model
from tests.window_row_check_fixtures import windows


def test_quinol_oxidase_declaration_preparations_stall_refusals_and_probes():
    """Registry lookup, 3-machine companion manifest (`cells.machines_manifest@1`) and standing
    validation with unchanged schemas, all 4 `stoichiometry_only` biological preparations plus
    custom `n_H`, fail-closed refusals (including electroneutral `n_H=0` voltage/pH stall refusals
    and `rapid_proton_buffer` refusal on `n_H > 0`), exact zero-parameter stall identities,
    1 M <-> 1 mM invariance, default-pH helper/builder consistency, menaquinol override, and live
    host-NumPy probes + buffered `CompositeModel` steps across all 4 preparations."""
    reg = machine_registry.active()
    machine = reg.get(qox.DECLARED_ID)
    assert machine is qox.MACHINE
    assert reg.lookup(qox.DECLARED_ID) is qox.MACHINE
    assert qox.DECLARED_ID in reg
    assert machine.errors() == []
    assert machine.representation == "aggregate_cycle"
    assert machine.host_kind == "cells.kind.transporter@1"
    assert machine.host_location == "membrane_patch"
    assert dict(machine.host_ends) == {
        "N": "cytoplasm_or_matrix",
        "P": "periplasm_or_intermembrane_space",
    }
    assert machine.models == (
        "cells.model.resolved_pump_composite@1",
        "cells.model.resolved_pump_tissue@3",
    )
    assert [bp.id for bp in machine.bound_pieces] == [
        qox.QUINOL_OXIDASE_LAW_ID,
        qox.HOST_KIND_ID,
        qox.RAPID_BINDING_LAW_ID,
        qox.PROTON_BUFFER_KIND_ID,
    ]
    assert [bp.role for bp in machine.bound_pieces] == [
        "primary_respiratory_cycle",
        "membrane_cycle_host",
        "proton_and_ligand_speciation_read",
        "proton_buffer_composition",
    ]
    assert [bp.required for bp in machine.bound_pieces] == [True, True, False, False]
    assert machine.models_explicitly and machine.omits
    assert machine.identity.complex_class == "quinol_oxygen_terminal_oxidase"
    assert machine.identity.ec_number == "7.1.1.3 / 7.1.1.7 / 1.10.3.11"
    assert machine.identity.go_complex_id == (
        "GO:0098803 (respiratory chain complex; GO:0009319 for cytochrome bo3)"
    )
    arch = machine.identity.subunit_architecture
    assert "PDB:7N9Z" in arch["heme_copper_bo3_oxidase"]
    assert "PDB:6RKO" in arch["cytochrome_bd_oxidase"]
    assert "PDB:7NKZ" in arch["cytochrome_bd_oxidase"]
    assert "PDB:3VV9" in arch["alternative_oxidase"]

    # Companion manifest & standing validation leave existing schemas intact.
    doc = declarations.manifest()
    sdoc = declarations.standing_manifest(doc=doc)
    mdoc = declarations.machines_manifest(doc=doc)
    standing = declarations.load_standing()
    assert standing is not None
    declarations.validate_standing(standing, doc)
    assert set(doc) == set(declarations.TOP_KEYS)
    assert set(sdoc) == set(declarations.STANDING_MANIFEST_TOP_KEYS)
    assert declarations.machines_format_errors(mdoc) == []
    assert declarations.machines_coverage_errors(mdoc, doc) == []
    machine_ids = [m["id"] for m in mdoc["machines"]]
    assert machine_ids == [m.machine_id for m in reg.machines()]
    assert {atp_synthase.DECLARED_ID, bfm.DECLARED_ID, qox.DECLARED_ID} <= set(machine_ids)

    # All 4 reference preparations: verified taxon IDs, c_ring_subunits=None, positive-int
    # stoichiometry (with `n_H` omitted for AOX -> resolved as 0), DOIs, and PDB structures.
    expected_preps = {
        "ecoli_cytochrome_bo3": (
            562,
            8,
            {"n_QH2": 2, "n_O2": 1, "n_H": 8},
            "10.1021/bi00230a019",
            "PDB:7N9Z",
        ),
        "ecoli_cytochrome_bd1": (
            562,
            4,
            {"n_QH2": 2, "n_O2": 1, "n_H": 4},
            "10.1021/bi00230a019",
            "PDB:6RKO",
        ),
        "mtb_cytochrome_bd": (
            1773,
            4,
            {"n_QH2": 2, "n_O2": 1, "n_H": 4},
            "10.1038/s41467-021-25537-z",
            "PDB:7NKZ",
        ),
        "tbrucei_alternative_oxidase": (
            5691,
            0,
            {"n_QH2": 2, "n_O2": 1},
            "10.1073/pnas.1218386110",
            "PDB:3VV9",
        ),
    }
    assert set(expected_preps) == {p.preparation_id for p in machine.identity.preparations}
    for prep_id, (taxon_id, expected_nh, stoich, doi, pdb_id) in expected_preps.items():
        prep = qox.get_preparation(prep_id)
        assert prep.taxon_id == taxon_id
        assert prep.c_ring_subunits is None
        assert dict(prep.stoichiometry) == stoich
        assert qox._preparation_n_H(prep) == expected_nh
        assert prep.parameter_status == "stoichiometry_only"
        assert prep.doi == doi
        assert pdb_id in prep.citation and pdb_id in prep.notes
        pop = machine.build_transporter(preparation=prep_id)
        assert pop["law"] == qox.QUINOL_OXIDASE_LAW_ID
        assert pop["parameters"]["n_H"] == expected_nh
        assert pop["parameters"]["k_O2"] == qox.DEFAULT_K_O2_M
        assert pop["roles"] == {"QH2": "QH2", "O2": "O2", "Q": "Q", "H": "H"}
        # Passing matching n_H alongside preparation is admitted.
        pop_match = machine.build_transporter(preparation=prep_id, n_H=expected_nh)
        assert pop_match["parameters"]["n_H"] == expected_nh

    # Custom n_H across full [0, 12] range works without a preparation.
    for custom_nh in (0, 1, 2, 6, 12):
        pop_c = machine.build_transporter(n_H=custom_nh, k_O2_M=1.0e-5)
        assert pop_c["parameters"] == {"n_H": custom_nh, "k_O2": 1.0e-5}

    # Fail-closed builder and analytical refusals.
    with pytest.raises(ConfigError, match="Unknown quinol oxidase preparation"):
        qox.get_preparation("unknown_oxidase")
    for kwargs, match in (
        (dict(preparation="ecoli_cytochrome_bo3", n_H=4), "Conflicting preparation"),
        (dict(preparation="tbrucei_alternative_oxidase", n_H=4), "Conflicting preparation"),
        (dict(n_H=True), "exact integer"),
        (dict(n_H=False), "exact integer"),
        (dict(n_H=-1), r"in \[0, 12\]"),
        (dict(n_H=13), r"in \[0, 12\]"),
        (dict(n_H=4.0), "exact integer"),
        (dict(k_O2_M=0.0), "positive finite"),
        (dict(k_O2_M=-1.0e-5), "positive finite"),
        (dict(k_O2_M=True), "positive finite"),
        (dict(rate_constant=0.0), "positive finite"),
        (dict(abundance=-1.0), "positive finite"),
        (dict(rate_constant=1e-200, abundance=1e-200), "positive and finite"),
        (dict(rate_constant=1e200, abundance=1e200), "positive and finite"),
        (dict(n_end="c"), "n_end must be"),
        (dict(one_way="yes"), "must be a bool"),
        (dict(roles={"bad_role": "QH2"}), "Unknown role key"),
        (dict(held_rows="O2"), "sequence of"),
        (dict(held_rows=[("bad", "N")]), "Unknown held_rows role"),
        (dict(held_rows=[("O2", "X")]), "held_rows end must be"),
        (dict(held_rows=[("O2", "N"), ("O2", "N")]), "Duplicate held_rows"),
    ):
        with pytest.raises(ConfigError, match=match):
            machine.build_transporter(**kwargs)

    for kwargs, match in (
        (dict(qh2_mM=0.0), "positive finite"),
        (dict(q_mM=-0.5), "positive finite"),
        (dict(o2_mM=float("nan")), "positive finite"),
        (dict(temperature_K=0.0), "positive finite"),
        (dict(ph_n=7.4, h_n_mM=1.0e-4), "not both"),
        (dict(ph_p=7.0, h_p_mM=1.0e-4), "not both"),
        (dict(ph_n=-400.0), "concentration range|out-of-range"),
        (dict(ph_p=400.0), "concentration range|out-of-range"),
        (dict(potentials={"QH2": 0.0, "Q": 0.0}), "missing required species"),
        (dict(proton_buffer={"species_id": "QH2"}), "must not collide"),
        (dict(proton_buffer={"unknown_k": 1}), "Unknown proton_buffer key"),
        (dict(proton_buffer={"mode": "bogus"}), "proton_buffer.mode must be"),
        (
            dict(preparation="ecoli_cytochrome_bo3", proton_buffer={"mode": "rapid_proton_buffer"}),
            "refused for electrogenic n_H=8",
        ),
        (
            dict(preparation="ecoli_cytochrome_bd1", proton_buffer={"mode": "rapid_proton_buffer"}),
            "refused for electrogenic n_H=4",
        ),
        (dict(composite=False, operators=[{"law": "dummy"}]), "composite=True"),
        (dict(observation_times=[]), "must be non-empty"),
        (dict(observation_times="0.0"), "non-empty sequence"),
        (dict(end_time=1e308, dt=1e-300), "end_time / dt must be positive and finite"),
        (dict(qh2_mM=1e200, cell_volume_pL=1e200), "Initial intracellular amount"),
        (dict(o2_outside_mM=1e200, outside_volume_pL=1e200), "Initial extracellular amount"),
        (dict(capacitance_F=1e250, vm_V=1e100), "q_cell_C is non-finite"),
    ):
        with pytest.raises(ConfigError, match=match):
            machine.build_world_definition(**kwargs)

    # Analytical stall refusals: electroneutral n_H=0 has no V_stall or delta_pH_stall (ValueError).
    with pytest.raises(ValueError, match="electroneutral n_H=0"):
        qox.thermodynamic_stall_potential_V(n_H=0)
    with pytest.raises(ValueError, match="electroneutral n_H=0"):
        qox.thermodynamic_stall_delta_ph(n_H=0)
    for fn, bad_kwargs in (
        (qox.thermodynamic_stall_potential_V, dict(n_H=True)),
        (qox.thermodynamic_stall_potential_V, dict(n_H=-1)),
        (qox.thermodynamic_stall_potential_V, dict(n_H=8, temperature_K=1e308)),
        (qox.thermodynamic_stall_delta_ph, dict(n_H=8, vm_V=1e308)),
        (qox.thermodynamic_stall_quinone_ratio, dict(n_H=-1)),
        (qox.thermodynamic_stall_quinone_ratio, dict(n_H=False)),
        (
            qox.thermodynamic_stall_quinone_ratio,
            dict(n_H=0, potentials={"QH2": 1000.0, "Q": 0.0, "O2": 0.0, "H": 0.0}),
        ),
        (
            qox.thermodynamic_stall_quinone_ratio,
            dict(n_H=0, potentials={"QH2": -1000.0, "Q": 0.0, "O2": 0.0, "H": 0.0}),
        ),
    ):
        with pytest.raises(ConfigError):
            fn(**bad_kwargs)

    # Extreme signed log-sum stability: exact cancellation at +/-1e308 potentials and 1e+/-200 c.
    sym_mu = {"QH2": 1e308, "Q": 1e308, "O2": 0.0, "H": 0.0}
    for c_ext in (1.0, 1e-200, 1e200):
        assert (
            qox.thermodynamic_stall_potential_V(
                n_H=8,
                qh2_mM=c_ext,
                q_mM=c_ext,
                o2_mM=1000.0,
                ph_n=7.0,
                ph_p=7.0,
                standard_concentration_mM=1000.0,
                potentials=sym_mu,
            )
            == 0.0
        )
        assert (
            qox.thermodynamic_stall_delta_ph(
                n_H=8,
                qh2_mM=c_ext,
                q_mM=c_ext,
                o2_mM=1000.0,
                vm_V=0.0,
                standard_concentration_mM=1000.0,
                potentials=sym_mu,
            )
            == 0.0
        )
    assert qox.thermodynamic_stall_quinone_ratio(
        n_H=0, o2_mM=1000.0, standard_concentration_mM=1000.0, potentials=sym_mu
    ) == pytest.approx(1.0, rel=1e-14)

    # Exact 1 M (1000 mM) <-> 1 mM (1.0 mM) standard-state invariance across all 3 helpers.
    for nh in (4, 8):
        v_1m = qox.thermodynamic_stall_potential_V(n_H=nh, standard_concentration_mM=1000.0)
        v_1mm = qox.thermodynamic_stall_potential_V(n_H=nh, standard_concentration_mM=1.0)
        assert abs(v_1m - v_1mm) <= 1e-14
        dph_1m = qox.thermodynamic_stall_delta_ph(
            n_H=nh, vm_V=-0.15, standard_concentration_mM=1000.0
        )
        dph_1mm = qox.thermodynamic_stall_delta_ph(
            n_H=nh, vm_V=-0.15, standard_concentration_mM=1.0
        )
        assert abs(dph_1m - dph_1mm) <= 1e-14
    for nh in (0, 4, 8):
        r_1m = qox.thermodynamic_stall_quinone_ratio(
            n_H=nh, vm_V=-0.35, standard_concentration_mM=1000.0
        )
        r_1mm = qox.thermodynamic_stall_quinone_ratio(
            n_H=nh, vm_V=-0.35, standard_concentration_mM=1.0
        )
        assert r_1m == pytest.approx(r_1mm, rel=1e-13)

    # Exact default-pH consistency (DEFAULT_N_PH = 7.4, DEFAULT_P_PH = 7.0) and mutual inverses.
    assert qox.DEFAULT_N_PH == 7.4 and qox.DEFAULT_P_PH == 7.0
    v_bo3 = qox.thermodynamic_stall_potential_V(n_H=8)
    v_bd = qox.thermodynamic_stall_potential_V(n_H=4)
    assert v_bo3 < -0.30 and v_bd < -0.65  # bd stalls at ~2x deeper PMF than bo3!
    # At equal Delta pH = 0, V_stall(bd) / V_stall(bo3) == 2.0 exactly.
    v_bo3_0 = qox.thermodynamic_stall_potential_V(n_H=8, ph_n=7.4, ph_p=7.4)
    v_bd_0 = qox.thermodynamic_stall_potential_V(n_H=4, ph_n=7.4, ph_p=7.4)
    assert v_bd_0 / v_bo3_0 == pytest.approx(2.0, rel=1e-14)
    # Mutual inverse: V_stall -> delta_pH_stall == DEFAULT_N_PH - DEFAULT_P_PH == 0.4,
    # and stall_quinone_ratio(vm_V=V_stall) == DEFAULT_Q_MM / DEFAULT_QH2_MM.
    for nh, v_s in ((8, v_bo3), (4, v_bd)):
        dph_back = qox.thermodynamic_stall_delta_ph(n_H=nh, vm_V=v_s)
        assert dph_back == pytest.approx(qox.DEFAULT_N_PH - qox.DEFAULT_P_PH, rel=1e-13, abs=1e-13)
        r_back = qox.thermodynamic_stall_quinone_ratio(n_H=nh, vm_V=v_s)
        assert r_back == pytest.approx(qox.DEFAULT_Q_MM / qox.DEFAULT_QH2_MM, rel=1e-12)

    # AOX (n_H=0) stall quinone ratio is strictly independent of vm_V and pH.
    r_aox_0 = qox.thermodynamic_stall_quinone_ratio(n_H=0, vm_V=0.0, ph_n=7.4, ph_p=7.0)
    r_aox_hi = qox.thermodynamic_stall_quinone_ratio(n_H=0, vm_V=-0.40, ph_n=8.2, ph_p=5.5)
    assert r_aox_0 == r_aox_hi

    # Menaquinol override for M. tuberculosis cytochrome bd: shifting mu[QH2] by +13.0 RT
    # shifts V_stall by exact -(2 / n_H) * (R * T / F) * 13.0.
    base_mu = qox.default_standard_potentials(temperature_K=310.0)
    delta_mu_mk = 13.0
    mk_mu = {**base_mu, "QH2": base_mu["QH2"] + delta_mu_mk}
    v_bd_mk = qox.thermodynamic_stall_potential_V(n_H=4, potentials=mk_mu)
    assert (v_bd_mk - v_bd) == pytest.approx(
        -(2.0 / 4.0) * (R * 310.0 / F) * delta_mu_mk, rel=1e-13
    )

    # Live host-NumPy probes & single-step checks across all 4 preparations in forward, stall,
    # and reverse regimes (verifying exact default-pH agreement between helper and builder!).
    def _probe_and_step(raw):
        spec = parse_spec(raw)
        impl = get_model(spec.model)
        st0, p = impl.initial_values(spec)
        ctrl = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        ro0 = impl.readouts(st0, ctrl, p, xp=np)
        assert bool(ro0.valid)
        v0 = np.asarray(ro0.field.potential_V)
        pr = transporter.probe(st0, v0, ctrl, p, xp=np)
        st1, ok = impl.imex_step(st0, spec.execution.dt, ctrl, p, xp=np)
        assert bool(ok)
        ro1 = impl.readouts(st1, ctrl, p, xp=np)
        v1 = np.asarray(ro1.field.potential_V)
        hist = impl.STATE_TYPE(*(np.stack(v) for v in zip(st0, st1, strict=True)))
        diag = impl.check_values(hist, spec, steps=np.array([0, 1]))
        assert diag["max_energy_balance_relative"] <= 1e-5
        assert diag["max_balance_error_fmol"] <= 1e-12
        assert diag["max_global_balance_error_fmol"] <= 1e-12
        assert diag["max_global_charge_bound_ratio"] <= 1.0
        return spec, st0, st1, pr, float(v0[0] - v0[1]), float(v1[0] - v1[1])

    # Electrogenic preparations: bo3 (n_H=8), bd1 (n_H=4), mtb_bd (n_H=4 with menaquinol override).
    for prep_id, nh, pot_override in (
        ("ecoli_cytochrome_bo3", 8, None),
        ("ecoli_cytochrome_bd1", 4, None),
        ("mtb_cytochrome_bd", 4, mk_mu),
    ):
        v_s = qox.thermodynamic_stall_potential_V(n_H=nh, potentials=pot_override)
        for label, vm_test in (("fwd", -0.15), ("stall", v_s), ("rev", v_s - 0.025)):
            spec, _, st1, pr, vm0, vm1 = _probe_and_step(
                machine.build_world_definition(
                    preparation=prep_id,
                    rate_constant=1.0e-5,
                    vm_V=vm_test,
                    potentials=pot_override,
                    jit=False,
                )
            )
            assert vm0 == pytest.approx(vm_test, rel=1e-12, abs=1e-14)
            x_val = float(pr.modes.x[0, 0])
            j_val = float(pr.modes.j[0, 0])
            jp_val = float(pr.modes.j_plus[0, 0])
            extent = float(st1.cycle_count[0, 0])
            sp_ids = list(spec.model.species_ids)
            q_i, qh2_i, h_i = sp_ids.index("Q"), sp_ids.index("QH2"), sp_ids.index("H")
            # Quinone moiety conserved: dQ + dQH2 == 0.
            assert abs(
                float(st1.amount_increment[q_i, 0]) + float(st1.amount_increment[qh2_i, 0])
            ) <= 1e-15
            if label == "stall":
                assert abs(x_val) <= 1e-12
                assert abs(j_val) <= 1e-12 * max(jp_val, 1.0)
                assert abs(extent) <= 1e-12 * 5.0e-4 * 1.0e-4
            elif label == "fwd":
                assert x_val < 0.0 and j_val > 0.0 and extent > 0.0
                # Pumping H+ from N -> P hyperpolarizes the vesicle (vm1 < vm0).
                assert vm1 < vm0
                assert float(st1.amount_increment[h_i, 0]) == pytest.approx(
                    -nh * extent, rel=1e-12, abs=1e-18
                )
                assert float(st1.extracellular_amount_increment[h_i, 0]) == pytest.approx(
                    nh * extent, rel=1e-12, abs=1e-18
                )
            else:
                assert x_val > 0.0 and j_val < 0.0 and extent < 0.0
                assert vm1 > vm0  # Reverse proton influx depolarizes vesicle.

    # Bioenergetic contrast: at v_bo3 - 0.05, bo3 is reversed (J < 0) while bd1 is still forward!
    _, _, _, pr_bd_at_bo3_rev, _, _ = _probe_and_step(
        machine.build_world_definition(
            preparation="ecoli_cytochrome_bd1", vm_V=v_bo3 - 0.05, jit=False
        )
    )
    assert float(pr_bd_at_bo3_rev.modes.j[0, 0]) > 0.0

    # Default-pH stall_delta_ph agreement: setting ph_p = DEFAULT_N_PH - stall_delta_ph with
    # default ph_n yields exact stall X = 0, J = 0 in the vesicle builder.
    dph_bo3_at_m030 = qox.thermodynamic_stall_delta_ph(n_H=8, vm_V=-0.30)
    _, _, _, pr_dph, _, _ = _probe_and_step(
        machine.build_world_definition(
            preparation="ecoli_cytochrome_bo3",
            vm_V=-0.30,
            ph_p=qox.DEFAULT_N_PH - dph_bo3_at_m030,
            jit=False,
        )
    )
    assert abs(float(pr_dph.modes.x[0, 0])) <= 1e-12
    assert abs(float(pr_dph.modes.j[0, 0])) <= 1e-12 * float(pr_dph.modes.j_plus[0, 0])

    # Electroneutral AOX (n_H=0): forward, exact BEARD_2005 stall, and mild-potential forward/
    # stall/reverse, verifying strictly Delta V_m == 0.0 and zero H+ movement in every regime!
    r_aox_beard = qox.thermodynamic_stall_quinone_ratio(n_H=0)
    _, _, st_aox_st, pr_aox_st, vm0_st, vm1_st = _probe_and_step(
        machine.build_world_definition(
            preparation="tbrucei_alternative_oxidase",
            q_mM=1.0,
            qh2_mM=1.0 / r_aox_beard,
            vm_V=-0.15,
            jit=False,
        )
    )
    assert abs(float(pr_aox_st.modes.x[0, 0])) <= 1e-12
    assert abs(float(pr_aox_st.modes.j[0, 0])) <= 1e-12
    assert abs(float(st_aox_st.cycle_count[0, 0])) <= 1e-20
    assert vm1_st == vm0_st

    mild_mu = {"QH2": 2.0, "Q": 0.0, "O2": 0.0, "H": 0.0}
    r_aox_mild = qox.thermodynamic_stall_quinone_ratio(n_H=0, potentials=mild_mu)
    for label, q_scale in (("fwd", 0.25), ("stall", 1.0), ("rev", 4.0)):
        spec_a, _, st_a, pr_a, vm0_a, vm1_a = _probe_and_step(
            machine.build_world_definition(
                preparation="tbrucei_alternative_oxidase",
                qh2_mM=1.0,
                q_mM=r_aox_mild * q_scale,
                vm_V=-0.15,
                potentials=mild_mu,
                jit=False,
            )
        )
        sp_a = list(spec_a.model.species_ids)
        h_ia = sp_a.index("H")
        assert float(st_a.amount_increment[h_ia, 0]) == 0.0
        assert float(st_a.extracellular_amount_increment[h_ia, 0]) == 0.0
        assert vm1_a == vm0_a  # Strictly electroneutral: zero membrane potential change!
        if label == "stall":
            assert abs(float(pr_a.modes.x[0, 0])) <= 1e-12
            assert abs(float(pr_a.modes.j[0, 0])) <= 1e-12 * float(pr_a.modes.j_plus[0, 0])
        elif label == "fwd":
            assert float(pr_a.modes.j[0, 0]) > 0.0 and float(st_a.cycle_count[0, 0]) > 0.0
        else:
            assert float(pr_a.modes.j[0, 0]) < 0.0 and float(st_a.cycle_count[0, 0]) < 0.0

    # Held O2 boundary work accounting (`held_o2=True`) on host NumPy.
    mu_o2_custom = {**base_mu, "O2": 5.0}
    spec_ho2, _, st_ho2, _, _, _ = _probe_and_step(
        machine.build_world_definition(
            preparation="ecoli_cytochrome_bo3",
            held_o2=True,
            potentials=mu_o2_custom,
            jit=False,
        )
    )
    o2_i = list(spec_ho2.model.species_ids).index("O2")
    ext_ho2 = float(st_ho2.cycle_count[0, 0])
    assert ext_ho2 > 0.0
    assert float(st_ho2.amount_increment[o2_i, 0]) == 0.0
    assert float(st_ho2.cycle_supplied_fmol[o2_i, 0]) == pytest.approx(ext_ho2, rel=1e-12)
    # Work = +1e-3 * R * T * extent * (mu_O2 + ln(c_O2 / c0)).
    expected_w = (
        1.0e-3
        * R
        * 310.0
        * ext_ho2
        * (mu_o2_custom["O2"] + math.log(qox.DEFAULT_O2_MM / 1000.0))
    )
    assert float(st_ho2.cycle_metabolic_work_pJ[0]) == pytest.approx(expected_w, rel=1e-12)

    # Proton buffer composition on `CompositeModel` exercising BOTH bound buffer pieces:
    # 1) `cells.binding.rapid_binding@1` on electrogenic `bo3` (n_H=8), `bd1` (n_H=4), and `AOX`
    #    (n_H=0);
    # 2) `cells.kind.rapid_proton_buffer@1` directly on electroneutral `AOX` (n_H=0).
    for prep_id, buf_cfg in (
        ("ecoli_cytochrome_bo3", True),
        ("ecoli_cytochrome_bd1", {"mode": "rapid_binding", "pK": 7.2, "buffer_outside": True}),
        ("tbrucei_alternative_oxidase", {"mode": "rapid_binding", "pK": 7.2}),
        ("tbrucei_alternative_oxidase", {"mode": "rapid_proton_buffer", "pK": 7.2}),
    ):
        raw_buf = machine.build_world_definition(
            preparation=prep_id,
            composite=True,
            proton_buffer=buf_cfg,
            vm_V=-0.15,
            standard_concentration_mM=1.0 if prep_id == "ecoli_cytochrome_bd1" else 1000.0,
            dt=1.0e-4,
            end_time=1.0e-4,
            observation_times=[0.0, 1.0e-4],
            jit=False,
        )
        spec_buf = parse_spec(raw_buf)
        assert isinstance(spec_buf.model, CompositeModel)
        assert raw_buf["model"]["id"] == COMPOSITE_MODEL_ID
        impl_buf = get_model(spec_buf.model)
        st_b, p_b = impl_buf.initial_values(spec_buf)
        st_in = impl_buf.inner.STATE_TYPE(
            *(getattr(st_b, f) for f in impl_buf.inner.STATE_TYPE._fields)
        )
        p_in = impl_buf.inner.LAYOUT_TYPE(
            *(getattr(p_b, f) for f in impl_buf.inner.LAYOUT_TYPE._fields)
        )
        ctrl_in = impl_buf.inner.Control(
            *(v[0] for v in control_values(projection(spec_buf), [0.0]))
        )
        st_in1, ok_b = impl_buf.inner.imex_step(st_in, 1.0e-4, ctrl_in, p_in, xp=np)
        assert bool(ok_b)
        final_b = st_b._replace(**st_in1._asdict())
        hist_b = impl_buf.STATE_TYPE(*(np.stack(v) for v in zip(st_b, final_b, strict=True)))
        diag_b = impl_buf.check_values(hist_b, spec_buf, steps=np.array([0, 1]))
        assert diag_b["max_energy_balance_relative"] <= 1e-5
        assert diag_b["max_balance_error_fmol"] <= 1e-12
        assert diag_b["max_global_balance_error_fmol"] <= 1e-12
        assert diag_b["max_global_charge_bound_ratio"] <= 1.0
        assert float(final_b.cycle_count[0, 0]) > 0.0
        assert float(final_b.cycle_dissipated_energy_pJ[0]) > 0.0


def test_quinol_oxidase_compiled_forward_stall_reverse_restart_and_composite(tmp_path):
    """Compiled end-to-end execution of `cells.machine.quinol_oxidase@1`:
      1) `cells.model.resolved_pump_tissue@3` (`ecoli_cytochrome_bo3`, `n_H=8`, single compiled
         window program reused across forward respiration, exact thermodynamic stall, and reverse
         super-stall regime) with `trapezoid_heat=True`, `one_way=True`, `row_checks='device'`,
         exact quinone moiety / stoichiometry / charge / energy closure, and bitwise checkpoint
         restart;
      2) `cells.model.resolved_pump_composite@1` compiled via `cells.execution.runner.run` on
         electroneutral `tbrucei_alternative_oxidase` (`n_H=0`, `reservoir_outside=True`),
         verifying strict `Delta V_m == 0.0`, conserved quinone moiety, and closed ledgers."""
    machine = machine_registry.active().lookup(qox.DECLARED_ID)
    dt, end_time = 1.0e-4, 8.0e-4
    obs = [0.0, 4.0 * dt, end_time]
    v_stall_bo3 = qox.thermodynamic_stall_potential_V(n_H=8)

    def _run_v3(
        vm_V: float, *, expect_sign: int, row_mode: str = "host", check_restart: bool = False
    ):
        raw = machine.build_world_definition(
            preparation="ecoli_cytochrome_bo3",
            rate_constant=1.0e-5,
            vm_V=vm_V,
            trapezoid_heat=True,
            one_way=True,
            dt=dt,
            end_time=end_time,
            observation_times=obs,
            jit=True,
        )
        spec = parse_spec(raw)
        impl = get_model(spec.model)
        wins = windows(spec, 4, row_mode)
        assert len(wins) == 2
        if row_mode == "device":
            assert any(w.row_checks.decided_by == "device" for w in wins)
        rows = {}
        for w in wins:
            for k_i, t_val in enumerate(np.asarray(w.times)):
                rows[float(t_val)] = type(w.final.state)(*(np.asarray(v)[k_i] for v in w.history))
        times = sorted(rows)
        history = impl.STATE_TYPE(
            *(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True))
        )
        steps = np.array([int(round(t / dt)) for t in times])
        diag = impl.check_values(history, spec, steps=steps)
        assert diag["max_energy_balance_relative"] <= 1e-5
        assert diag["max_global_charge_bound_ratio"] <= 1.0
        assert diag["max_balance_error_fmol"] <= 1e-12
        assert diag["max_global_balance_error_fmol"] <= 1e-12

        final = wins[-1].final.state
        extent = float(final.cycle_count[0, 0])
        fwd = float(final.cycle_forward_fmol[0, 0])
        bwd = float(final.cycle_backward_fmol[0, 0])
        q_heat = float(final.cycle_dissipated_energy_pJ[0])
        assert fwd >= 0.0 and bwd >= 0.0
        assert (fwd - bwd) == pytest.approx(extent, rel=1e-12, abs=1e-18)

        # Exact 2 QH2 + 1 O2 + 8 H+(N) <-> 2 Q + 8 H+(P) stoichiometry & quinone moiety closure.
        sp_ids = list(spec.model.species_ids)
        qh2_i, o2_i, q_i, h_i = (sp_ids.index(s) for s in ("QH2", "O2", "Q", "H"))
        dqh2 = float(final.amount_increment[qh2_i, 0])
        do2 = float(final.amount_increment[o2_i, 0])
        dq = float(final.amount_increment[q_i, 0])
        dh_n = float(final.amount_increment[h_i, 0])
        dh_p = float(final.extracellular_amount_increment[h_i, 0])
        assert dqh2 == pytest.approx(-2.0 * extent, rel=1e-12, abs=1e-18)
        assert do2 == pytest.approx(-extent, rel=1e-12, abs=1e-18)
        assert dq == pytest.approx(2.0 * extent, rel=1e-12, abs=1e-18)
        assert abs(dq + dqh2) <= 1e-15  # Exact quinone moiety conservation: Q + QH2 = const.
        assert dh_n == pytest.approx(-8.0 * extent, rel=1e-12, abs=1e-18)
        assert dh_p == pytest.approx(8.0 * extent, rel=1e-12, abs=1e-18)

        # Check membrane potential direction via model readouts.
        st0, params = impl.initial_values(spec)
        ctrl0 = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        ro0 = impl.readouts(st0, ctrl0, params, xp=np)
        ro_f = impl.readouts(final, ctrl0, params, xp=np)
        vm0 = float(np.asarray(ro0.field.potential_V)[0] - np.asarray(ro0.field.potential_V)[1])
        vm_f = float(np.asarray(ro_f.field.potential_V)[0] - np.asarray(ro_f.field.potential_V)[1])

        if expect_sign == 0:
            assert abs(extent) <= 1e-12 * 1.0e-5 * end_time
            assert q_heat >= 0.0 and abs(q_heat) <= 1e-18
            assert abs(vm_f - vm0) <= 1e-12
        elif expect_sign > 0:
            assert extent > 0.0 and fwd > bwd and q_heat > 0.0
            assert vm_f < vm0  # Forward H+ pumping N -> P hyperpolarizes the vesicle.
        else:
            assert extent < 0.0 and bwd > fwd and q_heat > 0.0
            assert vm_f > vm0  # Super-stall reverse H+ influx depolarizes the vesicle.

        if check_restart:
            snap = write_snapshot(tmp_path / "qox_bo3_half", spec, wins[0].final)
            loaded = load_snapshot(snap)
            resumed = windows(spec, 4, "host", loaded.checkpoint)
            assert len(resumed) == 1
            for arr_a, arr_b in zip(final, resumed[-1].final.state, strict=True):
                np_a, np_b = np.asarray(arr_a), np.asarray(arr_b)
                assert np_a.dtype == np_b.dtype and np_a.tobytes() == np_b.tobytes()

    _run_v3(-0.15, expect_sign=+1, row_mode="device", check_restart=True)
    _run_v3(v_stall_bo3, expect_sign=0, row_mode="host")
    _run_v3(v_stall_bo3 - 0.025, expect_sign=-1, row_mode="host")

    # 2. Compiled `cells.model.resolved_pump_composite@1` via `runner.run` on electroneutral
    #    `tbrucei_alternative_oxidase` (`n_H=0`) with grounded bath (`reservoir_outside=True`).
    raw_comp = machine.build_world_definition(
        preparation="tbrucei_alternative_oxidase",
        rate_constant=5.0e-4,
        composite=True,
        reservoir_outside=True,
        trapezoid_heat=False,
        one_way=True,
        vm_V=-0.15,
        dt=dt,
        end_time=dt,
        observation_times=[0.0, dt],
        jit=True,
    )
    spec_comp = parse_spec(raw_comp)
    assert isinstance(spec_comp.model, CompositeModel)
    assert raw_comp["model"]["id"] == COMPOSITE_MODEL_ID
    res_comp = runner.run(spec_comp)
    assert res_comp.diagnostics["max_energy_balance_relative"] <= 1e-5
    assert res_comp.diagnostics["max_balance_error_fmol"] <= 1e-12
    assert res_comp.diagnostics["max_global_balance_error_fmol"] <= 1e-12
    assert res_comp.diagnostics["max_global_charge_bound_ratio"] <= 1.0

    fin_c = res_comp.final.state
    ext_c = float(fin_c.cycle_count[0, 0])
    assert ext_c > 0.0
    assert float(fin_c.cycle_dissipated_energy_pJ[0]) > 0.0
    sp_c = list(spec_comp.model.species_ids)
    qh2_ic, o2_ic, q_ic, h_ic = (sp_c.index(s) for s in ("QH2", "O2", "Q", "H"))
    assert float(fin_c.amount_increment[qh2_ic, 0]) == pytest.approx(-2.0 * ext_c, rel=1e-12)
    assert float(fin_c.amount_increment[q_ic, 0]) == pytest.approx(2.0 * ext_c, rel=1e-12)
    assert float(fin_c.amount_increment[o2_ic, 0]) == pytest.approx(-ext_c, rel=1e-12)
    assert abs(
        float(fin_c.amount_increment[q_ic, 0]) + float(fin_c.amount_increment[qh2_ic, 0])
    ) <= 1e-15
    # Electroneutral AOX moves zero H+ and leaves V_m strictly unchanged (Delta psi == 0).
    assert float(fin_c.amount_increment[h_ic, 0]) == 0.0
    assert float(fin_c.extracellular_amount_increment[h_ic, 0]) == 0.0
    obs_c = res_comp.observations
    v_comp_0 = float(obs_c.cell_potential_V[0, 0] - obs_c.extracellular_potential_V[0, 0])
    v_comp_1 = float(obs_c.cell_potential_V[-1, 0] - obs_c.extracellular_potential_V[-1, 0])
    assert v_comp_0 == pytest.approx(-0.15, rel=1e-12, abs=1e-14)
    assert v_comp_1 == v_comp_0
