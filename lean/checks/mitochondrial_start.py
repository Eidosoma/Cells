"""MT-1b G5 development check. Solve state 4 from the declared inputs and Cells laws.

All concentrations below are M, rates mol/(L mito s), potentials mV (P minus N).
No reference trajectory, Step 0 fixture, output value or relaxed guard seeds the roots.
"""

import json
import math
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import expit

from cells.definitions.specs import ConfigError
from cells.execution.runner import run
from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R, ghk_leak
from cells.laws.routes import logmean_electrodiffusion_forms as forms_law
from cells.models import surface_pump_v3 as tissue
from cells.numerics.surface_field import CHARGE_ATOL_C
from tests.unit import test_mito_cycle_laws as fx
from validation.compartment_ph_engine import definitions as fr
from validation.mitochondria import beard2005_cardiac as src
from validation.mitochondria import component_comparison as cc

PARAM = src.parameter
WN, WP = PARAM("V_x"), PARAM("V_i")
CAP = PARAM("C_IM")
FARADS = CAP * F * 1e-9  # per 1 pL mitochondrion, mol/(L mV) to C/V
AREA = FARADS / 0.01
TEMP = 298.15
P_H = PARAM("X_Hle") * R * TEMP / F * 1e-12 / AREA
P_O2 = 9.9e-5
G = PARAM("gamma") * PARAM("p_Pi")
GA = PARAM("gamma") * PARAM("p_A")
TRACE = 1e-12
KD = PARAM("k_dH")
HE = 10**-7.1
ANCHOR_PH = 7.1418
LAWS = dict(
    c1="complex_I",
    c3="complex_III_eq24",
    c4="complex_IV",
    f1="atp_synthase",
    ant="nucleotide_exchange",
    pic="phosphate_carrier",
    khe="k_h_exchange",
    dh="nadh_supply",
    ak="adenylate_kinase",
)
Z = dict(H=1, K=1, Mg=2, ATP=-4, ADP=-3, AMP=-2, Pi=-2, NADH=-2, NAD=-1, cytc_red=2, cytc_ox=3)


def charge(rows):
    return math.fsum(Z.get(s, 0) * v for s, v in rows.items())


def bath(pi):
    return dict(
        Pi=pi,
        K=0.15,
        Mg=0.005,
        H=HE + pi * HE / (HE + KD),
        ATP=TRACE,
        ADP=TRACE,
        AMP=TRACE,
        O2=26e-6,
    )


def bound_mg(rows, x):
    return rows["ATP"] * x / (x + PARAM("K_MgATP")) + rows["ADP"] * x / (x + PARAM("K_MgADP"))


def free_mg(rows, weight=1.0):
    return brentq(lambda x: x + weight * bound_mg(rows, x) - rows["Mg"], 0, rows["Mg"], xtol=1e-22)


def free(rows, h, end):
    ka, kd = PARAM("K_MgATP"), PARAM("K_MgADP")
    mg = free_mg(rows)
    c = dict(
        rows,
        H=h,
        Mg=mg,
        ATP=rows["ATP"] * ka / (mg + ka),
        ADP=rows["ADP"] * kd / (mg + kd),
        Pi=rows["Pi"] * KD / (KD + h),
    )
    return {f"{cc.SET_INPUT.get(name, name)}_{end}": v for name, v in c.items()}


def split(pool, x):
    return PARAM(pool) * 1e-3 * expit(x), PARAM(pool) * 1e-3 * expit(-x)


def balances(x, pi):
    # Each pair of binder forms has one permeability. At zero outer voltage
    # their fluxes sum to that coefficient times the total concentration difference.
    # At steady state ANT exports a, the IMS kinase makes k, complex IV consumes w.
    # Thus inward ADP, ATP, AMP rates are a+2k, -a-k, -k. Pi and H both enter at a.
    v, nad, q, cyt, atp, phos, dose, b, w, ph = x
    w = w * 1e-4
    k = b * PARAM("X_AK") * TRACE**2
    beta = k / (GA * TRACE)
    low = -1 - beta
    high = min(1 - 2 * beta, G * pi / (GA * TRACE))
    # Bound a so the three outer adenylates and phosphate stay positive.
    alpha = low * expit(-dose) + high * expit(dose)
    a = alpha * GA * TRACE
    p = bath(pi)
    p.update(
        ATP=TRACE * (1 + alpha + beta),
        ADP=TRACE * (1 - alpha - 2 * beta),
        AMP=TRACE * (1 + beta),
        Pi=pi - a / G,
        H=p["H"] - a / G,
        O2=p["O2"] - w / G,
    )
    # Free Mg and nucleotide-bound Mg travel with different permeabilities.
    e = bath(pi)
    me = free_mg(e)
    p["Mg"] = me + (GA / G) * bound_mg(e, me)
    mp = free_mg(p, GA / G)
    p["Mg"] = mp + bound_mg(p, mp)
    p["cytc_red"], p["cytc_ox"] = split("cytC_tot", cyt)
    # Positive root of hp + Pi_P hp/(Kd+hp) = H_P, without subtracting close roots.
    u = KD + p["Pi"] - p["H"]
    hp = 2 * KD * p["H"] / (u + math.sqrt(u * u + 4 * KD * p["H"]))
    hn = 10**-ph
    n = dict(
        K=p["K"] * hn / hp,
        Mg=0.005,
        Pi=p["Pi"] * math.exp(phos),
        O2=p["O2"] - w / (AREA * P_O2 * 1e15),
        S_ox=0.001,
        S_red=0.001 / src.held_pair_ratio(),
    )
    n["H"] = hn + 0.040 * hn / (hn + HE) + n["Pi"] * hn / (hn + KD)
    n["ATP"], n["ADP"] = split("A_tot", atp)
    n["NADH"], n["NAD"] = split("NAD_tot", nad)
    n["QH2"], n["Q"] = split("Q_tot", q)
    leak = float(ghk_leak(1e3 * hn, 1e3 * hp, -v * 1e-3, 1, TEMP, AREA, P_H, 1.0, xp=np)) / 1000
    targets = dict(c1=2 * w, c3=2 * w, c4=w, dh=2 * w, f1=a, ant=a, pic=a, khe=0.0, ak=k)
    return n, p, v, hp, targets, leak


def adapters():
    data = Path(cc.__file__).parent / "references/components/interface/inputs.json"
    inputs = json.loads(data.read_text())
    out = {}
    for key, law in LAWS.items():
        out[key], reason = cc.engine_adapter(law, inputs)
        assert out[key] is not None, reason
    return out


def solve(laws, pi, inventory=None):
    """Fit only the steady balance equations. K/H exchange is at its analytic zero."""

    def residual(x):
        n, p, v, hp, targets, leak = balances(x, pi)
        coords = free(n, 10 ** -x[-1], "N") | free(p, hp, "P")
        err = []
        for key in ("c1", "c3", "c4", "dh", "f1", "ant", "pic", "ak"):
            out = laws[key].evaluate(dict(dpsi_mV=v), coords)
            target = targets[key]
            # Log of the balanced positive rates, even when J changes sign.
            err.append(
                math.log((out["S"] + max(0.0, -target)) / (out["J_minus"] + max(0.0, target)))
            )
        err.append((leak - 20 * targets["c4"] + 4 * targets["ant"]) * 1e3)
        err.append(
            x[-1] - ANCHOR_PH if inventory is None else (CAP * v + WN * charge(n) - inventory) * 100
        )
        return np.array(err)

    guess = [180.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, ANCHOR_PH]
    fit = least_squares(
        residual,
        guess,
        bounds=(
            [50.0, -25, -25, -25, -40, -20, -22, -10, 0.01, 6.5],
            [280.0, 25, 25, 25, 25, 20, 22, 10, 10, 7.8],
        ),
        xtol=1e-13,
        gtol=1e-13,
        ftol=1e-13,
        max_nfev=80,
    )
    return fit


def faced(laws, pi, fit, dt):
    """One matrix capacitor. Outer face P→bath, opposite to the inward balances above."""
    n, p, v, *_ = balances(fit.x, pi)
    raw = fx.host_p_world()
    m = raw["model"]
    matrix = m["cells"][0]
    outside = {o["id"]: o for o in m["extracellular"]}
    ims, external = outside[fr.LUMEN], outside[fr.BATH]
    m["membranes"] = [patch for patch in m["membranes"] if patch["id"] == fr.BOUNDING]
    patch = m["membranes"][0]
    patch.update(
        area_m2=AREA,
        capacitance_F=FARADS,
        permeability_m_per_s=dict.fromkeys(patch["permeability_m_per_s"], 0.0),
    )
    m["passive_routes"] = [
        dict(
            id="leak",
            patch=fr.BOUNDING,
            law="cells.route.proton_constant_field_leak@2",
            permeability_m_per_s=P_H,
        ),
        dict(
            id="oxygen",
            patch=fr.BOUNDING,
            law="cells.route.passive_neutral_permeation@1",
            species="O2",
            permeability_m_per_s=P_O2,
        ),
    ]
    for pop in m["transporters"]:
        pop["capacity_fmol_s"] = 1e3 * laws[pop["id"]].capacity
    z = {s["id"]: s["valence"] for s in m["species"]}
    buffer = next(s for s in m["species"] if s["id"] == "B_c")
    buffer["forms"][0]["standard_mu_RT"] = math.log(HE)
    read = m["stage_reads"][0]
    for node in (fr.LUMEN, fr.BATH):
        read["binders"][node] = ["ADP", "ATP", "Pi"]
    del read["k_on_per_mM_s"]["B_L"]
    for node, vol, sign, concs in [
        (matrix, WN, -1, n | dict(B_c=0.04)),
        (ims, WP, 1, p),
        (external, 1.0, 0, bath(pi)),
    ]:
        node["volume_pL"] = vol
        node["initial_charge_C"] = sign * FARADS * v * 1e-3
        amounts = {s: vol * 1e3 * concs.get(s, TRACE) for s in z}
        node["initial_amount_fmol"] = amounts
        node["fixed_charge_equivalent_fmol"] = node[
            "initial_charge_C"
        ] / CHARGE_PER_FMOL - math.fsum(z[s] * a for s, a in amounts.items())
    diffusivity = dict.fromkeys(z, 0.0)
    for row in bath(pi):
        diffusivity[row] = 1e-12 * PARAM("p_A" if row in ("ADP", "ATP", "AMP") else "p_Pi")
    m["faces"] = [
        dict(
            id="outer",
            sender=fr.LUMEN,
            receiver=fr.BATH,
            area_m2=PARAM("gamma") * 1e-9,
            length_m=1e-6,
            law=forms_law.LAW_ID,
            diffusivity_m2_per_s=diffusivity,
        )
    ]
    raw["execution"].update(membrane_capacity=1, face_capacity=1, dt=dt)
    ex = raw["experiment"]
    ex["membrane_controls"] = [
        r for r in ex["membrane_controls"] if r["membrane_id"] == fr.BOUNDING
    ]
    ex.update(end_time=2 * dt, observation_times=[0, dt, 2 * dt])
    return raw


def inventory(n, p, v):
    # Frame B excludes the fixed matrix buffer base and any inert fixture rows.
    return np.array([WN * charge(n) + CAP * v, WN * charge(n) + WP * charge(p)])


def reference_rows(n, p, v):
    rows = {"dpsi": v}
    for s in ("NAD", "NADH", "Q", "QH2"):
        rows[s] = n[s]
    for side, values, names in (
        ("N", n, ("H", "K", "Mg", "ATP", "ADP", "Pi", "O2")),
        ("P", p, bath(0.01)),
    ):
        for name in names:
            rows[f"{name}_{side}"] = values[name]
    rows.update(c2=p["cytc_red"], c3=p["cytc_ox"])
    return rows


def check_roots(laws):
    # Complete all four solves before opening the independent comparison file.
    limits = (1e-9, 1e-12, 1e-15)
    roots = {pi: solve(laws, pi) for pi in limits}

    def root(pi):
        n, p, v, *_ = balances(roots[pi].x, pi)
        return inventory(n, p, v)

    roots[0.010] = solve(laws, 0.010, root(limits[-1])[0])
    for fit in roots.values():
        assert fit.success and np.max(np.abs(fit.fun)) < 1e-10
    ref = json.loads((Path(cc.__file__).parent / "references_r2/interface.json").read_text())[
        "start_state"
    ]
    assert ref["rule_for_I_NP"] == "zero_potential_each"
    controls = []
    for pi, record in zip(limits, ref["anchor"], strict=True):
        assert record["Pi_e"] == pi and abs(roots[pi].x[-1] - ANCHOR_PH) < 1e-12
        expected = np.array([record["I_N"], record["I_NP"]])
        np.testing.assert_allclose(root(pi), expected, rtol=0, atol=1e-12)
        controls.append(
            dict(Pi_e_M=pi, inventory_M=root(pi).tolist(), error_M=(root(pi) - expected).tolist())
        )
    goal = np.array([ref["I_N_mol_per_L_mito"], ref["I_NP_mol_per_L_mito"]])
    np.testing.assert_allclose(root(0.010), goal, rtol=0, atol=1e-12)
    n, p, v, *_ = balances(roots[0.010].x, 0.010)
    rows = reference_rows(n, p, v)
    errors = {s: abs(val / ref["rows"][s] - 1) for s, val in rows.items()}
    # Comparing the 21 physical concentrations plus the capacitor voltage.
    assert len(errors) == 22 and max(errors.values()) < 1e-10
    wrong = root(limits[-1])[1] - goal[1]
    assert abs(wrong) > 1e-3
    return roots, dict(
        anchor=controls,
        start_M=root(0.010).tolist(),
        start_error_M=(root(0.010) - goal).tolist(),
        start_rows=rows,
        relative_errors=errors,
        reused_anchor_error_M=wrong,
        largest_scaled_residual=max(float(np.max(np.abs(fit.fun))) for fit in roots.values()),
    )


def transfers(layout, spec):
    # Reconstruct the seven charged rows and O2 by name, independently of the
    # mover stoichiometry. The face is positive outward in the engine.
    net = (
        layout.binding_rows,
        layout.binding_counts,
        layout.binding_present,
        layout.binding_held.shape[0],
    )
    names = forms_law.movers(spec.model, net, tissue.forms_of_binders(spec.model)).names
    weights = np.zeros((len(spec.model.species_ids), len(names)))
    bare = weights.copy()
    ids = list(spec.model.species_ids)

    def carry(mover, row, ligand=None):
        slot = names.index(mover)
        weights[ids.index(row), slot] = bare[ids.index(row), slot] = 1
        if ligand:
            weights[ids.index(ligand), slot] = 1

    for row in ("H", "Mg", "K", "O2", "AMP"):
        carry(row, row)
    for row, form, ligand in (("ADP", "MgADP", "Mg"), ("ATP", "MgATP", "Mg"), ("Pi", "H2PO4", "H")):
        carry(f"{row}:{row}", row)
        carry(f"{row}:{form}", row, ligand)
    conductive = layout.forms_face_factor[:, 0] > 0
    np.testing.assert_array_equal(conductive, np.any(weights, axis=0))
    z = np.asarray(spec.model.valence)
    np.testing.assert_array_equal(
        (z @ weights)[conductive], layout.forms_face_valence[conductive, 0]
    )
    return weights, z @ bare


def compiled(laws, pi, fit, dt):
    raw = faced(laws, pi, fit, dt)
    spec, impl, state, layout, control = fx.start(raw)
    z = np.array(spec.model.valence)
    ids = list(spec.model.species_ids)
    outside = [o.id for o in spec.model.extracellular]
    ims, external = outside.index(fr.LUMEN), outside.index(fr.BATH)
    basis = layout.field_floating_basis
    assert (
        basis.shape == (3, 1)
        and basis[0, 0] == basis[1 + ims, 0] != 0
        and basis[1 + external, 0] == 0
    )
    weights, bare_z = transfers(layout, spec)
    read, volts, _ = fx.evaluation(impl, state, layout, control)
    n, p, v, hp, _, _ = balances(fit.x, pi)
    # Verify the K/H equilibrium used to eliminate matrix K in the reduction.
    coords = free(n, 10 ** -fit.x[-1], "N") | free(p, hp, "P")
    assert abs(laws["khe"].evaluate(dict(dpsi_mV=v), coords)["x"]) < 1e-10

    # Use the exposed amounts and field, including the capacitor in I_N only.
    def actual(rows, amounts, width):
        return {s: amounts[ids.index(s)] / (1000 * width) for s in rows}

    bound_n = actual(n, layout.amount_reference[:, 0], layout.volume[0])
    bound_p = actual(
        p, layout.extracellular_amount_reference[:, ims], layout.extracellular_volume[ims]
    )
    for expected, actual_rows in ((n, bound_n), (p, bound_p)):
        np.testing.assert_allclose(
            [actual_rows[k] for k in expected], list(expected.values()), rtol=2e-15, atol=0
        )
    dv = (volts[1 + ims] - volts[0]) * 1e3
    np.testing.assert_allclose(
        inventory(bound_n, bound_p, dv), inventory(n, p, v), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(dv, v, atol=1e-9, rtol=0)
    ph = -math.log10(fx.free_molar(spec, layout, read)["h_N"])
    assert abs(ph - fit.x[-1]) < 1e-9 and abs(volts[1 + ims] - volts[1 + external]) < 1e-12
    material = float(
        np.max(
            tissue.material_rate(
                state, control, layout, xp=np, structure=impl.structure, potentials=volts
            )
        )
    )
    kind = tissue.bind_step_checks(spec).kind_rate
    limit = tissue.EXPLICIT_STEP_BOUND
    assert dt * max(material, kind) <= limit
    # Retain both larger-step refusals as negative controls.
    if pi < 0.01:
        assert material * 1e-6 > limit
        rejected, ok = impl.imex_step(state, 1e-6, control, layout, xp=np)
        assert not bool(ok)
        for old, new in zip(state, rejected, strict=True):
            np.testing.assert_array_equal(old, new)
    else:
        assert kind * 1e-5 > limit
        try:
            tissue.bind_step_checks(spec)(np.array([1e-5]))
        except ConfigError as exc:
            assert "declared kind's explicit-rate bound" in str(exc)
        else:
            raise AssertionError("10 µs exceeded the kind bound but was admitted")
    result = run(spec)
    assert raw["execution"]["jit"] and result.final.step_index == 2
    np.testing.assert_array_equal(result.times, [0.0, dt, 2 * dt])
    budget = CHARGE_ATOL_C / CHARGE_PER_FMOL
    observations = []
    h = result.history
    for i, time in enumerate(result.times):
        s = type(h)(*(v[i] for v in h))
        matrix = math.fsum(z * s.amount_increment[:, 0])
        outer = math.fsum(z * s.extracellular_amount_increment[:, ims])
        moved = s.forms_face_transferred[:, 0]
        rows = weights @ moved
        np.testing.assert_allclose(rows, -s.reservoir_supplied[:, external], rtol=0, atol=budget)
        outward = math.fsum(z * rows)
        combined = matrix + outer
        assert max(abs(combined), abs(outward), abs(combined + outward)) <= budget
        if i:
            # K/H exchange has zero target turnover and can vanish exactly.
            assert s.cycle_count.size == 9 and np.count_nonzero(s.cycle_count) >= 8
            assert moved[ids.index("O2")] < 0
            assert s.forms_face_dissipated_energy_pJ[0] > 0
        observations.append(
            dict(
                time_s=float(time),
                matrix=matrix,
                ims=outer,
                combined=combined,
                outward=outward,
                ledger_error=combined + outward,
                omitted_ligands=math.fsum(bare_z * moved),
            )
        )
    if pi == 0.01:
        assert abs(observations[-1]["omitted_ligands"]) > 10 * budget
    return dict(
        Pi_e_M=pi,
        dt_s=dt,
        refused_step_s=1e-6 if pi < 0.01 else 1e-5,
        matrix_pH=ph,
        inner_mV=dv,
        outer_mV=1e3 * (volts[1 + ims] - volts[1 + external]),
        material_per_s=material,
        kind_bound_per_s=kind,
        charge_budget_fmol_eq=budget,
        charge_changes_fmol_eq=observations,
        turnovers_fmol=s.cycle_count[0].tolist(),
        outer_transfers_fmol=dict(zip(ids, rows.tolist(), strict=True)),
    )


def main():
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    laws = adapters()
    roots, report = check_roots(laws)
    report["compiled"] = [
        compiled(laws, pi, roots[pi], dt) for pi, dt in ((1e-15, 1e-8), (0.01, 1e-6))
    ]
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
