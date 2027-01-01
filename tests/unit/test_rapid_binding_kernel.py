"""The general closure's kernel against the core-seams references (laws/reactions/rapid_binding.py;
docs/CORE_SEAMS_DESIGN.md §5 and §19 as amended on 18 November 2026; the references are
validation/core_seams/references, registered with their amendments C1-C3 before this output).

The engine runs on the references' registered inputs: the seam-C registry, systems S1-S7 with their
states' totals, the P1 nodes and the envelope's eight cases. S7, C4's binder mgx with its
H-releasing form, came with amendment C4 on 19 November 2026. It is compared with their recorded
values at the tolerances frozen before any read of the values
(core-pass-binding-20261118/frozen_constants.json, 23:13:29 UTC):
- the solve meets |g_L| <= 1e-13 A_L at every state, and its free ligands and forms lie within twice
  the references' floor_residual_1e-13. Its plants are a constant x1.01, a dropped form and a
  count off by one, each caught by a deviation or by the solve's failure (S7 without its
  H-releasing form has no speciation at some states);
- B4's path is B4's kernel bit for bit, and Newton agrees with it within the floor. A node's
  disjoint ligand sets solve exactly as if alone;
- the booked terms E_c, G* and S_c are within 16 eps of their terms, with S4[10]'s S_c undefined.
  The pairs' changes are within twice their floor, and each of the three planted bookings misses by
  its named sum;
- the booked change formed from increments (booked_change_pJ, the @3 owner's finding under X2) is
  the bulk difference within its rounding at a 1e-3 change, and S_c's first-order change within
  second order and rounding at the change's own scale at 1e-9 and 1e-13 (S1, S3, S7). Planted:
  the bulk difference booked whole misses the 1e-13 change by far more;
- K3b's derivative d ln c_free / d n_total (free_log_sensitivity_block) meets central differences
  of the solve at every registered state of S1-S7 (each row stepped at its own scale,
  Richardson-extrapolated), within 1e-6 relative per entry, and stays finite at an emptied
  binder. Planted: the dual's Hessian without the binders' covariance misses;
- the registered law declares the general form (seam F's fields), its free_energy G*;
- P1's nodes: the free amount, the admissible floor and the ladder's equilibrated free amounts,
  where today's predictor turns negative past n_free;
- the envelope's first-order lag lies within twice its floor on all eight cases, and equals B4's
  estimate for one two-form buffer. The cooperative chain is outside the budget, and a per-step
  minimum puts it inside (that plant flips the verdict); k_on swapped between ligands is caught;
- the fixed iteration count converges at a seeded random sweep, and too few iterations do not.
- the joint margin t* (amendment C4) meets the references' exact value and their LP's at every
  registered state, and each recorded lambda* is among the margin's vertices. Every registered
  state is valid. At C4's four planted states the margin and the verdicts are the references',
  with feasible_near inside the residual criterion. The lead's plant, two forms below base in
  different ligands, is refused at -0.9 and admitted at -0.4, and the enumeration's caps refuse.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cells.laws.electrochemistry import R
from cells.laws.reactions import rapid_binding as kernel
from cells.laws.reactions import rapid_proton_buffer as b4

REFS = Path(__file__).resolve().parents[2] / "validation" / "core_seams" / "references"
INPUTS = json.loads((REFS / "reference_inputs.json").read_text())["seam_c"]
VALUES = json.loads((REFS / "designs" / "core_seams_reference_values.json").read_text())["seam_c"]
REGISTRY = INPUTS["registry"]
C0 = REGISTRY["standard_concentration_mM"]
T_K = REGISTRY["temperature_K"]
EPS = np.finfo(float).eps


def binder_spec(binder, ligands, kon=None, *, plant=None):
    """(binder, forms base first with ln beta at c0, c0, k_on per ligand) from the registry, with an
    optional plant on the binder's forms: (form id, "constant" | "count")."""
    mu = {s: REGISTRY["species"][s]["mu0_RT"] for s in ligands}
    forms = REGISTRY["binders"][binder]["forms"]
    base = forms[0]["mu0_RT"]
    out = []
    for f in forms:
        pairs = tuple(f.get("counts", {}).items())
        beta = 0.0 if not pairs else base + sum(n * mu[s] for s, n in pairs) - f["mu0_RT"]
        if plant and plant[0] == f["id"] and plant[1] == "constant":
            beta += math.log(1.01)
        if plant and plant[0] == f["id"] and plant[1] == "count":
            pairs = ((pairs[0][0], pairs[0][1] + 1),) + pairs[1:]
        out.append((f["id"], pairs, beta))
    rates = tuple((s, (kon or {}).get((binder, s), 1.0)) for s in ligands)
    return (binder, tuple(out), C0, rates)


def system(name, *, plant=None, drop=None):
    s = INPUTS["systems"][name]
    ligands, binders = tuple(s["ligands"]), tuple(s["binders"])
    net = kernel.network(ligands, tuple(binder_spec(b, ligands, plant=plant) for b in binders))
    if drop is not None:  # Planted: the designated form dropped.
        for b, binder in enumerate(binders):
            for f, form in enumerate(REGISTRY["binders"][binder]["forms"]):
                if form["id"] == drop:
                    net["present"][b, f] = False
    return ligands, binders, s["volume_pL"], net


def totals(name, ligands, binders):
    states = INPUTS["manufactured_states"][name]
    volume = INPUTS["systems"][name]["volume_pL"]
    tl = np.array([[st["totals"]["ligands_fmol"][s] / volume for st in states] for s in ligands])
    tb = np.array([[st["totals"]["binders_fmol"][b] / volume for st in states] for b in binders])
    return tl, tb


def masks(net, nodes):
    member = np.ones((net["counts"].shape[0], nodes), dtype=bool)
    return kernel.connected_sets(member, net["counts"])


def one_step_k(binders, ligand):
    """Each binder's K as version 1 computes it: c0 exp(mu°_f - mu°_base - mu°_L)."""
    mu_l = REGISTRY["species"][ligand]["mu0_RT"]
    out = []
    for b in binders:
        forms = REGISTRY["binders"][b]["forms"]
        out.append(C0 * math.exp(forms[1]["mu0_RT"] - forms[0]["mu0_RT"] - mu_l))
    return np.array(out)


def solve(name, *, path=None, steps=kernel.NEWTON_STEPS, **planted):
    ligands, binders, volume, net = system(name, **planted)
    tl, tb = totals(name, ligands, binders)
    held, comp_l, comp_b = masks(net, tl.shape[1])
    use = path or net["path"]
    k = one_step_k(binders, ligands[0]) if use == "b4" else None
    u, valid = kernel.free_ligands(
        tl, tb, net["log_beta"], net["counts"], net["present"], held, comp_l, comp_b, k,
        path=use, steps=steps, xp=np,
    )  # fmt: skip
    return ligands, binders, volume, net, tl, tb, held, u, valid


def deviations(name, ligands, binders, net, tb, u):
    """Per state, max over the free ligands and every present form of |ln c - ln c_ref| over twice
    the references' floor_residual_1e-13 (> 1 is outside the tolerance)."""
    states = VALUES["systems"][name]["states"]
    x, forms = kernel.speciation(u, tb, net["log_beta"], net["counts"], net["present"], xp=np)
    worst = []
    for k, st in enumerate(states):
        floor = st["floor_residual_1e-13"]
        ratios = [abs(math.log(x[l, k]) - math.log(st["x_mM"][s])) / (2 * floor["x"][s])
                  for l, s in enumerate(ligands)]
        for b, binder in enumerate(binders):
            for f, form in enumerate(REGISTRY["binders"][binder]["forms"]):
                if not net["present"][b, f] or forms[b, f, k] <= 0:
                    continue
                ref = st["forms_mM"][binder][form["id"]]
                key = f"{binder}|{form['id']}"
                ratios.append(abs(math.log(forms[b, f, k]) - math.log(ref)) / (2 * floor["forms"][key]))
        worst.append(max(ratios))
    return np.array(worst)


SYSTEMS = sorted(INPUTS["systems"])


@pytest.mark.parametrize("name", SYSTEMS)
def test_the_solve_meets_the_references_at_every_registered_state(name):
    ligands, binders, volume, net, tl, tb, held, u, valid = solve(name)
    assert valid.all()
    g, scale = kernel.residual(u, tl, tb, net["log_beta"], net["counts"], net["present"], held,
                               xp=np)
    assert np.all(np.abs(g) <= kernel.RESIDUAL_RTOL * scale)
    assert np.all(deviations(name, ligands, binders, net, tb, u) <= 1.0)
    designated = INPUTS["systems"][name]["designated"]
    for planted in (dict(plant=(designated, "constant")), dict(drop=designated),
                    dict(plant=(designated, "count"))):
        # A planted network may have no speciation at some states (S7, C4's binder: without its
        # H-releasing form, the H totals cannot be met), where its solve fails. A failed solve
        # is caught too: numpy's overflow there is silenced, its validity asserted.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            p_ligands, p_binders, _, p_net, _, p_tb, _, p_u, p_valid = solve(
                name, path="newton", **planted
            )
            dev = deviations(name, p_ligands, p_binders, p_net, p_tb, p_u)
        caught = ~np.asarray(p_valid) | (np.nan_to_num(dev, nan=np.inf) > 1.0)
        assert caught.any(), planted


def margin_bound(tl, tb, net):
    """The frozen t* tolerance (frozen_constants_c4.json, 06:20:55 UTC), per state, in the totals'
    units: 16 eps (sum_L |T_L| + sum_B T_B max_f sum_L |n_L,f|)."""
    spread = np.max(np.where(net["present"], np.abs(net["counts"]).sum(axis=2), 0.0), axis=1)
    return 16 * EPS * (np.abs(tl).sum(axis=0) + (spread[:, None] * tb).sum(axis=0))


def exact_float(text):
    from fractions import Fraction

    return float(Fraction(text))


@pytest.mark.parametrize("name", SYSTEMS)
def test_the_joint_margin_meets_the_references_at_every_registered_state(name):
    """Amendment C4: t* at every state against the references' exact value and their LP's, within
    the frozen bound; every registered state valid; each recorded lambda* among the vertices."""
    from fractions import Fraction

    ligands, binders, volume, net = system(name)
    tl, tb = totals(name, ligands, binders)
    held, _, _ = masks(net, tl.shape[1])
    exact, _ = kernel.margin_vertices(net["counts"], net["present"])
    t = kernel.joint_margin(tl, tb, net["counts"], net["present"], net["margin_vertices"], held,
                            xp=np) * volume  # fmol
    bound = margin_bound(tl, tb, net) * volume
    for k, ref in enumerate(VALUES["validity"]["systems"][name]):
        assert abs(t[k] - exact_float(ref["t_star_exact"])) <= bound[k], (k, t[k], ref)
        assert abs(t[k] - ref["lp_t_star_fmol"]) <= bound[k], (k, t[k], ref)
        assert ref["valid"] and t[k] > 0
        assert tuple(Fraction(v) for v in ref["lambda_star"]) in exact


def planted_system(state):
    ligands, binders, volume, net = system(state["system"])
    tl = np.array([[state["totals"]["ligands_fmol"][s] / volume] for s in ligands])
    tb = np.array([[state["totals"]["binders_fmol"][b] / volume] for b in binders])
    held, comp_l, comp_b = masks(net, 1)
    return ligands, volume, net, tl, tb, held, comp_l, comp_b


def test_the_four_planted_states_meet_their_margins_and_verdicts():
    """C4's planted states (S7's mgx): t* -1/2, 0, +1/2 and -1 fmol within the frozen bound, each
    lambda* among the vertices; the read valid only at feasible_near, there inside the residual
    criterion at the frozen 48 steps. At the boundary (t* = 0 exactly) the read is refused by the
    margin or the solve's convergence; it is not asserted from t*'s float sign."""
    from fractions import Fraction

    for name, state in INPUTS["validity"]["planted"].items():
        ref = VALUES["validity"]["planted"][name]
        ligands, volume, net, tl, tb, held, comp_l, comp_b = planted_system(state)
        exact, _ = kernel.margin_vertices(net["counts"], net["present"])
        t = float(kernel.joint_margin(tl, tb, net["counts"], net["present"],
                                      net["margin_vertices"], held, xp=np)[0]) * volume
        bound = float(margin_bound(tl, tb, net)[0]) * volume
        assert abs(t - exact_float(ref["t_star_exact"])) <= bound, (name, t, ref["t_star_exact"])
        assert tuple(Fraction(v) for v in ref["lambda_star"]) in exact
        with np.errstate(all="ignore"):
            u, valid = kernel.free_ligands(tl, tb, net["log_beta"], net["counts"], net["present"],
                                           held, comp_l, comp_b, vertices=net["margin_vertices"],
                                           xp=np)  # fmt: skip
        assert bool(valid[0]) is ref["valid"], name
        if ref["valid"]:
            g, scale = kernel.residual(u, tl, tb, net["log_beta"], net["counts"], net["present"],
                                       held, xp=np)  # fmt: skip
            assert np.all(np.abs(g) <= kernel.RESIDUAL_RTOL * scale)


# The Lean lane's signed proton totals at float64 resolution (21 November 2026; D583/D584):
# copies of the registry's rel1 binder (forms holding 0 and -1 H), whose exact margin is
# T_H + sum T_B. Their exact margins sit within an ulp of 0 (0, +2^-54, -2^-53); exact-sum
# margin and floor-shifted dual/residual classify all binder orders accurately and recover the
# tiny-margin positive root without cancellation, while positive_held_totals still refuses every
# non-positive held total at the stage read.
LEAN_SIGNED = (
    (-1.7, (0.5, 0.6, 0.6), "exact margin 0"),
    (-0.8999999999999999, (0.3, 0.3, 0.3), "exact margin +2^-54"),
    (-3.8000000000000003, (0.3, 0.3, 1.0, 1.1, 1.1), "exact margin -2^-53"),
)


@pytest.mark.parametrize("h_total, binders, label", LEAN_SIGNED, ids=[c[2] for c in LEAN_SIGNED])
def test_the_closures_read_refuses_a_signed_held_total_on_its_own_sign(h_total, binders, label):
    """The read's precondition by construction (kinds/proton_buffer.py, positive_held_totals; host
    only, under 0.1 s each): each of the Lean lane's three cases holds a negative H total, so the
    closure's read refuses it on the total's own sign, whatever the margin's verdict. Direct kernel
    (D584): the exact-sum margin and floor-shifted solve match the exact sign across all binder
    orders (exact 0 and -2^-53 refused, +2^-54 admitted with accurate free H). Planted, the guard
    lifted: on the feasible +2^-54 case the kernel admits the negative total unrefused."""
    from fractions import Fraction
    from itertools import permutations

    from cells.kinds import proton_buffer

    specs = tuple((f"rel1_{k}",) + binder_spec("rel1", ("H",))[1:] for k in range(len(binders)))
    net = kernel.network(("H",), specs)
    held, comp_l, comp_b = masks(net, 1)
    exact_margin = Fraction.from_float(h_total) + sum(map(Fraction.from_float, binders))
    feasible = exact_margin > 0
    k_rel = math.exp(float(net["log_beta"][0, 1]))
    for order in sorted(set(permutations(binders))):
        tl, tb = np.array([[h_total]]), np.array([[b] for b in order])
        margin = float(
            kernel.joint_margin(
                tl, tb, net["counts"], net["present"], net["margin_vertices"], held, xp=np
            )[0]
        )
        assert (margin > 0.0) is feasible and (margin == 0.0) is (exact_margin == 0), (label, order)
        with np.errstate(all="ignore"):
            u, admitted = kernel.free_ligands(
                tl, tb, net["log_beta"], net["counts"], net["present"],
                held, comp_l, comp_b, vertices=net["margin_vertices"], xp=np,
            )  # fmt: skip
        assert bool(admitted[0]) is feasible, (label, order)
        guard = proton_buffer.positive_held_totals(tl, held, xp=np)
        assert not bool(guard[0]) and not bool(admitted[0] & guard[0]), (label, order)
        if feasible:
            m_f = float(exact_margin)
            root = (
                2.0 * k_rel * m_f
                / (k_rel - h_total + math.hypot(k_rel - h_total, 2.0 * math.sqrt(k_rel * m_f)))
            )
            assert abs(math.exp(float(u[0, 0])) / root - 1.0) <= 1e-12, (label, order)
    if label == "exact margin 0":
        # Tiny positive neighbor (+1 ULP above -1.7): admitted and accurate across all orders.
        h_pos = math.nextafter(h_total, math.inf)
        exact_pos = Fraction.from_float(h_pos) + sum(map(Fraction.from_float, binders))
        m_pos = float(exact_pos)
        root_pos = (
            2.0 * k_rel * m_pos
            / (k_rel - h_pos + math.hypot(k_rel - h_pos, 2.0 * math.sqrt(k_rel * m_pos)))
        )
        for order in sorted(set(permutations(binders))):
            tl_p, tb_p = np.array([[h_pos]]), np.array([[b] for b in order])
            u_p, ok_p = kernel.free_ligands(
                tl_p, tb_p, net["log_beta"], net["counts"], net["present"],
                held, comp_l, comp_b, vertices=net["margin_vertices"], xp=np,
            )  # fmt: skip
            assert bool(ok_p[0]) and abs(math.exp(float(u_p[0, 0])) / root_pos - 1.0) <= 1e-12


def test_two_forms_below_base_in_different_ligands_meet_the_joint_margin():
    """The lead's plant: one binder X with A {H: -1} and B {Mg: -1}. At T_X = 1 mM both per-ligand
    floors are -1 mM, yet both cannot be met at once. T_H = T_Mg = -0.9 mM has t* = -0.4 mM:
    refused, by the margin (the per-ligand floors pass). -0.4 mM has t* = +0.1 mM: admitted, the
    read converged."""
    spec_x = ("X", (("X_base", (), 0.0), ("X_A", (("H", -1),), 2.0), ("X_B", (("Mg", -1),), 2.0)),
              1000.0, (("H", 1.0), ("Mg", 1.0)))  # fmt: skip
    net = kernel.network(("H", "Mg"), (spec_x,))
    held, comp_l, comp_b = masks(net, 2)
    tl = np.array([[-0.9, -0.4], [-0.9, -0.4]])
    tb = np.array([[1.0, 1.0]])
    floor = kernel.admissible_floor(tb, net["counts"], net["present"], xp=np)
    assert np.all(tl > floor)  # The per-ligand floors pass at both.
    t = kernel.joint_margin(tl, tb, net["counts"], net["present"], net["margin_vertices"], held,
                            xp=np)  # fmt: skip
    assert np.allclose(t, [-0.4, 0.1], rtol=0, atol=float(np.max(margin_bound(tl, tb, net))))
    with np.errstate(all="ignore"):
        _, valid = kernel.free_ligands(tl, tb, net["log_beta"], net["counts"], net["present"],
                                       held, comp_l, comp_b, vertices=net["margin_vertices"],
                                       xp=np)  # fmt: skip
    assert valid.tolist() == [False, True]

    # D586: three-ligand competing release with normalized (1/3, 1/3, 1/3) vertex: denominator
    # clearing gives exact zero/signed margins at +/-1 ULP, ray-adapted Newton hits the exact
    # shared-balance root down to M = 2^-56 mM, and _projected_converged rejects a 2.489x bad root.
    lig3 = ("X", "Y", "Z")
    f3 = (("base", (), 0.0),) + tuple((f"rel{i}", ((s, -1),), 0.0) for i, s in enumerate(lig3))
    net3 = kernel.network(lig3, (("choice", f3, 1.0, tuple((s, 1.0) for s in lig3)),))
    v3 = net3["margin_vertices"]
    pts3, exp3 = [], []
    for h in (-1 / 16, -3 / 8, -7 / 16):
        b = -1.0 - 2 * h
        pts3.extend([(h, h, math.nextafter(b, -math.inf)), (h, h, b),
                     (h, h, math.nextafter(b, math.inf))])
        exp3.extend([False, False, True])
    tl3 = np.array(pts3, dtype=float).T
    tb3 = np.ones((1, len(pts3)))
    h3, cl3, cb3 = masks(net3, len(pts3))
    m3 = kernel.joint_margin(tl3, tb3, net3["counts"], net3["present"], v3, h3, xp=np)
    for k_i in range(0, len(pts3), 3):
        assert m3[k_i] < 0.0 and m3[k_i + 1] == 0.0 and m3[k_i + 2] > 0.0
    with np.errstate(all="ignore"):
        u3, ok3 = kernel.free_ligands(tl3, tb3, net3["log_beta"], net3["counts"], net3["present"],
                                      h3, cl3, cb3, vertices=v3, xp=np)  # fmt: skip
    assert ok3.tolist() == exp3
    for idx in (2, 5, 8):
        x3 = np.exp(u3[:, idx])
        _, forms3 = kernel.speciation(u3[:, idx : idx + 1], tb3[:, idx : idx + 1],
                                      net3["log_beta"], net3["counts"], net3["present"], xp=np)
        c_base = float(forms3[0, 0, 0])
        room_exact = float(m3[idx] * 3.0)
        assert abs((c_base + float(x3.sum())) / room_exact - 1.0) <= 1e-13
        for j in range(3):
            assert abs((x3[j] * (x3[j] - tl3[j, idx])) / c_base - 1.0) <= 1e-13
    # Planted: 2.489x inflated free concentrations pass componentwise residual but fail projected.
    u_good = u3[:, 2:3]
    u_bad = u_good + math.log(2.489)
    h1, _, _ = masks(net3, 1)
    g_bad, sc_bad = kernel.residual(u_bad, tl3[:, 2:3], tb3[:, 2:3], net3["log_beta"],
                                    net3["counts"], net3["present"], h1, xp=np)
    assert bool(np.all(np.abs(g_bad) <= kernel.RESIDUAL_RTOL * sc_bad))
    vm1 = kernel._vertex_margins(tl3[:, 2:3], tb3[:, 2:3], net3["counts"], net3["present"],
                                 v3, h1, xp=np)
    _, _, p_good = kernel._forms(u_good, net3["log_beta"], net3["counts"], net3["present"], xp=np)
    _, _, p_bad = kernel._forms(u_bad, net3["log_beta"], net3["counts"], net3["present"], xp=np)
    assert bool(kernel._projected_converged(np.exp(u_good), p_good, tb3[:, 2:3],
                                            net3["present"], h1, vm1, xp=np)[0])
    assert not bool(kernel._projected_converged(np.exp(u_bad), p_bad, tb3[:, 2:3],
                                                net3["present"], h1, vm1, xp=np)[0])
    # Non-power-of-two denominator vertex (2/11, 3/11, 6/11) at exact zero and +/-1 ULP.
    f_odd = (("base", (), 0.0), ("r0", (("X", -3),), 0.0), ("r1", (("Y", -2),), 0.0),
             ("r2", (("Z", -1),), 0.0))
    net_odd = kernel.network(lig3, (("odd", f_odd, 1.0, tuple((s, 1.0) for s in lig3)),))
    tl_odd = np.array([[-0.75, -0.75, -0.75], [-0.5, -0.5, -0.5],
                       [math.nextafter(-0.5, -math.inf), -0.5, math.nextafter(-0.5, math.inf)]])
    tb_odd = np.ones((1, 3))
    h_odd, cl_odd, cb_odd = masks(net_odd, 3)
    m_odd = kernel.joint_margin(tl_odd, tb_odd, net_odd["counts"], net_odd["present"],
                                net_odd["margin_vertices"], h_odd, xp=np)
    assert m_odd[0] < 0.0 and m_odd[1] == 0.0 and m_odd[2] > 0.0
    with np.errstate(all="ignore"):
        _, ok_odd = kernel.free_ligands(tl_odd, tb_odd, net_odd["log_beta"], net_odd["counts"],
                                        net_odd["present"], h_odd, cl_odd, cb_odd,
                                        vertices=net_odd["margin_vertices"], xp=np)  # fmt: skip
    assert ok_odd.tolist() == [False, False, True]

    # D591 Bug 1: continued-fraction denominator clearing above 256 (denom 239, 256, 257, 271)
    # and Bug 2: centered PSD Hessian + modified Cholesky on denom=239 & u=(-36, -37).
    for rel_counts, exp_pos_valid in (
        ((7, 9, 11), True),    # denom 239 (previously Cholesky NaN)
        ((1, 18, 26), False),  # denom 256 (true free X below binary64 subnormal)
        ((7, 10, 11), True),   # denom 257 (above old 256 cap)
        ((7, 9, 13), True),    # denom 271 (above old 256 cap)
    ):
        a_c, b_c, c_c = rel_counts
        f_r = (("base", (), 0.0),) + tuple(
            (f"rel{s}", ((s, -k_c),), 0.0) for s, k_c in zip(lig3, rel_counts, strict=True)
        )
        net_r = kernel.network(lig3, (("choice", f_r, 1.0, tuple((s, 1.0) for s in lig3)),))
        edge = -c_c / 2.0
        tl_r = np.array(
            [[-a_c / 4.0, -b_c / 4.0, math.nextafter(edge, z)] for z in (-math.inf, edge, math.inf)]
        ).T.copy()
        tb_r = np.ones((1, 3))
        h_r, cl_r, cb_r = masks(net_r, 3)
        m_r = kernel.joint_margin(tl_r, tb_r, net_r["counts"], net_r["present"],
                                  net_r["margin_vertices"], h_r, xp=np)
        assert m_r[0] < 0.0 and m_r[1] == 0.0 and m_r[2] > 0.0, rel_counts
        with np.errstate(all="ignore"):
            u_r, ok_r = kernel.free_ligands(tl_r, tb_r, net_r["log_beta"], net_r["counts"],
                                            net_r["present"], h_r, cl_r, cb_r,
                                            vertices=net_r["margin_vertices"], xp=np)  # fmt: skip
        assert ok_r.tolist() == [False, False, exp_pos_valid], rel_counts
        if exp_pos_valid:
            x_r = np.exp(u_r[:, 2])
            room_r = (tl_r[2, 2] - edge) / c_c
            weighted_share = sum(float(x_r[j]) / rel_counts[j] for j in range(3)) / room_r
            assert abs(weighted_share - 1.0) <= 1e-11, (rel_counts, weighted_share)

    # D591 Bug 2 minimal reproducer: 2-unit-release Hessian at u = (-36, -37) must stay SPD.
    f2_psd = (("base", (), 0.0), ("rx", (("X", -1),), 0.0), ("ry", (("Y", -1),), 0.0))
    net_psd = kernel.network(("X", "Y"), (("b", f2_psd, 1.0, (("X", 1.0), ("Y", 1.0))),))
    h_psd = kernel._hessian(np.array([[-36.0], [-37.0]]), np.ones((1, 1)), net_psd["log_beta"],
                            net_psd["counts"], net_psd["present"], np.ones((2, 1), dtype=bool),
                            xp=np)[:, :, 0]
    v_psd = np.array([1.0, 1.0])
    quad_psd = float(v_psd @ h_psd @ v_psd)
    assert np.all(np.linalg.eigvalsh(h_psd) > 0.0) and abs(quad_psd / 3.796643e-16 - 1.0) < 0.25

    # D593 Fix 1: 65-form binder needs the form-span guard on the small-step Newton shortcut.
    beta65 = (0.0,) + (-8.0,) * 63 + (6.5,)
    f65 = (("B", (), 0.0),) + tuple((f"HB{i}", (("H", i),), beta65[i]) for i in range(1, 65))
    net65 = kernel.network(("H",), (("B", f65, 1.0, (("H", 1e7),)),))
    h65, cl65, cb65 = masks(net65, 3)
    u65, ok65 = kernel.free_ligands(
        np.ones((1, 3)), np.array([[1 / 1024, 3 / 1024, 5 / 1024]]),
        net65["log_beta"], net65["counts"], net65["present"], h65, cl65, cb65,
        vertices=net65["margin_vertices"], xp=np,
    )  # fmt: skip
    assert ok65.all()
    assert abs(math.exp(float(u65[0, 1])) / 0.9041023217286553 - 1.0) <= 1e-12

    # D593 Fix 2: compensated form scores preserve 11*2^-47 contrast in H[1, 2] / H[2, 1].
    f_con = (("base", (), 0.0), ("rx", (("X", -7),), 0.0), ("ry", (("Y", -9),), 0.0),
             ("rz", (("Z", -11),), 0.0))
    net_con = kernel.network(lig3, (("c", f_con, 1.0, tuple((s, 1.0) for s in lig3)),))
    u_con = np.array([[-41.0, -41.0], [-62.0, -62.0], [-50.0 - 2.0**-47, -50.0 - 2.0 * 2.0**-47]])
    h_con = kernel._hessian(u_con, np.ones((1, 2)), net_con["log_beta"], net_con["counts"],
                            net_con["present"], np.ones((3, 2), dtype=bool), xp=np)
    for col, step_i in enumerate((1, 2)):
        p_z = math.exp(-8.0 + 11.0 * step_i * 2.0**-47)
        ref_yz = -99.0 * p_z / (1.0 + p_z) ** 2
        for i, j in ((1, 2), (2, 1)):
            assert abs(float(h_con[i, j, col]) - ref_yz) <= 2.0**-45 * abs(ref_yz)
    assert h_con[1, 2, 0] != h_con[1, 2, 1]

    # D595 Finding #4: congruence sensitivity avoids 386x-115000x Gill-Murray underestimation
    # and 0 * inf = NaN when base_free is subnormal or zero.
    u_s2 = np.array([[-44.12], [-45.12]])
    c_rel2 = np.array([[[0.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]])
    bf_rel2 = 1.0 / (1.0 + math.exp(44.12) + math.exp(45.12))
    d_rel2, _ = kernel.free_log_sensitivity_block(
        u_s2, np.array([[bf_rel2]]), np.zeros((1, 3)), c_rel2, np.ones((1, 3), dtype=bool),
        np.ones((2, 1), dtype=bool), np.ones((1, 1), dtype=bool), np.array([1.0]),
        np.arange(3), 3, xp=np,
    )
    h_rel2_null = math.exp(-44.12) + math.exp(-45.12) + bf_rel2 * (1.0 - bf_rel2)
    assert abs(float(d_rel2[0, 0, 0]) * h_rel2_null - 1.0) <= 1e-12
    c_pos2 = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    lb_pos2 = np.array([[0.0, 100.0, 100.0]])
    bf_pos2 = 1.0 / (1.0 + 2.0 * math.exp(50.0))
    d_pos2, _ = kernel.free_log_sensitivity_block(
        np.array([[-50.0], [-50.0]]), np.array([[bf_pos2]]), lb_pos2, c_pos2,
        np.ones((1, 3), dtype=bool), np.ones((2, 1), dtype=bool), np.ones((1, 1), dtype=bool),
        np.array([1.0]), np.arange(3), 3, xp=np,
    )
    h_pos2_null = 2.0 * math.exp(-50.0) + bf_pos2 * (1.0 - bf_pos2)
    assert abs(float(d_pos2[0, 0, 0]) * h_pos2_null - 1.0) <= 1e-12
    c_26 = np.vstack((np.zeros(3), -np.diag((1.0, 18.0, 26.0))))[None]
    u_740 = np.array([[-740.0 / k_i] for k_i in (1, 18, 26)])
    bf_740 = math.exp(-740.0) / 3.0
    d_740, _ = kernel.free_log_sensitivity_block(
        u_740, np.array([[bf_740]]), np.zeros((1, 4)), c_26, np.ones((1, 4), dtype=bool),
        np.ones((3, 1), dtype=bool), np.ones((1, 1), dtype=bool), np.array([1.0]),
        np.arange(4), 4, xp=np,
    )
    ref_740 = 1.0 / (math.exp(-740.0 / 18.0) / 324.0 + math.exp(-740.0 / 26.0) / 676.0)
    assert np.all(np.isfinite(d_740)) and abs(float(d_740[0, 0, 0]) / ref_740 - 1.0) <= 1e-12
    u_800 = np.array([[-800.0 / k_i] for k_i in (1, 18, 26)])
    d_800, _ = kernel.free_log_sensitivity_block(
        u_800, np.zeros((1, 1)), np.zeros((1, 4)), c_26, np.ones((1, 4), dtype=bool),
        np.ones((3, 1), dtype=bool), np.ones((1, 1), dtype=bool), np.array([1.0]),
        np.arange(4), 4, xp=np,
    )
    assert np.all(np.isfinite(d_800))


def test_the_margins_enumeration_is_refused_past_its_caps():
    """A network whose arrangement has more vertices than the cap is refused (planted: a cap of
    two vertices on S3's two ligands), as is one whose combinations pass theirs."""
    _, _, _, net = system("S3")
    with pytest.raises(ValueError, match="more than 2 vertices"):
        kernel.margin_vertices(net["counts"], net["present"], vertex_cap=2)
    with pytest.raises(ValueError, match="past the cap of 1"):
        kernel.margin_vertices(net["counts"], net["present"], combination_cap=1)


@pytest.mark.parametrize("name", ["S1", "S2"])
def test_b4s_path_is_b4_bit_for_bit_and_newton_agrees(name):
    ligands, binders, volume, net, tl, tb, held, u, valid = solve(name)
    assert net["path"] == "b4"
    k = one_step_k(binders, ligands[0])
    h, ok = b4.free_proton(tl[0], tb, k[:, None], xp=np)
    assert np.array_equal(u[0], np.log(h)) and np.array_equal(valid, ok)
    *_, u_newton, valid_newton = solve(name, path="newton")
    assert valid_newton.all()
    assert np.all(deviations(name, ligands, binders, net, tb, u_newton) <= 1.0)
    if name == "S1":
        # D584 positive trace H (2^-54 .. 3*2^-53 mM): log1p log-partition keeps Armijo accurate.
        trace_h = np.array([[2.0**-52, 2.0**-54, 3.0 * 2.0**-54, 3.0 * 2.0**-53]])
        trace_b = np.repeat(tb[:, :1], trace_h.shape[1], axis=1)
        t_held, t_cl, t_cb = masks(net, trace_h.shape[1])
        u_tr, ok_tr = kernel.free_ligands(
            trace_h, trace_b, net["log_beta"], net["counts"], net["present"],
            t_held, t_cl, t_cb, path="newton", vertices=net["margin_vertices"], xp=np,
        )  # fmt: skip
        h_ref, ok_ref = b4.free_proton(trace_h[0], trace_b, k[:, None], xp=np)
        assert ok_tr.all() and ok_ref.all()
        assert np.allclose(np.exp(u_tr[0]), h_ref, rtol=1e-12, atol=0.0)


def test_disjoint_ligand_sets_solve_exactly_as_if_alone():
    """S5: H on buf1 and Ca on cab0 at one node. The joint solve equals each set solved alone, bit
    for bit (Cholesky solves a block-diagonal system blockwise; the line search is per set).
    Planted: one shared line search per node makes the iterates differ."""
    ligands, binders, volume, net, tl, tb, held, u, valid = solve("S5")
    assert ligands == ("H", "Ca") and binders == ("buf1", "cab0")
    for keep_l, keep_b in ((0, 0), (1, 1)):
        alone = kernel.network((ligands[keep_l],), (binder_spec(binders[keep_b], (ligands[keep_l],)),))
        a_tl, a_tb = tl[keep_l : keep_l + 1], tb[keep_b : keep_b + 1]
        a_held, a_cl, a_cb = masks(alone, tl.shape[1])
        a_u = kernel.newton_ligands(a_tl, a_tb, alone["log_beta"], alone["counts"],
                                    alone["present"], a_held, a_cl, a_cb, xp=np)
        assert np.array_equal(a_u[0], u[keep_l])
    merged_l = held[None].astype(float).repeat(1, axis=0)  # One set holding both ligands.
    merged_b = np.ones((1, 2, tl.shape[1]))
    one = kernel.newton_ligands(tl, tb, net["log_beta"], net["counts"], net["present"], held,
                                merged_l, merged_b, xp=np)
    assert not np.array_equal(one, u)


def mu0p(ligands, binders):
    lig = np.array([REGISTRY["species"][s]["mu0_RT"] - math.log(C0) for s in ligands])
    bind = np.array([REGISTRY["binders"][b]["forms"][0]["mu0_RT"] - math.log(C0) for b in binders])
    return lig, bind


def booked(name):
    ligands, binders, volume, net, tl, tb, held, u, valid = solve(name)
    lig, bind = mu0p(ligands, binders)
    return kernel.booked_terms_pJ(u, tl, tb, net["log_beta"], net["counts"], net["present"], held,
                                  lig, bind, volume, T_K, xp=np)


@pytest.mark.parametrize("name", SYSTEMS)
def test_the_booked_terms_meet_the_references(name):
    e_c, g_star, s_c, defined = booked(name)
    states = VALUES["systems"][name]["states"]
    for k, st in enumerate(states):
        term = st["booked_term"]
        floor = 16 * EPS * term["terms_abs_pJ"]
        assert abs(e_c[k] - term["E_c_pJ"]) <= floor, (k, e_c[k], term["E_c_pJ"])
        assert abs(g_star[k] - term["G_star_pJ"]) <= floor, (k, g_star[k], term["G_star_pJ"])
        assert bool(defined[k]) is (term["S_c_pJ"] is not None)
        if term["S_c_pJ"] is not None:
            assert abs(s_c[k] - term["S_c_pJ"]) <= floor
    if name == "S4":
        assert not defined[10] and np.isfinite(e_c[10])  # H total < 0: E_c defined, S_c not.


def test_the_registered_law_declares_the_general_form_and_its_free_energy_is_g_star():
    """cells.binding.rapid_binding@1 as registered carries seam F's BindingLaw fields. Its forms are the
    registry's, its envelope and P1's free amounts are the kernel's, and its free_energy is G*,
    bit for bit with booked_terms_pJ's at S3's states. Planted: G* and E_c differ there, so a
    free_energy that returned E_c would be caught."""
    from cells.registry import laws

    law = laws.active().lookup(kernel.READ_ID)
    assert law is kernel.LAW and law.forms == "registry"
    assert law.envelope is kernel.lag_first_order and law.free_amounts is kernel.free_amounts
    ligands, binders, volume, net, tl, tb, held, u, valid = solve("S3")
    lig, bind = mu0p(ligands, binders)
    args = (u, tl, tb, net["log_beta"], net["counts"], net["present"], held, lig, bind, volume, T_K)
    e_c, g_star, _, _ = kernel.booked_terms_pJ(*args, xp=np)
    assert np.array_equal(law.free_energy(*args, xp=np), g_star)
    assert np.all(np.abs(g_star - e_c) > 16 * EPS * np.abs(g_star))


@pytest.mark.parametrize("name", SYSTEMS)
def test_each_pair_changes_by_dE_c_and_each_planted_booking_misses_by_its_sum(name):
    ligands, binders, volume, net, tl, tb, held, u, valid = solve(name)
    e_c, g_star, s_c, defined = booked(name)
    lig, bind = mu0p(ligands, binders)
    rt = 1e-3 * R * T_K
    caught = dict.fromkeys(("G_star_booked_whole", "B4_formula_on_moved_binders",
                            "S_c_alone_ideal_masked"), False)
    for pair in VALUES["systems"][name]["pairs"]:
        k, n = pair["pair"]
        floor = 2 * pair["floor_pJ"]
        d_e = e_c[n] - e_c[k]
        assert abs(d_e - pair["dE_c_pJ"]) <= floor, (pair["pair"], d_e, pair["dE_c_pJ"])
        # The references record each plant's miss as an amount, unsigned.
        misses = dict(
            G_star_booked_whole=d_e - (g_star[n] - g_star[k]),
            B4_formula_on_moved_binders=-rt * float(bind @ (tb[:, n] - tb[:, k])) * volume,
            S_c_alone_ideal_masked=(d_e - (s_c[n] - s_c[k])) if defined[k] and defined[n] else None,
        )
        for plant, miss in misses.items():
            ref = pair["plants_pJ"][plant]
            if miss is None or ref is None:
                continue
            assert abs(abs(miss) - ref) <= floor, (plant, pair["pair"], miss, ref)
            caught[plant] |= abs(miss) > floor
    assert all(caught.values()), caught


CHANGE_SCALES = (1e-3, 1e-9, 1e-13)  # Each a relative change of every total.


@pytest.mark.parametrize("scale", CHANGE_SCALES)
@pytest.mark.parametrize("name", ["S1", "S3", "S7"])
def test_the_booked_change_is_formed_at_its_own_scale(name, scale):
    """booked_change_pJ (the @3 owner's finding under X2): from each registered state, every
    total moved by `scale` of its free species' amount (each ligand up by its free amount, each
    binder down by half its free base form's), so that S_c's first-order change,
    sum_r RT ln(free_r / total_r) dN_r, is good to that relative order (times a factor bounded
    here by 1e3, large where a row is nearly all free and its log-ratio near 0). The change formed
    from increments meets it within that and rounding at the change's own scale, and at 1e-3 it is
    the bulk difference within the bulk's rounding. Planted: the bulk difference S_c(now) -
    S_c(start), booked whole, misses the change at 1e-13 by far more (its rounding is S_c's, not
    the change's)."""
    ligands, binders, volume, net, tl, tb, held, u, valid = solve(name)
    lig, bind = mu0p(ligands, binders)
    member = tb > 0
    keep = np.all(np.where(held, tl > 0, True), axis=0) & valid
    x, forms = kernel.speciation(u, tb, net["log_beta"], net["counts"], net["present"], xp=np)
    n_l, n_b = tl * volume, tb * volume
    d_l = np.where(held, scale * x * volume, 0.0)
    d_b = np.where(member, -0.5 * scale * forms[:, 0] * volume, 0.0)
    tl2, tb2 = (n_l + d_l) / volume, (n_b + d_b) / volume
    _, comp_l, comp_b = masks(net, tl.shape[1])
    u2, ok = kernel.free_ligands(tl2, tb2, net["log_beta"], net["counts"], net["present"], held,
                                 comp_l, comp_b, xp=np)
    change, defined = kernel.booked_change_pJ(
        u2, u, n_l, d_l, n_b, d_b, net["log_beta"], net["counts"], net["present"], held, member,
        volume, T_K, xp=np,
    )  # fmt: skip
    rt = 1e-3 * R * T_K
    base = np.where(member, forms[:, 0], 1.0) / np.where(member, tb, 1.0)
    ratio = np.where(held & (tl > 0), x / np.where(tl > 0, tl, 1.0), 1.0)  # Totals <= 0 kept out.
    reference = rt * (np.sum(np.where(held, np.log(ratio) * d_l, 0.0), axis=0)
                      + np.sum(np.where(member, np.log(base) * d_b, 0.0), axis=0))  # fmt: skip
    args = (net["log_beta"], net["counts"], net["present"])
    _, _, s1, _ = kernel.booked_terms_pJ(u, tl, tb, *args, held, lig, bind, volume, T_K, xp=np)
    _, _, s2, _ = kernel.booked_terms_pJ(u2, tl2, tb2, *args, held, lig, bind, volume, T_K, xp=np)
    bulk = s2 - s1
    keep &= ok & defined
    assert np.any(keep)
    error = np.abs(change - reference)[keep]
    if scale == CHANGE_SCALES[0]:  # Second order shows here: the bulk is the reference.
        assert np.all(np.abs(change - bulk)[keep] <= 64 * EPS * np.abs(s1)[keep])
    else:
        allowed = (1e3 * scale + 1e-11) * np.abs(reference)[keep] + 1e-30  # Second order, rounding.
        assert np.all(error <= allowed), (name, scale, np.max(error / allowed))
    if scale == CHANGE_SCALES[-1]:  # Planted: the bulk difference, booked whole.
        assert np.max(np.abs(bulk - reference)[keep]) > 1e3 * np.max(error)


def log_free(u, tb, net):
    """ln of every closure row's free form [L + B, ...]: ln x, then each binder's free base form."""
    _, log_p, _ = kernel._forms(u, net["log_beta"], net["counts"], net["present"], xp=np)
    return np.concatenate((u, np.log(tb) - log_p), axis=0)


def sensitivity(u, tl, tb, net, held, volume):
    """free_log_sensitivity_block on the closure's own rows (ligands, then binders)."""
    x, forms = kernel.speciation(u, tb, net["log_beta"], net["counts"], net["present"], xp=np)
    member = tb > 0
    rows = np.arange(tl.shape[0] + tb.shape[0])
    return kernel.free_log_sensitivity_block(
        u, forms[:, 0], net["log_beta"], net["counts"], net["present"], held, member,
        np.full(tl.shape[1], volume), rows, rows.size, xp=np,
    )  # fmt: skip


def central_block(tl, tb, net, volume, steps):
    """Central differences of the closure's ln free forms by each row's total (1/fmol), every other
    total held, for each step [L + B, states] (mM) in `steps`, every moved total solved in one
    batch: ([len(steps), L + B, L + B, states], valid [states] where every moved solve is)."""
    totals = np.concatenate((tl, tb), axis=0)
    n_rows, n_states = totals.shape
    n_l = tl.shape[0]
    moved = []
    for step in steps:
        for k in range(n_rows):
            for sign in (1.0, -1.0):
                one = totals.copy()
                one[k] = one[k] + sign * step[k]
                moved.append(one)
    batch = np.concatenate(moved, axis=1)
    held, comp_l, comp_b = masks(net, batch.shape[1])
    u, ok = kernel.free_ligands(batch[:n_l], batch[n_l:], net["log_beta"], net["counts"],
                                net["present"], held, comp_l, comp_b, xp=np)
    ln = log_free(u, batch[n_l:], net).reshape(n_rows, len(steps), n_rows, 2, n_states)
    out = (ln[:, :, :, 0] - ln[:, :, :, 1]) / (2 * np.stack(steps)[None] * volume)
    return np.moveaxis(out, 1, 0), np.all(ok.reshape(-1, n_states), axis=0)


@pytest.mark.parametrize("name", SYSTEMS)
def test_the_free_log_sensitivity_meets_central_differences(name, monkeypatch):
    """K3b's derivative (free_log_sensitivity_block): d ln c_i / d n_k over the closure's rows at
    every registered state, against central differences of the solve, every other total held. Each
    row moves by 1e-4 of its own scale (a ligand's residual scale A_L, since its total can sit far
    below its free and bound parts where forms release it; a binder's total), and the differences
    are Richardson-extrapolated from that step and half of it. They agree within 1e-6 relative per
    entry (the kinds owner's need) and a floor of 1e-9 of the block's largest entry; held marks
    every row. An emptied binder leaves D finite and the rest of the block unchanged. Planted: the
    dual's Hessian without the binders' covariance (the unbuffered slope) misses by far more."""
    ligands, binders, volume, net, tl, tb, held, u, valid = solve(name)
    d, marked = sensitivity(u, tl, tb, net, held, volume)
    assert bool(np.all(marked))
    _, a_l = kernel.residual(u, np.zeros_like(u), tb, net["log_beta"], net["counts"],
                             net["present"], held, xp=np)
    own = np.concatenate((a_l, tb), axis=0)
    (coarse, fine), ok = central_block(tl, tb, net, volume, (1e-4 * own, 5e-5 * own))
    keep = valid & ok  # Every valid state, a held total at or below zero included (S4, S7).
    assert np.array_equal(keep, valid), name
    fd = (4 * fine - coarse) / 3
    floor = 1e-6 * np.abs(fd) + 1e-9 * np.max(np.abs(fd), axis=(0, 1))
    error = np.abs(d - fd) - floor
    assert np.all(error[..., keep] <= 0), (name, np.max(error[..., keep]))
    # An empty binder (T_B = 0, still a member): D stays finite, and off its own row and column it
    # is the block without the binder; its own 1/T_B, unbounded there, is left out.
    _, forms = kernel.speciation(u, tb, net["log_beta"], net["counts"], net["present"], xp=np)
    base = forms[:, 0].copy()
    base[0] = 0.0
    rows = np.arange(tl.shape[0] + tb.shape[0])
    member = np.ones(tb.shape, dtype=bool)
    block = [
        kernel.free_log_sensitivity_block(
            u, base, net["log_beta"], net["counts"], net["present"], held, kept, np.full(
                tl.shape[1], volume), rows, rows.size, xp=np,
        )[0] for kept in (member, member & (np.arange(tb.shape[0]) > 0)[:, None])
    ]  # fmt: skip
    other = rows != tl.shape[0]  # Off the emptied binder's row and column.
    empty, absent = (b[other][:, other][..., valid] for b in block)
    assert np.all(np.isfinite(block[0][..., valid])), name
    assert np.allclose(empty, absent, rtol=1e-14, atol=0), name
    # Planted: the Hessian without the binders' covariance.
    original = kernel._hessian

    def unbuffered(u, total_binder, *args, **kwargs):
        return original(u, 0.0 * total_binder, *args, **kwargs)

    monkeypatch.setattr(kernel, "_hessian", unbuffered)
    planted, _ = sensitivity(u, tl, tb, net, held, volume)
    assert np.max((np.abs(planted - fd) - floor)[..., keep]) > 0, name


def p1_network(node):
    spec = INPUTS["p1_nodes"][node]["system"]
    ligands, binders = tuple(spec["ligands"]), tuple(spec["binders"])
    return ligands, binders, kernel.network(ligands, tuple(binder_spec(b, ligands) for b in binders))


def admitted_bound(u, tb, net, held):
    """The criterion's first-order worst case in ln x per ligand (its own scale, A_L)."""
    hess = kernel._hessian(u, tb, net["log_beta"], net["counts"], net["present"], held, xp=np)
    _, scale = kernel.residual(u, np.zeros_like(u), tb, net["log_beta"], net["counts"],
                               net["present"], held, xp=np)
    out = []
    for n in range(u.shape[1]):
        inverse = np.abs(np.linalg.inv(hess[:, :, n]))
        out.append(kernel.RESIDUAL_RTOL * inverse @ scale[:, n])
    return np.array(out).T


@pytest.mark.parametrize("node", ["P1a", "P1b"])
def test_p1s_free_amount_floor_and_ladder(node):
    """P1 (CORE_SEAMS §17): the closure's free amount at the node's stored totals, its admissible
    floor, and after each of the ladder's draws of k n_free from the ligand's total, the
    equilibrated free amount. Today's predictor (the free amount less the draw) turns negative past
    n_free, while the equilibrated free amount stays positive."""
    case, ref = INPUTS["p1_nodes"][node], VALUES["p1"][node]
    ligands, binders, net = p1_network(node)
    volume, ligand = case["volume_pL"], case["ligand"]
    tl = np.array([[case["totals"]["ligands_fmol"][s]] for s in ligands])
    tb = np.array([[case["totals"]["binders_fmol"][b]] for b in binders])
    draws = [r["drawn_fmol"] for r in ref["ladder"]]
    which = ligands.index(ligand)
    tl_all = np.repeat(tl, 1 + len(draws), axis=1)
    tl_all[which, 1:] -= np.array(draws)
    tb_all = np.repeat(tb, 1 + len(draws), axis=1)
    held, comp_l, comp_b = masks(net, tl_all.shape[1])
    k = one_step_k(binders, ligands[0]) if net["path"] == "b4" else None
    free, _, valid = kernel.free_amounts(tl_all, tb_all, volume, net["log_beta"], net["counts"],
                                         net["present"], held, comp_l, comp_b, k,
                                         path=net["path"], xp=np)
    assert valid.all()
    u = np.log(free / volume)
    bound = 2 * admitted_bound(u, tb_all / volume, net, held)[which]
    assert abs(free[which, 0] / ref["n_free_fmol"] - 1) <= bound[0]
    floor = kernel.admissible_floor(tb / volume, net["counts"], net["present"], xp=np)[which, 0]
    assert abs(floor * volume - ref["admissible_floor_fmol"]) <= 16 * EPS * abs(tb).sum()
    for r, rung in enumerate(ref["ladder"], start=1):
        assert abs(free[which, r] / rung["free_after_fmol"] - 1) <= bound[r], rung
        assert free[which, r] > 0
        today = ref["n_free_fmol"] - rung["drawn_fmol"]
        assert (today < 0) is (rung["drawn_over_free"] > 1)


def envelope_case(name, *, swap=False):
    case = INPUTS["envelope"]["cases"][name]
    ligands, binders = tuple(case["ligands"]), tuple(case["binders"])
    kon = {(b, l): k for b, l, k in case["kon_per_mM_per_s"]}
    if swap:  # Planted: k_on swapped between the two ligands.
        kon = {(b, l): kon[(b, other)] for (b, l) in kon for other in ligands if other != l}
    net = kernel.network(ligands, tuple(binder_spec(b, ligands, kon) for b in binders))
    volume = case["volume_pL"]
    tl = np.array([[case["totals"]["ligands_fmol"][s] / volume] for s in ligands])
    tb = np.array([[case["totals"]["binders_fmol"][b] / volume] for b in binders])
    held, comp_l, comp_b = masks(net, 1)
    u, valid = kernel.free_ligands(tl, tb, net["log_beta"], net["counts"], net["present"], held,
                                   comp_l, comp_b, path="newton", xp=np)
    drives = dict(case["drive_fmol_per_s"])
    d_l = np.array([[drives.get(s, 0.0) / volume] for s in ligands])
    d_b = np.array([[drives.get(b, 0.0) / volume] for b in binders])
    _, forms = kernel.speciation(u, tb, net["log_beta"], net["counts"], net["present"], xp=np)
    lag = kernel.lag_first_order(u, forms, tb, d_l, d_b, net["log_beta"], net["counts"],
                                 net["present"], held, net["step_matrix"], net["step_from"],
                                 net["step_ligand"], net["step_kon"], net["conservation"], xp=np)
    return ligands, binders, net, tl, tb, u, valid, lag


@pytest.mark.parametrize("name", sorted(INPUTS["envelope"]["cases"]))
def test_the_first_order_lag_meets_the_envelope_reference(name):
    ligands, _, _, _, _, _, valid, lag = envelope_case(name)
    ref = VALUES["envelope"]["cases"][name]
    assert valid.all()
    for l, s in enumerate(ligands):
        expected = ref["first_order_dln"][s]
        assert abs(lag[l, 0] - expected) <= 2 * ref["first_order_floor_rel"] * abs(expected), (
            s, lag[l, 0], expected)  # fmt: skip
    ph = abs(lag[ligands.index("H"), 0]) / kernel.LN10  # The references' pH: H's lag.
    assert abs(ph - ref["first_order_pH"]) <= 2 * ref["first_order_floor_rel"] * ref["first_order_pH"]
    assert bool(ph > kernel.LAG_BUDGET_PX) == bool(ref["first_order_pH"] > kernel.LAG_BUDGET_PX)


C5_CASES = tuple(INPUTS["envelope"]["amendment_c5"]["cases"])


def release_steps_of(net, binders):
    """The network's release steps, ((step, from form, ligand, to form), ...) by the registry's IDs:
    a unit step whose bound form holds count_f(L) <= 0 (amendment C5)."""
    _, width, nl = net["counts"].shape
    m = net["step_matrix"]
    out = []
    for s in range(m.shape[1]):
        ligand = int(net["step_ligand"][s])
        to = int(np.flatnonzero(m[nl:, s] > 0)[0]) + nl
        b, g = divmod(to - nl, width)
        if net["counts"][b, g, ligand] <= 0:
            f = (int(net["step_from"][s]) - nl) % width
            forms = REGISTRY["binders"][binders[b]]["forms"]
            out.append((s, forms[f]["id"], ligand, forms[g]["id"]))
    return out


@pytest.mark.parametrize("name", C5_CASES)
def test_the_first_order_lag_bounds_the_kinetic_lag_on_every_release_step_case(name):
    """Amendment C5, the comparison frozen at 07:11:51 UTC (frozen_constants_c5.json):
    - the network's release steps are the references';
    - every ligand's kinetic lag at the last record time is at most the engine's first-order lag,
      to the first order's registered accuracy, (1 + 2e-3) |lag| + two floors (the first
      order's and the kinetic row's), the cross-row drives included;
    - the budget verdict over every ligand is the kinetic reference's.
    The first order meeting the references' first order within twice its floor is the envelope
    test above, which reads every case."""
    ligands, binders, net, _, _, _, valid, lag = envelope_case(name)
    ref = VALUES["envelope"]["cases"][name]
    assert valid.all()
    found = [(f, ligands[l], g) for _, f, l, g in release_steps_of(net, binders)]
    assert sorted(found) == sorted((r["from"], r["ligand"], r["to"]) for r in ref["release_steps"])
    last = ref["kinetic"]["rows"][-1]
    for l, s in enumerate(ligands):
        mine = abs(float(lag[l, 0]))
        floors = ref["first_order_floor_rel"] * abs(ref["first_order_dln"][s]) + last["floor_dln"][s]
        assert abs(last["lag_dln"][s]) <= (1 + 2e-3) * mine + 2 * floors, (s, last, mine)
    engine = max(abs(float(v)) for v in lag[:, 0]) / kernel.LN10 > kernel.LAG_BUDGET_PX
    kinetic = max(abs(v) for v in last["lag_dln"].values()) / kernel.LN10 > kernel.LAG_BUDGET_PX
    assert engine is kinetic, (name, engine, kinetic)


@pytest.mark.parametrize("name", C5_CASES)
def test_a_release_steps_sign_flip_is_caught(name):
    """C5's plant: the release steps' ligand written with the wrong sign (taken to release L where
    it binds it), the forward flux unchanged. The engine's lag then misses the references' first
    order by more than twice its floor on some ligand."""
    ligands, binders, net, tl, tb, u, _, _ = envelope_case(name)
    ref = VALUES["envelope"]["cases"][name]
    matrix = net["step_matrix"].copy()
    for s, _, ligand, _ in release_steps_of(net, binders):
        matrix[ligand, s] = -matrix[ligand, s]
    case = INPUTS["envelope"]["cases"][name]
    volume = case["volume_pL"]
    drives = dict(case["drive_fmol_per_s"])
    d_l = np.array([[drives.get(s, 0.0) / volume] for s in ligands])
    d_b = np.array([[drives.get(b, 0.0) / volume] for b in binders])
    held, _, _ = masks(net, 1)
    _, forms = kernel.speciation(u, tb, net["log_beta"], net["counts"], net["present"], xp=np)
    planted = kernel.lag_first_order(u, forms, tb, d_l, d_b, net["log_beta"], net["counts"],
                                     net["present"], held, matrix, net["step_from"],
                                     net["step_ligand"], net["step_kon"], net["conservation"],
                                     xp=np)  # fmt: skip
    misses = [abs(float(planted[l, 0]) - ref["first_order_dln"][s])
              / (ref["first_order_floor_rel"] * abs(ref["first_order_dln"][s]))
              for l, s in enumerate(ligands)]  # fmt: skip
    assert max(misses) > 2, (name, misses)


def test_the_envelope_reduces_to_b4_and_its_plants_are_caught():
    ligands, binders, net, tl, tb, u, _, lag = envelope_case("E0_b4")
    case = INPUTS["envelope"]["cases"]["E0_b4"]
    kon = case["kon_per_mM_per_s"][0][2]
    rate = dict(case["drive_fmol_per_s"])["H"] / case["volume_pL"]
    k = one_step_k(binders, "H")
    ph = b4.lag_estimate_ph(np.exp(u[0]), tb, k[:, None], np.array([[kon]]), rate,
                            np.ones_like(tb, dtype=bool), xp=np)
    assert np.allclose(np.abs(lag[0]) / kernel.LN10, ph, rtol=1e-12)
    # The cooperative chain: outside the budget. A per-step minimum relaxation (B4's form with
    # lambda the slowest single step) puts it inside: the plant flips the verdict.
    ligands, binders, net, tl, tb, u, _, lag = envelope_case("E1_chain")
    assert np.max(np.abs(lag)) / kernel.LN10 > kernel.LAG_BUDGET_PX
    ref = VALUES["envelope"]["cases"]["E1_chain"]
    per_step = max(abs(v) for v in ref["per_step_estimate_dln"]["min_over_all_steps"].values())
    assert per_step / kernel.LN10 < kernel.LAG_BUDGET_PX
    # k_on swapped between the ligands: caught against the reference.
    _, _, _, _, _, _, _, swapped = envelope_case("E1_chain", swap=True)
    expected = np.array([ref["first_order_dln"][s] for s in ligands])
    tolerance = 2 * ref["first_order_floor_rel"] * np.abs(expected)
    assert np.any(np.abs(swapped[:, 0] - expected) > tolerance)

    # D600: concentration-ordered conservation row reduction keeps lag_first_order accurate when
    # the raw Gram matrix M diag(c) M^T loses rank (symmetric s=80/100/120, asymmetric (80,90),
    # 3-ligand, 2-binder, n=2 stoichiometry BX2, rest t=0, and buffered_voxel_lag_check).
    from decimal import Decimal, localcontext

    from cells.numerics import continuum_grid as cg

    def _decimal_lag_ref(u_v, forms_a, tb_v, dl_v, net_d):
        with localcontext() as ctx:
            ctx.prec = 90
            df = lambda v: Decimal.from_float(float(v))  # noqa: E731
            nl_d, (nb_d, nf_d) = len(u_v), forms_a.shape
            xv = [df(v).exp() for v in u_v]
            cv = xv + [df(forms_a[b, f]) for b in range(nb_d) for f in range(nf_d)]
            ns_d = len(cv)
            sm = net_d["step_matrix"]
            lp = [[Decimal(0)] * ns_d for _ in range(ns_d)]
            for r_i in range(sm.shape[1]):
                fl = df(net_d["step_kon"][r_i]) * cv[int(net_d["step_ligand"][r_i])] * cv[
                    int(net_d["step_from"][r_i])
                ]
                for s_i in range(ns_d):
                    if sm[s_i, r_i] != 0:
                        for t_i in range(ns_d):
                            if sm[t_i, r_i] != 0:
                                lp[s_i][t_i] += df(sm[s_i, r_i]) * fl * df(sm[t_i, r_i])
            hm = [[xv[i] if i == j else Decimal(0) for j in range(nl_d)] for i in range(nl_d)]
            ms = []
            for b in range(nb_d):
                fi = [f for f in range(nf_d) if net_d["present"][b, f]]
                sc = [
                    df(net_d["log_beta"][b, f])
                    + sum(df(net_d["counts"][b, f, j]) * df(u_v[j]) for j in range(nl_d))
                    for f in fi
                ]
                ma = max(sc)
                ws = [(a_i - ma).exp() for a_i in sc]
                zs = sum(ws)
                pb = [Decimal(0)] * nf_d
                for f, w_i in zip(fi, ws, strict=True):
                    pb[f] = w_i / zs
                mb = [sum(pb[f] * df(net_d["counts"][b, f, j]) for f in fi) for j in range(nl_d)]
                ms.append(mb)
                for i in range(nl_d):
                    for j in range(nl_d):
                        hm[i][j] += df(tb_v[b]) * sum(
                            pb[f]
                            * (df(net_d["counts"][b, f, i]) - mb[i])
                            * (df(net_d["counts"][b, f, j]) - mb[j])
                            for f in fi
                        )

            def _solve_d(mat, rhs_v):
                sz = len(rhs_v)
                aug = [mat[i][:] + [rhs_v[i]] for i in range(sz)]
                for col in range(sz):
                    piv = max(range(col, sz), key=lambda r_i: abs(aug[r_i][col]))
                    aug[col], aug[piv] = aug[piv], aug[col]
                    pv = aug[col][col]
                    for j in range(col, sz + 1):
                        aug[col][j] /= pv
                    for r_i in range(sz):
                        if r_i != col:
                            fac = aug[r_i][col]
                            for j in range(col, sz + 1):
                                aug[r_i][j] -= fac * aug[col][j]
                return [aug[i][sz] for i in range(sz)]

            du_d = _solve_d(hm, [df(v) for v in dl_v])
            dr_d = [xv[j] * du_d[j] for j in range(nl_d)]
            for b in range(nb_d):
                for f in range(nf_d):
                    sh = sum(
                        (df(net_d["counts"][b, f, j]) - ms[b][j]) * du_d[j] for j in range(nl_d)
                    )
                    dr_d.append(df(forms_a[b, f]) * sh)
            dv_d = [df(v) for v in dl_v] + [Decimal(0)] * (ns_d - nl_d)
            rh_d = [dv_d[s_i] - dr_d[s_i] for s_i in range(ns_d)]
            mc = net_d["conservation"]
            nr_d = mc.shape[0]
            al_d = sum(lp[s_i][s_i] for s_i in range(ns_d)) / Decimal(ns_d)
            sy_d = [
                [
                    lp[s_i][t_i]
                    + al_d * sum(df(mc[r_i, s_i]) * df(mc[r_i, t_i]) for r_i in range(nr_d))
                    for t_i in range(ns_d)
                ]
                for s_i in range(ns_d)
            ]
            y0_d = _solve_d(sy_d, rh_d)
            gm_d = [
                [
                    sum(df(mc[r_i, s_i]) * cv[s_i] * df(mc[t_i, s_i]) for s_i in range(ns_d))
                    for t_i in range(nr_d)
                ]
                for r_i in range(nr_d)
            ]
            rg_d = [
                -sum(df(mc[r_i, s_i]) * cv[s_i] * y0_d[s_i] for s_i in range(ns_d))
                for r_i in range(nr_d)
            ]
            lm_d = _solve_d(gm_d, rg_d)
            return np.array([
                float(y0_d[j] + sum(df(mc[r_i, j]) * lm_d[r_i] for r_i in range(nr_d)))
                for j in range(nl_d)
            ])

    lag_cases = [
        ("sym80", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         np.array([[0.5], [0.5]]), np.array([[1.0]]), np.array([[2.0**-116], [-2.0**-116]]), 1e-13),
        ("sym100", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 100.0), ("BY", (("Y", 1),), 100.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         np.array([[0.5], [0.5]]), np.array([[1.0]]), np.array([[2.0**-145], [-2.0**-145]]), 1e-13),
        ("sym120", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 120.0), ("BY", (("Y", 1),), 120.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         np.array([[0.5], [0.5]]), np.array([[1.0]]), np.array([[2.0**-175], [-2.0**-175]]), 1e-13),
        ("sym80_common", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         np.array([[0.5], [0.5]]), np.array([[1.0]]), np.array([[2.0**-116], [2.0**-116]]), 1e-12),
        ("asym_80_90", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 90.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         np.array([[0.5], [0.5]]), np.array([[1.0]]), np.array([[2.0**-120], [-2.0**-120]]), 1e-10),
        ("3lig80", ("X", "Y", "Z"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0),
                 ("BZ", (("Z", 1),), 80.0)), 1.0, (("X", 1.0), ("Y", 1.0), ("Z", 1.0))),),
         np.array([[1 / 3], [1 / 3], [1 / 3]]), np.array([[1.0]]),
         np.array([[2.0**-116], [-2.0**-116], [0.0]]), 1e-13),
        ("2lig_2bind80", ("X", "Y"),
         (("B1", (("B1", (), 0.0), ("B1X", (("X", 1),), 80.0), ("B1Y", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),
          ("B2", (("B2", (), 0.0), ("B2X", (("X", 1),), 80.0), ("B2Y", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0)))),
         np.array([[1.0], [1.0]]), np.array([[1.0], [1.0]]),
         np.array([[2.0**-116], [-2.0**-116]]), 1e-13),
        ("n2_bx2", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 40.0), ("BX2", (("X", 2),), 80.0),
                 ("BY", (("Y", 1),), 40.0)), 1.0, (("X", 1.0), ("Y", 1.0))),),
         np.array([[1.0], [0.5]]), np.array([[1.0]]), np.array([[2.0**-75], [-2.0**-75]]), 1e-9),
    ]
    for lbl, ligs, bspecs, tl_c, tb_c, dl_c, tol_c in lag_cases:
        nc = kernel.network(ligs, bspecs)
        hc, clc, cbc = masks(nc, 1)
        uc, okc = kernel.free_ligands(
            tl_c, tb_c, nc["log_beta"], nc["counts"], nc["present"], hc, clc, cbc,
            vertices=nc["margin_vertices"], xp=np,
        )
        assert bool(okc[0]), lbl
        _, fc = kernel.speciation(uc, tb_c, nc["log_beta"], nc["counts"], nc["present"], xp=np)
        db_z = np.zeros_like(tb_c)
        lg_got = kernel.lag_first_order(
            uc, fc, tb_c, dl_c, db_z, nc["log_beta"], nc["counts"], nc["present"], hc,
            nc["step_matrix"], nc["step_from"], nc["step_ligand"], nc["step_kon"],
            nc["conservation"], xp=np,
        )[:, 0]
        lg_ref = _decimal_lag_ref(uc[:, 0], fc[:, :, 0], tb_c[:, 0], dl_c[:, 0], nc)
        assert np.max(np.abs(lg_got - lg_ref)) <= tol_c * float(np.max(np.abs(lg_ref))), lbl
        if lbl == "sym80":
            lg_zero = kernel.lag_first_order(
                uc, fc, tb_c, np.zeros_like(dl_c), db_z, nc["log_beta"], nc["counts"],
                nc["present"], hc, nc["step_matrix"], nc["step_from"], nc["step_ligand"],
                nc["step_kon"], nc["conservation"], xp=np,
            )
            assert np.array_equal(lg_zero, np.zeros_like(lg_zero))
            bp80 = cg.BufferedClosureParams(
                is_general=True, is_b4=np.asarray(False), lig_idx=np.array([0, 1], dtype=np.int64),
                bind_idx=np.array([2], dtype=np.int64), unheld_idx=np.zeros((0,), dtype=np.int64),
                k_mM=np.ones((1,)), k_on=np.ones((1,)), mu_base_prime=np.zeros((1,)),
                counts=nc["counts"], present=nc["present"], log_beta=nc["log_beta"],
                comp_l=clc[:, :, 0], comp_b=cbc[:, :, 0], margin_vertices=nc["margin_vertices"],
                step_matrix=nc["step_matrix"], step_from=nc["step_from"],
                step_ligand=nc["step_ligand"], step_kon=nc["step_kon"],
                conservation=nc["conservation"],
            )
            g80 = np.array([0.5, 0.5, 1.0], dtype=np.float64).reshape((3, 1, 1, 1))
            for t_v, exp_px, exp_ok in (
                (0.0, 0.0, True), (2.0**-126, 0.0005657094, True), (2.0**-125, 0.0011314188, False)
            ):
                r80 = np.array([t_v, -t_v, 0.0], dtype=np.float64).reshape((3, 1, 1, 1))
                px_v, ok_v = cg.buffered_voxel_lag_check(g80, r80, 1.0, bp80, xp=np)
                assert bool(ok_v) is exp_ok
                if exp_px == 0.0:
                    assert float(px_v) == 0.0
                else:
                    assert abs(float(px_v) / exp_px - 1.0) < 1e-6
            # D602 Track C: equal-drive buffered_voxel_lag_check at lw=80 (t in {2^-124, 2^-123}).
            with localcontext() as ctx:
                ctx.prec = 100
                x_eq80 = Decimal(1) / (
                    (Decimal(1) + Decimal(4) * Decimal(80).exp()).sqrt() + Decimal(1)
                )
                gain_eq80 = ((Decimal("0.5") - x_eq80) / (Decimal(1) - x_eq80)) ** 2 / (
                    Decimal(2) * x_eq80 * x_eq80
                )
                ln10_d = Decimal(10).ln()
                for t_eq, exp_ok in ((2.0**-124, True), (2.0**-123, False)):
                    ref_px = float(Decimal.from_float(t_eq) * gain_eq80 / ln10_d)
                    r_eq = np.array([t_eq, t_eq, 0.0], dtype=np.float64).reshape((3, 1, 1, 1))
                    px_eq, ok_eq = cg.buffered_voxel_lag_check(g80, r_eq, 1.0, bp80, xp=np)
                    assert bool(ok_eq) is exp_ok
                    assert abs(float(px_eq) - ref_px) <= 2.0**-45 * ref_px

    # D602 Track C host regressions: 4 strong binding_free_pool cases (<=1 ULP), extreme lw sweep,
    # multi-phase B/BH/BH2 (0,150,250), 2-binder/3-ligand, decoupled (1.0,0.5) lw=(80,0), mixed
    # batch, _congruent_converged planted refusals, and steps=3 truncation.
    def _dec_eq_u(tl_v, tb_v, net_d, u_seed):
        with localcontext() as ctx:
            ctx.prec = 320
            nl_d = len(tl_v)
            nb_d, nf_d, _ = net_d["counts"].shape
            u_d = [Decimal.from_float(float(v)) for v in u_seed]
            tl_d = [Decimal.from_float(float(v)) for v in tl_v]
            tb_d = [Decimal.from_float(float(v)) for v in tb_v]
            for _ in range(40):
                xv = [v.exp() for v in u_d]
                gv = [xv[i] - tl_d[i] for i in range(nl_d)]
                hm = [[Decimal(0)] * nl_d for _ in range(nl_d)]
                for i in range(nl_d):
                    hm[i][i] = xv[i]
                for b in range(nb_d):
                    fi = [f for f in range(nf_d) if net_d["present"][b, f]]
                    sc = [
                        Decimal.from_float(float(net_d["log_beta"][b, f]))
                        + sum(Decimal(int(net_d["counts"][b, f, j])) * u_d[j] for j in range(nl_d))
                        for f in fi
                    ]
                    ma = max(sc)
                    ws = [(a_i - ma).exp() for a_i in sc]
                    zs = sum(ws)
                    ps = [w_i / zs for w_i in ws]
                    mb = [
                        sum(
                            ps[k] * Decimal(int(net_d["counts"][b, fi[k], j]))
                            for k in range(len(fi))
                        )
                        for j in range(nl_d)
                    ]
                    for i in range(nl_d):
                        gv[i] += tb_d[b] * mb[i]
                        for j in range(nl_d):
                            hm[i][j] += tb_d[b] * sum(
                                ps[k]
                                * (Decimal(int(net_d["counts"][b, fi[k], i])) - mb[i])
                                * (Decimal(int(net_d["counts"][b, fi[k], j])) - mb[j])
                                for k in range(len(fi))
                            )
                aug = [hm[i][:] + [-gv[i]] for i in range(nl_d)]
                for col in range(nl_d):
                    piv = max(range(col, nl_d), key=lambda r_i: abs(aug[r_i][col]))
                    aug[col], aug[piv] = aug[piv], aug[col]
                    pv = aug[col][col]
                    for j in range(col, nl_d + 1):
                        aug[col][j] /= pv
                    for r_i in range(nl_d):
                        if r_i != col:
                            fac = aug[r_i][col]
                            for j in range(col, nl_d + 1):
                                aug[r_i][j] -= fac * aug[col][j]
                du_d = [aug[i][nl_d] for i in range(nl_d)]
                st = max(abs(v) for v in du_d)
                if st > Decimal(4):
                    du_d = [v * Decimal(4) / st for v in du_d]
                u_d = [u_d[i] + du_d[i] for i in range(nl_d)]
                if st < Decimal("1e-50"):
                    break
            return np.array([float(v) for v in u_d]), u_d

    def _ulp_diff(a, b):
        return int(abs(np.float64(a).view(np.int64) - np.float64(b).view(np.int64)))

    strong_host_cases = [
        ("pool_sym80", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         [0.5, 0.5], [1.0], 1),
        ("pool_asym79_80", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 79.0), ("BY", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         [0.25, 0.75], [1.0], 1),
        ("pool_sub1ulp80", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         [math.nextafter(0.5, 0.0), 0.5], [1.0], 1),
        ("pool_sup1ulp80", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         [math.nextafter(0.5, 1.0), 0.5], [1.0], 1),
        ("bh_bh2_150_250", ("H",),
         (("B", (("B", (), 0.0), ("BH", (("H", 1),), 150.0), ("BH2", (("H", 2),), 250.0)), 1.0,
           (("H", 1.0),)),),
         [1.0], [1.0], 1),
        ("2bind_3lig80", ("X", "Y", "Z"),
         (("B1", (("B1", (), 0.0), ("B1X", (("X", 1),), 80.0), ("B1Y", (("Y", 1),), 80.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),
          ("B2", (("B2", (), 0.0), ("B2Y", (("Y", 1),), 80.0), ("B2Z", (("Z", 1),), 80.0)), 1.0,
           (("Y", 1.0), ("Z", 1.0)))),
         [0.5, 1.0, 0.5], [1.0, 1.0], 1),
        ("decoupled_80_0", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 0.0)), 1.0,
           (("X", 1.0), ("Y", 1.0))),),
         [1.0, 0.5], [1.0], 1),
    ] + [
        (f"sym_lw{lw_v}", ("X", "Y"),
         (("B", (("B", (), 0.0), ("BX", (("X", 1),), float(lw_v)),
                 ("BY", (("Y", 1),), float(lw_v))),
           1.0, (("X", 1.0), ("Y", 1.0))),),
         [0.5, 0.5], [1.0], 1)
        for lw_v in (14, 16, 40, 200, 600)
    ]
    for lbl_s, ligs_s, bspecs_s, tl_s, tb_s, ulp_lim in strong_host_cases:
        net_s = kernel.network(ligs_s, bspecs_s)
        hs, cls, cbs = masks(net_s, 1)
        us, oks = kernel.free_ligands(
            np.array(tl_s)[:, None], np.array(tb_s)[:, None], net_s["log_beta"], net_s["counts"],
            net_s["present"], hs, cls, cbs, vertices=net_s["margin_vertices"], xp=np,
        )
        assert bool(oks[0]), lbl_s
        u_ref_s, u_dec_s = _dec_eq_u(tl_s, tb_s, net_s, us[:, 0])
        with localcontext() as ctx:
            ctx.prec = 320
            for j in range(len(ligs_s)):
                assert _ulp_diff(us[j, 0], u_ref_s[j]) <= ulp_lim, lbl_s
                x_rel = abs(float(Decimal.from_float(float(us[j, 0])).exp() / u_dec_s[j].exp() - 1))
                assert x_rel < 1e-13, (lbl_s, x_rel)

    # Mixed batch (ordinary + lw=80 + infeasible), planted _congruent_converged refusals, steps=3.
    n80 = kernel.network(
        ("X", "Y"),
        (("B", (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0)), 1.0,
          (("X", 1.0), ("Y", 1.0))),),
    )
    hm_s, clm_s, cbm_s = masks(n80, 3)
    tl_mx = np.array([[2.0, 0.5, 0.5], [2.0, 0.5, 0.5]])
    tb_mx = np.array([[1.0, 1.0, -1.0]])
    u_mx, ok_mx = kernel.free_ligands(
        tl_mx, tb_mx, n80["log_beta"], n80["counts"], n80["present"], hm_s, clm_s, cbm_s,
        vertices=n80["margin_vertices"], xp=np,
    )
    assert ok_mx.tolist() == [True, True, False]
    h80_1, cl80_1, cb80_1 = masks(n80, 1)
    u80_1 = u_mx[:, 1:2]
    tl80_1, tb80_1 = np.array([[0.5], [0.5]]), np.array([[1.0]])
    assert bool(
        kernel._congruent_converged(
            u80_1, tl80_1, tb80_1, n80["log_beta"], n80["counts"], n80["present"], h80_1, cl80_1,
            xp=np,
        )[0]
    )
    for du_bad in (math.log(0.6463), math.log(19.62), 1e-12, -1e-12):
        assert not bool(
            kernel._congruent_converged(
                u80_1 + du_bad, tl80_1, tb80_1, n80["log_beta"], n80["counts"], n80["present"],
                h80_1, cl80_1, xp=np,
            )[0]
        )
    _, ok_s3_80 = kernel.free_ligands(
        tl80_1, tb80_1, n80["log_beta"], n80["counts"], n80["present"], h80_1, cl80_1, cb80_1,
        steps=3, vertices=n80["margin_vertices"], xp=np,
    )
    assert not bool(ok_s3_80[0])


def test_the_fixed_iteration_count_converges_and_too_few_do_not():
    rng = np.random.default_rng(1118)
    for name in ("S4", "S6"):
        ligands, binders, volume, net = system(name)
        nodes = 64
        x = np.array([10.0 ** rng.uniform(-10, -1 if s == "H" else 1.5, nodes) for s in ligands])
        tb = 10.0 ** rng.uniform(-3, 2, (len(binders), nodes))
        _, forms = kernel.speciation(np.log(x), tb, net["log_beta"], net["counts"],
                                     net["present"], xp=np)
        tl = x + np.einsum("bfn,bfl->ln", forms, net["counts"])
        held, comp_l, comp_b = masks(net, nodes)
        args = (net["log_beta"], net["counts"], net["present"], held, comp_l, comp_b)
        _, valid = kernel.free_ligands(tl, tb, *args, xp=np)
        assert valid.all()
        _, few = kernel.free_ligands(tl, tb, *args, steps=3, xp=np)
        assert not few.all()


def test_the_solve_runs_compiled_and_agrees_with_the_host():
    import jax
    import jax.numpy as jnp

    ligands, binders, volume, net, tl, tb, held, u, valid = solve("S6")
    _, comp_l, comp_b = masks(net, tl.shape[1])
    arrays = [jnp.asarray(a) for a in (net["log_beta"], net["counts"], net["present"], held,
                                       comp_l, comp_b)]

    @jax.jit
    def run(tl, tb):
        return kernel.free_ligands(tl, tb, *arrays, xp=jnp)

    u_dev, valid_dev = run(jnp.asarray(tl), jnp.asarray(tb))
    assert np.asarray(valid_dev).all()
    assert np.allclose(np.asarray(u_dev), u, rtol=0, atol=1e-12)
    # D584 + D593: single shared compiled (L=1, B=3, F=65, N=3) JAX callable across signed
    # boundary permutations, positive trace H (S1), and the 65-form span-guarded binder.
    def pad_1lig(tl_a, tb_a, net_a, h_a, cl_a, cb_a, *, b_max=3, f_max=65, n_max=3):
        nb_a, nf_a = net_a["present"].shape
        n_a = tl_a.shape[1]
        tl_p = np.ones((1, n_max))
        tl_p[:, :n_a] = tl_a
        tb_p = np.zeros((b_max, n_max))
        tb_p[:nb_a, :n_a] = tb_a
        lb_p = np.zeros((b_max, f_max))
        lb_p[:nb_a, :nf_a] = net_a["log_beta"]
        cnt_p = np.zeros((b_max, f_max, 1))
        cnt_p[:nb_a, :nf_a, :] = net_a["counts"]
        pre_p = np.zeros((b_max, f_max), dtype=bool)
        pre_p[:, 0] = True
        pre_p[:nb_a, :nf_a] = net_a["present"]
        h_p = np.zeros((1, n_max), dtype=bool)
        h_p[:, :n_a] = h_a
        cl_p = np.zeros((1, 1, n_max))
        cl_p[:, :, :n_a] = cl_a
        cb_p = np.zeros((1, b_max, n_max))
        cb_p[:, :nb_a, :n_a] = cb_a
        return [
            jnp.asarray(x)
            for x in (tl_p, tb_p, lb_p, cnt_p, pre_p, h_p, cl_p, cb_p, net_a["margin_vertices"])
        ]

    @jax.jit
    def run_1lig(tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, v_a):
        return kernel.free_ligands(
            tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, vertices=v_a, xp=jnp
        )

    rel_specs = tuple((f"rel1_{k}",) + binder_spec("rel1", ("H",))[1:] for k in range(3))
    rnet = kernel.network(("H",), rel_specs)
    r_held, r_cl, r_cb = masks(rnet, 3)
    r_tl = np.array([[-1.7, math.nextafter(-1.7, math.inf), math.nextafter(-1.7, -math.inf)]])
    r_tb = np.array([[0.5, 0.6, 0.6], [0.6, 0.5, 0.6], [0.6, 0.6, 0.5]])
    u_r_dev, ok_r_dev = run_1lig(*pad_1lig(r_tl, r_tb, rnet, r_held, r_cl, r_cb))
    assert np.asarray(ok_r_dev).tolist() == [False, True, False]
    k_rel = math.exp(float(rnet["log_beta"][0, 1]))
    m_pos = 2.0**-52
    h_pos = float(r_tl[0, 1])
    root_pos = (
        2.0 * k_rel * m_pos
        / (k_rel - h_pos + math.hypot(k_rel - h_pos, 2.0 * math.sqrt(k_rel * m_pos)))
    )
    assert abs(math.exp(float(u_r_dev[0, 1])) / root_pos - 1.0) <= 1e-12
    _, s1_b, _, s1_net = system("S1")
    _, s1_tb = totals("S1", ("H",), s1_b)
    s1_held, s1_cl, s1_cb = masks(s1_net, 1)
    s1_tl = np.array([[2.0**-52]])
    u_s1_dev, ok_s1_dev = run_1lig(*pad_1lig(s1_tl, s1_tb[:, :1], s1_net, s1_held, s1_cl, s1_cb))
    h_s1_ref, _ = b4.free_proton(s1_tl[0], s1_tb[:, :1], one_step_k(s1_b, "H")[:, None], xp=np)
    assert bool(ok_s1_dev[0])
    assert abs(math.exp(float(u_s1_dev[0, 0])) / float(h_s1_ref[0]) - 1.0) <= 1e-12

    beta65 = (0.0,) + (-8.0,) * 63 + (6.5,)
    f65 = (("B", (), 0.0),) + tuple((f"HB{i}", (("H", i),), beta65[i]) for i in range(1, 65))
    net65 = kernel.network(("H",), (("B", f65, 1.0, (("H", 1e7),)),))
    h65, cl65, cb65 = masks(net65, 3)
    u65_d, ok65_d = run_1lig(
        *pad_1lig(np.ones((1, 3)), np.array([[1 / 1024, 3 / 1024, 5 / 1024]]),
                  net65, h65, cl65, cb65)
    )
    assert np.asarray(ok65_d).all()
    assert abs(math.exp(float(u65_d[0, 1])) / 0.9041023217286553 - 1.0) <= 1e-12

    # D602 Track C compiled parity: multi-phase B/BH/BH2 (0, 150, 250) reusing run_1lig.
    f_bh2 = (("B", (), 0.0), ("BH", (("H", 1),), 150.0), ("BH2", (("H", 2),), 250.0))
    net_bh2 = kernel.network(("H",), (("B", f_bh2, 1.0, (("H", 1.0),)),))
    h_bh2, cl_bh2, cb_bh2 = masks(net_bh2, 1)
    u_bh2_d, ok_bh2_d = run_1lig(
        *pad_1lig(np.array([[1.0]]), np.array([[1.0]]), net_bh2, h_bh2, cl_bh2, cb_bh2)
    )
    assert bool(ok_bh2_d[0]) and abs(float(u_bh2_d[0, 0]) - (-125.0)) <= 1e-13

    # D586 + D591: single shared compiled (L=3, B=1, F=4, V=7, N=4) JAX callable across
    # denom=3 (1/3,1/3,1/3) and denom in {239, 256, 257, 271} + NB1 fori_loop hoisting.
    lig3 = ("X", "Y", "Z")
    f3 = (("base", (), 0.0),) + tuple((f"rel{i}", ((s, -1),), 0.0) for i, s in enumerate(lig3))
    net3 = kernel.network(lig3, (("choice", f3, 1.0, tuple((s, 1.0) for s in lig3)),))
    tl3 = np.array([
        [-1 / 16, -1 / 16, -1 / 16, -7 / 16],
        [-1 / 16, -1 / 16, -1 / 16, -7 / 16],
        [math.nextafter(-7 / 8, -math.inf), -7 / 8, math.nextafter(-7 / 8, math.inf),
         math.nextafter(-1 / 8, math.inf)],
    ])
    tb3 = np.ones((1, 4))
    h3, cl3, cb3 = masks(net3, 4)

    @jax.jit
    def run_3lig(tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, v_a):
        return (
            kernel.joint_margin(tl_a, tb_a, cnt_a, pres_a, v_a, h_a, xp=jnp),
            *kernel.free_ligands(tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a,
                                 vertices=v_a, xp=jnp),
        )

    j3_args = [jnp.asarray(a) for a in (net3["log_beta"], net3["counts"], net3["present"],
                                        h3, cl3, cb3)]
    j3_v = jnp.asarray(net3["margin_vertices"])
    m3_dev, u3_dev, ok3_dev = run_3lig(jnp.asarray(tl3), jnp.asarray(tb3), *j3_args, j3_v)
    m3_np = np.asarray(m3_dev)
    assert m3_np[0] < 0.0 and m3_np[1] == 0.0 and m3_np[2] > 0.0 and m3_np[3] > 0.0
    with np.errstate(all="ignore"):
        u3_host, ok3_host = kernel.free_ligands(
            tl3, tb3, net3["log_beta"], net3["counts"], net3["present"],
            h3, cl3, cb3, vertices=net3["margin_vertices"], xp=np,
        )  # fmt: skip
    assert np.asarray(ok3_dev).tolist() == [False, False, True, True]
    assert ok3_host.tolist() == [False, False, True, True]
    assert np.allclose(np.asarray(u3_dev)[:, 2:], u3_host[:, 2:], rtol=0, atol=1e-13)

    for rel_counts, exp_pos_valid in (
        ((7, 9, 11), True),    # denom 239
        ((1, 18, 26), False),  # denom 256 (below binary64 subnormal)
        ((7, 10, 11), True),   # denom 257
        ((7, 9, 13), True),    # denom 271
    ):
        a_c, b_c, c_c = rel_counts
        f_r = (("base", (), 0.0),) + tuple(
            (f"rel{s}", ((s, -k_c),), 0.0) for s, k_c in zip(lig3, rel_counts, strict=True)
        )
        net_r = kernel.network(lig3, (("choice", f_r, 1.0, tuple((s, 1.0) for s in lig3)),))
        edge = -c_c / 2.0
        tl_r = np.array([
            [-a_c / 4.0, -a_c / 4.0, -a_c / 4.0, -a_c / 4.0],
            [-b_c / 4.0, -b_c / 4.0, -b_c / 4.0, -b_c / 4.0],
            [math.nextafter(edge, -math.inf), edge, math.nextafter(edge, math.inf),
             math.nextafter(edge, math.inf)],
        ])
        mr_d, ur_d, okr_d = run_3lig(
            jnp.asarray(tl_r), jnp.asarray(tb3), jnp.asarray(net_r["log_beta"]),
            jnp.asarray(net_r["counts"]), jnp.asarray(net_r["present"]),
            j3_args[3], j3_args[4], j3_args[5], jnp.asarray(net_r["margin_vertices"]),
        )
        mr_np = np.asarray(mr_d)
        assert mr_np[0] < 0.0 and mr_np[1] == 0.0 and mr_np[2] > 0.0, rel_counts
        assert np.asarray(okr_d)[:3].tolist() == [False, False, exp_pos_valid], rel_counts
        if exp_pos_valid:
            xr = np.exp(np.asarray(ur_d)[:, 2])
            room_r = (tl_r[2, 2] - edge) / c_c
            assert abs(sum(float(xr[j]) / rel_counts[j] for j in range(3)) / room_r - 1.0) <= 1e-11

    # D591 Bug 2 compiled JAX SPD Hessian at u = (-36, -37).
    f2_psd = (("base", (), 0.0), ("rx", (("X", -1),), 0.0), ("ry", (("Y", -1),), 0.0))
    net_psd = kernel.network(("X", "Y"), (("b", f2_psd, 1.0, (("X", 1.0), ("Y", 1.0))),))
    h_psd_d = np.asarray(
        jax.jit(
            lambda uu: kernel._hessian(
                uu, jnp.ones((1, 1)), jnp.asarray(net_psd["log_beta"]),
                jnp.asarray(net_psd["counts"]), jnp.asarray(net_psd["present"]),
                jnp.ones((2, 1), dtype=bool), xp=jnp,
            )
        )(jnp.array([[-36.0], [-37.0]]))
    )[:, :, 0]
    v_psd = np.array([1.0, 1.0])
    assert np.all(np.linalg.eigvalsh(h_psd_d) > 0.0)
    assert abs(float(v_psd @ h_psd_d @ v_psd) / 3.796643e-16 - 1.0) < 0.25

    # D593 compiled JAX parity: (7, 9, 11) score contrast (_hessian + jax.jacfwd(residual)).
    f_con = (("base", (), 0.0), ("rx", (("X", -7),), 0.0), ("ry", (("Y", -9),), 0.0),
             ("rz", (("Z", -11),), 0.0))
    net_con = kernel.network(lig3, (("c", f_con, 1.0, tuple((s, 1.0) for s in lig3)),))
    u_con = jnp.array([[-41.0, -41.0], [-62.0, -62.0], [-50.0 - 2.0**-47, -50.0 - 2.0 * 2.0**-47]])
    j_lb_c = jnp.asarray(net_con["log_beta"])
    j_cnt_c = jnp.asarray(net_con["counts"])
    j_pre_c = jnp.asarray(net_con["present"])
    j_tb_c = jnp.ones((1, 2))
    j_h_c = jnp.ones((3, 2), dtype=bool)

    @jax.jit
    def contrast_pair(uu):
        hess_c = kernel._hessian(uu, j_tb_c, j_lb_c, j_cnt_c, j_pre_c, j_h_c, xp=jnp)
        jac_c = jax.vmap(
            jax.jacfwd(
                lambda uc: kernel.residual(
                    uc[:, None], jnp.zeros((3, 1)), jnp.ones((1, 1)),
                    j_lb_c, j_cnt_c, j_pre_c, jnp.ones((3, 1), dtype=bool), xp=jnp,
                )[0][:, 0]
            ),
            in_axes=1,
        )(uu)
        return hess_c, jnp.moveaxis(jac_c, 0, -1)

    h_con_d, jac_con_d = (np.asarray(x) for x in contrast_pair(u_con))
    for mat_c in (h_con_d, jac_con_d):
        for col, step_i in enumerate((1, 2)):
            p_z = math.exp(-8.0 + 11.0 * step_i * 2.0**-47)
            ref_yz = -99.0 * p_z / (1.0 + p_z) ** 2
            for i, j in ((1, 2), (2, 1)):
                assert abs(float(mat_c[i, j, col]) - ref_yz) <= 2.0**-45 * abs(ref_yz)
        assert mat_c[1, 2, 0] != mat_c[1, 2, 1]

    # D595 Finding #2: reverse-mode jax.grad through free_ligands matches jacfwd (no 0/TINY NaN).
    c_ad = jnp.array([[[0.0], [1.0], [2.0]]])
    lb_ad = jnp.array([[0.0, 10.0, 0.0]])
    pr_ad = jnp.ones((1, 3), dtype=bool)
    h_ad = jnp.ones((1, 1), dtype=bool)
    cl_ad = jnp.ones((1, 1, 1))
    cb_ad = jnp.ones((1, 1, 1))
    tb_ad = jnp.ones((1, 1))

    @jax.jit
    def grad_pair(t_val):
        def solve_u(tv):
            return kernel.free_ligands(
                jnp.array([[tv]]), tb_ad, lb_ad, c_ad, pr_ad, h_ad, cl_ad, cb_ad, xp=jnp
            )[0][0, 0]

        return jax.jacfwd(solve_u)(t_val), jax.grad(solve_u)(t_val)

    for t_ad in (0.5, 1.0, 2.0):
        gf_ad, gr_ad = (float(x) for x in grad_pair(jnp.array(t_ad)))
        assert math.isfinite(gr_ad) and abs(gr_ad - gf_ad) <= 1e-11 * abs(gf_ad)

    # D595 Finding #4 compiled JAX congruence sensitivity (including XLA subnormal base_free).
    @jax.jit
    def sens2_j(u_a, bf_a, lb_a, c_a):
        return kernel.free_log_sensitivity_block(
            u_a, bf_a, lb_a, c_a, jnp.ones((1, 3), dtype=bool), jnp.ones((2, 1), dtype=bool),
            jnp.ones((1, 1), dtype=bool), jnp.array([1.0]), jnp.arange(3), 3, xp=jnp,
        )[0]

    bf_r2 = 1.0 / (1.0 + math.exp(44.12) + math.exp(45.12))
    d_r2_j = np.asarray(
        sens2_j(
            jnp.array([[-44.12], [-45.12]]), jnp.array([[bf_r2]]), jnp.zeros((1, 3)),
            jnp.array([[[0.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]]),
        )
    )
    h_r2_null = math.exp(-44.12) + math.exp(-45.12) + bf_r2 * (1.0 - bf_r2)
    assert abs(float(d_r2_j[0, 0, 0]) * h_r2_null - 1.0) <= 1e-12
    bf_p2 = 1.0 / (1.0 + 2.0 * math.exp(50.0))
    d_p2_j = np.asarray(
        sens2_j(
            jnp.array([[-50.0], [-50.0]]), jnp.array([[bf_p2]]), jnp.array([[0.0, 100.0, 100.0]]),
            jnp.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]),
        )
    )
    h_p2_null = 2.0 * math.exp(-50.0) + bf_p2 * (1.0 - bf_p2)
    assert abs(float(d_p2_j[0, 0, 0]) * h_p2_null - 1.0) <= 1e-12
    c_26_j = jnp.asarray(np.vstack((np.zeros(3), -np.diag((1.0, 18.0, 26.0))))[None])
    u_740_j = jnp.array([[-740.0 / k_i] for k_i in (1, 18, 26)])
    d_740_j = np.asarray(
        jax.jit(
            lambda uu, bf: kernel.free_log_sensitivity_block(
                uu, bf, jnp.zeros((1, 4)), c_26_j, jnp.ones((1, 4), dtype=bool),
                jnp.ones((3, 1), dtype=bool), jnp.ones((1, 1), dtype=bool), jnp.array([1.0]),
                jnp.arange(4), 4, xp=jnp,
            )[0]
        )(u_740_j, jnp.array([[math.exp(-740.0) / 3.0]]))
    )
    ref_740 = 1.0 / (math.exp(-740.0 / 18.0) / 324.0 + math.exp(-740.0 / 26.0) / 676.0)
    assert np.all(np.isfinite(d_740_j))
    assert abs(float(d_740_j[0, 0, 0]) / ref_740 - 1.0) <= 1e-12

    # Round-2 audit B1/NB1: _safe_total_b rejects negatives/zeros/inf/nan identically on NumPy
    # and JAX, and jacrev through _spd_solve_checked stays finite on a zero-diagonal Hessian.
    bad_bf = np.array([[-1.0, -5e-324, -0.0, 0.0, math.inf, -math.inf, math.nan]])
    bad_mem = np.ones_like(bad_bf, dtype=bool)
    safe_tb_j = jax.jit(lambda bf, lp: kernel._safe_total_b(bf, lp, jnp.asarray(bad_mem), xp=jnp))
    for lp_val in (0.0, 740.0):
        lp_arr = np.full_like(bad_bf, lp_val)
        got_np = kernel._safe_total_b(bad_bf, lp_arr, bad_mem, xp=np)
        got_jx = np.asarray(safe_tb_j(jnp.asarray(bad_bf), jnp.asarray(lp_arr)))
        assert np.array_equal(got_np, np.zeros_like(bad_bf)) and np.array_equal(got_jx, got_np)
    u_800_j = jnp.array([[-800.0 / k_i] for k_i in (1, 18, 26)])
    jr_800 = np.asarray(
        jax.jit(
            jax.jacrev(
                lambda uu: kernel.free_log_sensitivity_block(
                    uu, jnp.zeros((1, 1)), jnp.zeros((1, 4)), c_26_j, jnp.ones((1, 4), dtype=bool),
                    jnp.ones((3, 1), dtype=bool), jnp.ones((1, 1), dtype=bool), jnp.array([1.0]),
                    jnp.arange(4), 4, xp=jnp,
                )[0]
            )
        )(u_800_j)
    )
    assert np.all(np.isfinite(jr_800))

    # D600 compiled JAX parity: row-reduced conservation Gram in lag_first_order (rest t=0,
    # opposite drive, mixed ill/well-conditioned batch) + buffered_voxel_lag_check.
    from cells.numerics import continuum_grid as cg

    f80 = (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0))
    net80 = kernel.network(("X", "Y"), (("B", f80, 1.0, (("X", 1.0), ("Y", 1.0))),))
    h80, cl80, cb80 = masks(net80, 2)
    u80_m, ok80_m = kernel.free_ligands(
        np.array([[1.5, 0.5], [1.5, 0.5]]), np.ones((1, 2)), net80["log_beta"], net80["counts"],
        net80["present"], h80, cl80, cb80, vertices=net80["margin_vertices"], xp=np,
    )
    assert ok80_m.all()
    _, f80_m = kernel.speciation(
        u80_m, np.ones((1, 2)), net80["log_beta"], net80["counts"], net80["present"], xp=np
    )
    j80_static = [
        jnp.asarray(a)
        for a in (
            u80_m, f80_m, np.ones((1, 2)), np.zeros((1, 2)), net80["log_beta"], net80["counts"],
            net80["present"], h80, net80["step_matrix"], net80["step_from"], net80["step_ligand"],
            net80["step_kon"], net80["conservation"],
        )
    ]

    @jax.jit
    def lag80_j(dl_a):
        return kernel.lag_first_order(
            j80_static[0], j80_static[1], j80_static[2], dl_a, j80_static[3], *j80_static[4:],
            xp=jnp,
        )

    for dl_case in (np.zeros((2, 2)), np.array([[1e-3, 2.0**-116], [-1e-3, -2.0**-116]])):
        got_h = kernel.lag_first_order(
            u80_m, f80_m, np.ones((1, 2)), dl_case, np.zeros((1, 2)), net80["log_beta"],
            net80["counts"], net80["present"], h80, net80["step_matrix"], net80["step_from"],
            net80["step_ligand"], net80["step_kon"], net80["conservation"], xp=np,
        )
        got_j = np.asarray(lag80_j(jnp.asarray(dl_case)))
        assert np.all(np.isfinite(got_j)) and np.allclose(got_j, got_h, rtol=1e-13, atol=0.0)
    bp80_j = cg.BufferedClosureParams(
        is_general=True, is_b4=jnp.asarray(False), lig_idx=jnp.array([0, 1], dtype=jnp.int64),
        bind_idx=jnp.array([2], dtype=jnp.int64), unheld_idx=jnp.zeros((0,), dtype=jnp.int64),
        k_mM=jnp.ones((1,)), k_on=jnp.ones((1,)), mu_base_prime=jnp.zeros((1,)),
        counts=jnp.asarray(net80["counts"]), present=jnp.asarray(net80["present"]),
        log_beta=jnp.asarray(net80["log_beta"]), comp_l=jnp.asarray(cl80[:, :, 0]),
        comp_b=jnp.asarray(cb80[:, :, 0]), margin_vertices=jnp.asarray(net80["margin_vertices"]),
        step_matrix=jnp.asarray(net80["step_matrix"]), step_from=jnp.asarray(net80["step_from"]),
        step_ligand=jnp.asarray(net80["step_ligand"]), step_kon=jnp.asarray(net80["step_kon"]),
        conservation=jnp.asarray(net80["conservation"]),
    )
    vox_lag_j = jax.jit(lambda g, r: cg.buffered_voxel_lag_check(g, r, 1.0, bp80_j, xp=jnp))
    g80_j = jnp.array([0.5, 0.5, 1.0], dtype=jnp.float64).reshape((3, 1, 1, 1))
    for t_v, exp_px, exp_ok in (
        (0.0, 0.0, True), (2.0**-126, 0.0005657094, True), (2.0**-125, 0.0011314188, False)
    ):
        r80_j = jnp.array([t_v, -t_v, 0.0], dtype=jnp.float64).reshape((3, 1, 1, 1))
        px_j, ok_j = vox_lag_j(g80_j, r80_j)
        assert bool(ok_j) is exp_ok
        if exp_px == 0.0:
            assert float(px_j) == 0.0
        else:
            assert abs(float(px_j) / exp_px - 1.0) < 1e-6

    # D602 Track C compiled JAX parity: equal-drive voxel lag, 4 strong binding_free_pool cases +
    # extreme lw/decoupled/mixed batch via one shared run_2lig, and jacfwd == jacrev at lw=0 & 80.
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 100
        x_eq80_j = Decimal(1) / ((Decimal(1) + Decimal(4) * Decimal(80).exp()).sqrt() + Decimal(1))
        gain_eq80_j = ((Decimal("0.5") - x_eq80_j) / (Decimal(1) - x_eq80_j)) ** 2 / (
            Decimal(2) * x_eq80_j * x_eq80_j
        )
        ln10_dj = Decimal(10).ln()
        for t_eq, exp_ok in ((2.0**-124, True), (2.0**-123, False)):
            ref_px_j = float(Decimal.from_float(t_eq) * gain_eq80_j / ln10_dj)
            r_eq_j = jnp.array([t_eq, t_eq, 0.0], dtype=jnp.float64).reshape((3, 1, 1, 1))
            px_eq_j, ok_eq_j = vox_lag_j(g80_j, r_eq_j)
            assert bool(ok_eq_j) is exp_ok
            assert abs(float(px_eq_j) - ref_px_j) <= 2.0**-45 * ref_px_j

    # Reuse already-compiled run_3lig (L=3, B=1, F=4, V=7, N=4) with ligand 2 unheld for all 4
    # strong binding_free_pool cases, lw=600, decoupled (80, 0), and mixed batch (0 extra compiles).
    h80_3, cl80_3, cb80_3 = masks(net80, 3)
    cnt23 = np.zeros((1, 4, 3))
    cnt23[:, :3, :2] = net80["counts"]
    pre23 = np.zeros((1, 4), dtype=bool)
    pre23[:, :3] = net80["present"]
    h23 = np.zeros((3, 4), dtype=bool)
    h23[:2, :3] = h80_3
    cl23 = np.zeros((3, 3, 4))
    cl23[:2, :2, :3] = cl80_3
    cb23 = np.zeros((3, 1, 4))
    cb23[:2, :, :3] = cb80_3
    v23 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] * 3 + [[1.0, 0.0, 0.0]])
    j23_s = [jnp.asarray(a) for a in (cnt23, pre23, h23, cl23, cb23, v23)]

    for tl_2, tb_2, lw_2, exp_ok_2 in (
        (np.array([[0.5, math.nextafter(0.5, 0.0), math.nextafter(0.5, 1.0)], [0.5, 0.5, 0.5]]),
         np.ones((1, 3)), (80.0, 80.0), [True, True, True]),
        (np.array([[0.25, 2.0, 0.5], [0.75, 2.0, 0.5]]),
         np.array([[1.0, 1.0, -1.0]]), (79.0, 80.0), [True, True, False]),
        (np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
         np.ones((1, 3)), (600.0, 600.0), [True, True, True]),
        (np.array([[1.0, 0.5, 0.5], [0.5, 0.5, 0.5]]),
         np.ones((1, 3)), (80.0, 0.0), [True, True, True]),
    ):
        lb_2 = np.array([[0.0, lw_2[0], lw_2[1]]])
        u2_h, ok2_h = kernel.free_ligands(
            tl_2, tb_2, lb_2, net80["counts"], net80["present"], h80_3, cl80_3, cb80_3,
            vertices=net80["margin_vertices"], xp=np,
        )
        tl23 = np.ones((3, 4))
        tl23[:2, :3] = tl_2
        tb23 = np.zeros((1, 4))
        tb23[:, :3] = tb_2
        lb23 = np.zeros((1, 4))
        lb23[:, :3] = lb_2
        _, u2_j, ok2_j = run_3lig(jnp.asarray(tl23), jnp.asarray(tb23), jnp.asarray(lb23), *j23_s)
        assert ok2_h.tolist() == exp_ok_2 and np.asarray(ok2_j)[:3].tolist() == exp_ok_2
        for col_i, good_i in enumerate(exp_ok_2):
            if good_i:
                assert np.allclose(
                    np.asarray(u2_j)[:2, col_i], u2_h[:, col_i], rtol=0, atol=1e-13
                )

    j2_c, j2_p = jnp.asarray(net80["counts"]), jnp.asarray(net80["present"])
    h80_1n, cl80_1n, cb80_1n = masks(net80, 1)
    h80_1j, cl80_1j, cb80_1j = (jnp.asarray(a) for a in (h80_1n, cl80_1n, cb80_1n))

    def _f2_ad(tl_v, tb_v, lb_v):
        return kernel.free_ligands(
            tl_v[:, None], tb_v[:, None], lb_v, j2_c, j2_p, h80_1j, cl80_1j, cb80_1j, xp=jnp
        )[0][:, 0]

    ad2_rev = jax.jit(jax.jacrev(_f2_ad, argnums=0))
    ad2_jvp = jax.jit(
        lambda tl_v, tv, lb_v: jax.jvp(
            lambda x: _f2_ad(x, jnp.array([1.0]), lb_v), (tl_v,), (tv,)
        )[1]
    )
    for lw_ad in ((0.0, 0.0), (12.0, 12.0), (80.0, 80.0)):
        lb_ad_np = np.array([[0.0, lw_ad[0], lw_ad[1]]])
        ar_np = np.asarray(ad2_rev(jnp.array([0.5, 0.5]), jnp.array([1.0]), jnp.asarray(lb_ad_np)))
        u_ad, ok_ad = kernel.free_ligands(
            np.array([[0.5], [0.5]]), np.ones((1, 1)), lb_ad_np, net80["counts"], net80["present"],
            h80_1n, cl80_1n, cb80_1n, xp=np,
        )
        assert ok_ad.all()
        _, forms_ad = kernel.speciation(
            u_ad, np.ones((1, 1)), lb_ad_np, net80["counts"], net80["present"], xp=np
        )
        sens_ad, _ = kernel.free_log_sensitivity_block(
            u_ad, forms_ad[:, 0], lb_ad_np, net80["counts"], net80["present"], h80_1n,
            np.ones((1, 1), dtype=bool), np.array([1.0]), np.arange(3), 3, xp=np,
        )
        assert np.all(np.isfinite(ar_np))
        assert np.allclose(ar_np, sens_ad[:2, :2, 0], rtol=1e-12, atol=0.0)
        assert abs(float(ar_np[0, 1] - ar_np[1, 0])) <= 1e-12 * max(abs(float(ar_np[0, 1])), 1.0)
    # Round-2 audit B1: tied-maximum JVP in _log_probs_basic and free_ligands along [1, -1].
    t_mask = jnp.ones((1, 3), dtype=bool)
    a_tie = jnp.array([[0.0, 5.0, 5.0]])
    _, p_tie, _ = kernel._log_probs_basic(a_tie, t_mask, xp=jnp)
    jp_tie = np.asarray(jax.jacfwd(lambda x: kernel._log_probs_basic(x, t_mask, xp=jnp)[1])(a_tie))
    jl_tie = np.asarray(jax.grad(lambda x: kernel._log_probs_basic(x, t_mask, xp=jnp)[2][0])(a_tie))
    assert np.allclose(jp_tie.sum(axis=(0, 1)), 0.0, atol=1e-15)
    assert np.allclose(jl_tie, np.asarray(p_tie), rtol=0, atol=1e-15)
    jvp_80 = np.asarray(
        ad2_jvp(jnp.array([0.5, 0.5]), jnp.array([1.0, -1.0]), jnp.array([[0.0, 80.0, 80.0]]))
    )
    assert np.allclose(jvp_80, np.array([2.0, -2.0]), rtol=1e-12, atol=0.0)

    # NB1 + D602: optimization_barriers stay outside all loops; Veltkamp stays outside Newton loops.
    def barrier_counts(jaxpr, in_loop=False, in_newton=False):
        in_l, out_l, velt_l = 0, 0, 0
        for eqn in jaxpr.eqns:
            prim = eqn.primitive.name
            if prim == "optimization_barrier":
                if in_loop:
                    in_l += 1
                else:
                    out_l += 1
            elif in_newton and prim == "mul":
                for iv in eqn.invars:
                    if hasattr(iv, "val") and float(iv.val) == kernel._VELTKAMP_SPLIT:
                        velt_l += 1
            is_loop = prim in ("scan", "while")
            is_newt = is_loop and eqn.params.get("length", 99) > 2
            for val in eqn.params.values():
                subs = (
                    [val.jaxpr] if hasattr(val, "jaxpr")
                    else [item.jaxpr for item in val if hasattr(item, "jaxpr")]
                    if isinstance(val, (tuple, list)) else []
                )
                for sub in subs:
                    a, b, c = barrier_counts(sub, in_loop or is_loop, in_newton or is_newt)
                    in_l += a
                    out_l += b
                    velt_l += c
        return in_l, out_l, velt_l

    j_s6_v = jnp.asarray(net["margin_vertices"])
    for fn_trace, x_in, b_in in (
        (lambda a, b: kernel.free_ligands(a, b, *arrays, vertices=j_s6_v, xp=jnp),
         jnp.asarray(tl), jnp.asarray(tb)),
        (lambda a, b: kernel.free_ligands(a, b, *j3_args, vertices=j3_v, xp=jnp),
         jnp.asarray(tl3), jnp.asarray(tb3)),
    ):
        in_loop, out_loop, velt_loop = barrier_counts(jax.make_jaxpr(fn_trace)(x_in, b_in).jaxpr)
        assert in_loop == 0 and velt_loop == 0 and out_loop > 0


# ------------------------------------------------------------------ Phase A0 buffered_volume_gauge


def _decimal_monoprotic_feq_pJ(n_u, n_h, n_b, k_mM, vol, temp_K, *, n_imp=0.0):
    """Independent 80-digit Decimal equilibrium free energy F_eq(n, V) in pJ (monoprotic)."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 80
        d_f = lambda x: Decimal.from_float(float(x))  # noqa: E731
        d_rt = Decimal("1e-3") * d_f(R) * d_f(temp_K)
        d_v = d_f(vol)
        d_th = d_f(n_h) / d_v
        d_tb = [d_f(b) / d_v for b in n_b]
        d_k = [d_f(k) for k in k_mM]

        # Fast 80-digit Decimal Newton after 12 bisection steps for h + sum B_b h / (h + K_b) = T_H
        lo = Decimal("0")
        hi = d_th
        for _ in range(12):
            mid = (lo + hi) / 2
            val = mid + sum(b * mid / (mid + k) for b, k in zip(d_tb, d_k, strict=True))
            if val < d_th:
                lo = mid
            else:
                hi = mid
        h = (lo + hi) / 2
        for _ in range(25):
            f_val = h + sum(b * h / (h + k) for b, k in zip(d_tb, d_k, strict=True)) - d_th
            if abs(f_val) <= Decimal("1e-70") * (d_th + Decimal("1e-70")):
                break
            df = Decimal("1") + sum(
                b * k / ((h + k) * (h + k)) for b, k in zip(d_tb, d_k, strict=True)
            )
            h_next = h - f_val / df
            if h_next <= lo or h_next >= hi:
                h_next = (lo + hi) / 2
            if f_val < 0:
                lo = h
            else:
                hi = h
            h = h_next
        u = h.ln()

        feq = Decimal("0")
        for nu in n_u:
            dn = d_f(nu)
            if dn > 0:
                feq += dn * ((dn / d_v).ln() - Decimal("1"))
        d_imp = d_f(n_imp)
        if d_imp > 0:
            feq += d_imp * ((d_imp / d_v).ln() - Decimal("1"))
        feq += d_f(n_h) * u - d_v * h
        for nb_i, k_i in zip(n_b, d_k, strict=True):
            d_nb = d_f(nb_i)
            if d_nb > 0:
                p_b = Decimal("1") + h / k_i
                feq += d_nb * ((d_nb / d_v).ln() - Decimal("1") - p_b.ln())
        return d_rt * feq, float(h)


def _decimal_general_feq_pJ(n_u, n_l, n_b, log_beta, counts, present, vol, temp_K, u_seed=None):
    """Independent 80-digit Decimal equilibrium free energy F_eq(n, V) in pJ for
    cells.binding.rapid_binding@1."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 80
        d_f = lambda x: Decimal.from_float(float(x))  # noqa: E731
        d_rt = Decimal("1e-3") * d_f(R) * d_f(temp_K)
        d_v = d_f(vol)
        l_cnt = len(n_l)
        b_cnt, f_cnt = present.shape
        d_tl = [d_f(x) / d_v for x in n_l]
        d_tb = [d_f(x) / d_v for x in n_b]
        d_lb = [[d_f(log_beta[b, f]) for f in range(f_cnt)] for b in range(b_cnt)]
        d_cnt = [
            [[d_f(counts[b, f, lig]) for lig in range(l_cnt)] for f in range(f_cnt)]
            for b in range(b_cnt)
        ]

        if u_seed is None:
            held, cl, cb = kernel.connected_sets(np.ones((b_cnt, 1), dtype=bool), counts)
            u_f64, ok = kernel.free_ligands(
                np.asarray(n_l, dtype=float)[:, None] / vol,
                np.asarray(n_b, dtype=float)[:, None] / vol,
                log_beta,
                counts,
                present,
                held,
                cl,
                cb,
                xp=np,
            )
            assert bool(ok[0])
            u = [d_f(u_f64[lig, 0]) for lig in range(l_cnt)]
        else:
            u = [d_f(u_seed[lig]) for lig in range(l_cnt)]

        # Precompute present forms and nonzero ligand stoichiometries per binder.
        nz_forms = [
            [
                (
                    f,
                    d_lb[b][f],
                    [(lig, d_cnt[b][f][lig]) for lig in range(l_cnt) if d_cnt[b][f][lig] != 0],
                )
                for f in range(f_cnt)
                if present[b, f]
            ]
            for b in range(b_cnt)
        ]

        def eval_res_jac(u_vec):
            x = [ui.exp() for ui in u_vec]
            g = [x[lig] - d_tl[lig] for lig in range(l_cnt)]
            jac = [[Decimal("0") for _ in range(l_cnt)] for _ in range(l_cnt)]
            for lig in range(l_cnt):
                jac[lig][lig] += x[lig]
            log_p = []
            for b in range(b_cnt):
                a = []
                for f, lb_bf, nz in nz_forms[b]:
                    s = lb_bf
                    for lig, c in nz:
                        s += c * u_vec[lig]
                    a.append((f, s, nz))
                m = max(s for _, s, _ in a)
                w = [(f, (s - m).exp(), nz) for f, s, nz in a]
                z = sum(v for _, v, _ in w)
                log_p.append(m + z.ln())
                inv_z = Decimal("1") / z
                mean = [Decimal("0")] * l_cnt
                sec = [[Decimal("0")] * l_cnt for _ in range(l_cnt)]
                for _, v, nz in w:
                    pf = v * inv_z
                    for l1, c1 in nz:
                        pc1 = pf * c1
                        mean[l1] += pc1
                        for l2, c2 in nz:
                            if l2 >= l1:
                                sec[l1][l2] += pc1 * c2
                tb_b = d_tb[b]
                for l1 in range(l_cnt):
                    g[l1] += tb_b * mean[l1]
                    for l2 in range(l1, l_cnt):
                        cov_val = tb_b * (sec[l1][l2] - mean[l1] * mean[l2])
                        jac[l1][l2] += cov_val
                        if l2 != l1:
                            jac[l2][l1] += cov_val
            return x, g, jac, log_p

        def solve_small(mat, rhs):
            n = len(rhs)
            aug = [mat[r][:] + [rhs[r]] for r in range(n)]
            for c in range(n):
                piv = max(range(c, n), key=lambda r: abs(aug[r][c]))
                aug[c], aug[piv] = aug[piv], aug[c]
                for r in range(c + 1, n):
                    fac = aug[r][c] / aug[c][c]
                    for k in range(c, n + 1):
                        aug[r][k] -= fac * aug[c][k]
            sol = [Decimal("0")] * n
            for r in range(n - 1, -1, -1):
                rhs_r = aug[r][n] - sum(aug[r][k] * sol[k] for k in range(r + 1, n))
                sol[r] = rhs_r / aug[r][r]
            return sol

        scale_tl = max(Decimal("1"), max(abs(t) for t in d_tl))
        for _ in range(30):
            x, g, jac, log_p = eval_res_jac(u)
            if max(abs(gi) for gi in g) <= Decimal("1e-45") * scale_tl:
                break
            step = solve_small(jac, [-gi for gi in g])
            u = [u[lig] + step[lig] for lig in range(l_cnt)]

        x, g, _, log_p = eval_res_jac(u)
        assert max(abs(gi) for gi in g) <= Decimal("1e-40") * scale_tl
        feq = Decimal("0")
        for nu in n_u:
            dn = d_f(nu)
            if dn > 0:
                feq += dn * ((dn / d_v).ln() - Decimal("1"))
        for lig in range(l_cnt):
            feq += d_f(n_l[lig]) * u[lig] - d_v * x[lig]
        for b in range(b_cnt):
            d_nb = d_f(n_b[b])
            if d_nb > 0:
                feq += d_nb * ((d_nb / d_v).ln() - Decimal("1") - log_p[b])
        return d_rt * feq, [float(xi) for xi in x]


def test_buffered_volume_gauge_matches_quadrature_and_80_digit_decimal():
    """FR-65/FR-73 Phase A0: buffered_volume_change_pJ and buffered_osmotic_pressure_Pa match
    both independent scipy.integrate.quad (rtol=1e-13) and 80-digit Decimal equilibrium free
    energy to relative error < 1e-12 across sigma in {0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0} for
    cells.kind.rapid_proton_buffer@1 (1 & 2 buffers) and cells.binding.rapid_binding@1
    (multi-ligand + multi-binder)."""
    from scipy.integrate import quad
    from scipy.optimize import brentq

    from cells.numerics import buffered_volume_gauge as bvg

    sigmas = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
    temp_K = 310.0
    v0 = 1.2
    rt_pJ = 1e-3 * R * temp_K

    # --- Case 1 & 2: cells.kind.rapid_proton_buffer@1 with 1 & 2 buffers (+ unheld + impermeant)
    monoprotic_cases = [
        ("rpb_1buf", [12.0, 8.0], 4.5, [10.0], [1e-4], 2.5),
        ("rpb_2buf", [15.0], 9.0, [8.0, 12.0], [1e-4, 5e-3], 0.0),
    ]
    for label, n_u, n_h, n_b, k_mM, n_imp in monoprotic_cases:
        u_idx = list(range(len(n_u)))
        h_idx = [len(n_u)]
        b_idx = list(range(len(n_u) + 1, len(n_u) + 1 + len(n_b)))
        bp = bvg.monoprotic_params(h_idx, b_idx, u_idx, k_mM)
        n_vec = np.asarray([*n_u, n_h, *n_b], dtype=float)[:, None]
        n_col = np.repeat(n_vec, len(sigmas), axis=1)
        v0_arr = np.full(len(sigmas), v0)
        v1_arr = v0_arr * np.asarray(sigmas)
        imp_arr = np.full(len(sigmas), n_imp) if n_imp > 0 else None

        psi, mag, ok = bvg.buffered_volume_change_pJ(
            n_col, v0_arr, v1_arr, temp_K, bp, n_imp_m=imp_arr, xp=np
        )
        assert ok.all() and np.all(mag >= 0.0)
        pi_all, ok_pi_all = bvg.buffered_osmotic_pressure_Pa(
            n_col, v1_arr, temp_K, bp, n_imp_m=imp_arr, xp=np
        )
        assert ok_pi_all.all()

        f0_dec, _ = _decimal_monoprotic_feq_pJ(n_u, n_h, n_b, k_mM, v0, temp_K, n_imp=n_imp)

        def indep_integrand(v_val, n_u=n_u, n_h=n_h, n_b=n_b, k_mM=k_mM, n_imp=n_imp):
            th = n_h / v_val
            tb = [b / v_val for b in n_b]
            h = brentq(
                lambda x: x + sum(b * x / (x + k) for b, k in zip(tb, k_mM, strict=True)) - th,
                0.0,
                th,
                xtol=1e-16,
                rtol=4 * EPS,
            )
            c_tot = (sum(n_u) + sum(n_b) + n_imp) / v_val + h
            return -rt_pJ * c_tot

        for idx, sig in enumerate(sigmas):
            if sig == 1.0:
                assert psi[idx] == 0.0 and mag[idx] == 0.0
                continue
            f1_dec, h1_dec = _decimal_monoprotic_feq_pJ(
                n_u, n_h, n_b, k_mM, v0 * sig, temp_K, n_imp=n_imp
            )
            psi_dec = float(f1_dec - f0_dec)
            psi_quad, _ = quad(indep_integrand, v0, v0 * sig, epsabs=0.0, epsrel=1e-13, limit=200)
            assert abs(psi[idx] - psi_dec) / abs(psi_dec) < 1e-12, (label, sig, psi[idx], psi_dec)
            rel_q = abs(psi[idx] - psi_quad) / abs(psi_quad)
            assert rel_q < 1e-12, (label, sig, psi[idx], psi_quad)

            # Verify exact envelope-theorem osmotic pressure Pi_buf at V1 = sigma * V0
            pi_ref = R * temp_K * ((sum(n_u) + sum(n_b) + n_imp) / (v0 * sig) + h1_dec)
            assert abs(float(pi_all[idx]) - pi_ref) / pi_ref < 1e-13

        # Tiny-step cancellation-freedom check (sigma = 1 +/- 1e-12) against 80-digit Decimal
        for eps_sig in (1e-12, -1e-12):
            v1_tiny = v0 * (1.0 + eps_sig)
            psi_tiny, _, ok_tiny = bvg.buffered_volume_change_pJ(
                n_vec, v0, v1_tiny, temp_K, bp, n_imp_m=(n_imp if n_imp > 0 else None), xp=np
            )
            assert bool(ok_tiny[0])
            f1_t, _ = _decimal_monoprotic_feq_pJ(n_u, n_h, n_b, k_mM, v1_tiny, temp_K, n_imp=n_imp)
            ref_t = float(f1_t - f0_dec)
            assert abs(float(psi_tiny[0]) - ref_t) / abs(ref_t) < 1e-11, (label, eps_sig)

    # --- Case 3: cells.binding.rapid_binding@1 multi-ligand (H, Mg, Ca) + multi-binder (S6)
    ligands, binders, v_ref, net = system("S6")
    st0 = INPUTS["manufactured_states"]["S6"][0]
    n_u_g = [6.0]
    n_l_g = [float(st0["totals"]["ligands_fmol"][s]) for s in ligands]
    n_b_g = [float(st0["totals"]["binders_fmol"][b]) for b in binders]
    u_idx_g = [0]
    l_idx_g = list(range(1, 1 + len(ligands)))
    b_idx_g = list(range(1 + len(ligands), 1 + len(ligands) + len(binders)))
    bp_g = bvg.general_params(
        lig_idx=l_idx_g,
        bind_idx=b_idx_g,
        unheld_idx=u_idx_g,
        log_beta=net["log_beta"],
        counts=net["counts"],
        present=net["present"],
        margin_vertices=net["margin_vertices"],
    )
    n_vec_g = np.asarray([*n_u_g, *n_l_g, *n_b_g], dtype=float)[:, None]
    n_col_g = np.repeat(n_vec_g, len(sigmas), axis=1)
    v0_g = np.full(len(sigmas), v_ref)
    v1_g = v0_g * np.asarray(sigmas)
    psi_g, mag_g, ok_g = bvg.buffered_volume_change_pJ(n_col_g, v0_g, v1_g, T_K, bp_g, xp=np)
    assert ok_g.all() and np.all(mag_g >= 0.0)
    pi_g_all, ok_pg_all = bvg.buffered_osmotic_pressure_Pa(n_col_g, v1_g, T_K, bp_g, xp=np)
    assert ok_pg_all.all()

    f0_g, _ = _decimal_general_feq_pJ(
        n_u_g, n_l_g, n_b_g, net["log_beta"], net["counts"], net["present"], v_ref, T_K
    )

    # Independent damped Newton solver in float64 (adaptive early stop, independent of engine)
    lb_g, cnt_g, pres_g = net["log_beta"], net["counts"], net["present"]
    n_l_arr, n_b_arr = np.asarray(n_l_g, dtype=float), np.asarray(n_b_g, dtype=float)
    u_cache = [np.log(np.maximum(n_l_arr / v_ref, 1e-12))]

    def indep_general_integrand(v_val):
        tl = n_l_arr / v_val
        tb = n_b_arr / v_val
        u_v = u_cache[0].copy()
        for _ in range(30):
            x = np.exp(u_v)
            a = np.where(pres_g, lb_g + cnt_g @ u_v, -np.inf)
            top = np.max(a, axis=1, keepdims=True)
            w = np.where(pres_g, np.exp(a - top), 0.0)
            p = w / np.sum(w, axis=1, keepdims=True)
            mean = (p[:, :, None] * cnt_g).sum(axis=1)
            g = x + tb @ mean - tl
            if np.max(np.abs(g)) <= 1e-15 * max(1.0, float(np.max(np.abs(tl)))):
                break
            pw = p[:, :, None, None] * cnt_g[:, :, :, None] * cnt_g[:, :, None, :]
            cov = pw.sum(axis=1) - mean[:, :, None] * mean[:, None, :]
            jac = np.diag(x) + (tb[:, None, None] * cov).sum(axis=0)
            step = np.linalg.solve(jac, -g)
            alpha = 1.0
            norm0 = float(np.dot(g, g))
            for _ in range(12):
                u_try = u_v + alpha * step
                x_t = np.exp(u_try)
                a_t = np.where(pres_g, lb_g + cnt_g @ u_try, -np.inf)
                w_t = np.where(pres_g, np.exp(a_t - np.max(a_t, axis=1, keepdims=True)), 0.0)
                p_t = w_t / np.sum(w_t, axis=1, keepdims=True)
                g_t = x_t + tb @ (p_t[:, :, None] * cnt_g).sum(axis=1) - tl
                if float(np.dot(g_t, g_t)) < norm0:
                    u_v = u_try
                    break
                alpha *= 0.5
            else:
                u_v = u_v + alpha * step
        u_cache[0] = u_v
        x_v = np.exp(u_v)
        c_tot = (sum(n_u_g) + sum(n_b_g)) / v_val + float(np.sum(x_v))
        return -1e-3 * R * T_K * c_tot

    for idx, sig in enumerate(sigmas):
        if sig == 1.0:
            assert psi_g[idx] == 0.0 and mag_g[idx] == 0.0
            continue
        if sig in (0.1, 10.0):
            # Exact substitution V = v_ref * exp(s), dV = V ds eliminates 1/V stiffness.
            ref_quad, _ = quad(
                lambda s: (v_ref * math.exp(s)) * indep_general_integrand(v_ref * math.exp(s)),
                0.0,
                math.log(sig),
                epsabs=0.0,
                epsrel=1e-13,
                limit=200,
            )
            assert abs(psi_g[idx] - ref_quad) / abs(ref_quad) < 1e-12, (
                "S6",
                sig,
                psi_g[idx],
                ref_quad,
            )
        indep_general_integrand(v_ref * sig)  # Warm seed for 80-digit Decimal Newton
        f1_g, x1_g = _decimal_general_feq_pJ(
            n_u_g,
            n_l_g,
            n_b_g,
            net["log_beta"],
            net["counts"],
            net["present"],
            v_ref * sig,
            T_K,
            u_seed=u_cache[0],
        )
        ref_dec = float(f1_g - f0_g)
        assert abs(psi_g[idx] - ref_dec) / abs(ref_dec) < 1e-12, ("S6", sig, psi_g[idx], ref_dec)

        pi_ref_g = R * T_K * ((sum(n_u_g) + sum(n_b_g)) / (v_ref * sig) + sum(x1_g))
        assert abs(float(pi_g_all[idx]) - pi_ref_g) / pi_ref_g < 1e-12

    # Telescoping / path-independence:
    # Psi(V0 -> 0.4 V0) + Psi(0.4 V0 -> 3.5 V0) == Psi(V0 -> 3.5 V0)
    v_mid, v_hi = 0.4 * v_ref, 3.5 * v_ref
    p_tel, _, ok_tel = bvg.buffered_volume_change_pJ(
        np.repeat(n_vec_g, 3, axis=1),
        np.array([v_ref, v_mid, v_ref]),
        np.array([v_mid, v_hi, v_hi]),
        T_K,
        bp_g,
        xp=np,
    )
    assert ok_tel.all()
    assert abs((float(p_tel[0]) + float(p_tel[1])) - float(p_tel[2])) / abs(float(p_tel[2])) < 1e-14


def test_buffered_volume_gauge_planted_double_counted_osmolarity_fails():
    """Planted failure (docs/GROWTH_DIVISION_MOVING_FIELD_DESIGN.md §4.3 plant 1): using total
    proton concentration H_tot instead of free proton concentration x_H in osmotic pressure
    double-counts bound HB complexes and fails against buffered_volume_change_pJ and exact
    80-digit Decimal free energy decisively."""
    from scipy.integrate import quad

    from cells.numerics import buffered_volume_gauge as bvg

    temp_K, v0, v1 = 310.0, 1.0, 2.0
    n_u, n_h, n_b, k_mM = [5.0], 10.0, [20.0], [1e-4]
    bp = bvg.monoprotic_params([1], [2], [0], k_mM)
    n_vec = np.asarray([n_u[0], n_h, n_b[0]], dtype=float)[:, None]

    psi_exact, _, ok = bvg.buffered_volume_change_pJ(n_vec, v0, v1, temp_K, bp, xp=np)
    assert bool(ok[0])
    f0, _ = _decimal_monoprotic_feq_pJ(n_u, n_h, n_b, k_mM, v0, temp_K)
    f1, _ = _decimal_monoprotic_feq_pJ(n_u, n_h, n_b, k_mM, v1, temp_K)
    psi_dec = float(f1 - f0)
    assert abs(float(psi_exact[0]) - psi_dec) / abs(psi_dec) < 1e-13

    # Planted: double-counted osmolarity sums H_tot + B + C_u instead of x_H + B + C_u
    def pi_planted(v):
        return R * temp_K * (n_u[0] + n_h + n_b[0]) / v

    psi_planted, _ = quad(lambda v: -1e-3 * pi_planted(v), v0, v1, epsabs=0.0, epsrel=1e-13)
    rel_err_planted = abs(psi_planted - psi_dec) / abs(psi_dec)
    assert rel_err_planted > 0.35, rel_err_planted


def test_buffered_volume_gauge_jax_parity_masking_and_invalid_inputs():
    """FR-65/FR-73 Phase A0: JAX/NumPy parity, exact jax.grad w.r.t. v1 across sigma in
    {0.5, 1.0, 2.0} (unbuffered, monoprotic, and general with absent form), empty bind_idx
    ligand folding, index validation, dormant masking, and warning-free invalid/v1==v0 checks."""
    import warnings

    import jax
    import jax.numpy as jnp

    from cells.numerics import buffered_volume_gauge as bvg

    jax.config.update("jax_enable_x64", True)

    # 1. Constructor index validation (negative / duplicate / overlapping refused)
    with pytest.raises(ValueError, match="non-negative"):
        bvg.monoprotic_params([-1], [1], [0], [1e-4])
    with pytest.raises(ValueError, match="disjoint"):
        bvg.monoprotic_params([1], [2], [0, 1], [1e-4])
    with pytest.raises(ValueError, match="disjoint"):
        bvg.general_params(
            [0], [0], [], np.zeros((1, 1)), np.zeros((1, 1, 1)), np.ones((1, 1), dtype=bool)
        )

    # 2. Empty bind_idx with non-empty lig_idx folds ligands cleanly into ideal solutes
    n_two = np.array([[10.0], [5.0]], dtype=float)
    bp_u = bvg.unbuffered_params(2)
    bp_m0 = bvg.monoprotic_params([1], [], [0], [])
    bp_g0 = bvg.general_params(
        [1], [], [0], np.zeros((0, 0)), np.zeros((0, 0, 1)), np.zeros((0, 0), dtype=bool)
    )
    psi_u, _, ok_u = bvg.buffered_volume_change_pJ(n_two, 1.0, 2.0, 310.0, bp_u, xp=np)
    pi_u, ok_piu = bvg.buffered_osmotic_pressure_Pa(n_two, 2.0, 310.0, bp_u, xp=np)
    assert bool(ok_u[0]) and bool(ok_piu[0])
    for bp_empty in (bp_m0, bp_g0):
        psi_e, _, ok_e = bvg.buffered_volume_change_pJ(n_two, 1.0, 2.0, 310.0, bp_empty, xp=np)
        pi_e, ok_pie = bvg.buffered_osmotic_pressure_Pa(n_two, 2.0, 310.0, bp_empty, xp=np)
        assert bool(ok_e[0]) and bool(ok_pie[0])
        np.testing.assert_allclose(psi_e, psi_u, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(pi_e, pi_u, rtol=1e-15, atol=0.0)

    # 3. Unbuffered + monoprotic JAX primal & exact jax.grad at sigma in {0.5, 1.0, 2.0} + dormant
    bp_m = bvg.monoprotic_params([1], [2], [0], [1e-4])
    n_m = np.array(
        [
            [10.0, 10.0, 10.0, 10.0, 0.0],
            [5.0, 5.0, 5.0, 5.0, 0.0],
            [12.0, 12.0, 12.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    v0_m = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    v1_m = np.array([0.5, 1.0, 2.0, 2.0, 0.0])
    act_m = np.array([True, True, True, True, False])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        psi_np, mag_np, ok_np = bvg.buffered_volume_change_pJ(
            n_m, v0_m, v1_m, 310.0, bp_m, active_mask=act_m, xp=np
        )
        pi_np, ok_pi_np = bvg.buffered_osmotic_pressure_Pa(
            n_m, v1_m, 310.0, bp_m, active_mask=act_m, xp=np
        )

    assert ok_np.all() and ok_pi_np.all()
    assert psi_np[1] == 0.0 and math.copysign(1.0, psi_np[1]) > 0.0
    assert psi_np[4] == 0.0 and mag_np[4] == 0.0 and pi_np[4] == 0.0
    ideal_ref = -1e-3 * R * 310.0 * (10.0 + 5.0) * math.log(2.0)
    assert abs(psi_np[3] - ideal_ref) / abs(ideal_ref) < 1e-14

    n_ub = np.array([[10.0, 10.0, 10.0, 0.0], [5.0, 5.0, 5.0, 0.0]], dtype=float)
    v0_ub = np.array([1.0, 1.0, 1.0, 0.0])
    v1_ub = np.array([0.5, 1.0, 2.0, 0.0])
    act_ub = np.array([True, True, True, False])
    pi_ub_np, ok_pub = bvg.buffered_osmotic_pressure_Pa(
        n_ub, v1_ub, 310.0, bp_u, active_mask=act_ub, xp=np
    )
    assert ok_pub.all()

    # 4. General cells.binding.rapid_binding@1 (2 competing ligands, absent form slot)
    # JAX primal & exact jax.grad at sigma in {0.5, 1.0, 2.0} + dormant masking
    lb_g = np.array([[0.0, 8.0, 2.5, 0.0]], dtype=float)
    cnt_g = np.array(
        [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]],
        dtype=float,
    )
    pres_g = np.array([[True, True, True, False]], dtype=bool)
    bp_g = bvg.general_params([1, 2], [3], [0], lb_g, cnt_g, pres_g)
    n_g0 = np.array([4.0, 6.0, 3.0, 5.0], dtype=float)
    n_g = np.column_stack([n_g0, n_g0, n_g0, np.zeros_like(n_g0)])
    v0_g = np.array([1.0, 1.0, 1.0, 0.0])
    v1_g = np.array([0.5, 1.0, 2.0, 0.0])
    act_g = np.array([True, True, True, False])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        psi_gnp, _, ok_gnp = bvg.buffered_volume_change_pJ(
            n_g, v0_g, v1_g, T_K, bp_g, active_mask=act_g, xp=np
        )
        pi_gnp, ok_pgnp = bvg.buffered_osmotic_pressure_Pa(
            n_g, v1_g, T_K, bp_g, active_mask=act_g, xp=np
        )
    assert ok_gnp.all() and ok_pgnp.all()
    assert psi_gnp[1] == 0.0 and math.copysign(1.0, psi_gnp[1]) > 0.0
    assert psi_gnp[3] == 0.0 and pi_gnp[3] == 0.0

    # Separate small @jax.jit functions avoid superlinear LLVM compile cost on 1 CPU core.
    @jax.jit
    def run_unbuf_grad(nu, v0u, v1u, au):
        return jax.grad(
            lambda v: jnp.sum(
                bvg.buffered_volume_change_pJ(nu, v0u, v, 310.0, bp_u, active_mask=au, xp=jnp)[0]
            )
        )(v1u)

    @jax.jit
    def run_mono_jax(nm, v0m, v1m, am):
        def mono_sum(v):
            p_val, m_val, ok_val = bvg.buffered_volume_change_pJ(
                nm, v0m, v, 310.0, bp_m, active_mask=am, xp=jnp
            )
            return jnp.sum(p_val), (p_val, m_val, ok_val)

        (_, (p_m, m_m, ok_m)), gm = jax.value_and_grad(mono_sum, has_aux=True)(v1m)
        return p_m, m_m, ok_m, gm

    @jax.jit
    def run_general_jax(ng, v0g, v1g, ag):
        def gen_sum(v):
            p_val, _, ok_val = bvg.buffered_volume_change_pJ(
                ng, v0g, v, T_K, bp_g, active_mask=ag, xp=jnp
            )
            return jnp.sum(p_val), (p_val, ok_val)

        (_, (p_g, ok_g)), gg = jax.value_and_grad(gen_sum, has_aux=True)(v1g)
        return p_g, ok_g, gg

    gu_j = run_unbuf_grad(
        jnp.asarray(n_ub), jnp.asarray(v0_ub), jnp.asarray(v1_ub), jnp.asarray(act_ub)
    )
    psi_j, mag_j, ok_j, gm_j = run_mono_jax(
        jnp.asarray(n_m), jnp.asarray(v0_m), jnp.asarray(v1_m), jnp.asarray(act_m)
    )
    psi_gj, ok_gj, g_gj = run_general_jax(
        jnp.asarray(n_g), jnp.asarray(v0_g), jnp.asarray(v1_g), jnp.asarray(act_g)
    )
    assert np.asarray(ok_j).all() and np.asarray(ok_gj).all()
    np.testing.assert_allclose(np.asarray(psi_j), psi_np, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(mag_j), mag_np, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(gu_j), -1e-3 * pi_ub_np, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(gm_j), -1e-3 * pi_np, rtol=1e-14, atol=0.0)
    assert float(np.asarray(gu_j)[3]) == 0.0 and float(np.asarray(gm_j)[4]) == 0.0
    np.testing.assert_allclose(np.asarray(psi_gj), psi_gnp, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_gj), -1e-3 * pi_gnp, rtol=1e-13, atol=0.0)
    assert float(np.asarray(g_gj)[3]) == 0.0

    # 5. Invalid active inputs (including v1 == v0 & infeasible general totals) fail closed
    # with zero RuntimeWarnings under warnings.simplefilter("error")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, ok_neg_v = bvg.buffered_volume_change_pJ(n_m[:, :1], 1.0, -0.5, 310.0, bp_m, xp=np)
        _, _, ok_neg_b = bvg.buffered_volume_change_pJ(
            np.array([[10.0], [5.0], [-1.0]]), 1.0, 2.0, 310.0, bp_m, xp=np
        )
        _, _, ok_zero_h = bvg.buffered_volume_change_pJ(
            np.array([[10.0], [0.0], [1.0]]), 1.0, 2.0, 310.0, bp_m, xp=np
        )
        _, _, ok_ovf_eq = bvg.buffered_volume_change_pJ(
            np.array([[10.0], [1e200], [1.0]]), 1e-200, 1e-200, 310.0, bp_m, xp=np
        )
        _, ok_pi_bad = bvg.buffered_osmotic_pressure_Pa(n_m[:, :1], 0.0, 310.0, bp_m, xp=np)
        n_g_bad = np.array([[4.0], [-5.0], [3.0], [5.0]], dtype=float)
        _, _, ok_g_eq = bvg.buffered_volume_change_pJ(n_g_bad, 1.0, 1.0, T_K, bp_g, xp=np)
        _, _, ok_g_neq = bvg.buffered_volume_change_pJ(n_g_bad, 1.0, 2.0, T_K, bp_g, xp=np)
        _, ok_g_pi = bvg.buffered_osmotic_pressure_Pa(n_g_bad, 1.0, T_K, bp_g, xp=np)
    assert not bool(ok_neg_v[0])
    assert not bool(ok_neg_b[0])
    assert not bool(ok_zero_h[0])
    assert not bool(ok_ovf_eq[0])
    assert not bool(ok_pi_bad[0])
    assert not bool(ok_g_eq[0])
    assert not bool(ok_g_neq[0])
    assert not bool(ok_g_pi[0])
