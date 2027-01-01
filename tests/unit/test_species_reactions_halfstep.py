"""Tier-1 tests of cells.operator.local_species_reactions@1's half-step (D152 version 1, milestone 2), host side.

The closed forms and identities the note states (docs/SHARED_INVENTORY_REACTIONS_DESIGN.md §3.1,
§3.3, §4.2, §4.4 and Appendix A), in NumPy:
* open linear kinetics 0 -> S -> 0 against turnover's closed form, third order in h;
* a closed passive S <-> P relaxing to its potentials' ratio, its heat -dG >= 0 at every step and
  its total heat G(start) - G(end);
* Michaelis-Menten depletion against K_M ln(S0/S) + (S0 - S) = V_max t, third order in h;
* on seeded random states of the enzyme network (every law and both factor kinds): W - H = dG to
  1e-12 of its terms (Decimal, from the states), dn = nu dxi, the moiety totals moved only by the
  sources and sinks, the standard term = sum_r dG°'_r dxi_r, H = -dG at passive-only nodes;
* the node's class from its multipliers, and the hybrid's branch by Appendix A's signs, with the
  share and the quadrature against their closed forms, on a constructed passive reversal and on
  probe 2e's crossing state;
* the stage condition on unidirectional fluxes (a passive route in reverse included) and its
  refusal; positivity from a 1e-15 mM trace under a fast sink, and the anchored stall; the
  divided-difference potential across its series boundary; the Hill factors; benign padding (every
  intermediate finite with NumPy raising on divide, invalid and overflow, and a planted zero
  padding raising); the host refusal report; the observed rates and affinities;
* the passive law's kernel itself (laws/reactions/mass_action.py), near equilibrium and at random
  states (planted: 1 - e^-x for -expm1(-x), the standard part's sign, and the flux's).
The independent references of record (Appendix A's NumPy dG tests per law, the dissipation integral)
are another agent's (§3.4); these tests check the closed forms the note states.
"""

import functools
import math
from decimal import Decimal, getcontext
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.laws.reactions.mass_action import reversible_flux, reversible_flux_entries
from cells.operators import species_reactions as sr
from cells.registry.models import get_model
from validation.tissue import species_reactions_fixtures as rfx

getcontext().prec = 50
R_SI = Decimal("6.02214076e23") * Decimal("1.380649e-23")  # N_A k_B, exact (SI 2019).
RT_PJ = Decimal("1e-3") * R_SI * Decimal("310")  # pJ/fmol at the fixtures' 310 K.
RT = float(RT_PJ)
CELL = {"cells": ["cell_0"]}


def dense_nu(p):
    """Reconstruct dense [rows, route] stoichiometry nu = beta - alpha from the sparse layout."""
    k, count = len(p.reaction_rows), len(p.reaction_route_node)
    nu = np.zeros((k, count))
    if count:
        np.add.at(
            nu,
            (np.asarray(p.reaction_entry_row), np.arange(count)[:, None]),
            np.asarray(p.reaction_entry_beta) - np.asarray(p.reaction_entry_alpha),
        )
    return nu


def bind(raw):
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    return spec, model, model.operators[0], state, p


def control(multiplier):
    return SimpleNamespace(reaction_multiplier=np.asarray(multiplier, dtype=float))


def step(op, state, p, multiplier, h):
    return op.half_step(state, h, control(multiplier), p, xp=np)


def row(spec, name):
    return list(spec.model.species_ids).index(name)


def amount(spec, state, p, name, node="cell_0"):
    s = row(spec, name)
    cells = [c.id for c in spec.model.cells]
    if node in cells:
        i = cells.index(node)
        return float(p.amount_reference[s, i] + state.amount_increment[s, i])
    i = [c.id for c in spec.model.extracellular].index(node)
    return float(
        p.extracellular_amount_reference[s, i] + state.extracellular_amount_increment[s, i]
    )


def set_amounts(spec, state, p, values):
    """state with the amounts {(species, node): fmol} set through the stored increments."""
    cell, outside = state.amount_increment.copy(), state.extracellular_amount_increment.copy()
    cells = [c.id for c in spec.model.cells]
    nodes = [c.id for c in spec.model.extracellular]
    for (name, node), value in values.items():
        s = row(spec, name)
        if node in cells:
            cell[s, cells.index(node)] = value - p.amount_reference[s, cells.index(node)]
        else:
            j = nodes.index(node)
            outside[s, j] = value - p.extracellular_amount_reference[s, j]
    return state._replace(amount_increment=cell, extracellular_amount_increment=outside)


def free_energy(spec, state, p, names, node, standard):
    """Appendix A's G at one node, Decimal: RT sum n (ln(n/V) - 1) + sum mu°' n."""
    cells = [c.id for c in spec.model.cells]
    volume = Decimal(
        float(p.volume[cells.index(node)])
        if node in cells
        else float(p.extracellular_volume[[c.id for c in spec.model.extracellular].index(node)])
    )
    total = Decimal(0)
    for name in names:
        n = Decimal(amount(spec, state, p, name, node))
        total += RT_PJ * n * ((n / volume).ln() - 1) + standard[name] * n
    return total


def standard_potentials(spec, op_index=0):
    """{species: mu°' (pJ/fmol, Decimal)} = RT (mu°/RT - ln c0) of the network's declaration."""
    declaration = spec.model.operators[op_index]
    c0 = Decimal(declaration.standard_concentration_mM)
    return {
        s.identity.id: RT_PJ * (Decimal(s.standard_mu_RT) - c0.ln()) for s in declaration.species
    }


# ------------------------------------------------------------------ closed forms


def passive_kernel_errors(kernel):
    """Where a kernel leaves J = k (prod a^alpha - e^dmu prod a^beta) and A/RT, the logarithm of the
    two terms' ratio (empty: it keeps both).

    Near equilibrium: A <-> B at activities 1 and 1 + e, where J is 1 - a_B, to 2e-15 of itself and
    of either sign. At random states of 2 A + B <-> C: to 1e-14 of the larger one-way rate, and A/RT
    to 2e-14, in decimals.
    """
    out = []
    e = np.array([1e-12, -1e-12, 3e-10, -3e-10, 1e-6, -1e-6, 1e-3, -1e-3])
    one, none = np.ones_like(e), np.zeros_like(e)
    near = np.stack((one, 1 + e))
    flux, affinity = kernel(near, np.stack((one, none)), np.stack((none, one)), none, one)
    exact = 1 - near[1]
    signs = np.array_equal(np.sign(flux), -np.sign(e)) and np.array_equal(
        np.sign(affinity), -np.sign(e)
    )
    if not signs or np.any(np.abs(flux - exact) > 2e-15 * np.abs(exact)):
        out.append("near equilibrium")
    rng = np.random.default_rng(7)
    activity, dmu = 10 ** rng.uniform(-6, 3, (3, 24)), rng.uniform(-8, 8, 24)
    k = 10 ** rng.uniform(-3, 2, 24)
    order = np.array([[2.0], [1.0], [0.0]]), np.array([[0.0], [0.0], [1.0]])
    flux, affinity = kernel(activity, *(np.tile(n, 24) for n in order), dmu, k)
    for j, a in enumerate(activity.T):
        a, b, c = (Decimal(float(x)) for x in a)
        forward, reverse = a**2 * b, Decimal(float(dmu[j])).exp() * c
        scale = Decimal(float(k[j])) * max(forward, reverse)
        missed = Decimal(float(flux[j])) - Decimal(float(k[j])) * (forward - reverse)
        if abs(missed) > Decimal("1e-14") * scale or abs(
            Decimal(float(affinity[j])) - (forward / reverse).ln()
        ) > Decimal("2e-14"):
            out.append("states")
            break
    return out


def test_the_passive_kernel_meets_its_closed_form_and_each_plant_misses_it():
    kernel = functools.partial(reversible_flux, xp=np)
    assert passive_kernel_errors(kernel) == []

    def subtracted(activity, reactants, products, delta_mu, scale):
        forward = np.sum(reactants * np.log(activity), axis=-2)
        reverse = np.sum(products * np.log(activity), axis=-2) + delta_mu
        x, largest = forward - reverse, np.exp(np.maximum(forward, reverse))
        return scale * largest * (1 - np.exp(-np.abs(x))) * np.sign(x), x

    # Planted: the small differences lost, the standard part's sign, and the net flux's.
    assert passive_kernel_errors(subtracted) == ["near equilibrium"]
    assert passive_kernel_errors(lambda a, r, p, d, k: kernel(a, r, p, -d, k)) == ["states"]
    unsigned = lambda *args: tuple(np.abs(v) for v in kernel(*args))  # noqa: E731
    assert passive_kernel_errors(unsigned) == ["near equilibrium", "states"]


def test_reversible_flux_entries_matches_dense_reversible_flux():
    """Sparse reversible_flux_entries agrees with dense reversible_flux on near-equilibrium and
    random 1-, 2-, and 3-species reactions, including padded zero-coefficient slots."""

    def sparse_wrapper(activity, reactants, products, delta_mu, scale):
        log_a = np.log(activity)  # [S, R]
        # Transpose to route-major [R, S] (already sorted in ascending species row order),
        # and append two padded zero-coefficient slots pointing at row 0 to check padding safety.
        pad_log = np.broadcast_to(log_a[0:1, :].T, (activity.shape[1], 2))
        pad_zero = np.zeros((activity.shape[1], 2))
        entry_log_a = np.concatenate((log_a.T, pad_log), axis=1)
        entry_alpha = np.concatenate((reactants.T, pad_zero), axis=1)
        entry_beta = np.concatenate((products.T, pad_zero), axis=1)
        return reversible_flux_entries(entry_log_a, entry_alpha, entry_beta, delta_mu, scale, xp=np)

    assert passive_kernel_errors(sparse_wrapper) == []
    rng = np.random.default_rng(43)
    for n_species, alpha_col, beta_col in (
        (2, [1.0, 0.0], [0.0, 1.0]),
        (3, [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        (6, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    ):
        routes = 32
        activity = 10 ** rng.uniform(-6, 3, (n_species, routes))
        dmu = rng.uniform(-8, 8, routes)
        scale = 10 ** rng.uniform(-3, 2, routes)
        alpha = np.tile(np.array(alpha_col)[:, None], (1, routes))
        beta = np.tile(np.array(beta_col)[:, None], (1, routes))
        dense_net, dense_aff = reversible_flux(activity, alpha, beta, dmu, scale, xp=np)
        sparse_net, sparse_aff = sparse_wrapper(activity, alpha, beta, dmu, scale)
        np.testing.assert_array_equal(sparse_net, dense_net)
        np.testing.assert_array_equal(sparse_aff, dense_aff)


def test_unbounded_product_driven_reaction_uses_dynamic_entry_width():
    """Driven mass_action and michaelis_menten do not cap product count: 8-product (M = 9,
    unrolled species_sum) and 19-product (M = 20 > UNROLLED_TERMS, scan fallback) reactions bind
    with dynamic entry width, stay finite under NumPy error traps, and close stoichiometry,
    moieties and energy exactly."""
    for n_products in (8, 19):
        m_width = n_products + 1
        products = tuple(f"P{i}" for i in range(1, n_products + 1))
        species = (
            [rfx.species("S", moieties={f"M{i}": 1 for i in range(1, n_products + 1)})]
            + [rfx.species("E", moieties={"E": 1})]
            + [rfx.species(name, moieties={f"M{i}": 1}) for i, name in enumerate(products, 1)]
        )
        reactions = [
            rfx.mass_action("split_ma", CELL, {"S": 1}, dict.fromkeys(products, 1), 2.0),
            rfx.michaelis_menten(
                "split_mm", CELL, "S", dict.fromkeys(products, 1), 1.5, 5e-4, catalyst="E"
            ),
            rfx.mass_action("clear_p1", CELL, {"P1": 1}, {}, 0.5),
        ]
        raw = rfx.face_free_network(
            ("E", *products),
            species,
            reactions,
            rfx.always(["split_ma", "split_mm", "clear_p1"]),
            profile=dict(S=dict(cell_0=1e-3), E=dict(cell_0=2e-4), P1=dict(cell_0=1e-4)),
            end=0.1,
            dt=0.01,
        )
        spec, _, op, state, p = bind(raw)
        assert np.asarray(p.reaction_entry_row).shape == (3, m_width)
        # Route 0 (S -> P1..Pn): rows [0, 2..n+1] strictly ascending; E (row 1) not touched.
        assert np.asarray(p.reaction_entry_row)[0].tolist() == [0, *range(2, n_products + 2)]
        assert np.asarray(p.reaction_entry_alpha)[0].tolist() == [1.0] + [0.0] * n_products
        assert np.asarray(p.reaction_entry_beta)[0].tolist() == [0.0] + [1.0] * n_products
        # Route 1 (MM with catalyst E at row 1): same touched rows + catalyst row 1.
        assert int(p.reaction_route_catalyst[1]) == 1 and bool(p.reaction_route_has_catalyst[1])
        # Route 2 (P1 -> 0): 1 touched row [2] + n_products zero-padded slots.
        assert np.asarray(p.reaction_entry_row)[2].tolist() == [2] + [0] * n_products
        assert np.asarray(p.reaction_entry_alpha)[2].tolist() == [1.0] + [0.0] * n_products
        assert np.asarray(p.reaction_entry_beta)[2].tolist() == [0.0] * m_width
        m = np.ones(3)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            terms = sr.half_step_terms(state, m, 0.005, p, xp=np)
            new, ok = step(op, state, p, m, 0.005)
        assert ok and terms.valid and terms.driven_only[0]
        dxi = new.reaction_extent_fmol - state.reaction_extent_fmol
        assert np.all(dxi > 0)
        nu = dense_nu(p)
        all_names = ("S", "E", *products)
        for k_idx, name in enumerate(all_names):
            dn = amount(spec, new, p, name) - amount(spec, state, p, name)
            expected = float(nu[k_idx] @ dxi)
            assert dn == pytest.approx(expected, rel=1e-12, abs=1e-18), name
        # Catalyst E is read, never written.
        assert amount(spec, new, p, "E") == amount(spec, state, p, "E")
        # Driven-only exact energy booking: W = dG, H = 0.
        standard = standard_potentials(spec)
        dg = free_energy(spec, new, p, all_names, "cell_0", standard) - free_energy(
            spec, state, p, all_names, "cell_0", standard
        )
        assert float(terms.heat[0]) == 0.0
        assert abs(Decimal(float(terms.work[0])) - dg) <= Decimal("1e-12") * abs(dg)


def test_open_linear_kinetics_follow_turnovers_closed_form_at_third_order():
    """0 -> S at P and S -> 0 at k (Appendix A: n(t) = n0 e^{-kt} + (P/k)(1 - e^{-kt}));
    SSPRK(3,3) is third order (probe 2b's B9: ratios 8.19 and 8.10)."""
    reactions = [
        rfx.mass_action("make", CELL, {}, {"S": 1}, 2e-4),
        rfx.mass_action("clear", CELL, {"S": 1}, {}, 0.5),
    ]
    raw = rfx.face_free_network(
        (),
        [rfx.species("S")],
        reactions,
        rfx.always(["make", "clear"]),
        profile=dict(S=dict(cell_0=1e-3)),
        end=4.0,
        dt=0.1,
    )
    spec, _, op, state, p = bind(raw)
    n0, P, k, T = amount(spec, state, p, "S"), 2e-4 * 1.0, 0.5, 4.0
    exact = n0 * math.exp(-k * T) + P / k * (1 - math.exp(-k * T))
    errors = []
    for h in (0.2, 0.1, 0.05):
        s = state
        for _ in range(int(round(T / h))):
            s, ok = step(op, s, p, [1.0, 1.0], h)
            assert ok
        errors.append(abs(amount(spec, s, p, "S") - exact) / exact)
    ratios = [errors[0] / errors[1], errors[1] / errors[2]]
    assert errors[0] < 1e-4 and all(7.0 < r < 9.0 for r in ratios), (errors, ratios)


def test_a_closed_passive_network_relaxes_to_its_potentials_and_books_its_free_energy():
    """S <-> P with mu°_P - mu°_S = -RT ln 10 relaxes to c_P/c_S = 10 (Appendix A); at a
    passive-only node every step books H = -dG >= 0 (to rounding), and the total heat is
    G(start) - G(end)."""
    spec, model, op, state, p = bind(rfx.passive_relaxation(end=40.0, dt=0.1))
    standard = standard_potentials(spec)
    start = free_energy(spec, state, p, ("S", "P"), "cell_0", standard)
    s = state
    for _ in range(800):  # 40 s at h = 0.05: (k_f + k_r) t = 44.
        previous = s
        s, ok = step(op, s, p, [1.0], 0.05)
        assert ok
        heat = s.reaction_dissipated_energy_pJ[0] - previous.reaction_dissipated_energy_pJ[0]
        magnitude = s.reaction_energy_magnitude_pJ[0] - previous.reaction_energy_magnitude_pJ[0]
        assert heat >= -2.5 * np.finfo(float).eps * magnitude
        assert s.reaction_work_pJ[0] == 0.0
    ratio = amount(spec, s, p, "P") / amount(spec, s, p, "S")
    assert abs(ratio / 10.0 - 1.0) < 1e-12, ratio
    end = free_energy(spec, s, p, ("S", "P"), "cell_0", standard)
    total = Decimal(float(s.reaction_dissipated_energy_pJ[0]))
    assert total > 0 and abs(total - (start - end)) <= Decimal("1e-12") * abs(start - end)


def test_michaelis_menten_depletion_follows_its_closed_form_at_third_order():
    """S -> P at V_max c_S / (K_M + c_S) (no catalyst): K_M ln(S0/S) + (S0 - S) = V_max t."""
    reactions = [rfx.michaelis_menten("deplete", CELL, "S", {"P": 1}, 1e-3, 5e-4)]
    raw = rfx.face_free_network(
        ("P",),
        [rfx.species("S", moieties={"X": 1}), rfx.species("P", moieties={"X": 1})],
        reactions,
        rfx.always(["deplete"]),
        profile=dict(S=dict(cell_0=1e-3)),
        end=0.5,
        dt=0.1,
    )
    spec, _, op, state, p = bind(raw)
    s0, km, vmax, T = amount(spec, state, p, "S"), 5e-4, 1e-3, 0.5  # 1 pL: fmol = mM.
    residuals = []
    for h in (0.05, 0.025, 0.0125):
        s = state
        for _ in range(int(round(T / h))):
            s, ok = step(op, s, p, [1.0], h)
            assert ok
        c = amount(spec, s, p, "S")
        residuals.append(abs(km * math.log(s0 / c) + (s0 - c) - vmax * T) / (vmax * T))
    ratios = [residuals[0] / residuals[1], residuals[1] / residuals[2]]
    assert residuals[0] < 1e-6 and all(7.0 < r < 9.0 for r in ratios), (residuals, ratios)


# ------------------------------------------------------------------ the bookings


MOIETIES = dict(S={"X": 1}, E={"Y": 1}, C={"X": 1, "Y": 1}, P={"X": 1})
NAMES = ("S", "E", "C", "P")


def random_case(rng, spec, state, p):
    """Random amounts (a decade either side of the profile), parameters and multipliers."""
    values = {}
    for name, nodes in rfx.ENZYME_PROFILE.items():
        for node, level in nodes.items():
            values[(name, node)] = level * 10 ** rng.uniform(-1, 1)
    state = set_amounts(spec, state, p, values)
    q = p._replace(
        reaction_rate_constant=np.asarray(p.reaction_rate_constant)
        * 10 ** rng.uniform(-0.5, 0.5, 5),
        reaction_standard_mu_RT=rng.uniform(-3, 3, 4),
        reaction_standard_concentration_mM=np.asarray(10 ** rng.uniform(-0.7, 0.3)),
        reaction_factor_half_saturation_mM=np.asarray(p.reaction_factor_half_saturation_mM)
        * 10 ** rng.uniform(-0.5, 0.5, np.shape(p.reaction_factor_half_saturation_mM)),
    )
    multiplier = np.where(rng.uniform(size=5) < 0.25, 0.0, 10 ** rng.uniform(-1, 0.5, 5))
    return state, q, multiplier


def test_the_bookings_are_exact_on_random_states():
    spec, _, op, base, p0 = bind(rfx.two_factor_network(c0=0.5))
    rng = np.random.default_rng(152)
    columns = dict(cell_0=0, ecs_0=1 + 1)  # The combined node axis: the cell, the bath, ecs_0.
    checked = dict(mixed=0, passive_only=0, driven_only=0)
    for i in range(45):
        state, p, m = random_case(rng, spec, base, p0)
        # A refused case may take the log of a non-positive stage before its refusal.
        if i % 3 == 1:  # The cell's driven routes off, its binding on: passive-only.
            m[[1, 3]], m[0] = 0.0, max(m[0], 0.5)
        elif i % 3 == 2:  # The binding off: the cell driven-only (or idle).
            m[0] = 0.0
        with np.errstate(invalid="ignore"):
            report = sr.stage_report(state, control(m), p, 0.1)
        if report["start_rate_per_s"] == 0:
            continue
        h = 0.2 / report["start_rate_per_s"]  # h L = 0.2 at the start.
        with np.errstate(invalid="ignore"):
            terms = sr.half_step_terms(state, m, h, p, xp=np)
            new, ok = op.half_step(state, h, control(m), p, xp=np)
        if not ok:
            continue
        mu = {
            s: RT_PJ
            * (Decimal(float(v)) - Decimal(float(p.reaction_standard_concentration_mM)).ln())
            for s, v in zip(NAMES, p.reaction_standard_mu_RT, strict=True)
        }
        routes = spec.model.operators[0].routes
        nu = dense_nu(p)
        dxi = new.reaction_extent_fmol - state.reaction_extent_fmol
        start = sr.node_amounts(state, p, xp=np)
        change = np.where(terms.written, terms.dn, 0.0)
        volume = np.concatenate((p.volume, p.extracellular_volume))
        for node, column in columns.items():
            # The exact dG of the step's own move, n -> n + dn, in 50 digits (Appendix A).
            v = Decimal(float(volume[column]))
            exact = Decimal(0)
            for k, name in enumerate(NAMES):
                a = Decimal(float(start[k, column]))
                b = a + Decimal(float(change[k, column]))
                exact += RT_PJ * (b * ((b / v).ln() - 1) - a * ((a / v).ln() - 1))
                exact += mu[name] * (b - a)
            booked = Decimal(float(terms.work[column])) - Decimal(float(terms.heat[column]))
            scale = Decimal(float(terms.magnitude[column])) + Decimal("1e-30")
            assert abs(booked - exact) <= Decimal("1e-12") * scale, node
            # The stored states agree to the anchored representation's resolution.
            g0 = free_energy(spec, state, p, NAMES, node, mu)
            g1 = free_energy(spec, new, p, NAMES, node, mu)
            resolution = sum(
                8
                * Decimal(float(np.spacing(amount(spec, state, p, n, node))))
                * (abs(RT_PJ * (Decimal(amount(spec, state, p, n, node)) / v).ln()) + abs(mu[n]))
                for n in NAMES
            )
            assert abs(booked - (g1 - g0)) <= Decimal("1e-12") * scale + resolution, node
            at = [j for j, r in enumerate(routes) if r.node == node]
            resolution = 8 * max(np.spacing(amount(spec, state, p, n, node)) for n in NAMES)
            for name in NAMES:  # dn = nu dxi, row by row.
                k = NAMES.index(name)
                dn = amount(spec, new, p, name, node) - amount(spec, state, p, name, node)
                expected = math.fsum(nu[k, j] * dxi[j] for j in at)
                assert abs(dn - expected) <= 1e-12 * abs(expected) + resolution, (node, name)
            for moiety in ("X", "Y"):  # Moiety totals move only through sources and sinks.
                moved = math.fsum(
                    MOIETIES[name].get(moiety, 0)
                    * (amount(spec, new, p, name, node) - amount(spec, state, p, name, node))
                    for name in NAMES
                )
                opened = math.fsum(
                    sum(MOIETIES[name].get(moiety, 0) * nu[NAMES.index(name), j] for name in NAMES)
                    * dxi[j]
                    for j in at
                )
                assert abs(moved - opened) <= 1e-12 * abs(opened) + 4 * resolution
            standard = math.fsum(
                sum(float(mu[name]) * nu[NAMES.index(name), j] for name in NAMES) * dxi[j]
                for j in at
            )
            assert abs(float(terms.standard[column]) - standard) <= 1e-12 * float(scale)
            if terms.passive_only[column]:
                assert terms.heat[column] == -terms.free_energy[column]
                assert terms.work[column] == 0.0
                checked["passive_only"] += 1
            elif terms.driven_only[column]:
                assert terms.heat[column] == 0.0 and terms.work[column] == terms.free_energy[column]
                checked["driven_only"] += 1
            elif terms.mixed[column]:
                assert terms.work[column] == terms.free_energy[column] + terms.heat[column]
                checked["mixed"] += 1
    assert all(v > 0 for v in checked.values()), checked


# ------------------------------------------------------------------ the node class and the hybrid


def reversal_world():
    """A fast A <-> B pumps B past a slow B <-> C, which starts in reverse (C above B) and flips
    within the step: a passive route that reverses with no driven push. A driven C -> 0 shares the
    node (K = 1 throughout; A, B, C share moiety X)."""
    reactions = [
        rfx.passive("fast", CELL, {"A": 1}, {"B": 1}, 100.0),
        rfx.passive("slow", CELL, {"B": 1}, {"C": 1}, 1.0),
        rfx.mass_action("drain", CELL, {"C": 1}, {}, 1.0),
    ]
    species = [rfx.species(n, moieties={"X": 1}) for n in ("A", "B", "C")]
    profile = dict(A=dict(cell_0=1e-3), B=dict(cell_0=1e-6), C=dict(cell_0=1e-5))
    return rfx.face_free_network(
        ("A", "B", "C"),
        species,
        reactions,
        rfx.always(["fast", "slow", "drain"]),
        profile=profile,
        end=0.1,
        dt=0.01,
    )


def closed_form_heats(terms, state, p, h):
    """Each passive route's share and quadrature from Appendix A, written out here: the share
    -dxi_r sum_s nu_sr mu-bar_s with mu-bar_s = RT [ln(n/V) + (1 + x) log1p(x) / x - 1] + mu°'_s,
    and the quadrature h sum_k b_k RT J_r(Y_k) A_r(Y_k), b = (1/6, 1/6, 2/3)."""
    n = sr.node_amounts(state, p, xp=np)[:, 0]  # The cell.
    dn = np.where(terms.written[:, 0], terms.dn[:, 0], 0.0)
    standard = RT * (
        np.asarray(p.reaction_standard_mu_RT)
        - math.log(float(p.reaction_standard_concentration_mM))
    )
    mu = np.empty_like(n)
    for k, (a, d) in enumerate(zip(n, dn, strict=True)):
        x = d / a
        ratio = 1 + x / 2 - x * x / 6 if abs(x) < 1e-6 else (1 + x) * math.log1p(x) / x
        mu[k] = RT * (math.log(a / float(p.volume[0])) + ratio - 1) + standard[k]
    nu = dense_nu(p)
    share = -terms.extent * (nu * mu[:, None]).sum(axis=0)
    (j1, j2, j3), (a1, a2, a3) = terms.rates, terms.affinities
    quadrature = h * RT * (j1 * a1 + j2 * a2 + 4 * j3 * a3) / 6
    return share, quadrature


def test_the_node_class_follows_its_multipliers_and_the_hybrid_its_signs():
    spec, _, op, state, p = bind(reversal_world())
    h = 0.004  # h L = 0.4 on the fast route.
    # The driven route switched off: passive-only, H = -dG and W = 0, although the slow route
    # reverses within the step (its branch would be the quadrature).
    off = sr.half_step_terms(state, np.array([1.0, 1.0, 0.0]), h, p, xp=np)
    assert off.valid and off.passive_only[0] and not off.mixed[0]
    assert off.nonreversing.tolist()[:2] == [True, False]
    assert off.heat[0] == -off.free_energy[0] and off.work[0] == 0.0 and off.heat[0] > 0
    # The passive routes switched off: driven-only, H = 0 and W = dG.
    driven = sr.half_step_terms(state, np.array([0.0, 0.0, 1.0]), h, p, xp=np)
    assert driven.valid and driven.driven_only[0]
    assert driven.heat[0] == 0.0 and driven.work[0] == driven.free_energy[0]
    # All on: mixed; the fast route keeps its sign (its share), the slow one reverses (its
    # quadrature), each against its closed form; W = dG + H.
    mixed = sr.half_step_terms(state, np.ones(3), h, p, xp=np)
    assert mixed.valid and mixed.mixed[0]
    (j1, j2, j3), end = mixed.rates, mixed.end_affinity
    signs = [np.sign(j1), np.sign(j2), np.sign(j3), np.sign(end)]
    rule = [  # Appendix A: three stage rates and the end-state affinity of one nonzero sign.
        bool(signs[0][i] != 0 and signs[1][i] == signs[0][i] == signs[2][i] == signs[3][i])
        for i in range(2)
    ]
    assert mixed.nonreversing.tolist()[:2] == rule == [True, False]
    share, quadrature = closed_form_heats(mixed, state, p, h)
    assert mixed.route_heat[0] == pytest.approx(share[0], rel=1e-12)
    assert mixed.route_heat[1] == pytest.approx(quadrature[1], rel=1e-12) and quadrature[1] > 0
    assert mixed.route_heat[2] == 0.0  # A driven route books no heat.
    assert mixed.heat[0] == pytest.approx(share[0] + quadrature[1], rel=1e-12)
    assert mixed.work[0] == mixed.free_energy[0] + mixed.heat[0]


def test_probe_2e_crossing_takes_the_quadrature_then_the_share():
    """The sink carries S below P within the first half-step: the passive route reverses there
    (quadrature, positive); once past the crossing it keeps its sign (share); every heat >= 0."""
    spec, _, op, state, p = bind(rfx.crossing(dt=0.1, sink=1.0, offset=0.01))
    h = 0.05
    first = sr.half_step_terms(state, np.ones(2), h, p, xp=np)
    assert first.valid and first.mixed[0] and not first.nonreversing[0]
    _, quadrature = closed_form_heats(first, state, p, h)
    assert first.route_heat[0] == pytest.approx(quadrature[0], rel=1e-12) and first.heat[0] > 0
    s, branches = state, []
    for _ in range(10):
        terms = sr.half_step_terms(s, np.ones(2), h, p, xp=np)
        branches.append(bool(terms.nonreversing[0]))
        assert terms.heat[0] >= 0
        s, ok = step(op, s, p, np.ones(2), h)
        assert ok
    assert branches[0] is False and all(branches[2:]), branches


# ------------------------------------------------------------------ the stage condition


def one_route(reaction, profile, species=("S", "P")):
    raw = rfx.face_free_network(
        tuple(n for n in species if n != "S"),
        [rfx.species(n, moieties={"X": 1}) for n in species],
        [reaction],
        rfx.always([reaction["id"]]),
        profile=profile,
        end=1.0,
        dt=0.1,
    )
    return bind(raw)


def test_the_stage_condition_reads_unidirectional_fluxes_and_refuses_beyond_one_half():
    # A first-order driven conversion: L = k at every stage.
    spec, _, op, state, p = one_route(
        rfx.mass_action("convert", CELL, {"S": 1}, {"P": 1}, 10.0),
        dict(S=dict(cell_0=1e-3), P=dict(cell_0=1e-6)),
    )
    for h, admitted in ((0.025, True), (0.049, True), (0.051, False), (0.09, False)):
        new, ok = step(op, state, p, [1.0], h)
        report = sr.stage_report(state, control([1.0]), p, 2 * h)
        assert bool(ok) is admitted and report["admitted"] is admitted, h
        assert report["max_hL"] == pytest.approx(10.0 * h, rel=1e-9)
        assert report["admissible_dt_at_start_s"] == pytest.approx(0.1, rel=1e-9)
    # A passive route running in reverse (P well above its equilibrium with S): its net rate is
    # negative, and the condition reads the reverse flux's consumption of P (k_r = 1/s), not the
    # signed net rate, which would read nothing for P (§4.2, the correction found in review).
    spec, _, op, state, p = one_route(
        rfx.passive("back", CELL, {"S": 1}, {"P": 1}, 1.0),
        dict(S=dict(cell_0=1e-6), P=dict(cell_0=1e-3)),
    )
    terms = sr.half_step_terms(state, np.ones(1), 0.4, p, xp=np)
    assert terms.rates[0][0] < 0 and terms.valid
    for h, admitted in ((0.4, True), (0.6, False)):
        _, ok = step(op, state, p, [1.0], h)
        assert bool(ok) is admitted, h


def test_a_trace_under_a_fast_sink_stays_positive_and_stalls_at_its_anchor():
    """§4.4: depletion keeps every amount positive at h L = 1/2; an amount cleared far below its
    anchor stalls near eps x the anchor, positive and unrefused; production from a 1e-15 mM trace is
    positive."""
    spec, _, op, state, p = one_route(
        rfx.mass_action("sink", CELL, {"S": 1}, {}, 9.9), dict(S=dict(cell_0=1e-3)), ("S",)
    )
    anchor = amount(spec, state, p, "S")
    s, history = state, []
    for _ in range(200):  # k t = 99 at h = 0.05 (h L = 0.495).
        s, ok = step(op, s, p, [1.0], 0.05)
        assert ok
        history.append(amount(spec, s, p, "S"))
    assert all(v > 0 for v in history)
    assert history[-1] <= 8 * np.spacing(anchor) and history[-1] > 0
    spec, _, op, state, p = one_route(
        rfx.mass_action("make", CELL, {}, {"S": 1}, 1e-3), dict(S=dict(cell_0=1e-15)), ("S",)
    )
    s, ok = step(op, state, p, [1.0], 0.05)
    assert ok and amount(spec, s, p, "S") > amount(spec, state, p, "S") > 0


# ------------------------------------------------------------------ pieces


def test_the_divided_potential_is_the_exact_divided_difference_across_its_series_boundary():
    spec, _, op, state, p = bind(rfx.passive_relaxation())
    net = sr.network(p, np.ones(1), xp=np)
    n = sr.node_amounts(state, p, xp=np)
    standard = standard_potentials(spec)
    volume = Decimal(float(p.volume[0]))
    for x in (-0.3, -1e-3, -1.0000001e-6, -0.9999999e-6, 1e-9, 0.9999999e-6, 1.0000001e-6, 0.4):
        dn = np.zeros_like(n)
        dn[0, 0] = x * n[0, 0]
        mean = sr.divided_potential(n, dn, net, xp=np)[0, 0]
        a = Decimal(float(n[0, 0]))
        b = a + Decimal(float(dn[0, 0]))

        def g(v):
            return RT_PJ * v * ((v / volume).ln() - 1) + standard["S"] * v

        exact = (g(b) - g(a)) / (b - a)
        assert abs(Decimal(float(mean)) - exact) <= Decimal("1e-13") * abs(exact), x


def test_hill_factors_match_their_closed_forms_from_the_trace_to_large_values():
    for law in ("hill_activation", "hill_inhibition"):
        reaction = rfx.mass_action(
            "convert", CELL, {"S": 1}, {"P": 1}, 1.0, factors=[rfx.hill(law, "E", 1e-3, 2.5)]
        )
        spec, _, op, state, p = one_route(reaction, dict(S=dict(cell_0=1e-3)), ("S", "P", "E"))
        net = sr.network(p, np.ones(1), xp=np)
        for x in (1e-15, 1e-9, 1e-4, 1e-3, 1e-1, 1e3):
            s = set_amounts(spec, state, p, {("E", "cell_0"): x})
            rate = sr.route_rates(sr.node_amounts(s, p, xp=np), net, p, xp=np).rate[0]
            factor = rate / amount(spec, s, p, "S")  # k V c_S = n_S at k = 1, V = 1 pL.
            # The stored amount (anchor + increment): an amount far below its anchor is resolved
            # to about eps x the anchor (§4.4), so the closed form takes the amount stored.
            stored = Decimal(amount(spec, s, p, "E"))
            xn, kn = stored ** Decimal(2.5), Decimal("1e-3") ** Decimal(2.5)
            exact = xn / (kn + xn) if law == "hill_activation" else kn / (kn + xn)
            assert abs(Decimal(float(factor)) - exact) <= Decimal("1e-13") * exact, (law, x)


def test_every_unused_branch_and_padded_entry_stays_finite_on_the_host():
    """The lead's ruling Q11 (a): every law and both factor kinds, padded cell and outside slots
    and padded factor slots, with NumPy raising on divide, invalid and overflow. The operator
    evaluates its declared factors only (one branch each), so a planted zero in the padding (a
    padded factor's K) is never read: the terms are unchanged, bit for bit; planted at the
    declared factors it raises, so the check bites."""
    raw = rfx.two_factor_network(c0=0.5)
    raw["execution"]["capacity"] += 1
    raw["execution"]["extracellular_capacity"] += 1
    spec, _, op, state, p = bind(raw)
    assert np.asarray(p.reaction_factor_kind).shape == (5, 2)
    m = np.ones(5)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        terms = sr.half_step_terms(state, m, 1e-3, p, xp=np)
        new, ok = op.half_step(state, 1e-3, control(m), p, xp=np)
    assert ok and terms.valid
    for name in sr.Step._fields:
        assert np.all(np.isfinite(np.asarray(getattr(terms, name), dtype=float))), name
    for name, value in new._asdict().items():
        assert np.all(np.isfinite(np.asarray(value, dtype=float))), name
    kind = np.asarray(p.reaction_factor_kind)
    assert (kind == 0).any() and (kind > 0).any()

    def planted(where):
        k = np.where(where, 0.0, p.reaction_factor_half_saturation_mM)
        return p._replace(reaction_factor_half_saturation_mM=k)

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        padded = sr.half_step_terms(state, m, 1e-3, planted(kind == 0), xp=np)
    for name in sr.Step._fields:
        a, b = (np.asarray(getattr(t, name), dtype=float) for t in (terms, padded))
        assert a.tobytes() == b.tobytes(), name
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        with pytest.raises(FloatingPointError):
            sr.half_step_terms(state, m, 1e-3, planted(kind > 0), xp=np)


def test_the_observed_rates_and_affinities():
    spec, model, op, state, p = bind(rfx.enzyme_network())
    columns = op.observe({}, state, control(np.ones(5)), p, None, model, spec)
    rates = sr.route_rates(
        sr.node_amounts(state, p, xp=np), sr.network(p, np.ones(5), xp=np), p, xp=np
    )
    assert columns["reaction_rate_fmol_per_s"].tolist() == rates.rate.tolist()
    affinity = columns["reaction_affinity_RT"]
    assert affinity[0] == rates.affinity[0] and affinity[0] != 0.0
    assert affinity[1:].tolist() == [0.0, 0.0, 0.0, 0.0]  # Driven routes.
    assert set(columns) == {*sr.STATE_AXES, *sr.READOUT_COLUMNS}


def test_neutral_initially_empty_driven_reactions_and_refusals():
    """FR-74: neutral initially_empty rows at finite extracellular nodes compose with driven
    mass-action cells.operator.local_species_reactions@1: missing substrate gives zero uptake,
    reactions create absent products from exact zero with closed energy ledgers, Hill factors stay
    finite at zero, sterile blanks remain exact zero, stage_report/observe handle zero, and
    out-of-scope inputs are refused."""
    from cells.definitions.specs import ConfigError

    def make_empty_world(amounts, *, declare_empty=True, passive=False, cell_empty=False,
                         perm_s=0.0, backend="cpu", with_factor=True):
        raw = rfx.species_world(
            ("A", "B", "P", "R"),
            faces=False,
            dt=0.01,
            end=0.02,
            observation_times=[0.0, 0.01, 0.02],
        )
        ecs = next(n for n in raw["model"]["extracellular"] if n["id"] == "ecs_0")
        v = ecs["volume_pL"]
        for name, val in amounts.items():
            ecs["initial_amount_fmol"][name] = (
                1.0 * v if (cell_empty and val == 0.0) else float(val) * v
            )
        if perm_s:
            raw["model"]["membranes"][0]["permeability_m_per_s"]["P"] = perm_s
        empty_list = [k for k, val in amounts.items() if val == 0.0]
        if declare_empty and empty_list:
            raw["model"]["initially_empty"] = (
                {"cell_0": empty_list} if cell_empty else {"ecs_0": empty_list}
            )
            if cell_empty:
                cell = raw["model"]["cells"][0]
                for k in empty_list:
                    cell["initial_amount_fmol"][k] = 0.0
        listed = [
            rfx.species("A", moieties={"a": 1}),
            rfx.species("B", moieties={"b": 1}),
            rfx.species("P", moieties={"a": 1, "b": 1}),
            rfx.species("R", moieties={"r": 1}),
        ]
        factors = [
            rfx.hill("hill_activation", "R", 0.5, 2.0),
            rfx.hill("hill_inhibition", "P", 0.5, 2.0),
        ] if with_factor else []
        rxs = [
            rfx.mass_action("grow", {"outside": ["ecs_0"]}, {"A": 1, "B": 1}, {"P": 1}, 2.0,
                            factors=factors),
        ]
        ctrls = [("grow", None, [(0.0, 1.0)])]
        if passive:
            rxs.append(
                rfx.passive("rev", {"outside": ["ecs_0"]}, {"A": 1, "B": 1}, {"P": 1}, 0.1)
            )
            ctrls.append(("rev", None, [(0.0, 1.0)]))
        raw["execution"]["backend"] = backend
        return rfx.with_reactions(raw, listed, rxs, ctrls)

    # 1. Create absent product P from exact zero with Hill inhibition at P=0 (=1.0)
    spec, model, op, state, p = bind(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}))
    m_on = np.ones(1)
    new, ok = op.half_step(state, 0.005, control(m_on), p, xp=np)
    assert bool(ok) and bool(sr.reactions_domain_valid(new, p, xp=np))
    assert bool(model.domain_valid(new, p, p.active, xp=np))
    p_idx = spec.model.species_ids.index("P")
    ecs_idx = [n.id for n in spec.model.extracellular].index("ecs_0")
    p_after = float(p.extracellular_amount_reference[p_idx, ecs_idx] +
                    new.extracellular_amount_increment[p_idx, ecs_idx])
    assert p_after > 0.0
    bal = model.balances(new, p)
    assert abs(float(bal["energy"])) <= 1e-12
    rep = sr.stage_report(state, control(m_on), p, 0.01)
    assert rep["valid"] and rep["admitted"] and math.isfinite(rep["start_rate_per_s"])
    obs = op.observe({}, state, control(m_on), p, None, model, spec)
    assert float(obs["reaction_rate_fmol_per_s"][0]) > 0.0
    assert float(obs["reaction_affinity_RT"][0]) == 0.0

    # 2. Missing substrate A=0 gives exact zero uptake; missing Hill activator R=0 stays sterile
    for zero_case in (
        {"A": 0.0, "B": 0.5, "P": 0.0, "R": 0.5},
        {"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.0},
    ):
        _, m2, op2, st2, p2 = bind(make_empty_world(zero_case))
        new2, ok2 = op2.half_step(st2, 0.005, control(m_on), p2, xp=np)
        assert bool(ok2) and bool(sr.reactions_domain_valid(new2, p2, xp=np))
        assert float(new2.reaction_extent_fmol[0]) == 0.0
        assert abs(float(m2.balances(new2, p2)["energy"])) == 0.0

    # 3. Refusals: undeclared zero, passive reaction, cell node, inner mover, GPU
    with pytest.raises(ConfigError):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, declare_empty=False))
    with pytest.raises(ConfigError, match="require driven mass action"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, passive=True))
    with pytest.raises(ConfigError, match="finite extracellular nodes only"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, cell_empty=True))
    with pytest.raises(ConfigError, match="zero membrane, junction and channel permeability only"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, perm_s=1e-9))
    mover_raw = make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5})
    ecs_m = next(n for n in mover_raw["model"]["extracellular"] if n["id"] == "ecs_0")
    ecs_m["initial_amount_fmol"]["S"] = 0.0
    mover_raw["model"]["initially_empty"]["ecs_0"].append("S")
    mover_raw["model"]["membranes"][1]["permeability_m_per_s"]["S"] = 1e-9
    with pytest.raises(ConfigError, match="initially_empty refuses membrane"):
        parse_spec(mover_raw)
    with pytest.raises(ConfigError, match="cpu backend"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, backend="gpu"))


# ------------------------------------------------------------------ FR-89 mathematical & half-step tests


def _fr89_decimal_rate(
    c,
    alpha,
    beta,
    km,
    mu_rt,
    c0_mM,
    v_pL,
    rate_param,
    *,
    m_share=1,
    denom_kind="common_modular",
    catalyst_idx=None,
    factors=(),
):
    """Independent 60-digit Decimal oracle for reversible_saturable_detailed_balance@1."""
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 60
        D = Decimal
        dc = [D(str(float(x))) for x in c]
        dc0 = D(str(float(c0_mM)))
        dm = D(int(m_share))
        dmu = [D(str(float(x))) for x in mu_rt]
        nu = [int(b) - int(a) for a, b in zip(alpha, beta, strict=True)]
        x = sum(D(n) * (m + (ci / dc0).ln()) for n, m, ci in zip(nu, dmu, dc, strict=True))
        y = x / dm
        pi_r, pi_p, num_r = D(1), D(1), D(1)
        for ci, a, b, k in zip(dc, alpha, beta, km, strict=True):
            ai, bi = int(a), int(b)
            sat = math.isfinite(k)
            ke = D(str(float(k))) if sat else dc0
            if ai > 0:
                u = ci / ke
                num_r *= u ** (D(ai) / dm)
                if sat:
                    pi_r *= (D(1) + u) ** (D(ai) / dm)
            if bi > 0 and sat:
                v = ci / ke
                pi_p *= (D(1) + v) ** (D(bi) / dm)
        denom = (pi_r + pi_p - D(1)) if denom_kind == "common_modular" else (pi_r * pi_p)
        s0 = num_r / denom
        phi = D(1)
        for f_kind, f_idx, f_k, f_n, f_basal in factors:
            xi = dc[f_idx]
            dk, dn, db = D(str(float(f_k))), D(str(float(f_n))), D(str(float(f_basal)))
            ratio = (xi / dk) ** dn
            f0 = ratio / (D(1) + ratio) if f_kind == "hill_activation" else D(1) / (D(1) + ratio)
            phi *= db + (D(1) - db) * f0
        kappa = (
            D(str(float(v_pL)))
            * D(str(float(rate_param)))
            * (dc[catalyst_idx] if catalyst_idx is not None else D(1))
        )
        j_net = kappa * phi * s0 * (D(1) - y.exp())
        geom = sum((D(j) * y).exp() for j in range(m_share))
        j_plus = kappa * phi * s0 / geom
        j_minus = j_plus * x.exp()
        return j_net, j_plus, j_minus, -x


def _fr89_eval_single_route(
    c,
    alpha,
    beta,
    km_map,
    mu_rt,
    *,
    c0=1.0,
    vol=1.0,
    rate=5.0,
    m_share=1,
    denominator="common_modular",
    catalyst_idx=None,
    factors=(),
    multiplier=1.0,
):
    """Evaluate FR-89's actual _extended_route_rates on a single synthetic route."""
    n_sp = len(c)
    touched = sorted({i for i in range(n_sp) if int(alpha[i]) > 0 or int(beta[i]) > 0})
    m_width = max(1, len(touched))
    entry_row = np.zeros((1, m_width), dtype=np.int64)
    entry_alpha = np.zeros((1, m_width), dtype=np.float64)
    entry_beta = np.zeros((1, m_width), dtype=np.float64)
    entry_km = np.ones((1, m_width), dtype=np.float64)
    entry_sat = np.zeros((1, m_width), dtype=bool)
    log_c0 = math.log(c0)
    dg0 = 0.0
    log_k_shift = 0.0
    for idx_e, s in enumerate(touched):
        a_i, b_i = float(alpha[s]), float(beta[s])
        entry_row[0, idx_e] = s
        entry_alpha[0, idx_e] = a_i
        entry_beta[0, idx_e] = b_i
        nu_i = b_i - a_i
        dg0 += nu_i * float(mu_rt[s])
        if s in km_map:
            entry_km[0, idx_e] = float(km_map[s])
            entry_sat[0, idx_e] = True
            log_k_shift += nu_i * (math.log(float(km_map[s])) - log_c0)
    gamma0 = (dg0 + log_k_shift) / float(m_share)
    f_width = len(factors)
    f_kind = np.zeros((1, f_width), dtype=np.int64)
    f_sp = np.zeros((1, f_width), dtype=np.int64)
    f_k = np.ones((1, f_width), dtype=np.float64)
    f_n = np.ones((1, f_width), dtype=np.float64)
    f_b = np.zeros((1, f_width), dtype=np.float64)
    for fi, (kind_s, sp_i, kh, nh, bf) in enumerate(factors):
        f_kind[0, fi] = sr.FACTOR_LAWS[kind_s]
        f_sp[0, fi] = sp_i
        f_k[0, fi] = kh
        f_n[0, fi] = nh
        f_b[0, fi] = bf
    p = SimpleNamespace(
        active=np.array([True]),
        outside_active=np.array([False]),
        reservoir=np.array([False]),
        volume=np.array([float(vol)]),
        extracellular_volume=np.array([1.0]),
        temperature=np.float64(310.0),
        reaction_rows=np.arange(n_sp, dtype=np.int64),
        reaction_route_node=np.array([0], dtype=np.int64),
        reaction_route_outside=np.array([False]),
        reaction_route_law=np.array([sr.PASSIVE_SATURABLE], dtype=np.int64),
        reaction_entry_row=entry_row,
        reaction_entry_alpha=entry_alpha,
        reaction_entry_beta=entry_beta,
        reaction_route_catalyst=np.array([0 if catalyst_idx is None else catalyst_idx], dtype=np.int64),
        reaction_route_has_catalyst=np.array([catalyst_idx is not None]),
        reaction_route_substrate=np.array([0], dtype=np.int64),
        reaction_rate_constant=np.array([float(rate)]),
        reaction_saturation_mM=np.array([1.0]),
        reaction_factor_kind=f_kind,
        reaction_factor_species=f_sp,
        reaction_factor_half_saturation_mM=f_k,
        reaction_factor_coefficient=f_n,
        reaction_factor_slots=np.flatnonzero(f_kind).astype(np.int64),
        reaction_standard_mu_RT=np.asarray(mu_rt, dtype=np.float64),
        reaction_standard_concentration_mM=np.float64(c0),
        reaction_entry_km_mM=entry_km,
        reaction_entry_saturated=entry_sat,
        reaction_route_affinity_share=np.array([int(m_share)], dtype=np.int64),
        reaction_route_denom_independent=np.array([denominator == sr.DENOMINATOR_INDEPENDENT]),
        reaction_route_gamma0=np.array([gamma0]),
        reaction_factor_basal=f_b,
        reaction_routed_node_mask=np.array([True, False]),
    )
    net = sr._extended_network(p, np.array([float(multiplier)]), xp=np)
    amounts = np.column_stack([np.asarray(c, dtype=np.float64) * vol, np.ones(n_sp)])
    rates, (fwd, rev) = sr._extended_route_rates(amounts, net, p, xp=np)
    return float(rates.rate[0]), float(fwd[0]), float(rev[0]), float(rates.affinity[0])


def test_fr89_max_molecularity_12_common_modular_and_halfstep():
    """Adviser Amendments 4 & 5: exercise maximum supported side molecularity 12 with repeated
    stoichiometries (distinguishing 2010 common_modular (1+a)^alpha from 2006 convenience kinetics)
    against the 60-digit Decimal oracle and inside an ExtendedLocalSpeciesReactions half-step."""
    # 4 S0 + 4 S1 + 4 S2 <-> 5 P0 + 4 P1 + 3 P2 (12 on each side, repeated stoichiometries!).
    names = ("S0", "S1", "S2", "P0", "P1", "P2")
    alpha = [4, 4, 4, 0, 0, 0]
    beta = [0, 0, 0, 5, 4, 3]
    km_map = {0: 0.5, 1: 0.6, 2: 0.7, 3: 0.8, 4: 0.9, 5: 1.0}
    mu_rt = [0.4, 0.2, 0.1, 0.0, 0.1, 0.2]
    c_test = [0.8, 1.1, 0.9, 0.6, 0.7, 1.0]
    jn, jp, jm, aff = _fr89_eval_single_route(
        c_test, alpha, beta, km_map, mu_rt, rate=0.5, m_share=3, denominator="common_modular"
    )
    djn, djp, djm, daff = _fr89_decimal_rate(
        c_test,
        alpha,
        beta,
        [km_map[i] for i in range(6)],
        mu_rt,
        1.0,
        1.0,
        0.5,
        m_share=3,
        denom_kind="common_modular",
    )
    assert abs(jn - float(djn)) / abs(float(djn)) <= 1e-12
    assert abs((jp / jm) * math.exp(-float(daff)) - 1.0) <= 1e-13
    # Verify common_modular differs from 2006 geometric-sum convenience denominator for alpha_i = 4:
    u0 = c_test[0] / km_map[0]
    assert (1.0 + u0) ** 4 != pytest.approx(sum(u0**k for k in range(5)), rel=1e-2)

    # Full composite half-step at side molecularity 12:
    raw = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    listed = [
        rfx.species(s, moieties={"u": 1}, mu=mu_rt[i]) for i, s in enumerate(names)
    ]
    rxn = {
        "id": "mol12_cm",
        "sites": CELL,
        "reactants": {"S0": 4, "S1": 4, "S2": 4},
        "products": {"P0": 5, "P1": 4, "P2": 3},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.2,
        "saturation_mM": {names[i]: km_map[i] for i in range(6)},
        "denominator": "common_modular",
        "affinity_share": 3,
        "factors": [],
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("mol12_cm", None, [(0.0, 1.0)])], c0=1.0)
    spec, model, op, state, p = bind(raw)
    st1, ok = step(op, state, p, [1.0], 0.005)
    assert bool(ok) and bool(op.domain_valid(st1, p, None, xp=np))
    assert float(st1.reaction_work_pJ[0]) == 0.0
    assert float(st1.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(st1.reaction_route_heat_pJ[0]) - float(st1.reaction_dissipated_energy_pJ[0])) <= 1e-14
    assert abs(float(model.balances(st1, p)["energy"])) <= 1e-13


def test_fr89_stiffness_counterexample_and_spectral_contraction_bound(monkeypatch):
    """Design §3.4 & Plant 4: 4-on-4 passive reaction near equilibrium where h*max L ~ 0.45 <= 0.5
    still has h*rho ~ 3.60 > 1.0. Spectral bound rejects cleanly; disabling spectral bound (Plant 4)
    produces -dG* ~ -1.463e-4 pJ < -1e-12 which is also rejected fail-closed by the pre-allocation
    energy check; shrinking h to h*rho <= 1.0 succeeds with strictly positive -dG*."""
    names = ("A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4")
    raw = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    cell = raw["model"]["cells"][0]
    v_cell = float(cell["volume_pL"])
    eps = 1e-3
    for s in names[:4]:
        cell["initial_amount_fmol"][s] = (1.0 + eps) * v_cell
    for s in names[4:]:
        cell["initial_amount_fmol"][s] = (1.0 - eps) * v_cell
    listed = [rfx.species(s, moieties={"m": 1}, mu=0.0) for s in names]
    rxn = {
        "id": "r4on4",
        "sites": CELL,
        "reactants": dict.fromkeys(names[:4], 1),
        "products": dict.fromkeys(names[4:], 1),
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 10.0,
        "saturation_mM": dict.fromkeys(names, 1.0),
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("r4on4", None, [(0.0, 1.0)])], c0=1.0)
    spec, model, op, state, p = bind(raw)
    m_on = np.array([1.0])
    h_bad = 0.45 / (10.0 / 31.0)
    st_bad = sr._extended_half_step_terms(state, m_on, h_bad, p, xp=np)
    assert float(st_bad.max_hl) <= 0.5
    assert float(st_bad.max_h_rho) > 3.0
    assert not bool(st_bad.valid)
    rep = sr.stage_report(state, control(m_on), p, 2.0 * h_bad)
    assert not rep["admitted"] and rep["max_h_rho"] > 3.0
    # Plant 4: disabling spectral bound reveals -dG* < -1e-4 pJ, still caught by passive energy check!
    monkeypatch.setattr(sr, "THETA_STAB", math.inf)
    st_plant = sr._extended_half_step_terms(state, m_on, h_bad, p, xp=np)
    assert float(-st_plant.free_energy[0]) < -1e-4
    assert not bool(st_plant.valid)  # Caught fail-closed by pre-allocation -dG* >= -1e-12 pJ!
    monkeypatch.undo()
    # Admitted step with h * rho_bound <= 1.0 gives strictly positive dissipation.
    h_good = 0.9 / (8.0 * 10.0 / 31.0)
    st_good = sr._extended_half_step_terms(state, m_on, h_good, p, xp=np)
    assert bool(st_good.valid)
    assert float(st_good.max_h_rho) <= 1.0
    assert float(-st_good.free_energy[0]) > 0.0
    new_good, ok_good = step(op, state, p, m_on, h_good)
    assert bool(ok_good) and float(new_good.reaction_work_pJ[0]) == 0.0


def test_fr89_adviser_mixed_node_4species_counterexample():
    """Adviser Amendment 3 mandatory regression: unbuffered, rotor-free 4-species mixed node where
    nonreversing == True yet raw endpoint share/RT ~ -6.083023969e-6 < 0. ExtendedLocalSpeciesReactions
    selects positive stage quadrature quad/RT ~ +8.276835388e-6 > 0 with exact W = dG + H closure."""
    names = ("A", "B", "C", "D")
    n0 = [0.2040836628907579, 0.2641417585238525, 0.0599052425476627, 18.3039462501608]
    q_mat = [
        [-0.0877650964586264, 0.1382447307581076, 0.20802501486099645, 0.04865943922441259],
        [0.018003132974609475, -0.3414044407634149, 0.25968913819404515, 0.08282119448951432],
        [0.04260440815372779, 0.11073818621476413, -0.4835422910634544, 0.15958591271082495],
        [0.02715755533028914, 0.0924215237905432, 0.01582813800841282, -0.2910665464247518],
    ]
    raw = rfx.species_world(names, faces=False, dt=2.0, end=2.0)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = 1.0
    for s, amt in zip(names, n0, strict=True):
        cell["initial_amount_fmol"][s] = amt
    listed = [
        rfx.species("A", moieties={"u": 1}, mu=0.0),
        rfx.species("B", moieties={"u": 1}, mu=0.0),
        rfx.species("C", moieties={"u": 1}, mu=-3.15),
        rfx.species("D", moieties={"u": 1}, mu=0.0),
    ]
    reactions = [
        {
            "id": "passive_abcd",
            "sites": CELL,
            "reactants": {"A": 1, "B": 1},
            "products": {"C": 1, "D": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.001,
            "saturation_mM": {},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
        }
    ]
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            reactions.append(
                rfx.mass_action(
                    f"q_{j}_to_{i}",
                    CELL,
                    {names[j]: 1},
                    {names[i]: 1},
                    q_mat[i][j],
                )
            )
    sched = [(r["id"], None, [(0.0, 1.0)]) for r in reactions]
    raw = rfx.with_reactions(raw, listed, reactions, sched, c0=1.0)
    spec, model, op, state, p = bind(raw)
    m_on = np.ones(len(reactions))
    h = 1.0
    st = sr._extended_half_step_terms(state, m_on, h, p, xp=np)
    assert bool(st.valid)
    assert float(st.max_hl) == pytest.approx(0.484327, rel=2e-4)
    assert float(st.max_h_rho) == pytest.approx(0.003384, rel=2e-3)
    assert bool(st.nonreversing[0]) is True
    rt = float(1e-3 * sr.R * p.temperature)
    assert float(st.raw_share[0]) / rt == pytest.approx(-6.083023969e-6, rel=1e-6)
    assert float(st.quadrature[0]) / rt == pytest.approx(+8.276835388e-6, rel=1e-6)
    assert float(st.route_heat[0]) == float(st.quadrature[0])
    assert float(st.heat[0]) == float(st.quadrature[0])
    assert float(st.heat[0]) > 0.0
    assert float(st.work[0] - st.heat[0] - st.free_energy[0]) == pytest.approx(0.0, abs=1e-14)
    new, ok = step(op, state, p, m_on, h)
    assert bool(ok) and bool(op.domain_valid(new, p, None, xp=np))
    assert float(new.reaction_route_heat_pJ[0]) == float(new.reaction_dissipated_energy_pJ[0])
    assert abs(float(model.balances(new, p)["energy"])) <= 1e-13
