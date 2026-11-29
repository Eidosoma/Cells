"""cells.assembly_representation.rate_equations@1 under `lumen_volume: permeating` (FR-39 Phase B,
landing 1; docs/VESICLE_PORES_PHASE_B_LAWS.md, tagged fr39-phase-b-laws-2026-11-28): the permeating
lumen and the linear stretch law, cells.assembly_mechanics.permeating_lumen@1 and
area_elasticity@1.

Identities, closed forms and an independent solve of the sheet's one-vesicle equations (scipy, in
this file), never the acceptance's references, which are code-blind and kept apart (PLAN §8):
- **R1's swelling** (the sheet's §11.3 values; a lipid pool place at a trace and a decoupled pool
  pair are this file's scaffolding, since a world declares a step and a lysis returns its lipids):
  V(t) and σ(t) against the independent solve, the lysis at σ_max located, the release with the
  lumen's volume, a shear refused on the tense vesicle, every book closed (planted: the solve at
  L_p·(1 + 10⁻³) and at ν_A·1.01);
- **the twin identity:** the same world with the pore law takes exactly its pore-free twin's steps
  until its opening, where the clock H meets E at the elastic σ, w = 0 (Phase A's rupture), and
  H(t) and the opening's time agree with the solve;
- **the double limit** (the sheet's §2.4, R1-limit): K × 10⁵ against the landed osmotic lumen's
  own closed forms on the same counts (planted: K unscaled, from the solve);
- **the shear:** the admission v ≤ k^(−1/2) on v = V/V_sph(A_ref), the mean split of V, the work
  (k − 1)·C_close of a floppy parent, and the dilute bound's stop (outside_domain) as the lumen
  concentrates (planted: the split's V not split, which the volume book refuses);
- **32 slots** of R1's founder with the pore law: bitwise equal until each opens, each at its own
  draw's H = E, each equal to its single-lineage twin, and the opening count in a fixed-seed band
  (planted: one reused draw for every slot);
- **a composed world** (a join, a permeant, a membrane conversion that changes A_ref, regular
  mixing and the transition-state factor): it crosses α = 0 (a restart) and stops outside_domain
  at α_max, with its books and margins closed;
- **the world's own check** of the mechanics (planted: the drive off by 10⁻⁶, F_el without its ½,
  the water's heat negated).
A new file (D224): it compiles seven (d) worlds with a volume coordinate, which no existing file's
fixtures build. 124 s on two loaded CPUs (29 November 2026; tier 2, below 90 s expected on a quiet
core, which the round measures), most of it compiles and R1's two worlds and the 32 slots at
rtol 1e-13, the representation's floor, which the pore clock's D309 bound needs there.
"""

import copy
import json
import math

import jax
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from cells.definitions.specs import ConfigError, parse_spec
from cells.models.assembly_lineages_v2 import (
    AREA_ELASTICITY,
    BILAYER_GEOMETRY,
    IDEAL_MIXING,
    MASS_ACTION,
    MEMBRANE_PERMEATION,
    PERMEATING_LUMEN,
    PHASE_EXCHANGE,
    PORE_NUCLEATION,
    REGULAR_MIXING,
    SHARED_POOL,
    SHEAR_FISSION,
    TRANSITION_STATE,
    area_elasticity,
    lumen,
    permeating_lumen,
    pore_clock,
    pore_nucleation,
    rate_equations,
    records,
    runner,
)
from validation.assembly_lineages_v2 import binomial_band

jax.config.update("jax_enable_x64", True)

# R1's values (the sheet's §11.3; amendment 1, §A1.5): egg PC at 298.15 K. The derived inputs are
# their formulas in binary64, in the order written (§A1.5); the printed values are roundings.
T_K, C0_MM = 298.15, 1000.0
Q, R0 = 0.683e-18, 1e-5  # one quantum per lipid; R_nom, which sets the lipid count
K, GAMMA, E_A, ETA = 0.140, 14.2e-12, 27e3, 3e-10
SIGMA_MAX, CLOSE = 6e-3, 250.0
LUMEN_MM = {"S": 200.0, "G": 1.0}  # sucrose and glucose inside
BATH_MM, TRACE_MM = 151.0, 1e-6  # sucrose held outside; glucose (and the scaffold lipid) at a trace
NA, KB = 6.02214076e23, 1.380649e-23
R_GAS = NA * KB
V_W = 18.0153e-3 / 997.0476  # M_w/ρ_w (NIST Chemistry WebBook, water at 298.15 K, 0.101325 MPa)
L_P = 3.5e-5 * V_W / (R_GAS * T_K)  # P_f v_w/(R_gas T), P_f = 3.5e-5 m/s
SIGMA_STAR = 3.5e-3  # N/m: ν_A sets k_v = 2/s there, on the founder's A_ref
U = "test (R1's value, the sheet's §11.3)"
L_P_PROVENANCE = ("L_p = P_f v_w/(R_gas T), P_f = 3.5e-5 m/s (Olbrich et al. 2000's 30-40 um/s, "
                  "a proxy), v_w = M_w/rho_w at 298.15 K, T = 298.15 K (amendment 1, A1.5)")
NU_A_PROVENANCE = ("nu_A = (2/s)/[A_ref sigma_*^(1/2) T^(-3/2) exp(-E_A/(R_gas T)) "
                   "exp(-sigma_beta/sigma_*)], sigma_* = 3.5e-3 N/m (amendment 1, A1.5)")
TIGHT = {"rtol": 1e-13, "atol_count": 1e-6}  # the floor of RTOL_RANGE: D309's clock bound needs it
LOOSE = {"rtol": 1e-10, "atol_count": 1e-6}
OBSERVED = (1.0, 2.0, 3.0, 4.0, 5.0)
SCAFFOLD = 1000  # each of the decoupled pool pair's counts (above the envelope's 98)
POOL_L = 1e-6  # the pool's volume (L): the pair's concentration is 1.7e-12 mM


def species(name, moieties, **mu):
    return {"id": name, "moieties": moieties, "standard_mu_RT": mu, "catalogue": None,
            "evidence": None}  # fmt: skip


def lipids(radius=R0):
    """N_lipid = round(8·π·R²/q), half to even (amendment 1, §A1.5), so A_ref = q·N_lipid/2 is not
    exactly 4πR²."""
    return int(round(8.0 * math.pi * radius**2 / Q))


def nu_a(n_lipid):
    """ν_A by its formula (amendment 1, §A1.5), at the founder's A_ref = q·N_lipid/2."""
    area_ref = Q * n_lipid / 2.0
    sigma_beta = math.pi * GAMMA**2 / (KB * T_K)
    return 2.0 / (area_ref * SIGMA_STAR**0.5 * T_K**-1.5 * math.exp(-E_A / (R_GAS * T_K))
                  * math.exp(-sigma_beta / SIGMA_STAR))  # fmt: skip


NU_A = nu_a(lipids())


def lumen_counts(n_lipid, v0, millimolar):
    """{species: count} of a lumen at concentrations `millimolar` in V₀ = v₀ V_sph(A_ref)."""
    area = Q * n_lipid / 2.0
    volume_L = v0 * area**1.5 / (6.0 * math.sqrt(math.pi)) * 1e3
    return {name: int(round(c * 1e-3 * volume_L * NA)) for name, c in millimolar.items()}


def c_ext(bath_mM):
    """The bath's total osmolarity, summed as the parse sums the pool's declared solutes (place
    order: L, S, G held, then the pair): equal to them, so §0.2c rule 6 holds at its limit."""
    total = 0.0
    for held in (TRACE_MM, bath_mM, TRACE_MM):
        total += held
    for _ in range(2):
        total += SCAFFOLD / (NA * POOL_L) * 1e3
    return total


def r1_world(*, pores=False, k=K, bath=BATH_MM, v0=1.0, millimolar=None, division=False,
             radius=R0, sigma_max=SIGMA_MAX):  # fmt: skip
    """R1's world, with this file's scaffolding (module docstring)."""
    n_lipid = lipids(radius)
    inside = lumen_counts(n_lipid, v0, millimolar or LUMEN_MM)
    w = {
        "units": {"time": "s", "temperature_K": T_K, "standard_concentration_mM": C0_MM},
        "conventions": {"free_energy_form": "discrete", "condensed_measure": "multinomial",
                        "membrane_kinetics": "count_on_m", "lumen_volume": "permeating",
                        "empty_catalyst_phase": "uncatalysed", "last_molecule": "kept",
                        "exchange_encounter": "insertion_area"},
        "species": [species("L", {"l": 1}, solution=0.0, bilayer=0.0),
                    species("S", {"s": 1}, solution=0.0), species("G", {"g": 1}, solution=0.0),
                    species("X", {"x": 1}, solution=0.0), species("Y", {"x": 1}, solution=0.0)],
        "phases": {"pool": {"volume_L": POOL_L, "species": [
            {"id": "L", "kind": "held", "held_mM": TRACE_MM},
            {"id": "S", "kind": "held", "held_mM": bath},
            {"id": "G", "kind": "held", "held_mM": TRACE_MM},
            {"id": "X", "kind": "finite"}, {"id": "Y", "kind": "finite"}]},
            "membrane": {"species": ["L"]}, "lumen": {"species": ["S", "G"]}},
        "steps": [{"id": "pair", "phase": "pool", "reactants": {"X": 1}, "products": {"Y": 1},
                   "law": MASS_ACTION, "forward_rate_per_s": 1.0}],
        "free_energy": [{"law": IDEAL_MIXING}],
        "founder": {"X@pool": SCAFFOLD, "Y@pool": SCAFFOLD, "L@membrane": n_lipid,
                    "S@lumen": inside["S"], "G@lumen": inside["G"]},
        "geometry": {"law": BILAYER_GEOMETRY, "area_quantum_m2": Q,
                     "area_per_leaflet": {"L": {"quanta": 1, "provenance": U}},
                     "vesicle_floor": {"quanta": 1, "provenance": U},
                     "closure_cost_kT": {"value": CLOSE, "provenance": U},
                     "sigma_max_N_per_m": {"value": sigma_max, "provenance": U}},
        "mechanics": [
            {"law": PERMEATING_LUMEN,
             "outside_osmolarity_mM": {"value": c_ext(bath), "provenance": U},
             "hydraulic_permeability_m_per_Pa_s": {"value": L_P, "provenance": L_P_PROVENANCE},
             "founder_reduced_volume": {"value": v0, "provenance": U}},
            {"law": AREA_ELASTICITY, "area_modulus_N_per_m": {"value": k, "provenance": U}}],
    }  # fmt: skip
    if pores:
        w["hazard"] = {"law": PORE_NUCLEATION, **{
            name: {"value": value, "provenance": U} for name, value in (
                ("nu_A", NU_A), ("gamma_N", GAMMA), ("E_A_J_per_mol", E_A),
                ("eta_298_Pa_s_m", ETA))}}  # fmt: skip
        w["hazard"]["nu_A"]["provenance"] = NU_A_PROVENANCE
    if division:
        w["division"] = {"law": SHEAR_FISSION, "continuation": "uniform"}
    return w


def representation(w, *, horizon, observations=OBSERVED, integrator=LOOSE, schedules=None,
                   mode="single_lineage", seed=1):  # fmt: skip
    d = {
        "schema_version": 1,
        "model": {"id": "cells.model.assembly_lineages@2", "world": copy.deepcopy(w)},
        "experiment": {"time_horizon_s": horizon, "event_limit": 1, "row_every_events": 1,
                       "observation_times_s": list(observations), "trace": False,
                       "uniforms": False},
        "execution": {"backend": "cpu", "precision": "float64", "mode": mode,
                      "stream": {"seed": seed, "environment": 0, "lineage": 0, "branch": 0},
                      "representation": {
                          "id": "cells.assembly_representation.rate_equations@1",
                          "envelope": {"min_count": 98.0, "provenance": "D368's qualified n_min"},
                          "integrator": {"id": "cells.solver.rosenbrock_rodas4_dense@1",
                                         **integrator, "step_limit": 1000000}}},
    }  # fmt: skip
    if schedules:
        d["experiment"]["schedules"] = schedules
    return d


# ------------------------------------------------------------------ the independent solve


def solve(world, *, horizon, times, energy=None, lp=L_P, nu_a=NU_A, k=None):
    """The sheet's one-vesicle equations (§2-§5), written here from the sheet alone: V(t) and H(t)
    against a held bath, dV/dt = L_p·4πR²·(k_BT(N_L/V − N_A c_ext) − 2σ/R), σ = K max(0, 4πR²/A_ref
    − 1), dH/dt = A_ref ν_A σ^½ T^−3/2 e^(−E_A/RT) e^(−πΓ²/(σ k_BT)); events σ = σ_max and, given
    `energy`, H = E. DOP853 at rtol 1e-13. Returns (V at `times`, H at `times`, the event times)."""
    founder = world["founder"]
    n_l = float(founder["S@lumen"] + founder["G@lumen"])
    a_ref = Q * founder["L@membrane"] / 2.0
    k = world["mechanics"][1]["area_modulus_N_per_m"]["value"] if k is None else k
    c = world["mechanics"][0]["outside_osmolarity_mM"]["value"]  # mM = mol/m³
    v0 = world["mechanics"][0]["founder_reduced_volume"]["value"] * a_ref**1.5 / (
        6.0 * math.sqrt(math.pi))
    kt = KB * T_K
    log_c = math.log(nu_a) - 1.5 * math.log(T_K) - E_A / (KB * NA * T_K)

    def tension(volume):
        radius = (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0)
        return radius, max(0.0, k * (4.0 * math.pi * radius**2 / a_ref - 1.0))

    def rhs(_, y):
        radius, sigma = tension(y[0])
        drive = kt * (n_l / y[0] - NA * c) - 2.0 * sigma / radius
        rate = 0.0 if sigma <= 0 else a_ref * math.exp(
            log_c + 0.5 * math.log(sigma) - math.pi * GAMMA**2 / (sigma * kt))
        return [lp * 4.0 * math.pi * radius**2 * drive, rate]

    def lysis(_, y):
        return tension(y[0])[1] - SIGMA_MAX

    lysis.terminal = True
    events = [lysis]
    if energy is not None:
        def opening(_, y):
            return y[1] - energy

        opening.terminal = True
        events.append(opening)
    out = solve_ivp(rhs, (0.0, horizon), [v0, 0.0], method="DOP853", rtol=1e-13,
                    atol=[1e-28, 1e-16], t_eval=[t for t in times if t <= horizon],
                    events=events, dense_output=True)  # fmt: skip
    return out


def rows_at(run, name, times):
    """The rows' `name` (slot 0) at the observation `times`."""
    kinds, at = run.rows["row_kind"].tolist(), run.rows["row_time_s"]
    picked = [i for i, (kind, t) in enumerate(zip(kinds, at, strict=True))
              if kind == "observed" and t in times]  # fmt: skip
    values = np.asarray(run.rows[name])[picked]
    return values[:, 0] if values.ndim == 2 else values


# ------------------------------------------------------------------ R1, its swelling and its twin


@pytest.fixture(scope="module")
def swelling():
    """R1 without the pore law, and with it (the twin), each with a shear on the tense vesicle at
    2 s, at the representation's tightest tolerance."""
    shear = [{"index": 0, "kind": "shear", "k": 2, "times_s": [2.5]}]
    out = {}
    for name, pores in (("swell", False), ("open", True)):
        d = representation(r1_world(pores=pores, division=True), horizon=12.0, integrator=TIGHT,
                           schedules=shear)  # fmt: skip
        spec = parse_spec(d)
        out[name] = (d, spec, runner.run(spec))
    return out


def test_a_vesicle_swells_to_sigma_max_and_lyses_with_its_volume_released(swelling, tmp_path):
    d, spec, run = swelling["swell"]
    world = d["model"]["world"]
    assert run.status == "lysed"
    refused, lysis = run.events
    assert refused["outcome"] == "refused_volume" and refused["time_s"] == 2.5  # tense: v > 1
    assert lysis["cause"] == "threshold" and lysis["time_s"] == run.rows["row_time_s"][-1]
    assert abs(lysis["sigma_N_per_m"] - SIGMA_MAX) <= 10 * TIGHT["rtol"] * SIGMA_MAX
    # The independent solve: V(t) and σ(t) at the observations, and the lysis time.
    ref = solve(world, horizon=12.0, times=OBSERVED)
    volume = rows_at(run, "volume_m3", OBSERVED)
    assert np.max(np.abs(volume / ref.y[0] - 1.0)) <= 1e-9
    radius = (3.0 * ref.y[0] / (4.0 * math.pi)) ** (1.0 / 3.0)
    sigma = K * (4.0 * math.pi * radius**2 / (Q * world["founder"]["L@membrane"] / 2.0) - 1.0)
    assert np.max(np.abs(rows_at(run, "tension_N_per_m", OBSERVED) - sigma)) <= 1e-8 * SIGMA_MAX
    (t_lysis,) = ref.t_events[0]
    assert abs(lysis["time_s"] - t_lysis) <= 1e-7
    # Planted: the solve at L_p (1 + 1e-3) fails each comparison by orders of magnitude.
    planted = solve(world, horizon=12.0, times=OBSERVED, lp=L_P * (1 + 1e-3))
    assert np.max(np.abs(volume / planted.y[0] - 1.0)) > 1e3 * 1e-9
    radius = (3.0 * planted.y[0] / (4.0 * math.pi)) ** (1.0 / 3.0)
    planted_sigma = K * (4.0 * math.pi * radius**2 / (Q * world["founder"]["L@membrane"] / 2.0)
                         - 1.0)  # fmt: skip
    assert np.max(np.abs(rows_at(run, "tension_N_per_m", OBSERVED) - planted_sigma)) > (
        1e3 * 1e-8 * SIGMA_MAX)
    assert abs(lysis["time_s"] - planted.t_events[0][0]) > 1e3 * 1e-7
    # The release: the lumen's water back to the bath with its molecules, and every book closed.
    v_lysis = lysis["volume_released_m3"]
    assert run.rows["volume_m3"][-1, 0] == 0.0 and run.rows["volume_released_m3"][-1] == v_lysis
    assert lysis["returned"]["S@pool"] == world["founder"]["S@lumen"]
    assert run.volume["closes"] and run.volume["largest_relative_gap"] <= 1e-12
    v0 = run.rows["volume_m3"][0, 0]
    assert run.volume["water_in_m3"] == pytest.approx(v_lysis - v0, rel=1e-9, abs=0.0)
    # V₀ by its formula in the order written (amendment 1, §A1.5), recorded exactly (A2's scale
    # for V, amendment 2, §A2.2); the start row's V is x₀/ρ0, within two roundings of it.
    v0_exact = 1.0 * (Q * world["founder"]["L@membrane"] / 2.0) ** 1.5 / (6.0 * math.sqrt(math.pi))
    assert run.volume["founder_volume_m3"] == [v0_exact]
    assert abs(v0 / v0_exact - 1.0) <= 4 * 2.0**-52
    assert run.ledger["closes"] and run.moieties["closes"] and run.dissipation["holds"]
    assert np.all(np.diff(run.rows["water_heat_kT"]) >= 0.0)
    heat = run.rows["heat_kT"] - run.rows["continuous_heat_kT"]  # the events' heat
    assert heat[-1] == lysis["release_heat_kT"]
    # The records (FORMAT_RATE_EQUATIONS.md): the lifecycle, the laws, the mechanics block, rows.
    out = records.write_run(tmp_path, run)
    record = json.loads((out / "run.json").read_text())
    assert record["representation"]["statuses"] == list(rate_equations.PERMEATING_STATUSES)
    assert "permeating" in record["representation"]["formulas"]
    laws = {law["id"]: law for law in record["laws"]}
    assert laws[PERMEATING_LUMEN]["limit_formulas"] == rate_equations.NO_LIMIT_HOOK[
        PERMEATING_LUMEN]  # fmt: skip
    assert record["mechanics"]["volume"] == run.volume
    assert record["mechanics"]["domain"] == {"alpha_max": 0.05, "dilute_bound_M": 0.25}
    saved = np.load(out / "rows.npz")
    for name in ("volume_m3", "radius_m", "projected_area_m2", "dilation", "tension_N_per_m",
                 "water_heat_kT", "water_in_m3", "volume_released_m3"):  # fmt: skip
        assert np.array_equal(saved[name], run.rows[name]), name


def test_the_pore_law_reads_the_elastic_tension_and_its_twin_s_steps(swelling):
    _, _, twin = swelling["swell"]
    d, spec, run = swelling["open"]
    world = d["model"]["world"]
    assert run.status == "lysed"
    refused, opening = run.events
    assert refused["outcome"] == "refused_volume" and opening["cause"] == "pore"
    # The twin identity: H is out of step selection, so every row before the opening is the
    # twin's, bit for bit; the twin's later rows differ (it lyses at σ_max later).
    n = len(run.rows["row_kind"]) - 1
    assert run.rows["row_kind"].tolist()[n] == "lysis" and n >= 3
    for name, values in twin.rows.items():
        assert np.array_equal(values[:n], run.rows[name][:n]), name
    assert twin.events[-1]["time_s"] > opening["time_s"]
    # The opening: H = E at the elastic σ of the located state, k_v the law's at A_ref, w = 0.
    _, energy = pore_clock.threshold(rate_equations._Run(spec).base_key, 0, 0)
    assert opening["threshold_E"] == energy
    assert abs(opening["clock_H"] - energy) <= 10 * (rate_equations.H_ERROR + 1e-13 * energy)
    area_ref = Q * world["founder"]["L@membrane"] / 2.0
    assert opening["area_m2"] == area_ref
    log_nu, gamma, e_a, _ = pore_nucleation.parameters(spec.model.world)
    log_k = pore_nucleation.log_rate(area_ref, opening["sigma_N_per_m"], T_K, log_nu, gamma, e_a)
    assert opening["rate_per_s"] == pytest.approx(math.exp(log_k), rel=1e-12, abs=0.0)
    assert (opening["work_kT"], opening["opening_heat_kT"], opening["delta_F_kT"]) == (
        pore_clock.opening_from_f(spec.model.world, area_ref, opening["sigma_N_per_m"]))
    # The two-part booking (amendment 2, §A2.3) from the sheet's §5.1 directly: q_open = −ΔF_open,
    # ΔF_open = σ_β/σ − ln(A_ref·n_s); the release's part closes the books (run.ledger, below).
    sigma_beta = math.pi * GAMMA**2 / (KB * T_K)
    n_s = (4.0 * math.pi * ETA * NU_A * math.exp(-E_A / (R_GAS * 298.15))
           / (math.sqrt(math.pi) * GAMMA * KB**-0.5 * 298.15))  # fmt: skip
    delta_f = sigma_beta / opening["sigma_N_per_m"] - math.log(area_ref * n_s)
    assert opening["opening_heat_kT"] == pytest.approx(-delta_f, rel=1e-12, abs=1e-12)
    assert opening["opening_heat_kT"] != pytest.approx(-delta_f - math.log(2.0), rel=1e-6)  # η·2
    assert {"release_heat_kT", "release_reservoir_work_kT"} <= set(opening)
    # The opening's state, every place's count and V (amendment 2, §A2.1): no solute crosses.
    names = [place.name for place in spec.model.world.places]
    at_opening = dict(zip(names, opening["counts"], strict=True))
    for place in ("L@membrane", "S@lumen", "G@lumen"):
        assert at_opening[place] == world["founder"][place], place
    # Against the independent solve: H at the observations and the opening's time.
    ref = solve(world, horizon=12.0, times=OBSERVED, energy=energy)
    (t_open,) = ref.t_events[1]
    observed = [t for t in OBSERVED if t < opening["time_s"]]
    h = rows_at(run, "pore_clock_H", observed)
    h_ref = ref.sol(observed)[1]
    assert np.max(np.abs(h - h_ref) / np.maximum(h_ref, 1e-12)) <= 1e-6
    assert abs(opening["time_s"] - t_open) <= 1e-6

    def sigma_at(t):  # σ of the solve's V at time t
        radius = (3.0 * solve(world, horizon=t, times=[t]).y[0][-1] / (4.0 * math.pi)) ** (1 / 3)
        return K * (4.0 * math.pi * radius**2 / area_ref - 1.0)

    assert opening["sigma_N_per_m"] == pytest.approx(sigma_at(t_open), rel=1e-6, abs=0.0)
    v_open = solve(world, horizon=t_open, times=[t_open]).y[0][-1]
    assert opening["volume_released_m3"] == pytest.approx(v_open, rel=1e-6, abs=0.0)
    # Planted: ν_A·1.01 moves the solve's H by 1% and its opening by about 1 ms, so each
    # comparison fails far beyond its tolerance.
    planted = solve(world, horizon=12.0, times=OBSERVED, energy=energy, nu_a=NU_A * 1.01)
    t_planted = planted.t_events[1][0]
    assert abs(opening["time_s"] - t_planted) > 100 * 1e-6
    h_planted = planted.sol(observed)[1]
    assert np.max(np.abs(h - h_planted) / np.maximum(h_planted, 1e-12)) > 1e3 * 1e-6
    assert opening["sigma_N_per_m"] != pytest.approx(sigma_at(t_planted), rel=1e-6, abs=0.0)
    pores = run.statistics["pores"]
    assert 0.0 < pores["largest_clock_error_fraction"] <= 1.0
    # Each vesicle's threshold and fate, with its time and H (the acceptance's openings).
    assert pores["vesicles"] == [{"key": 0, "counter": 0, "threshold_E": energy, "drawn_s": 0.0,
                                  "fate": "opened", "time_s": opening["time_s"],
                                  "clock_H": opening["clock_H"]}]  # fmt: skip
    assert run.ledger["closes"] and run.volume["closes"] and run.dissipation["holds"]


def test_the_stiff_limit_is_the_landed_osmotic_lumen():
    """R1-limit (the sheet's §11.4): K × 10⁵ and the bath at 200.84 mM (Δc = 0.16 mM) relaxes in
    about 7 ms to the landed osmotic lumen's σ = Δπ R/2 and V = V_sph on the same counts, within
    2 × 10⁻³ (the gap is about 2.7 × 10⁻⁴, the sheet's estimate)."""
    w = r1_world(k=K * 1e5, bath=200.84)
    run = runner.run(parse_spec(representation(w, horizon=0.2, observations=(0.1,))))
    assert run.status == "complete" and run.ledger["closes"] and run.volume["closes"]
    sigma, volume = run.rows["tension_N_per_m"][-1, 0], run.rows["volume_m3"][-1, 0]
    landed_sigma, landed_volume = _landed(w)
    gap = abs(sigma / landed_sigma - 1.0)
    assert gap <= 2e-3 and abs(volume / landed_volume - 1.0) <= 2e-3
    assert 1e-4 <= gap <= 1e-3  # the sheet's 2.7e-4, from the stiff vesicle's own swelling
    # Planted: K unscaled (the independent solve's equilibrium) is far outside the band.
    planted = solve(w, horizon=200.0, times=[200.0], k=K)
    radius = (3.0 * planted.y[0][-1] / (4.0 * math.pi)) ** (1.0 / 3.0)
    planted_sigma = K * (4.0 * math.pi * radius**2 / (Q * w["founder"]["L@membrane"] / 2) - 1.0)
    assert abs(planted_sigma / landed_sigma - 1.0) > 0.5


def _landed(w):
    """The landed osmotic lumen's σ and V (cells.free_energy.osmotic_lumen@1's own functions) on
    the world's counts: its constants from a stand-in for an osmotic world, which at R1's counts
    the founder bound admits only under the permeating lumen."""
    from types import SimpleNamespace

    from cells.models.assembly_lineages_v2 import OSMOTIC_LUMEN
    from cells.models.assembly_lineages_v2 import spec as spec_rules

    world = spec_rules.parse_world(w)
    outside = {"outside_osmolarity_mM": (permeating_lumen.outside_mM(world), U)}
    stand_in = SimpleNamespace(units=world.units, geometry=world.geometry,
                               terms=((OSMOTIC_LUMEN, outside),))  # fmt: skip
    c = np.asarray(lumen.constants(stand_in))
    n_lumen = np.int64(w["founder"]["S@lumen"] + w["founder"]["G@lumen"])
    footprint = np.int64(w["founder"]["L@membrane"])
    sigma = float(lumen.tension(n_lumen, footprint, world.units.kT_J, Q, c, np))
    volume_L = float(np.exp(lumen.log_volume(n_lumen, footprint, c, np)))
    return sigma, volume_L * 1e-3


# ------------------------------------------------------------------ the shear and the dilute bound


def split_definition():
    """A floppy vesicle (v₀ = 0.6) in a hypertonic bath (300 mM against the lumen's 240 mM), so it
    shrinks and its lumen concentrates: k = 4 is refused at 0.5 s (v > 1/2), k = 2 splits it at 1 s
    (v ≤ 2^−1/2), and the followed daughter reaches the dilute bound, 0.25 M, and stops."""
    w = r1_world(bath=300.0, v0=0.6, millimolar={"S": 239.0, "G": 1.0}, division=True)
    schedules = [{"index": 0, "kind": "shear", "k": 4, "times_s": [0.5]},
                 {"index": 1, "kind": "shear", "k": 2, "times_s": [1.0]}]  # fmt: skip
    return representation(w, horizon=20.0, observations=(0.25, 0.75), schedules=schedules)


@pytest.fixture(scope="module")
def split():
    spec = parse_spec(split_definition())
    return spec, runner.run(spec)


def test_a_floppy_vesicle_splits_by_its_mean_with_its_volume_and_stops_at_the_dilute_bound(split):
    spec, run = split
    refused, fission = [e for e in run.events if e["kind"] == "fission"]
    assert refused["outcome"] == "refused_volume" and refused["k"] == 4
    assert fission["outcome"] == "split" and fission["k"] == 2
    # The admission reads the coordinate: v = V/V_sph(A_ref) at the parent's state.
    parent = fission["parent_volume_m3"]
    area_ref = Q * fission["parent_counts"][spec.model.world.place_index("L@membrane")] / 2.0
    v = parent / (area_ref**1.5 / (6.0 * math.sqrt(math.pi)))
    assert 0.5 < v <= 2**-0.5
    # The mean split of V, and a floppy parent's work: (k − 1) C_close, F_v being homogeneous.
    daughters = fission["daughter_volumes_m3"]
    assert daughters[0] == parent / 2 and daughters[0] + daughters[1] == parent
    # F_v's rounding: six evaluations of F_cont at about |F(0)|, each to about 64 eps of it
    scale = 1e-13 * abs(run.ledger["free_energy_kT"][0])
    assert abs(fission["shear_work_kT"] - CLOSE) <= scale
    assert abs(fission["shear_work_kT"] - (CLOSE + 1.0)) > scale  # planted: 1 k_BT more
    assert fission["lysed_at_birth"] == [False, False]
    # The lumen concentrates as water leaves: the dilute bound's stop, outside_domain.
    assert run.status == "outside_domain" and run.statistics["stop_reason"] == "dilute"
    assert run.rows["row_kind"].tolist()[-1] == "outside_domain"
    world = spec.model.world
    last = run.rows["counts"][-1]
    lumen_count = sum(last[world.place_index(n)] for n in ("S@lumen", "G@lumen"))
    concentration = lumen_count / (run.rows["volume_m3"][-1, 0] * 1e3 * NA)
    assert abs(concentration / permeating_lumen.DILUTE_BOUND_M - 1.0) <= 10 * LOOSE["rtol"]
    planted_bound = permeating_lumen.DILUTE_BOUND_M * (1 + 1e-6)  # a stop at another bound
    assert abs(concentration / planted_bound - 1.0) > 10 * LOOSE["rtol"]
    # The volume book holds the sink's daughter: every book closed.
    assert run.volume["closes"] and run.ledger["closes"] and run.moieties["closes"]
    assert run.rows["volume_released_m3"][-1] == pytest.approx(daughters[1 - fission["followed"]],
                                                               rel=1e-15, abs=0.0)  # fmt: skip


def test_the_volume_book_refuses_a_split_whose_sink_takes_no_volume(split, monkeypatch):
    """Planted: the daughter that leaves with the sink takes no volume from the book (the split's
    V is not booked): the state and so the ledger are as before, and the volume book refuses."""
    spec, _ = split
    original = rate_equations._Run.shear

    def unbooked(self, event):
        before = self.volume_out
        original(self, event)
        self.volume_out = before

    monkeypatch.setattr(rate_equations._Run, "shear", unbooked)
    with pytest.raises(ConfigError, match="the volume book did not close"):
        runner.run(spec)


# ------------------------------------------------------------------ 32 slots of R1's founder


SLOTS = 32  # the band's fail level then still excludes a reused draw (0 or 32 opened at p = 1/2)


@pytest.fixture(scope="module")
def population():
    w = r1_world(pores=True)
    vesicle = {name: w["founder"].pop(name) for name in ("L@membrane", "S@lumen", "G@lumen")}
    w["founder"] |= {name: 0 for name in vesicle}
    w["population"] = {"structure": SHARED_POOL, "slots": SLOTS,
                       "founders": [dict(vesicle) for _ in range(SLOTS)]}  # fmt: skip
    d = representation(w, horizon=7.0, integrator=TIGHT, mode="population")
    spec = parse_spec(d)
    return d, spec, runner.run(spec)


def test_identical_founders_on_32_slots_open_each_at_its_own_draw(population, swelling):
    d, spec, run = population
    world = d["model"]["world"]
    assert run.status == "complete" and not run.rows["alive"][-1].any()
    openings = [e for e in run.events if e["kind"] == "lysis"]
    assert len(openings) == SLOTS and {e["cause"] for e in openings} == {"pore"}
    # Every bath place is held, so the slots are identical until each opens, bit for bit.
    for volumes, alive in zip(run.rows["volume_m3"], run.rows["alive"], strict=True):
        living = volumes[alive]
        assert np.all(living == living[0]) if living.size else not alive.any()
    # Each slot equals its single-lineage twin (the swelling's pore world) until it opens.
    _, _, twin = swelling["open"]
    observed = [t for t in OBSERVED if t < min(e["time_s"] for e in openings)]
    single = rows_at(twin, "volume_m3", observed)
    assert np.max(np.abs(rows_at(run, "volume_m3", observed) / single - 1.0)) <= 1e-9
    # Each opening at its own draw (domain 7, its key, counter 0): H_ref(t) = E_k, from the solve.
    founder = {**world["founder"], **world["population"]["founders"][0]}
    ref = solve({**world, "founder": founder}, horizon=7.0, times=OBSERVED, energy=50.0)
    draws = {key: energy for key, counter, _, energy, _ in run.statistics["pores"]["draws"]}
    assert len(draws) == SLOTS and all(key == slot << 32 for slot, key in enumerate(draws))
    planted = solve({**world, "founder": founder}, horizon=7.0, times=OBSERVED, energy=50.0,
                    nu_a=NU_A * 1.01)  # planted: ν_A·1.01 moves every crossing beyond 1e-6 s
    for e in openings:
        assert e["threshold_E"] == draws[e["key"]]
        assert abs(_crossing(ref, e["threshold_E"]) - e["time_s"]) <= 1e-6
        assert abs(_crossing(planted, e["threshold_E"]) - e["time_s"]) > 1e-6
    fates = {v["key"]: v for v in run.statistics["pores"]["vesicles"]}
    assert {k: (v["fate"], v["time_s"], v["threshold_E"]) for k, v in fates.items()} == {
        e["key"]: ("opened", e["time_s"], e["threshold_E"]) for e in openings}
    # The count opened by t_j, where the solve's p_j = 1 − exp(−H(t_j)) is 0.1, 0.5 and 0.9, in a
    # Binomial(32, p_j) band at 1e-5 (FR-60's band); planted: one reused draw for every slot, so
    # all open at once, 0 or 32 by t_0.5, outside the fail band at 1e-9.
    times = [_crossing(ref, -math.log1p(-p)) for p in (0.1, 0.5, 0.9)]
    for p, t in zip((0.1, 0.5, 0.9), times, strict=True):
        lo, hi = binomial_band.band(SLOTS, p, 1e-5)
        assert lo <= sum(e["time_s"] <= t for e in openings) <= hi
    lo, hi = binomial_band.band(SLOTS, 0.5, 1e-9)
    assert not lo <= sum(openings[0]["time_s"] <= times[1] for _ in openings) <= hi
    assert run.ledger["closes"] and run.volume["closes"] and run.dissipation["holds"]


def _crossing(ref, energy):
    """The time where the solve's dense H reaches `energy` (bisection on its dense output)."""
    lo, hi = 0.0, ref.sol.t_max
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ref.sol(mid)[1] < energy else (lo, mid)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ a composed world


def composed_world():
    """A 1 µm vesicle at v₀ = 0.95 whose lumen holds an impermeant I and gains a permeant P from the
    pool, so it swells through α = 0 and stretches to α_max (σ_max beyond K α_max): L joins from
    the pool, a slow membrane conversion L → M (one quantum to two) changes A_ref, with regular
    mixing of L and M and the transition-state factor on the conversion."""
    n_lipid = lipids(1e-6)
    inside = lumen_counts(n_lipid, 0.95, {"I": 130.0, "P": 1.0})
    return {
        "units": {"time": "s", "temperature_K": T_K, "standard_concentration_mM": C0_MM},
        "conventions": {"free_energy_form": "discrete", "condensed_measure": "multinomial",
                        "membrane_kinetics": "count_on_m", "lumen_volume": "permeating",
                        "empty_catalyst_phase": "uncatalysed", "last_molecule": "kept",
                        "exchange_encounter": "insertion_area"},
        "species": [species("L", {"l": 1}, solution=0.0, bilayer=0.0),
                    species("M", {"l": 1}, solution=0.0, bilayer=-0.2),
                    species("I", {"i": 1}, solution=0.0), species("P", {"p": 1}, solution=0.0)],
        "phases": {"pool": {"volume_L": 1e-12, "species": [
            {"id": "L", "kind": "finite"}, {"id": "M", "kind": "held", "held_mM": TRACE_MM},
            {"id": "I", "kind": "held", "held_mM": TRACE_MM}, {"id": "P", "kind": "finite"}]},
            "membrane": {"species": ["L", "M"]}, "lumen": {"species": ["I", "P"]}},
        "steps": [
            {"id": "join", "locus": "membrane", "reactants": {"L@pool": 1},
             "products": {"L@membrane": 1}, "law": PHASE_EXCHANGE,
             "insertion_velocity_m_per_s": {"value": 1e-6, "provenance": U}},
            {"id": "enter", "locus": "membrane", "reactants": {"P@pool": 1},
             "products": {"P@lumen": 1}, "law": MEMBRANE_PERMEATION,
             "permeability_m_per_s": {"value": 1e-7, "provenance": U}},
            {"id": "convert", "phase": "membrane", "reactants": {"L": 1}, "products": {"M": 1},
             "law": MASS_ACTION, "forward_rate_per_s": 1e-4}],
        "free_energy": [{"law": IDEAL_MIXING},
                        {"law": REGULAR_MIXING, "chi_kT": [{"pair": ["L", "M"], "chi": 0.5}]}],
        "rate_factor": {"law": TRANSITION_STATE, "catalysing_phase": "membrane",
                        "entries": [{"catalyst": "M", "step": "convert", "ddG_kT": 0.3}]},
        "founder": {"L@pool": int(round(1e-3 * 1e-12 * NA)), "P@pool": int(round(0.1e-12 * NA)),
                    "L@membrane": n_lipid - 1000, "M@membrane": 500, "I@lumen": inside["I"],
                    "P@lumen": inside["P"]},
        "geometry": {"law": BILAYER_GEOMETRY, "area_quantum_m2": Q,
                     "area_per_leaflet": {"L": {"quanta": 1, "provenance": U},
                                          "M": {"quanta": 2, "provenance": U}},
                     "vesicle_floor": {"quanta": 1, "provenance": U},
                     "closure_cost_kT": {"value": 25.0, "provenance": U},
                     "sigma_max_N_per_m": {"value": 0.01, "provenance": U}},
        "mechanics": [
            {"law": PERMEATING_LUMEN, "outside_osmolarity_mM": {"value": 120.0, "provenance": U},
             "hydraulic_permeability_m_per_Pa_s": {"value": L_P, "provenance": L_P_PROVENANCE},
             "founder_reduced_volume": {"value": 0.95, "provenance": U}},
            {"law": AREA_ELASTICITY, "area_modulus_N_per_m": {"value": K, "provenance": U}}],
    }  # fmt: skip


def test_a_composed_world_crosses_its_kink_and_stops_at_alpha_max_with_its_books():
    spec = parse_spec(representation(composed_world(), horizon=60.0, observations=(1.0,)))
    run = runner.run(spec)
    assert run.status == "outside_domain" and run.statistics["stop_reason"] == "strain"
    assert run.statistics["restarts"] == 1  # α = 0, floppy to stretched
    alpha = run.rows["dilation"][:, 0]
    assert alpha[0] < 0.0 and abs(alpha[-1] / area_elasticity.ALPHA_MAX - 1) <= 1e-8
    assert abs(alpha[-1] / (area_elasticity.ALPHA_MAX * (1 + 1e-6)) - 1) > 1e-8  # planted
    assert run.rows["row_kind"].tolist()[-1] == "outside_domain"
    world = spec.model.world
    counts = run.rows["counts"]
    for place in ("P@lumen", "L@membrane", "M@membrane"):  # each writer moved its counts
        assert counts[-1, world.place_index(place)] != counts[0, world.place_index(place)]
    assert run.ledger["closes"] and run.moieties["closes"] and run.volume["closes"]
    assert run.dissipation["holds"]
    check = run.check["world"]
    assert check["drive"] <= rate_equations.DRIVE_RTOL and check["water_margin"] >= 0.0


PLANTS = {
    "the drive off by 1e-6": (
        permeating_lumen, "drive", lambda f: lambda *a: f(*a) * (1.0 + 1e-6),
        "the water's drive is not -k_BT dF_cont/dV"),
    "F_el without its half": (
        area_elasticity, "energy", lambda f: lambda *a: 2.0 * f(*a),
        "the water's drive is not -k_BT dF_cont/dV"),
    "the water's heat negated": (
        permeating_lumen, "heat", lambda f: lambda *a: -f(*a), "the water's heat J_w drive is "
        "negative"),
}  # fmt: skip


@pytest.mark.parametrize("name", [None, *sorted(PLANTS)])
def test_the_world_s_own_check_reads_its_mechanics(name, monkeypatch):
    problem = rate_equations.Problem(parse_spec(representation(composed_world(), horizon=1.0,
                                                               observations=())))
    rng = np.random.default_rng(rate_equations.CHECK_SEED)
    if name is None:
        worst = rate_equations.mechanics_check(problem, rng)
        assert worst["drive"] <= rate_equations.DRIVE_RTOL and worst["drive_difference"] <= 1e-6
        return
    module, attribute, plant, match = PLANTS[name]
    monkeypatch.setattr(module, attribute, plant(getattr(module, attribute)))
    with pytest.raises(ConfigError, match=match):
        rate_equations.mechanics_check(problem, rng)


# ------------------------------------------------------------------ a shear in a population


def population_shear_definition():
    """Two 1 µm vesicles of R1's laws on three slots, with every bath place held: one slightly
    hypertonic (tense below σ_max at its equilibrium), one hypotonic (it shrinks to v ≈ 0.67, below
    2^−1/2); a shear with k = 2 at 10 s splits the floppy one into the free slot and refuses the
    tense one."""
    w = r1_world(radius=1e-6, division=True)
    w["division"].pop("continuation")  # a population declares none: every daughter lives
    n_lipid = w["founder"].pop("L@membrane")
    for name in ("S@lumen", "G@lumen"):
        w["founder"].pop(name)
    w["founder"] |= {"L@membrane": 0, "S@lumen": 0, "G@lumen": 0}
    founders = []
    for sucrose in (152.0, 100.0):
        inside = lumen_counts(n_lipid, 1.0, {"S": sucrose, "G": 1.0})
        founders.append({"L@membrane": n_lipid, "S@lumen": inside["S"], "G@lumen": inside["G"]})
    w["population"] = {"structure": SHARED_POOL, "slots": 3, "founders": founders}
    schedules = [{"index": 0, "kind": "shear", "k": 2, "times_s": [10.0]}]
    return representation(w, horizon=12.0, observations=(5.0,), schedules=schedules,
                          mode="population")  # fmt: skip


def test_a_shear_in_a_population_splits_the_floppy_slot_and_refuses_the_tense_one():
    run = runner.run(parse_spec(population_shear_definition()))
    assert run.status == "complete"
    tense, floppy = [e for e in run.events if e["kind"] == "fission"]
    assert (tense["slot"], tense["outcome"]) == (0, "refused_volume")
    assert (floppy["slot"], floppy["outcome"], floppy["homes"]) == (1, "split", [1, 2])
    parent, daughters = floppy["parent_volume_m3"], floppy["daughter_volumes_m3"]
    assert daughters[0] == parent / 2 and daughters[0] + daughters[1] == parent
    row = run.rows["row_kind"].tolist().index("shear")
    assert run.rows["volume_m3"][row, 1] == daughters[0]
    assert run.rows["volume_m3"][row, 2] == daughters[1]
    assert run.rows["alive"][row].tolist() == [True, True, True]
    scale = 1e-13 * abs(run.ledger["free_energy_kT"][0])  # F_v's rounding, as the split row's
    assert abs(floppy["shear_work_kT"] - CLOSE) <= scale
    assert abs(floppy["shear_work_kT"] - (CLOSE + 1.0)) > scale  # planted: 1 k_BT more
    assert run.rows["tension_N_per_m"][row, 0] > 0.0 == run.rows["tension_N_per_m"][row, 1]
    assert run.volume["closes"] and run.ledger["closes"] and run.moieties["closes"]
