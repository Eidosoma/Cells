"""cells.assembly_mechanics.pore_episode@1 in cells.assembly_representation.rate_equations@1 (FR-39
Phase B, landing 2; docs/VESICLE_PORES_PHASE_B_LAWS.md §5.3 and §6-§10, tagged
fr39-phase-b-laws-2026-11-28, with its amendments 1-3): the open pore's episode.

Identities, closed forms and an independent solve of the sheet's one-vesicle episode (scipy, in this
file, from the sheet alone), never the acceptance's references, which are code-blind and kept apart:
- **an episode of R1** with the episode law, its founder stretched to σ ≈ 3.8 mN/m (v₀ = 1.041) so
  it opens within milliseconds: the solve started from the engine's recorded opening (amendment 2's
  conditioning) and compared at the engine's own rows (the peak, every observation inside the
  episode, the reseal), the reseal's time, the episode's books by channel, the opening's bookings
  against F6's closed form and the reseal's against its definition, every book closed, H frozen
  at E_0 while open and E_1 drawn at the reseal (planted: the solve at C·1.01 and at δr·10);
- **a burst** at a planted terminal fraction: inside the domain R/2 is never reached, since the
  pore's own area relieves the strain by r = 2R·α^(1/2) ≤ 0.447R at α ≤ α_max (the sheet's §8.2), so
  only a planted r_term shows the release from the open state;
- **the Reynolds stop** at a planted bound on the same compiled world;
- **a shear refused** while the pore is open (`refused_open_pore`, the sheet's §8.6);
- **the world's own check** of the episode, which guards the ideal lumen's convective form
  (planted: §7.3's printed convective heat, without amendment 2's c_ext − Σ c_out term, which R1's
  scaffolded bath makes nonzero; and a test-only excess term that reads the lumen, since no term
  of the family can read it beside the permeating lumen, so no world reaches a refusal of one);
- **one Γ and one η_m**, the pore law's, for the barrier and the edge, the damping and the pore.
The domain stops and two slots are test_assembly_lineages_v2_pore_episode_stops.py's.
A new file (D224): it compiles a (d) world with an open pore, which no existing file builds; the
lead's 90 s limit for a tier-2 file splits the episode's tests in two. 86 s on two CPUs at a load
of 9 to 17 (29 November 2026; tier 2, the round's quiet measurement to come): the compile, the
run at rtol 1e-8 (about 1.6·10³ steps) and three independent solves.
"""

import copy
import json
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from cells.definitions.specs import ConfigError, parse_spec
from cells.models.assembly_lineages_v2 import (
    PORE_EPISODE,
    pore_clock,
    pore_episode,
    pore_nucleation,
    rate_equations,
    runner,
)
from tests.unit import test_assembly_lineages_v2_permeating_lumen as r1

U = "test (R1-episode's value, the sheet's §11.3)"
C_DRAG, ETA_S, H_M, R_MIN, RHO, RE_MAX = 8.085, 1.069e-3, 3e-9, 5e-9, 1024.0, 1.0
DIFFUSIVITY = {"S": 5.04e-10, "G": 6.76e-10}
V0 = 1.041  # the founder's reduced volume: α ≈ 0.027, σ ≈ 3.8 mN/m, k_v ≈ 70/s
RTOL = {"rtol": 1e-8, "atol_count": 1e-1}  # amendment 1's atol_count = 10⁷·rtol
OBSERVED = tuple(round(0.01 * k, 2) for k in range(1, 21))
HORIZON = 0.2


def episode_world(*, v0=V0, r_min=R_MIN, rho=RHO, division=False):
    """R1 with the pore law and the episode law (the landing-1 file's R1, its scaffolding too)."""
    w = r1.r1_world(pores=True, v0=v0, division=division)
    w["mechanics"].append({
        "law": PORE_EPISODE,
        "aqueous_friction_C": {"value": C_DRAG, "provenance": U},
        "solvent_viscosity_Pa_s": {"value": ETA_S, "provenance": U},
        "membrane_thickness_m": {"value": H_M, "provenance": U},
        "reseal_radius_m": {"value": r_min, "provenance": U},
        "liquid_density_kg_per_m3": {"value": rho, "provenance": U},
        "reynolds_max": {"value": RE_MAX, "provenance": U},
        "diffusivity_m2_per_s": {s: {"value": v, "provenance": U}
                                 for s, v in DIFFUSIVITY.items()},
    })  # fmt: skip
    return w


SHEAR = [{"index": 0, "kind": "shear", "k": 2, "times_s": [0.05]}]  # while R1's pore is open


def definition(w, *, horizon=HORIZON, observations=OBSERVED, seed=1, mode="single_lineage",
               schedules=None):  # fmt: skip
    d = r1.representation(w, horizon=horizon, observations=observations, integrator=RTOL,
                          mode=mode, seed=seed, schedules=schedules)  # fmt: skip
    d["execution"]["representation"]["integrator"]["step_limit"] = 10_000_000
    return d


# ------------------------------------------------------------------ the independent solve
def solve(w, opening, *, until, c=C_DRAG, dr_factor=1.0, numbers=True):
    """The sheet's one-vesicle episode (§2, §5.3, §6, §7; amendment 2's general convective heat),
    written here from the sheet alone and started from the engine's recorded opening (amendment 2,
    §A2.1): its time, V and counts; σ_open of that closed state, r_0 = Γ/σ + δr·`dr_factor`.
    y = [V, r, n_S, n_G, ∫Q, the leaks (convective S, G; diffusive S, G), the heats (friction,
    convection, diffusion, water), ∫J_w]; events: dr/dt = 0 downward (the peak), r = r_min upward
    (the arming), then r = r_min downward (the reseal), and with `numbers` the largest Re =
    ρQ/(πrη_s) and r/R (their time derivatives along the flow, downward). DOP853 at rtol 1e-12."""
    a_ref = r1.Q * w["founder"]["L@membrane"] / 2.0
    c_ext = w["mechanics"][0]["outside_osmolarity_mM"]["value"]  # mM = mol/m³
    k_el = w["mechanics"][1]["area_modulus_N_per_m"]["value"]
    kt, na = r1.KB * r1.T_K, r1.NA
    eta_m = r1.ETA  # η_m(T) = η₂₉₈ at T = 298.15 K
    outside = np.asarray([r1.BATH_MM, r1.TRACE_MM]) * na  # molecules per m³
    diff_coeff = np.asarray([DIFFUSIVITY["S"], DIFFUSIVITY["G"]])
    counts = opening["counts_by_place"]
    volume0 = opening["volume_m3"]

    def shape(v, r):
        radius = (3.0 * v / (4.0 * math.pi)) ** (1.0 / 3.0)
        alpha = (4.0 * math.pi * radius**2 - math.pi * r * r) / a_ref - 1.0
        return radius, k_el * max(0.0, alpha)

    radius0, sigma0 = shape(volume0, 0.0)
    r_c = r1.GAMMA / sigma0
    r0 = r_c + dr_factor * math.sqrt(kt / (math.pi * sigma0))

    def rhs(_, y):
        v, r, n = y[0], y[1], y[2:4]
        radius, sigma = shape(v, r)
        laplace = 2.0 * sigma / radius
        area_proj = 4.0 * math.pi * radius**2 - math.pi * r * r
        drive = kt * (n.sum() / v - na * c_ext) - laplace
        j_w = r1.L_P * area_proj * drive
        friction = 2.0 * eta_m + c * ETA_S * r
        dr = (sigma * r - r1.GAMMA) / friction
        q = r**3 * laplace / (3.0 * ETA_S)
        inside = n / v
        conv = q * inside
        g_d = 1.0 / (H_M / (math.pi * r * r) + 1.0 / (2.0 * r))
        diff = g_d * diff_coeff * (inside - outside)
        logs = np.log(inside / outside)
        heat_f = 2.0 * math.pi * (sigma * r - r1.GAMMA) ** 2 / (friction * kt)
        heat_c = q * laplace / kt + q * np.sum(inside * logs - inside + outside) + q * (
            na * c_ext - outside.sum())
        heat_d = np.sum(diff * logs)
        return np.concatenate(([j_w - q, dr], -(conv + diff), [q], conv, diff,
                               [heat_f, heat_c, heat_d, j_w * drive / kt, j_w]))  # fmt: skip

    def peak(_, y):
        radius, sigma = shape(y[0], y[1])
        return sigma * y[1] - r1.GAMMA

    def mark(_, y):
        return y[1] - R_MIN

    def slopes(t, y):  # d(r²σ/R)/dt and d(r/R)/dt, from the flow
        f = rhs(t, y)
        v, r = y[0], y[1]
        radius, sigma = shape(v, r)
        d_radius = f[0] / (4.0 * math.pi * radius**2)
        d_sigma = 0.0 if sigma <= 0 else k_el * (8.0 * math.pi * radius * d_radius
                                                 - 2.0 * math.pi * r * f[1]) / a_ref
        growth = (2.0 * r * f[1] * sigma + r * r * d_sigma) / radius
        aspect = f[1] / radius - r * d_radius / radius**2
        return growth - r * r * sigma * d_radius / radius**2, aspect

    def re_peak(t, y):
        return slopes(t, y)[0]

    def aspect_peak(t, y):
        return slopes(t, y)[1]

    peak.direction, mark.direction, mark.terminal = -1, 1, True
    re_peak.direction = aspect_peak.direction = -1
    start = np.zeros(14)
    start[:4] = [volume0, r0, counts["S@lumen"], counts["G@lumen"]]
    t0 = opening["time_s"]
    options = {"method": "DOP853", "rtol": 1e-12, "dense_output": True,
               "atol": [1e-30, 1e-24, 1e-3, 1e-5, 1e-30, *(1e-3,) * 4, *(1e-6,) * 4, 1e-30]}
    events = [peak, mark, re_peak, aspect_peak] if numbers else [peak, mark]
    first = solve_ivp(rhs, (t0, until), start, events=events, **options)
    if first.status != 1:  # never armed (the turn-back world): the whole span unarmed
        return first, None, r0
    armed = first.t_events[1][0]
    mark.direction = -1
    second = solve_ivp(rhs, (armed, until), first.y_events[1][0], events=events, **options)
    return first, second, r0


def extrema(first, second, index):
    """The solve's events of one kind (0 the radius's peak, 2 Re's, 3 r/R's), in time order."""
    return [*first.t_events[index], *(second.t_events[index] if second is not None else ())]


def pore_numbers(w, pieces, t, rho=RHO):
    """(Re, r/R) of the solve at time t: Re = ρQ/(πrη_s), Q = r³·2σ/(3η_s R), with the declared ρ
    (amendment 2, §A2.2)."""
    v, r = at(pieces, t)[:2]
    a_ref = r1.Q * w["founder"]["L@membrane"] / 2.0
    radius = (3.0 * v / (4.0 * math.pi)) ** (1.0 / 3.0)
    alpha = (4.0 * math.pi * radius**2 - math.pi * r * r) / a_ref - 1.0
    sigma = r1.K * max(0.0, alpha)
    q = r**3 * 2.0 * sigma / radius / (3.0 * ETA_S)
    return rho * q / (math.pi * r * ETA_S), r / radius


def peaks(first, second):
    """The solve's peaks (dr/dt = 0 downward), before and after the arming."""
    return extrema(first, second, 0)


def at(pieces, t):
    """The solve's state at time t, from whichever piece holds it."""
    first, second = pieces
    if second is not None and t >= second.t[0]:
        return second.sol(t)
    return first.sol(t)


# ------------------------------------------------------------------ R1's episode
@pytest.fixture(scope="module")
def episode():
    """R1-episode's run, and its run state as the books saw it (for the books' plants)."""
    w = episode_world(division=True)
    d = definition(w, schedules=SHEAR)
    spec = parse_spec(d)
    states, book = [], rate_equations._volume_book
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rate_equations, "_volume_book",
                      lambda state: states.append(state) or book(state))  # fmt: skip
        run = runner.run(spec)
    return w, spec, run, states[0]


def _opening(run, spec):
    names = [p.name for p in spec.model.world.places]
    (opening,) = [e for e in run.events if e["kind"] == "opening"]
    return opening | {"counts_by_place": dict(zip(names, opening["counts"], strict=True))}


def test_an_episode_opens_leaks_and_reseals_as_the_independent_solve(episode, tmp_path):
    w, spec, run, _ = episode
    assert run.status == "complete"
    opening = _opening(run, spec)
    (reseal,) = [e for e in run.events if e["kind"] == "reseal"]
    (record,) = run.statistics["pores"]["episodes"]
    kinds = [str(k) for k in run.rows["row_kind"]]
    events = [k for k in kinds if k not in ("observed",)]
    assert events == ["start", "opening", "peak", "reseal", "end"]
    t_open, t_end = opening["time_s"], reseal["time_s"]
    first, second, r0 = solve(w, opening, until=t_end + 0.01)
    assert opening["start_radius_m"] == pytest.approx(r0, rel=1e-12, abs=0.0)
    # The reseal's time, since the opening, and the peak's (the solve's own events)
    (t_reseal,) = second.t_events[1]
    duration = t_end - t_open
    assert abs(duration - (t_reseal - t_open)) <= 1e-6 * duration
    (t_peak,) = peaks(first, second)
    assert abs(record["peak_time_s"] - t_peak) <= 1e-9 + 1e-6 * (t_peak - t_open)
    assert record["peak_radius_m"] == pytest.approx(at((first, second), record["peak_time_s"])[1],
                                                    rel=1e-6, abs=0.0)  # fmt: skip
    # The largest Re (with the declared ρ) and the largest r/R, each refined, against the solve's
    # own extrema (amendment 2's scales, Re_max and 1/2); planted: ρ·1.01 in the solve
    pieces = (first, second)
    (t_re,) = extrema(first, second, 2)
    (t_aspect,) = extrema(first, second, 3)
    assert abs(record["largest_reynolds_time_s"] - t_re) <= 1e-9 + 1e-6 * (t_re - t_open)
    assert abs(record["largest_r_over_R_time_s"] - t_aspect) <= 1e-9 + 1e-6 * (t_aspect - t_open)
    re_ref, _ = pore_numbers(w, pieces, t_re)
    _, aspect_ref = pore_numbers(w, pieces, t_aspect)
    assert record["largest_reynolds"] == pytest.approx(re_ref, rel=1e-6, abs=1e-6 * RE_MAX)
    assert record["largest_r_over_R"] == pytest.approx(aspect_ref, rel=1e-6, abs=0.0)
    planted, _ = pore_numbers(w, pieces, t_re, rho=1.01 * RHO)
    assert abs(record["largest_reynolds"] - planted) > 100 * 1e-6 * planted
    # Every row inside the episode, at the engine's own times: r, V and the lumen's counts
    times = run.rows["row_time_s"]
    inside = [i for i, t in enumerate(times) if t_open < t < t_end]
    assert len(inside) >= 3  # the peak and the observations at 0.01 s
    radii = run.rows["pore_radius_m"][:, 0]
    counts = run.rows["counts"]
    names = [p.name for p in spec.model.world.places]
    s_at, g_at = names.index("S@lumen"), names.index("G@lumen")
    for i in inside:
        ref = at((first, second), times[i])
        assert radii[i] == pytest.approx(ref[1], rel=1e-6, abs=1e-6 * R_MIN), times[i]
        assert run.rows["volume_m3"][i, 0] == pytest.approx(ref[0], rel=1e-9, abs=0.0)
        assert counts[i, s_at] == pytest.approx(ref[2], rel=1e-8, abs=0.0)
        assert counts[i, g_at] == pytest.approx(ref[3], rel=1e-8, abs=0.0)
    # Each row's counts (amendment 5, §A5.6's n and n_x): the run's, and a peak row's its re-step's
    steps, located = run.rows["accepted_steps"], run.rows["crossings"]
    assert np.all(np.diff(steps) >= 0) and steps[-1] == run.statistics["accepted"]
    assert located[-1] == run.statistics["crossings"]
    peak = kinds.index("peak")
    assert steps[peak] > steps[peak - 1] and located[peak] > located[peak - 1]
    # The episode's books, at the engine's reseal: ∫Q, the leaks and the heats by channel
    ref = at((first, second), t_end)
    assert record["pore_out_m3"] == pytest.approx(ref[4], rel=1e-6, abs=0.0)
    leaked = record["leaked"]
    for j, (place, channel) in enumerate([("S@lumen", "convective"), ("G@lumen", "convective"),
                                          ("S@lumen", "diffusive"), ("G@lumen", "diffusive")]):
        assert leaked[place][channel] == pytest.approx(ref[5 + j], rel=1e-6, abs=0.0)
    for j, channel in enumerate(("friction", "convection", "diffusion", "water")):
        assert record["heat_kT"][channel] == pytest.approx(ref[9 + j], rel=1e-5, abs=0.0)
    assert record["water_in_m3"] == pytest.approx(ref[13], rel=1e-5, abs=0.0)
    for place in ("S@lumen", "G@lumen"):  # the cargo: Δn = −(convective + diffusive), no other
        assert abs(leaked[place]["other"]) <= 1e-9 * abs(leaked[place]["count_change"])
    # Planted: the solve at C·1.01 moves the reseal and every row's r far beyond their bands;
    # δr·10 moves the peak
    planted = solve(w, opening, until=t_end + 0.05, c=1.01 * C_DRAG, numbers=False)
    assert abs(duration - (planted[1].t_events[1][0] - t_open)) > 100 * 1e-6 * duration
    late = inside[-1]
    assert abs(radii[late] / at(planted[:2], times[late])[1] - 1.0) > 100 * 1e-6
    plant = peaks(*solve(w, opening, until=t_end + 0.01, dr_factor=10.0, numbers=False)[:2])[0]
    assert abs(record["peak_time_s"] - plant) > 100 * (1e-9 + 1e-6 * (t_peak - t_open))
    # The bookings: q_open the pore law's pair, q_settle against F6's closed form at the recorded
    # σ_open, r_0, A_ref and n_s, within 64 ε of its terms; q_reseal against its definition
    a_ref, sigma = opening["area_m2"], opening["sigma_N_per_m"]
    log_sites = math.log(a_ref) + opening["log_site_density_per_m2"]
    kt = r1.KB * r1.T_K
    quartic = r1.K * math.pi**2 * r0**4 / (2.0 * a_ref * kt)
    closed = 1.0 - log_sites - quartic
    eps = 2.0**-52
    assert abs(opening["settle_heat_kT"] - closed) <= 64 * eps * (1.0 + abs(log_sites) + quartic)
    assert abs(opening["settle_heat_kT"] - (closed + 1e-9)) > 64 * eps * (1.0 + abs(log_sites))
    sigma_beta = math.pi * r1.GAMMA**2 / kt
    assert opening["opening_heat_kT"] == pytest.approx(log_sites - sigma_beta / sigma, rel=1e-12)
    r_end = reseal["radius_m"]
    radius = (3.0 * reseal["volume_m3"] / (4.0 * math.pi)) ** (1.0 / 3.0)
    alpha_open = (4.0 * math.pi * radius**2 - math.pi * r_end**2) / a_ref - 1.0
    alpha_closed = 4.0 * math.pi * radius**2 / a_ref - 1.0
    rise = 0.5 * r1.K * a_ref * (alpha_closed**2 - alpha_open**2) / kt
    expected = 2.0 * math.pi * r_end * r1.GAMMA / kt - rise
    assert reseal["reseal_heat_kT"] == pytest.approx(expected, rel=1e-6, abs=0.0)
    assert abs(r_end / R_MIN - 1.0) <= 10 * 10 * RTOL["rtol"]
    # Every book closed, every channel's margin held
    assert run.ledger["closes"] and run.volume["closes"] and run.moieties["closes"]
    # The volume book with ∫Q, from the rows' own columns: it closes, and without ∫Q (planted) it
    # misses by the leak itself, far beyond its tolerance
    held = (np.where(run.rows["alive"], run.rows["volume_m3"], 0.0).sum(axis=1)
            + run.rows["volume_released_m3"] - run.rows["water_in_m3"])  # fmt: skip
    gap = np.abs(held + run.rows["pore_out_m3"] - held[0]) / held[0]
    assert gap.max() <= run.volume["tolerance"]
    assert np.abs(held - held[0]).max() / held[0] > 1e6 * run.volume["tolerance"]
    assert run.dissipation["holds"]
    assert "integral of Q" in run.volume["identity"]
    # H frozen at E_0 while the pore is open, E_1 drawn at the reseal (domain 7, key 0, counter 1)
    clock = run.rows["pore_clock_H"][:, 0]
    energy = opening["threshold_E"]
    assert all(clock[i] == energy for i in inside)
    assert clock[kinds.index("reseal")] == 0.0
    base = rate_equations._Run(spec).base_key
    _, e1 = pore_clock.threshold(base, 0, 1)
    assert reseal["next_threshold_E"] == e1
    entries = run.statistics["pores"]["vesicles"]
    assert [(e["counter"], e["fate"]) for e in entries] == [(0, "opened"), (1, "alive")]
    assert entries[1]["drawn_s"] == t_end and entries[1]["threshold_E"] == e1
    assert run.rows["pore_counter"][-1, 0] == 1
    assert record["end"]["fate"] == "resealed" and record["counter"] == 0
    # A shear while the pore is open is refused (the sheet's §8.6)
    (shear,) = [e for e in run.events if e["kind"] == "fission"]
    assert shear["outcome"] == "refused_open_pore" and t_open < shear["time_s"] < t_end
    # The record: run.json holds the episodes, rows.npz each slot's pore (a development run's
    # write_run once lacked the law's limit rule)
    rate_equations.write_run(tmp_path / "run", run)
    written = json.loads((tmp_path / "run" / "run.json").read_text())
    assert written["representation"]["statistics"]["pores"]["episodes"][0]["end"]["fate"] == (
        "resealed")
    with np.load(tmp_path / "run" / "rows.npz") as rows:
        assert np.isnan(rows["pore_radius_m"][0, 0]) and rows["pore_counter"][-1, 0] == 1


@pytest.mark.parametrize("plant", ["the printed convective heat", "a lumen-reading excess term"])
def test_the_world_s_own_check_ties_the_convective_heat_to_f_cont(episode, monkeypatch, plant):
    """The general convective heat (amendment 2, §A2.3) is what F_cont releases, and it is the
    ideal lumen's. Two plants the check must refuse: §7.3's printed form, without c_ext − Σ c_out,
    caught on R1's scaffolded bath (c_ext above the crossing species' Σ c_out by the lipid's trace
    and the pair); and an excess term that reads the lumen, ½·n_S·n_G/(n_S + n_G), test-only: no
    term of the family can read the lumen beside the permeating lumen (regular mixing reads the
    membrane; the osmotic lumen is refused under `permeating`; a lumen potential outside a shell),
    so this check is what guards the ideal-lumen form, where version 1 refused no world."""
    _, spec, run, _ = episode
    check = run.check["world"]["episode"]
    assert check["heat_identity"] <= rate_equations.EPISODE_RTOL
    assert check["radius_law"] <= rate_equations.EPISODE_RTOL
    assert check["channel_margin"] >= 0.0
    problem = rate_equations.Problem(spec)
    rng = np.random.default_rng(rate_equations.CHECK_SEED)
    if plant == "the printed convective heat":
        printed = pore_episode.convection_heat

        def convection_heat(q, laplace_pa, inside, outside, bath, kT, xp):  # §7.3's printed form
            return printed(q, laplace_pa, inside, outside, xp.sum(outside, axis=-1), kT, xp)

        monkeypatch.setattr(pore_episode, "convection_heat", convection_heat)
    else:
        ideal = problem.free_energy
        s_at, g_at = (int(i) for i in problem.lumen_places)

        def free_energy(n, xp=None, terms=None):  # F_cont with a lumen-reading excess term
            out = ideal(n) if terms is None else ideal(n, terms=terms)
            return out + 0.5 * n[s_at] * n[g_at] / (n[s_at] + n[g_at])

        monkeypatch.setattr(problem, "free_energy", free_energy)
    with pytest.raises(ConfigError, match="the channels' heats are not the flows' release"):
        rate_equations.episode_check(problem, rng)


def test_a_planted_burst_releases_the_vesicle_from_its_open_state(episode, monkeypatch):
    """Inside the domain r never reaches R/2 (module docstring), so the release from the open state
    is shown at a planted terminal fraction, r_term = R/100, on the same compiled world: the
    burst's lysis (cause pore) books q = −(F_cont(after) − F_cont(open)) + w_r, its edge included,
    and every book closes."""
    _, spec, _, _ = episode
    monkeypatch.setattr(pore_episode, "TERMINAL_FRACTION", 0.01)
    run = runner.run(spec)
    assert run.status == "lysed"
    (record,) = run.statistics["pores"]["episodes"]
    assert record["end"]["fate"] == "ruptured" and record["reseal_heat_kT"] is None
    lysis = run.events[-1]
    assert lysis["kind"] == "lysis" and lysis["cause"] == "pore" and lysis["open"]
    radius = (3.0 * lysis["volume_released_m3"] / (4.0 * math.pi)) ** (1.0 / 3.0)
    assert record["end"]["radius_m"] == pytest.approx(0.01 * radius, rel=1e-7)
    assert record["peak_radius_m"] == record["end"]["radius_m"]  # the extremum at the end
    assert run.ledger["closes"] and run.volume["closes"] and run.moieties["closes"]
    entries = run.statistics["pores"]["vesicles"]
    assert [(e["counter"], e["fate"]) for e in entries] == [(0, "opened")]


def test_a_run_stops_at_the_reynolds_bound(episode, monkeypatch):
    """Re above Re_max stops the run `outside_domain` (the sheet's §7.5), the episode ending so:
    shown at a planted bound, Re_max = 10⁻², on the same compiled world (the declared ρ's own use
    is the main row's largest Re, against the solve's)."""
    _, spec, _, _ = episode
    monkeypatch.setattr(rate_equations._program(spec)["problem"], "re_max", 1e-2)
    run = runner.run(spec)
    assert run.status == "outside_domain" and run.statistics["stop_reason"] == "reynolds"
    (record,) = run.statistics["pores"]["episodes"]
    assert record["end"]["fate"] == "outside_domain"
    assert record["end"]["time_s"] - record["opening"]["time_s"] < 1e-4
    assert run.ledger["closes"] and run.volume["closes"]
    assert str(run.rows["row_kind"][-1]) == "outside_domain"


@pytest.mark.parametrize("book", ["volume", "moiety"])
def test_an_episode_world_s_book_refuses_a_defect_of_twice_its_bound(episode, book):
    """Amendment 5, §A5.1-§A5.2: in an episode world each linear book holds every row to
    max(1e-12, ε(4N + 2n_c)·S), N the run's accepted steps, S its components' largest total over
    its scale and n_c the terms of its total; a defect of twice that bound, sized from the honest
    run's own N and S and injected once inside the episode (from its first observed row on, as a
    defect in the state persists), is refused by the engine's own book at its own bound."""
    _, _, run, state = episode
    times = [r[1] for r in state.rows]
    kinds = [r[0] for r in state.rows]
    (opening,) = [e for e in run.events if e["kind"] == "opening"]
    first = next(i for i, (k, t) in enumerate(zip(kinds, times, strict=True))
                 if k == "observed" and t > opening["time_s"])  # fmt: skip
    (episode,) = run.statistics["pores"]["episodes"]
    assert times[first] < episode["end"]["time_s"] and run.statistics["accepted"] == state.accepted
    planted = copy.copy(state)
    if book == "volume":
        honest = run.volume
        bound = rate_equations.rounding_tolerance(state, honest["magnitude"], honest["terms"])
        assert honest["tolerance"] == bound and honest["largest_relative_gap"] <= bound
        defect = 2.0 * bound * max(1.0, honest["initial_m3"] * state.p.rho0)  # the book's scale
        planted.rows = [r if i < first else (*r[:7], r[7] | {"volume_out": r[7]["volume_out"]
                                                             + defect})
                        for i, r in enumerate(state.rows)]  # fmt: skip
        refused = rate_equations._volume_book(planted)
        assert not refused["closes"] and refused["largest_relative_gap"] > bound
        assert refused["tolerance"] == pytest.approx(bound, rel=1e-6)
    else:
        honest = run.moieties
        (entry,) = [m for m in honest["by_moiety"] if m["name"] == "s"]
        bound = rate_equations.rounding_tolerance(state, entry["magnitude"], entry["terms"])
        assert entry["tolerance"] == bound and entry["largest_relative_drift"] <= bound
        assert honest["closes"] and honest["tolerance"] <= bound
        s_at = [pl.name for pl in state.world.places].index("S@lumen")
        total = float(state.p.moieties[list(state.p.moiety_names).index("s")]
                      @ state.rows[0][2][: state.p.P])  # the s moiety's T(0): lumen and pool
        defect = 2.0 * bound * max(1.0, abs(total))

        def shifted(y):
            y = y.copy()
            y[s_at] += defect
            return y

        planted.rows = [r if i < first else (r[0], r[1], shifted(r[2]), *r[3:])
                        for i, r in enumerate(state.rows)]  # fmt: skip
        refused = rate_equations._books(planted)[1]
        (bad,) = [m for m in refused["by_moiety"] if m["name"] == "s"]
        assert not refused["closes"] and bad["largest_relative_drift"] > bad["tolerance"]
        assert bad["tolerance"] == pytest.approx(bound, rel=1e-6)


def test_the_episode_law_reads_the_pore_law_s_line_tension_and_friction(episode):
    """One Γ for the barrier and the edge, one η_m for the opening's damping and the open pore."""
    _, spec, _, _ = episode
    problem = rate_equations.Problem(spec)
    _, gamma, e_a, eta = pore_nucleation.parameters(spec.model.world)
    assert problem.gamma == gamma == r1.GAMMA
    assert problem.eta_m == pore_nucleation.eta_m(r1.T_K, e_a, eta) == r1.ETA
