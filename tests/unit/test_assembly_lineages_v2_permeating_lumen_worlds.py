"""cells.assembly_representation.rate_equations@1 under `lumen_volume: permeating` (FR-39 Phase B,
landing 1; docs/VESICLE_PORES_PHASE_B_LAWS.md, tagged fr39-phase-b-laws-2026-11-28): the permeating
lumen and the linear stretch law, cells.assembly_mechanics.permeating_lumen@1 and
area_elasticity@1, beyond R1's swelling. R1's swelling, its twin and its 32 slots are in
test_assembly_lineages_v2_permeating_lumen.py, whose builders (R1's world, the representation and
the independent solve) this file reads.

Identities, closed forms and that independent solve, never the acceptance's references, which are
code-blind and kept apart (PLAN §8):
- **the double limit** (the sheet's §2.4, R1-limit): K × 10⁵ against the landed osmotic lumen's
  own closed forms on the same counts (planted: K unscaled, from the solve);
- **the shear:** the admission v ≤ k^(−1/2) on v = V/V_sph(A_ref), the mean split of V, the work
  (k − 1)·C_close of a floppy parent, and the dilute bound's stop (outside_domain) as the lumen
  concentrates (planted: the split's V not split, which the volume book refuses);
- **a composed world** (a join, a permeant, a membrane conversion that changes A_ref, regular
  mixing and the transition-state factor): it crosses α = 0 (a restart) and stops outside_domain
  at α_max, with its books and margins closed;
- **the world's own check** of the mechanics (planted: the drive off by 10⁻⁶, F_el without its ½,
  the water's heat negated).
Split from test_assembly_lineages_v2_permeating_lumen.py by subject on 29 November 2026 (D224),
since the whole measured 108 s cold, over tier 2's 90 s cap: it compiles four worlds with a volume
coordinate (the stiff limit, the floppy split, the composed world with its own check, and the
population's shear), which no other file's fixtures build. It measured 109 s cold on one core,
CPU 13 at load average 24, where the whole took 173 s, so about 68 s at the landing's conditions;
about 29 s of it is the first compile both parts now pay.
"""

import math

import jax
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.models.assembly_lineages_v2 import (
    AREA_ELASTICITY,
    BILAYER_GEOMETRY,
    IDEAL_MIXING,
    MASS_ACTION,
    MEMBRANE_PERMEATION,
    PERMEATING_LUMEN,
    PHASE_EXCHANGE,
    REGULAR_MIXING,
    SHARED_POOL,
    TRANSITION_STATE,
    area_elasticity,
    lumen,
    permeating_lumen,
    rate_equations,
    runner,
)
from tests.unit.test_assembly_lineages_v2_permeating_lumen import (
    C0_MM,
    CLOSE,
    L_P,
    L_P_PROVENANCE,
    LOOSE,
    NA,
    T_K,
    TRACE_MM,
    K,
    Q,
    U,
    lipids,
    lumen_counts,
    r1_world,
    representation,
    solve,
    species,
)

jax.config.update("jax_enable_x64", True)


# ------------------------------------------------------------------ the double limit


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
