"""cells.assembly_mechanics.pore_episode@1's stops and its population (FR-39 Phase B, landing 2;
docs/VESICLE_PORES_PHASE_B_LAWS.md §7.5, §8.4 and §10, with amendments 1-3), beside
test_assembly_lineages_v2_pore_episode.py, whose R1-episode world this file reads:
- **the turn-back stop:** a pore that turns back below r_0 before arming (a declared r_min of 4 µm,
  above the pore's peak, near 3.3 µm) stops the run `outside_domain`, the episode ending so;
- **two slots** that open at their own draws, each its own episode, every book closed.
A new file (D224): the lead's 90 s limit for a tier-2 file splits the episode's tests in two; this
half compiles two (d) worlds with an open pore. 83 to 94 s on two CPUs at a load of 5 to 11 (29
November 2026; tier 2, the round's quiet measurement to come), mostly the two compiles.
"""

import pytest

from cells.definitions.specs import parse_spec
from cells.models.assembly_lineages_v2 import SHARED_POOL, pore_clock, rate_equations, runner
from tests.unit.test_assembly_lineages_v2_pore_episode import definition, episode_world


def test_a_pore_that_turns_back_before_arming_stops_the_run():
    """A pore that turns back below r_0 before arming (its r_min above its peak) stops the run
    `outside_domain` (amendment 1, §A1.6), the episode ending with that fate at r_0."""
    spec = parse_spec(definition(episode_world(r_min=4e-6)))
    run = runner.run(spec)
    assert run.status == "outside_domain" and run.statistics["stop_reason"] == "turnback"
    (record,) = run.statistics["pores"]["episodes"]
    assert record["end"]["fate"] == "outside_domain" and record["peak_radius_m"] < 4e-6
    assert record["end"]["radius_m"] == pytest.approx(record["opening"]["start_radius_m"],
                                                      rel=1e-6)  # fmt: skip
    assert run.ledger["closes"] and run.volume["closes"]


def test_two_slots_open_at_their_own_draws_each_its_own_episode():
    """A population of two R1-episode founders: each opens at its own threshold, H frozen while
    its pore is open, and no shear or clock of one reads the other's pore."""
    w = episode_world()
    vesicle = {n: w["founder"].pop(n) for n in ("L@membrane", "S@lumen", "G@lumen")}
    w["founder"] |= {n: 0 for n in vesicle}
    w["population"] = {"structure": SHARED_POOL, "slots": 2,
                       "founders": [dict(vesicle) for _ in range(2)]}
    spec = parse_spec(definition(w, mode="population", horizon=0.3,
                                 observations=(0.1, 0.2, 0.3)))  # fmt: skip
    run = runner.run(spec)
    assert run.status == "complete"
    openings = [e for e in run.events if e["kind"] == "opening"]
    assert sorted(e["slot"] for e in openings) == [0, 1]
    episodes = run.statistics["pores"]["episodes"]
    assert [e["slot"] for e in episodes] == [e["slot"] for e in openings]
    for e in openings:
        _, energy = pore_clock.threshold(rate_equations._Run(spec).base_key, e["key"], 0)
        assert e["threshold_E"] == energy
    assert run.ledger["closes"] and run.volume["closes"] and run.moieties["closes"]
    assert run.dissipation["holds"]
