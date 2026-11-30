"""The definition of cells.model.assembly_lineages@2 (OL1): parse, round trip, and every refusal.

Structural only: nothing here computes a rate or a free energy (the lead's ruling of 17 November
2026: no numerical output of OL1's laws until the references' design is committed).

Each claim with a planted error it must catch (D187):
- a world parses, and its definition is a fixed point of parse and to_dict, with a stable world id
  (planted: a value changed changes the id);
- every convention is a named token with no default (planted: each token dropped in turn; a
  reserved, an unknown and a disallowed combination);
- D152's rules for steps: at most 3 molecules a side, positive integer counts, conserved moieties,
  no step that changes nothing, places that exist, and a locus that matches the places (planted:
  one breach each);
- the free-energy terms: the ideal term first and once; regular mixing with a symmetric, finite
  chi of zero diagonal over membrane species (planted: a diagonal, a pool species, a pair twice);
- the rate factor: catalysts of the condensed phase only (§0.2a), each pair once, ddG in its
  domain; a GARD law (hosted by @1) cannot be named (planted: each);
- the founder lists every finite place, and holds a membrane molecule under kept and extinct;
- a membrane place on both sides of a step parses under the multinomial measure, and under @1's
  only in a world declared `world_role: probe` (§0.2b rule 8: singular at N = r, +inf there);
  planted: the same step in a world without the role, and a role of another value;
- one declaration, two executions: D152's species and passive reaction entries parse here with
  `phase` in place of `sites` and their values carried unchanged;
- world_role comes only from a registered world file: the reader passes it on, the probe driver adds
  nothing to a world record, and a world the parser refuses is recorded (planted: a driver that adds
  the role);
- a registered refusal world is parsed under the probed pair its `refused_under` names, and rule 8
  refuses it there (planted: the first pair, under which it is an ordinary world);
- every run of the ladder (OL1-4b) has its own stream identity over all rungs and both pairs, as the
  references' design requires ("none shared"; planted: lineage word = the run's index on every
  rung, which repeats across rungs);
- OL5's registered OL2 and OL3 inputs (validation/ool/references/designs, as the references'
  export gives them): the reader maps every world and run, which the parser admits, adding no key
  the mapping does not name; and the parser refuses each of the 22 registered declarations
  (planted: a sigma_max whose missing source took the default provenance would be admitted,
  against the ruling of 22 November 2026; a world key the reader added is caught);
- FR-56 (D430; docs/LIPID_TEMPERATURE_FOOTPRINT_DESIGN.md §7): a preparation's (temperature, area)
  rows resolve at the parse into the integer k(T). A1: the parse, the round trip and every
  refusal by name, each planted as a declaration, with the pore law's refusal planted away. A2: the
  world at T is, leaf by leaf over layout, tables and structure, the world declared at k(T), and
  its controls (no rows, equal areas, T at the first row) are the undeclared world (planted: one
  species' rows applied to all, two species' rows swapped, and the reference integers left in
  place_quanta, in step_quanta or in the lumen term). A3: each preparation's integers, as literals
  of its own arithmetic (planted: the slope's sign, T in °C after the range check, a flat pair
  taken for the reference, another lipid's consistent entry). A4: each preparation's rows at the
  other's temperatures, a control that they are different declarations. Host only: parses,
  layouts and tables, no rate and no compile.
"""

import copy
import dataclasses
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.models.assembly_lineages import GARD_PAIR_CONSISTENT
from cells.models.assembly_lineages_v2 import (
    BILAYER_GEOMETRY,
    IDEAL_MIXING,
    MASS_ACTION,
    MEMBRANE_PERMEATION,
    MODEL_ID,
    OSMOTIC_LUMEN,
    PHASE_EXCHANGE,
    PORE_NUCLEATION,
    PRESCRIBED_SHELL,
    SHARED_POOL,
    conventions,
    model,
    records,
)
from cells.models.assembly_lineages_v2 import geometry as geometry_rules
from cells.models.assembly_lineages_v2 import spec as v2_spec
from tests.assembly_lineage_v2_fixtures import definition, step, world
from validation.tissue import species_reactions_fixtures as d152


def parsed(the_world, **kw):
    return parse_spec(definition(the_world, **kw))


def refused(the_world, match):
    with pytest.raises(ConfigError, match=match):
        parsed(the_world)


def test_a_world_parses_and_its_definition_is_a_fixed_point():
    spec = parsed(world())
    data = spec.to_dict()
    again = parse_spec(data)
    assert again == spec and again.to_dict() == data and again.fingerprint == spec.fingerprint
    assert data["model"]["id"] == MODEL_ID
    names = [p.name for p in spec.model.world.places]
    assert names == [
        "L@pool", "S@pool", "F@pool", "L@membrane", "P@membrane", "D@membrane", "L@lumen",
        "S@lumen",
    ]  # fmt: skip
    # Planted: one value changed (a step's rate) changes the world's id and the fingerprint.
    other = world()
    other["steps"][0]["forward_rate_per_s"] = 11.0
    changed = parsed(other)
    assert v2_spec.world_id(changed.model.world) != v2_spec.world_id(spec.model.world)
    assert changed.fingerprint != spec.fingerprint


@pytest.mark.parametrize("token", sorted(conventions.TOKENS))
def test_every_convention_is_declared_with_no_default(token):
    planted = world()
    del planted["conventions"][token]
    refused(planted, "every token is declared, with no default")


def test_reserved_unknown_and_disallowed_tokens_are_refused():
    refused(world(conventions={"free_energy_form": "continuum"}), "reserved for the deterministic")
    refused(world(conventions={"membrane_kinetics": "area_on_m"}), "membrane_kinetics is one of")
    refused(world(measure="multinomial_less_one", last="reversible"), "last_molecule 'reversible'")
    refused(world(measure="multinomial", last="extinct"), "last_molecule 'extinct'")
    planted = world()
    planted["conventions"]["extra"] = "x"
    refused(planted, "unknown=\\['extra'\\]")
    for measure, last in (
        ("multinomial", "kept"),
        ("multinomial", "reversible"),
        ("multinomial_less_one", "kept"),
        ("multinomial_less_one", "extinct"),
    ):
        spec = parsed(world(measure=measure, last=last, lumen=False, catalysis=False))
        assert spec.model.world.conventions.offset == conventions.OFFSET[measure]  # fmt: skip


def _with_step(entry, the_world=None):
    out = the_world or world()
    out["steps"].append(entry)
    return out


def test_d152_rules_for_steps_are_kept():
    refused(_with_step(step("four", {"L": 4}, {"D": 1}, 1.0, phase="membrane")), "4 reactant")
    refused(_with_step(step("four_out", {"D": 1}, {"L": 4}, 1.0, phase="membrane")), "4 product")
    refused(_with_step(step("same", {"L": 1}, {"L": 1}, 1.0, phase="membrane")), "changes nothing")
    refused(_with_step(step("half", {"L": 1.5}, {"D": 1}, 1.0, phase="membrane")), "positive int")
    refused(_with_step(step("unbalanced", {"L": 1}, {"P": 1}, 1.0, phase="membrane")), "moieties")
    refused(_with_step(step("nowhere", {"Q@pool": 1}, {"L@membrane": 1}, 1.0, locus="membrane")),
            "not a declared place")  # fmt: skip
    refused(_with_step(step("wrong", {"L@pool": 1}, {"L@membrane": 1}, 1.0, locus="pool")),
            "span phases, so its locus is the membrane")  # fmt: skip
    refused(_with_step(step("inside", {"S@pool": 2}, {"S@pool": 1, "S@lumen": 1}, 1.0,
                            locus="lumen")), "span phases")  # fmt: skip
    planted = world()
    planted["steps"].append(copy.deepcopy(planted["steps"][0]))
    refused(planted, "step IDs are unique")
    planted = world()
    planted["steps"][0]["law"] = "cells.exchange.reservoir_exchange@1"
    refused(planted, "law is one of")


def test_the_free_energy_terms_are_refused_out_of_form():
    planted = world()
    planted["free_energy"].reverse()
    refused(planted, "first, exactly once")
    planted = world()
    planted["free_energy"].append({"law": "cells.free_energy.ideal_mixing@1"})
    refused(planted, "first, exactly once")
    for pair, match in ((["L", "L"], "zero diagonal"), (["L", "S"], "not a membrane species")):
        planted = world()
        planted["free_energy"][1]["chi_kT"].append({"pair": pair, "chi": 1.0})
        refused(planted, match)
    planted = world()
    planted["free_energy"][1]["chi_kT"].append({"pair": ["P", "L"], "chi": 1.0})
    refused(planted, "listed twice")
    planted = world()
    planted["free_energy"][1]["chi_kT"][0]["chi"] = float("inf")
    refused(planted, "finite number")


def test_the_rate_factor_is_refused_out_of_its_scope():
    planted = world()
    planted["rate_factor"]["catalysing_phase"] = "lumen"
    refused(planted, "the catalysing phase is the membrane in OL1")
    planted = world()
    planted["rate_factor"]["entries"][0]["catalyst"] = "S"
    refused(planted, "is not a species of the membrane")
    planted = world()
    planted["rate_factor"]["entries"].append(dict(planted["rate_factor"]["entries"][0]))
    refused(planted, "listed twice")
    planted = world()
    planted["rate_factor"]["entries"][0]["ddG_kT"] = -31.0
    refused(planted, "ddG_kT is in")
    planted = world()
    planted["rate_factor"]["law"] = GARD_PAIR_CONSISTENT  # Hosted by @1: not this family's.
    refused(planted, "is not a cells.rate_factor_law@2 of cells.model.assembly_lineages@2")
    # A factor on a step wholly in the pool or wholly in the lumen (the lead's ruling of 20
    # November); one on a step through the wall (pool to lumen) stays admitted.
    entry = {"catalyst": "P", "step": "make_L", "ddG_kT": 0.4}
    planted = world()
    planted["rate_factor"]["entries"].append(entry)
    refused(planted, "lies wholly in the pool")
    planted = world()
    planted["phases"]["lumen"]["species"].append("F")
    planted["founder"]["F@lumen"] = 0
    planted["steps"].append(step("make_L_inside", {"F": 1}, {"L": 1}, 0.1, phase="lumen"))
    planted["rate_factor"]["entries"].append(dict(entry, step="make_L_inside"))
    refused(planted, "lies wholly in the lumen")
    planted = world()
    planted["rate_factor"]["entries"].append(dict(entry, step="permeate_S"))
    parsed(planted)


def test_the_founder_and_the_measure_s_refusals():
    planted = world()
    del planted["founder"]["S@pool"]
    refused(planted, "missing=\\['S@pool'\\]")
    planted = world()
    planted["founder"]["F@pool"] = 3
    refused(planted, "unknown=\\['F@pool'\\]")
    for last in ("kept", "extinct"):
        planted = world(measure="multinomial_less_one" if last == "extinct" else "multinomial",
                        last=last, catalysis=False)  # fmt: skip
        planted["founder"].update({"L@membrane": 0, "P@membrane": 0, "D@membrane": 0})
        refused(planted, "holds at least one molecule")
    empty = world(last="reversible")
    empty["founder"].update({"L@membrane": 0, "P@membrane": 0, "D@membrane": 0})
    assert parsed(empty).model.world.conventions.last_molecule == "reversible"
    # P on both sides: a P catalyses L + P -> D, written out (2 P + L -> D + P, balanced).
    both = step("catalysed", {"P": 2, "L": 1}, {"D": 1, "P": 1}, 1.0, phase="membrane")
    assert parsed(_with_step(copy.deepcopy(both), world(lumen=False))).model.world.steps[-1]
    one = world(measure="multinomial_less_one", lumen=False, catalysis=False)
    refused(_with_step(copy.deepcopy(both), copy.deepcopy(one)), "§0.2b rule 8")  # Planted.
    probe = _with_step(copy.deepcopy(both), copy.deepcopy(one))
    probe["world_role"] = "probe"
    spec = parsed(probe)
    assert spec.model.world.role == "probe" and spec.model.world.steps[-1].id == "catalysed"
    assert spec.to_dict()["model"]["world"]["world_role"] == "probe"  # It is part of the world.
    plain = parsed(world(lumen=False))
    assert "world_role" not in plain.to_dict()["model"]["world"]
    other = copy.deepcopy(probe)
    other["world_role"] = "run"  # Planted: a role of another value.
    refused(other, "world_role is probe")


def test_the_experiment_and_execution_are_refused_out_of_form():
    data = definition(world())
    del data["experiment"]["trace"]
    with pytest.raises(ConfigError, match="missing=\\['trace'\\]"):
        parse_spec(data)
    data = definition(world(), molecules=10)  # Below the founder's largest count (50).
    with pytest.raises(ConfigError, match="molecule_capacity"):
        parse_spec(data)
    data = definition(world())
    data["model"]["world"]["units"]["time"] = "nominal"
    with pytest.raises(ConfigError, match="physical units"):
        parse_spec(data)


def test_one_declaration_d152_s_entries_parse_with_their_values_unchanged():
    """D152's species and passive reaction entries, as its own fixtures write them, parse here with
    `phase` in place of `sites` (and no `factors`): stoichiometry, rate constant, potential and
    moieties are carried unchanged (SHARED_INVENTORY_REACTIONS_DESIGN §2.1; the design note
    §2.3)."""
    entries = [
        d152.species("A", moieties={"x": 1}, mu=-0.5),
        d152.species("B", moieties={"x": 1}, mu=0.25),
        d152.species("C", moieties={"x": 2}, mu=-2.0),
    ]
    reaction = d152.passive("bind", "all", {"A": 1, "B": 1}, {"C": 1}, 3.5)
    assert reaction["law"] == d152.PASSIVE
    the_world = world(lumen=False, regular=False, catalysis=False, held=False)
    the_world["species"] += entries
    the_world["phases"]["pool"]["species"] += [{"id": n, "kind": "finite"} for n in "ABC"]
    the_world["founder"].update({"A@pool": 3, "B@pool": 4, "C@pool": 0})
    here = {k: v for k, v in reaction.items() if k not in ("sites", "factors")}
    here.update(phase="pool", law=MASS_ACTION)
    the_world["steps"].append(here)
    spec = parsed(the_world)
    bound = spec.model.world.steps[-1]
    assert dict(bound.reactants) == {"A@pool": 1, "B@pool": 1}
    assert dict(bound.products) == {"C@pool": 1}
    assert bound.forward_rate_per_s == reaction["forward_rate_per_s"] and bound.locus == "pool"
    by_id = {s.id: s for s in spec.model.world.species}
    for entry in entries:
        assert by_id[entry["id"]].mu_solution == entry["standard_mu_RT"]
        assert dict(by_id[entry["id"]].moieties) == entry["moieties"]


def registered_world(*, role=None):
    """A minimal registered world (the references' format, ool_references.world@1): a membrane of
    A, B and C, with A + B + C -> C + C (C on both sides: rule 8's step under @1's measure)."""
    species = [
        {"id": n, "moieties": m, "standard_mu_RT": {"bilayer": {"float": mu}}}
        for n, m, mu in (("A", {"a": 1}, 0.0), ("B", {"b": 1}, 0.0), ("C", {"a": 1, "b": 1}, -0.7))
    ]
    out = {
        "format": "ool_references.world@1",
        "units": {"time": "s"},
        "temperature_K": 298.15,
        "standard_concentration_mM": {"float": 1.0},
        "phases": {"membrane": {"kind": "condensed"}},
        "species": species,
        "places": [{"species": n, "phase": "membrane"} for n in "ABC"],
        "regular_mixing_chi": [],
        "steps": [
            {"id": "r", "law": MASS_ACTION, "locus": "membrane",
             "reactants": {"A@membrane": 1, "B@membrane": 1, "C@membrane": 1},
             "products": {"C@membrane": 2}, "forward_rate_per_s": {"float": 1.0},
             "transition_state_factor": []}
        ],
        "initial_state": {"A@membrane": 2, "B@membrane": 2, "C@membrane": 1},
    }  # fmt: skip
    if role is not None:
        out["world_role"] = role
    return out


def added_keys(registered, definition):
    """World keys a definition carries that its registered file does not state (none may be)."""
    world = definition["model"]["world"]
    stated = {"units", "conventions", "species", "phases", "steps", "free_energy", "founder"}
    stated |= (
        {"rate_factor"} if any(s["transition_state_factor"] for s in registered["steps"]) else set()
    )
    stated |= {"world_role"} if "world_role" in registered else set()
    return set(world) - stated


def test_world_role_comes_only_from_the_registered_file(tmp_path):
    """§0.2b rule 8: the role is the registered world's own declaration; the reader passes it on as
    it is, and the probe driver adds nothing to a world record. A world the parser refuses is
    recorded with the parser's message (planted: a driver that adds the role)."""
    from validation.assembly_lineages_v2 import probes

    pair = ("multinomial_less_one", "extinct")
    for role in (None, "probe"):
        source = registered_world(role=role)
        made = probes._definition(source, pair, horizon=1.0, events=1, row_every=1)
        assert added_keys(source, made) == set()
        assert made["model"]["world"].get("world_role") == role
    planted = probes._definition(registered_world(), pair, horizon=1.0, events=1, row_every=1)
    planted["model"]["world"]["world_role"] = "probe"  # Planted: the driver adds the role.
    assert added_keys(registered_world(), planted) == {"world_role"}
    # Without the role, rule 8 refuses the world, and the refusal is recorded, not raised.
    without = probes._definition(registered_world(), pair, horizon=1.0, events=1, row_every=1)
    assert probes._parsed_or_refusal(tmp_path / "a", without, {"role": "test"}) is None
    message = json.loads((tmp_path / "a" / "refused.json").read_text())["message"]
    assert "§0.2b rule 8" in message
    with_role = probes._definition(registered_world(role="probe"), pair, horizon=1.0, events=1,
                                   row_every=1)  # fmt: skip
    spec = probes._parsed_or_refusal(tmp_path / "b", with_role, {"role": "test"})
    assert spec is not None and spec.model.world.role == "probe"


def test_a_refusal_world_is_parsed_under_the_pair_it_names(tmp_path):
    from validation.assembly_lineages_v2 import probes

    source = registered_world() | {"refused_under": {"condensed_measure": "multinomial_less_one"}}
    assert probes.refusal_pair(source) == ("multinomial_less_one", "extinct")
    assert probes.refusal_pair(registered_world()) == probes.PAIRS[0]
    (tmp_path / "inputs" / "refusals").mkdir(parents=True)
    (tmp_path / "inputs" / "refusals" / "singular.world.json").write_text(json.dumps(source))
    probes.refusals(tmp_path / "inputs", tmp_path / "out")
    (entry,) = json.loads((tmp_path / "out" / "refusals" / "refusals.json").read_text())["results"]
    assert entry["refused"] and "§0.2b rule 8" in entry["message"]
    assert entry["conventions"]["condensed_measure"] == "multinomial_less_one"
    planted = probes._definition(source, probes.PAIRS[0], horizon=1.0, events=1, row_every=1)
    assert parse_spec(planted).model.world.role is None  # Planted: the first pair admits it.


def test_every_ladder_run_has_its_own_stream_identity():
    from validation.assembly_lineages_v2 import probes

    spec = parse_spec(definition(world()))
    blocks = [(r, p) for r in range(len(probes.WB_RUNGS)) for p in range(len(probes.PAIRS))]

    def identities(specs):
        return [json.dumps(v2_spec.stream_identity(s), sort_keys=True) for s in specs]

    made = [i for rung, pair in blocks for i in identities(probes.wb_specs(spec, rung, pair))]
    assert len(made) == len(blocks) * probes.WB_RUNS == len(set(made))
    assert probes.wb_lineages(0, 0) == tuple(range(probes.WB_RUNS))  # the first block as before
    shared = [dataclasses.replace(spec, execution=dataclasses.replace(spec.execution, lineage=w))
              for w in range(probes.WB_RUNS)]  # fmt: skip
    planted = [i for _ in blocks for i in identities(shared)]  # Planted: index on every rung.
    assert len(set(planted)) == probes.WB_RUNS < len(planted)  # shared across rungs: caught


REGISTERED2 = Path(__file__).resolve().parents[2] / "validation" / "ool" / "references" / "designs"
KERNEL_WORLDS2 = ("ol2_wa", "ol2_wa_diffusion", "ol2_closed", "ol2_two")
WORLD_KEYS2 = {"units", "conventions", "species", "phases", "steps", "free_energy", "founder",
               "geometry", "population", "division"}  # fmt: skip


def registered2(name):
    """A registered OL2/OL3 document as OL5's export gives it: its free-text description and the
    role tags on a founder's vesicles removed (the export's two removed fields, not inputs)."""
    document = json.loads((REGISTERED2 / name).read_text())
    document.pop("description", None)
    for vesicle in (document.get("founder") or {}).get("vesicles") or []:
        vesicle.pop("role", None)
    return document


def test_the_registered_ol2_and_ol3_inputs_map_and_every_declaration_is_refused():
    """OL5's probe roles (FORMAT_OL2.md): every registered world and run maps and parses, with no
    key beyond the mapping's; each of the 22 declarations is refused by the parser, the reader
    raising for none. Parse only: no rate is computed."""
    from validation.assembly_lineages_v2 import probes2
    from validation.assembly_lineages_v2 import registered as reader

    settings = {"experiment": probes2.PROBE_EXPERIMENT, "execution": probes2.EXECUTION}
    division = registered2("ol3_division.json")["worlds"]
    for name in KERNEL_WORLDS2:
        document = registered2(f"{name}.world2.json")
        vesicle = 0 if "vesicles" in document["founder"] else None
        made = reader.definition2(document, vesicle=vesicle, **settings)
        assert set(made["model"]["world"]) <= WORLD_KEYS2
        parse_spec(made)
    runs = sorted(REGISTERED2.glob("*_run.json"))
    assert len(runs) == 6
    for path in runs:
        run = registered2(path.name)
        made = reader.definition2(registered2(f"{run['world']}.world2.json"), run=run,
                                  division=division.get(run["world"]), **settings)  # fmt: skip
        assert set(made["model"]["world"]) <= WORLD_KEYS2
        assert parse_spec(made).execution.mode == run["mode"]
    planted = copy.deepcopy(made)
    planted["model"]["world"]["registered_units"] = {}  # Planted: a key the reader added.
    assert not set(planted["model"]["world"]) <= WORLD_KEYS2
    declarations = sorted((REGISTERED2 / "refusals2").glob("*.json"))
    assert len(declarations) == 22
    for path in declarations:
        document = registered2(f"refusals2/{path.name}")
        if document["format"] == reader.RUN_FORMAT2:
            made = reader.definition2(registered2(f"{document['world']}.world2.json"),
                                      run=document, division=division.get(document["world"]),
                                      **settings)  # fmt: skip
        else:
            made = reader.definition2(document, **settings)
        with pytest.raises(ConfigError):
            parse_spec(made)
    # sigma_max's source (§0.2c rule 8, as ruled): a missing one passes through as no provenance.
    sourceless = registered2("refusals2/refuse_sigma_max_without_source.world2.json")
    made = reader.definition2(sourceless, **settings)
    sigma = made["model"]["world"]["geometry"]["sigma_max_N_per_m"]
    assert "provenance" not in sigma
    with pytest.raises(ConfigError, match="sigma_max_N_per_m is"):
        parse_spec(made)
    sigma["provenance"] = reader.provenance2(sourceless)  # Planted: the default put in its place.
    parse_spec(made)


# ------------------------------------------------- FR-56: a footprint that follows the temperature
# Rows A1-A4 of the design note's §7. POPC's two preparations, each its own rows, never averaged
# (D344, D351): the areas per molecule per leaflet are the note's §1, with their sources' errors in
# the comments (they judge nothing here). The expected integers are each row's own arithmetic at
# q = 0.1 Å², written as literals: identities of the declaration, not predictions.
QUANTUM = 1e-21  # m², 0.1 Å²
SCATTERING = {  # Kučerka, Nieh and Katsaras 2011 (doi:10.1016/j.bbamem.2011.07.022)
    "quanta": 643,
    "source": "doi:10.1016/j.bbamem.2011.07.022, POPC at 30 and 50 °C",
    "rows": [[303.15, 6.43e-19], [323.15, 6.73e-19]],  # 64.3 ± 1.3 and 67.3 ± 1.3 Å²
}
NMR = {  # Leftin et al. 2014 (doi:10.1016/j.bpj.2014.07.044)
    "quanta": 604,
    "source": "doi:10.1016/j.bpj.2014.07.044, POPC at 28 and 48 °C",
    "rows": [[301.15, 6.04e-19], [321.15, 7.05e-19]],  # 60.4 ± 3.6 and 70.5 ± 4.2 Å²
}
FR56 = "unsourced; FR-56's test"


def rows_entry(preparation, rows=None, **changes):
    """A species' area entry with one preparation's rows; its first row is the sourced area."""
    rows = copy.deepcopy(rows if rows is not None else preparation["rows"])
    entry = {"quanta": preparation["quanta"], "provenance": "sourced", "sourced_m2": rows[0][1],
             "source": preparation["source"], "thermal_rows": rows}  # fmt: skip
    return entry | changes


def fixed(quanta):
    return {"quanta": quanta, "provenance": FR56}


def vesicle(t, areas, *, sigma_max=1e3, population=False):
    """An osmotic vesicle for FR-56's rows: L and P join its membrane from the pool, L becomes D
    inside it, and S enters its lumen beside an impermeant I. `areas` gives each membrane species'
    entry; the floor (2572 quanta) is a fixed area, as §0.2c rule 5 has it."""

    def made(name, moieties, **mu):
        return {"id": name, "moieties": moieties, "standard_mu_RT": mu, "catalogue": None,
                "evidence": None}  # fmt: skip

    def join(name):
        return {"id": f"join_{name}", "locus": "membrane", "reactants": {f"{name}@pool": 1},
                "products": {f"{name}@membrane": 1}, "law": PHASE_EXCHANGE,
                "insertion_velocity_m_per_s": {"value": 2e-9, "provenance": FR56}}  # fmt: skip

    out = {
        "units": {"time": "s", "temperature_K": t, "standard_concentration_mM": 1000.0},
        "conventions": {"free_energy_form": "discrete", "condensed_measure": "multinomial",
                        "membrane_kinetics": "count_on_m", "lumen_volume": "osmotic",
                        "empty_catalyst_phase": "uncatalysed", "last_molecule": "kept",
                        "exchange_encounter": "insertion_area"},  # fmt: skip
        "species": [made("L", {"l": 1}, solution=0.0, bilayer=-2.0),
                    made("P", {"p": 1}, solution=0.0, bilayer=-2.5),
                    made("D", {"l": 1}, solution=0.0, bilayer=-2.2),
                    made("S", {"s": 1}, solution=0.0), made("I", {"i": 1}, solution=0.0)],
        "phases": {"pool": {"volume_L": 1e-22, "species": [
                       {"id": name, "kind": "finite"} for name in ("L", "P", "D", "S", "I")]},
                   "membrane": {"species": ["L", "P", "D"]}, "lumen": {"species": ["S", "I"]}},
        "steps": [join("L"), join("P"),
                  {"id": "iso", "phase": "membrane", "reactants": {"L": 1}, "products": {"D": 1},
                   "law": MASS_ACTION, "forward_rate_per_s": 0.5},
                  {"id": "entry", "locus": "membrane", "reactants": {"S@pool": 1},
                   "products": {"S@lumen": 1}, "law": MEMBRANE_PERMEATION,
                   "permeability_m_per_s": {"value": 5e-10, "provenance": FR56}}],
        "free_energy": [{"law": IDEAL_MIXING}, {"law": OSMOTIC_LUMEN, "outside_osmolarity_mM":
                                                {"value": 1000.0, "provenance": FR56}}],
        "founder": {"L@pool": 4, "P@pool": 4, "D@pool": 0, "S@pool": 3, "I@pool": 0,
                    "L@membrane": 40, "P@membrane": 30, "D@membrane": 10, "S@lumen": 1,
                    "I@lumen": 2},
        "geometry": {"law": BILAYER_GEOMETRY, "area_quantum_m2": QUANTUM,
                     "area_per_leaflet": copy.deepcopy(areas),
                     "vesicle_floor": {"quanta": 2572, "provenance": FR56},
                     "closure_cost_kT": {"value": 25.0, "provenance": FR56},
                     "sigma_max_N_per_m": {"value": sigma_max, "provenance": FR56}},
    }  # fmt: skip
    if population:  # two founders of a shared pool, the pool's counts kept
        inside = {k: out["founder"][k] for k in
                  ("L@membrane", "P@membrane", "D@membrane", "S@lumen", "I@lumen")}  # fmt: skip
        out["population"] = {"structure": SHARED_POOL, "slots": 3,
                             "founders": [inside, dict(inside, **{"L@membrane": 44})]}  # fmt: skip
        out["founder"] |= {k: 0 for k in inside}
    return out


def vesicle_spec(t, areas, **kw):
    d = definition(vesicle(t, areas, **kw), molecules=256)
    if kw.get("population"):
        d["execution"]["mode"] = "population"
    return parse_spec(d)


def leaves(value, path):
    """(path, array) of every leaf of a layout or tables, in field order."""
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        for name, item in zip(value._fields, value, strict=True):
            yield from leaves(item, f"{path}.{name}")
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            yield from leaves(item, f"{path}[{i}]")
    else:
        yield path, np.asarray(value)


def differing(a, b):
    """The leaves of two specs' layouts and tables that differ in dtype, shape or bytes, and
    "structure" if the compile keys differ."""
    out = []
    for name, of in (("layout", model.layout), ("tables", model.tables)):
        x, y = dict(leaves(of(a), name)), dict(leaves(of(b), name))
        out += [k for k in sorted(set(x) | set(y)) if k not in x or k not in y
                or (x[k].dtype, x[k].shape, x[k].tobytes()) != (y[k].dtype, y[k].shape,
                                                                y[k].tobytes())]  # fmt: skip
    return out + (["structure"] if model.structure(a) != model.structure(b) else [])


def k_at(t, entry, q=None):
    """k(T) of L, declared by `entry`, in a vesicle at t (the parse's own integer), on the
    quantum q (QUANTUM unless given)."""
    areas = {"L": entry, "P": fixed(604), "D": fixed(700)}
    w = vesicle(t, areas)
    if q is not None:
        w["geometry"]["area_quantum_m2"] = q
    spec = parse_spec(definition(w, molecules=256))
    return dict((n, k) for n, k, *_ in spec.model.world.geometry[1]["area_per_leaflet"])["L"]


WARM = 313.15  # 40 °C, inside both preparations' rows
AT_WARM = {"L": fixed(658), "P": fixed(665), "D": fixed(700)}  # A3's literals at 40 °C
WITH_ROWS = {"L": rows_entry(SCATTERING), "P": rows_entry(NMR), "D": fixed(700)}
GEOMETRY_QUANTA = "layout.geometry[0]"  # place_quanta, kernel.GEOMETRY_FIELDS' first
STEP_QUANTA = "layout.geometry[2]"
LUMEN_QUANTA = "layout.terms[0][1]"  # the osmotic lumen term's quanta


def test_rows_parse_round_trip_and_write_back_their_declaration():
    """A1's round trip: the definition is a fixed point; the writer returns the declared quanta and
    rows, not k(T); the world's id is its own, not the world's declared at k(T)."""
    spec = vesicle_spec(WARM, WITH_ROWS)
    data = spec.to_dict()
    again = parse_spec(data)
    assert again == spec and again.to_dict() == data and again.fingerprint == spec.fingerprint
    written = data["model"]["world"]["geometry"]["area_per_leaflet"]
    assert written["L"] == rows_entry(SCATTERING) and written["P"] == rows_entry(NMR)
    assert written["D"] == fixed(700)
    direct = vesicle_spec(WARM, AT_WARM)
    assert v2_spec.world_id(spec.model.world) != v2_spec.world_id(direct.model.world)
    assert spec.fingerprint != direct.fingerprint
    record = records.world_record(spec.model.world)["derived"]["geometry"]["footprints"]
    assert record["temperature_K"] == WARM and record["law"] == geometry_rules.ROWS_LAW
    assert record["species"]["D"] == {"footprint": "fixed", "quanta": 700}
    scattering = record["species"]["L"]
    assert (scattering["footprint"], scattering["quanta"], scattering["declared_quanta"]) == (
        "rows",
        658,
        643,
    )
    assert scattering["bracket_K"] == [303.15, 323.15]
    assert scattering["area_m2"] == pytest.approx(6.58e-19, rel=1e-15, abs=0)
    assert scattering["alpha_per_K"] == pytest.approx((67.3 / 64.3 - 1) / 20, rel=1e-12, abs=0)
    assert record["species"]["P"]["quanta"] == 665


def _no_sourced(areas):
    del areas["L"]["sourced_m2"], areas["L"]["source"]


def _flat_rows(rows):
    return [[t, rows[0][1]] for t, _ in rows]


def _keeps_w(areas):
    """A species E of L's declared area, with no rows, that L becomes: the step keeps W at the
    declared quanta and loses 15 quanta at 40 °C."""
    areas["E"] = fixed(643)


EXACT_Q = 2.0**-70  # m²: an area that is a whole number of quanta is exact in binary


def exact_entry(quanta, change):
    """An entry on EXACT_Q whose rows change by `change` quanta over 20 K (exact doubles)."""
    rows = [[303.15, quanta * EXACT_Q], [323.15, (quanta + change) * EXACT_Q]]
    return {"quanta": quanta, "provenance": "sourced", "sourced_m2": rows[0][1],
            "source": "FR-56's test: exact quanta", "thermal_rows": rows}  # fmt: skip


def exact_quantum(w):
    w["geometry"]["area_quantum_m2"] = EXACT_Q


ROWS_REFUSALS = {
    "rows without the sourced area and source": (
        lambda a: _no_sourced(a), WARM, "thermal_rows come with its sourced_m2 and source"),
    "an unknown key beside them": (
        lambda a: a["L"].update(thermal_row=a["L"].pop("thermal_rows")), WARM,
        "sourced_m2 and source together"),
    "one row": (lambda a: a["L"]["thermal_rows"].pop(), WARM, "at least two rows"),
    "rows that are not a list": (
        lambda a: a["L"].update(thermal_rows={"303.15": 6.43e-19}), WARM, "at least two rows"),
    "a row that is not a pair": (
        lambda a: a["L"]["thermal_rows"][1].append(1.0), WARM,
        "thermal_rows\\[1\\] is \\[temperature_K, area_m2\\]"),
    "rows that do not rise": (
        lambda a: a["L"]["thermal_rows"].reverse(), WARM, "rise strictly in temperature"),
    "two rows at one temperature": (
        lambda a: a["L"]["thermal_rows"][1].__setitem__(0, 303.15), WARM, "rise strictly"),
    "an area that is not positive": (
        lambda a: a["L"]["thermal_rows"][1].__setitem__(1, 0.0), WARM, "finite and positive"),
    "a boolean temperature": (
        lambda a: a["L"]["thermal_rows"][1].__setitem__(0, True), WARM, "a finite number"),
    "another entry's rows (a first row that is not the sourced area)": (
        lambda a: a["L"].update(thermal_rows=copy.deepcopy(NMR["rows"])), WARM,
        "first thermal row is its reference"),
    "rows in degrees Celsius": (
        lambda a: a["L"].update(thermal_rows=[[30.0, 6.43e-19], [50.0, 6.73e-19]]), WARM,
        "outside 200 to 400 K: the rows are in kelvin"),
    "a world in degrees Celsius": (lambda a: None, 40.0, "temperature_K, 40 K, is outside 200"),
    "a world outside the rows": (
        lambda a: None, 302.15, "302.15 K, is outside the rows, 303.15 to 323.15 K"),
    "a step that keeps W at the declared quanta and not at k(T)": (
        _keeps_w, WARM, "step iso_E keeps the footprint W"),
    "an unknown key beside the rows": (
        lambda a: a["L"].update(bogus=1), WARM, "thermal_rows come with its sourced_m2 and source"),
    "k(T) below one quantum": (
        lambda a: a["L"]["thermal_rows"][1].__setitem__(1, 1e-22), 323.15,
        "k\\(323.15 K\\) is 0 quanta, outside 1 to 1048576"),
    "a quantum just coarser than the 2% rule (q = 2^-70, a change of 24 quanta)": (
        lambda a: a.update(L=exact_entry(760, 24), P=fixed(604)), WARM, "half a quantum",
        exact_quantum),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(ROWS_REFUSALS))
def test_every_rows_refusal_is_by_name(name):
    """A1: each refusal of the note's §7, planted as a declaration."""
    plant, t, match, *edit = ROWS_REFUSALS[name]
    areas = copy.deepcopy(WITH_ROWS)
    plant(areas)
    w = vesicle(t, areas)
    for change in edit:  # a row that also edits the world (its quantum)
        change(w)
    if "E" in areas:
        w["species"].append(
            {
                "id": "E",
                "moieties": {"l": 1},
                "standard_mu_RT": {"solution": 0.0, "bilayer": -2.1},
                "catalogue": None,
                "evidence": None,
            }
        )
        w["phases"]["pool"]["species"].append({"id": "E", "kind": "finite"})
        w["phases"]["membrane"]["species"].append("E")
        w["founder"] |= {"E@pool": 0, "E@membrane": 0}
        w["steps"].append(
            {
                "id": "iso_E",
                "phase": "membrane",
                "reactants": {"L": 1},
                "products": {"E": 1},
                "law": MASS_ACTION,
                "forward_rate_per_s": 0.5,
            }
        )
    refused(w, match)


def test_the_bounds_and_the_coarse_quantum_are_refused_by_name():
    """A1: the 2% rule (q = 1e-19 m²: half a quantum, 0.5 Å², against 2% of 3.0 Å²) and the bound
    on k(T) (a declared integer near 2²⁰ that the rows carry past it), each with its control."""
    coarse = vesicle(WARM, {"L": rows_entry(SCATTERING, quanta=6), "P": fixed(6), "D": fixed(7)})
    coarse["geometry"]["area_quantum_m2"] = 1e-19
    coarse["geometry"]["vesicle_floor"]["quanta"] = 24
    refused(coarse, "half a quantum, 5e-20 m², is above 2% of the change")
    coarse["geometry"]["area_per_leaflet"]["L"]["thermal_rows"] = _flat_rows(SCATTERING["rows"])
    parsed(coarse)  # Control: equal areas have no change for the rounding to misstate.
    q = 6.2e-25  # 6.43e-19 m² is 1,037,097 quanta; 6.73e-19 m² would be 1,085,484 > 2**20
    big = vesicle(323.15, {"L": rows_entry(SCATTERING, quanta=1037097), "P": fixed(10**6),
                           "D": fixed(10**6)})  # fmt: skip
    big["geometry"]["area_quantum_m2"] = q
    big["founder"].update({"L@membrane": 1, "P@membrane": 0, "D@membrane": 0})
    big["geometry"]["vesicle_floor"]["quanta"] = 1
    refused(big, "k\\(323.15 K\\) is 1085484 quanta, outside 1 to 1048576")
    big["units"]["temperature_K"] = 303.15
    parsed(big)  # Control: at the first row it is the declared integer.


def test_the_2_percent_rule_is_exact_at_its_limit(monkeypatch):
    """A1: on exact quanta (q = 2^-70), the 2% rule is decided in rational arithmetic: a change of
    25 quanta, whose 2% is exactly half a quantum, is admitted, and 24 quanta refused. Planted:
    the constant loosened x2, which admits 24."""
    at_limit = vesicle(WARM, {"L": exact_entry(760, 25), "P": fixed(604), "D": fixed(700)})
    exact_quantum(at_limit)
    parsed(at_limit)
    below = vesicle(WARM, {"L": exact_entry(760, 24), "P": fixed(604), "D": fixed(700)})
    exact_quantum(below)
    refused(below, "half a quantum")
    monkeypatch.setattr(geometry_rules, "COARSE", 2 * geometry_rules.COARSE)  # Planted.
    parsed(below)  # caught: the refused row parses


def test_rows_beside_the_pore_law_are_refused_until_a_qualification_covers_them(monkeypatch):
    """A1, the lead's ruling (D430): rows beside the pore law, which a tension hold needs, are
    refused by name; with the refusal planted away the same world parses, so the row bites."""
    w = vesicle(WARM, WITH_ROWS, sigma_max=0.02)  # σ from F, below σ_β/4 (the sheet's §2)
    w["hazard"] = {"law": PORE_NUCLEATION, **{k: {"value": v, "provenance": FR56} for k, v in (
        ("nu_A", 1e10), ("gamma_N", 11e-12), ("E_A_J_per_mol", 27e3),
        ("eta_298_Pa_s_m", 3e-10))}}  # fmt: skip
    refused(w, f"thermal_rows beside {PORE_NUCLEATION}")
    held = definition(w, molecules=256)  # and beside a tension hold, which reads the pore law
    held["experiment"]["tension_holds"] = [{"index": 0, "sigma_N_per_m": 5e-3, "start_s": 0.0,
                                            "end_s": 0.5}]  # fmt: skip
    with pytest.raises(ConfigError, match="and so beside a tension hold"):
        parse_spec(held)
    w_fixed = copy.deepcopy(w)
    w_fixed["geometry"]["area_per_leaflet"] = copy.deepcopy(AT_WARM)
    parsed(w_fixed)  # Control: the pore law with fixed footprints.
    monkeypatch.setattr(geometry_rules, "rows_refusals", lambda world: None)  # Planted.
    assert parsed(w).model.world.hazard[0] == PORE_NUCLEATION


def test_a_shell_takes_no_rows():
    """A1: a prescribed shell declares no area_per_leaflet at all, rows included (FR-21)."""
    w = world()
    w["conventions"]["lumen_volume"] = "declared"
    w["geometry"] = {"law": PRESCRIBED_SHELL, "area_m2": {"value": 1e-15, "provenance": FR56},
                     "area_per_leaflet": {"L": rows_entry(SCATTERING)}}  # fmt: skip
    refused(w, "a prescribed shell declares no area_per_leaflet")


def test_the_rows_world_is_the_world_declared_at_k_t_leaf_by_leaf(monkeypatch):
    """A2: four twins, leaf by leaf over layout, tables and structure, and a population's."""
    # 1. No rows: nothing is added, so the undeclared world is the world it was (D148).
    plain = vesicle_spec(WARM, AT_WARM)
    assert "thermal" not in plain.model.world.geometry[1]
    assert geometry_rules.footprints(plain.model.world) is None
    assert "footprints" not in records.world_record(plain.model.world)["derived"]["geometry"]
    assert all(
        "thermal_rows" not in e
        for e in plain.to_dict()["model"]["world"]["geometry"]["area_per_leaflet"].values()
    )
    # 2. Equal areas: the zero coefficient is the undeclared world, with its own id.
    flat = {"L": rows_entry(SCATTERING, _flat_rows(SCATTERING["rows"])), "P": fixed(604),
            "D": fixed(700)}  # fmt: skip
    undeclared = {"L": fixed(643), "P": fixed(604), "D": fixed(700)}
    for t in (303.15, WARM, 323.15):
        assert differing(vesicle_spec(t, flat), vesicle_spec(t, undeclared)) == []
    assert (v2_spec.world_id(vesicle_spec(WARM, flat).model.world)
            != v2_spec.world_id(vesicle_spec(WARM, undeclared).model.world))  # fmt: skip
    # 3. T at the first row: the declared integer, so the undeclared world.
    first = {"L": rows_entry(SCATTERING), "P": fixed(604), "D": fixed(700)}
    assert differing(vesicle_spec(303.15, first), vesicle_spec(303.15, undeclared)) == []
    # 4. Two species with different rows and one without, against the world declared at k(T).
    warm, direct = vesicle_spec(WARM, WITH_ROWS), vesicle_spec(WARM, AT_WARM)
    assert differing(warm, direct) == []
    assert differing(vesicle_spec(WARM, WITH_ROWS, population=True),
                     vesicle_spec(WARM, AT_WARM, population=True)) == []  # fmt: skip
    # The plants, each a code fault the twin must see (the note's §7).
    tables = geometry_rules._at_temperature

    def one_to_all(areas, found, q, w):  # Planted: L's rows for every species.
        return tables(areas, {name: found["L"] for name, *_ in areas}, q, w)

    def swapped(areas, found, q, w):  # Planted: L's and P's rows exchanged.
        return tables(areas, {"L": found["P"], "P": found["L"]}, q, w)

    for plant, leaf in ((one_to_all, GEOMETRY_QUANTA), (swapped, GEOMETRY_QUANTA)):
        monkeypatch.setattr(geometry_rules, "_at_temperature", plant)
        assert leaf in differing(vesicle_spec(WARM, WITH_ROWS), direct)
        monkeypatch.undo()
    declared = {"L": 643, "P": 604, "D": 700}
    place_quanta = geometry_rules.place_quanta

    def on_reference(world, capacity):
        out = place_quanta(world, capacity)
        if world.geometry[1].get("thermal"):  # the rows world only; its twin is unchanged
            for i, place in enumerate(world.places):
                if place.phase == "membrane":
                    out[i] = declared[place.species]
        return out

    def lumen_on_reference(world, capacity):
        if sys._getframe(1).f_globals["__name__"].endswith(".lumen"):
            return on_reference(world, capacity)
        return place_quanta(world, capacity)

    monkeypatch.setattr(geometry_rules, "place_quanta", on_reference)  # Planted: every reader.
    assert {GEOMETRY_QUANTA, STEP_QUANTA, LUMEN_QUANTA} <= set(differing(warm, direct))
    monkeypatch.setattr(geometry_rules, "place_quanta", lumen_on_reference)  # Planted: the lumen.
    assert differing(warm, direct) == [LUMEN_QUANTA]
    monkeypatch.undo()
    geometry_layout = model.geometry_layout

    def stale_steps(world, P, R, place):  # Planted: step_quanta from the declared integers.
        out = list(geometry_layout(world, P, R, place))
        if not world.geometry[1].get("thermal"):
            return tuple(out)
        quanta = np.zeros(P, dtype=np.int64)
        quanta[: len(world.places)] = [declared.get(p.species, 0) if p.phase == "membrane" else 0
                                       for p in world.places]  # fmt: skip
        _, alpha, beta = model.entries(world, R)
        out[2] = np.sum(quanta[place] * (beta - alpha), axis=1).astype(np.int64)
        return tuple(out)

    monkeypatch.setattr(model, "geometry_layout", stale_steps)
    assert differing(warm, direct) == [STEP_QUANTA]


# A3: (temperature, the preparation, its declared integer at q = 0.1 Å², and the source's own
# area there, Å²): each line through two points reproduces both, so this tests the code and the
# declaration, not the physics. 40 °C is 64.3 + 3.0/2 = 65.8 Å² and 60.4 + 10.1·12/20 = 66.46 Å².
IDENTITIES = [
    (303.15, SCATTERING, 643, 64.3), (323.15, SCATTERING, 673, 67.3),
    (313.15, SCATTERING, 658, None), (301.15, NMR, 604, 60.4), (321.15, NMR, 705, 70.5),
    (313.15, NMR, 665, None),
]  # fmt: skip
# The declared integer's authority at the reference: on EXACT_Q, 600.5 quanta is an exact tie, at
# which either integer may be declared (§0.2c rule 4); the declared 601 holds at the first row, and
# a row's own tie elsewhere rounds to even (650.5 to 650).
TIE = {"quanta": 601, "source": "FR-56's test: a reference at a tie",
       "rows": [[303.15, 600.5 * 2.0**-70], [323.15, 650.5 * 2.0**-70]]}  # fmt: skip
TIES = [(303.15, TIE, 601), (323.15, TIE, 650)]
# A three-row table, two pairs: 64.3, 67.3 and 67.3 Å² at 30, 40 and 50 °C (each pair's change is
# 3.0 Å² or none, so the 2% rule passes). At 34 °C it is 65.5 Å², and at 45 °C 67.3 Å², a flat pair
# away from the first area: 673 quanta, not the declared 643.
THREE = {"quanta": 643, "source": "FR-56's test: a three-row table",
         "rows": [[303.15, 6.43e-19], [313.15, 6.73e-19], [323.15, 6.73e-19]]}  # fmt: skip


@pytest.mark.parametrize("t, preparation, expected, row", IDENTITIES)
def test_each_preparation_s_rows_give_its_own_integers(t, preparation, expected, row):
    """A3: on exact quanta. Where the source tabulates an area, the integer is within half a
    quantum of it (the rounding); the source's ± is beside it in the table and judges nothing."""
    k = k_at(t, rows_entry(preparation))
    assert k == expected
    if row is not None:
        assert abs(k * 0.1 - row) <= 0.05 + 1e-9


@pytest.mark.parametrize("t, preparation, expected", TIES)
def test_the_declared_integer_holds_at_the_reference_and_a_tie_rounds_to_even(
    t, preparation, expected, monkeypatch
):
    """A3: the declared integer's authority at the reference, at an exact tie (601, where the
    nearest-even rule gives 600), and a row's own tie elsewhere to even. Planted: the reference
    rounded like any other temperature, which gives 600."""
    assert k_at(t, rows_entry(preparation), q=2.0**-70) == expected
    if t == 303.15:

        def no_authority(self, t_, declared, q):  # Planted: the reference rounded too
            return int((self.area(t_) / Decimal(q)).to_integral_value(rounding="ROUND_HALF_EVEN"))

        monkeypatch.setattr(geometry_rules.ThermalRows, "quanta", no_authority)
        assert k_at(t, rows_entry(preparation), q=2.0**-70) == 600  # caught: 601 expected


def test_a_three_row_table_and_the_identities_plants(monkeypatch):
    """A3: the three-row table (an interior row's own area, each pair its own line, a flat pair
    away from the first area), and the plants, each caught on an integer."""
    three = rows_entry(THREE)
    assert [k_at(t, three) for t in (303.15, 307.15, 313.15, 318.15, 323.15)] == [
        643,
        655,
        673,
        673,
        673,
    ]

    def record_at(t):  # the footprints record's entry for L at t
        areas = {"L": three, "P": fixed(604), "D": fixed(700)}
        return geometry_rules.footprints(vesicle_spec(t, areas).model.world)["species"]["L"]

    interior = record_at(313.15)  # an exact interior row: the first pair that holds it
    assert interior["bracket_K"] == [303.15, 313.15] and interior["quanta"] == 673
    assert interior["alpha_per_K"] == pytest.approx((6.73e-19 / 6.43e-19 - 1) / 10, rel=1e-12,
                                                    abs=0)  # fmt: skip
    bracket = geometry_rules.ThermalRows.bracket

    def last_pair(self, t):  # Planted: the last pair that holds t, not the first
        i = bracket(self, t)
        return i + 1 if i is not None and i + 2 < len(self.rows) and self.rows[i + 1][0] == t else i

    monkeypatch.setattr(geometry_rules.ThermalRows, "bracket", last_pair)
    planted = record_at(313.15)
    assert planted["bracket_K"] == [313.15, 323.15] and planted["alpha_per_K"] == 0.0  # caught
    monkeypatch.undo()
    area = geometry_rules.ThermalRows.area

    def flat_is_reference(self, t, declared, q):  # Planted: any flat pair taken as the first area.
        i = self.bracket(t)
        if self.rows[i][1] == self.rows[i + 1][1]:
            return declared
        return quanta(self, t, declared, q)

    quanta = geometry_rules.ThermalRows.quanta
    monkeypatch.setattr(geometry_rules.ThermalRows, "quanta", flat_is_reference)
    assert k_at(318.15, three) == 643  # caught: 673 expected
    monkeypatch.undo()

    def interpolated(sign=1.0, celsius=0.0):
        def planted(self, t):
            i = self.bracket(t)
            (t0, a0), (t1, a1) = self.rows[i], self.rows[i + 1]
            if t in (t0, t1):
                return area(self, t)
            slope = (Decimal(a1) - Decimal(a0)) / (Decimal(t1) - Decimal(t0))
            return Decimal(a0) + Decimal(sign) * slope * (Decimal(t - celsius) - Decimal(t0))

        return planted

    for plant, found in ((interpolated(sign=-1.0), 628), (interpolated(celsius=273.15), 248)):
        monkeypatch.setattr(geometry_rules.ThermalRows, "area", plant)
        assert k_at(313.15, rows_entry(SCATTERING)) == found  # caught: 658 expected
        monkeypatch.undo()
    # Planted: another preparation's whole entry, consistent in itself, under the scattering's
    # source. Nothing in the engine compares a source, so only the integers move.
    other = rows_entry(NMR, source=SCATTERING["source"])
    assert [k_at(t, other) for t in (303.15, 313.15)] == [614, 665]  # caught: 643 and 658


def test_each_preparation_s_rows_at_the_other_s_temperatures():
    """A4: a control that the two are different declarations: the scattering rows at 48 °C give
    670 against the NMR's own 705, and the NMR rows at 30 °C 614 against the scattering's 643
    (67.0 and 61.41 Å²). Each is refused outside its own rows."""
    assert k_at(321.15, rows_entry(SCATTERING)) == 670
    assert k_at(303.15, rows_entry(NMR)) == 614
    for t, preparation in ((301.15, SCATTERING), (323.15, NMR)):
        areas = {"L": rows_entry(preparation), "P": fixed(604), "D": fixed(700)}
        refused(vesicle(t, areas), "is outside the rows")


# -------------------------------------------- FR-60: a scheduled change of a state's energy
# Rows H1-H3 of the design note's §7 (docs/STATE_ENERGY_WORK_DESIGN.md; D430): host only, parses,
# segment arrays and the kernel's own rates; no compile.
LN2, LN3 = math.log(2.0), math.log(3.0)


def carrier(d=0.0, founder=(1, 0), steps=None):
    """One carrier in a pool, A <-> B, with B d above A; an inert wall molecule M keeps the
    membrane non-empty (last_molecule kept)."""
    sp = [species_v("A", {"c": 1}, solution=0.0), species_v("B", {"c": 1}, solution=d),
          species_v("M", {"m": 1}, bilayer=0.0)]  # fmt: skip
    pool = [{"id": "A", "kind": "finite"}, {"id": "B", "kind": "finite"}]
    founder_ = {"A@pool": founder[0], "B@pool": founder[1], "M@membrane": 1}
    out = {"units": {"time": "s", "temperature_K": 296.15, "standard_concentration_mM": 1000.0},
           "conventions": dict(world()["conventions"]), "species": sp,
           "phases": {"pool": {"volume_L": 1e-21, "species": pool},
                      "membrane": {"species": ["M"]}},
           "steps": steps or [step("flip", {"A": 1}, {"B": 1}, 1.0, phase="pool")],
           "free_energy": [{"law": IDEAL_MIXING}], "founder": founder_}  # fmt: skip
    return out


def species_v(name, moieties, **mu):
    return {"id": name, "moieties": moieties, "standard_mu_RT": mu, "catalogue": None,
            "evidence": None}  # fmt: skip


def change(sets, times=(10.0, 20.0), index=0):
    return {"index": index, "kind": "potential_change", "times_s": list(times),
            "external_kT": [copy.deepcopy(s) for s in sets]}  # fmt: skip


def with_change(the_world, sets, *, horizon=30.0, mode=None, times=(10.0, 20.0), more=()):
    d = definition(the_world, horizon=horizon)
    d["experiment"]["schedules"] = [change(sets, times), *more]
    if mode is not None:
        d["execution"]["mode"] = mode
    return d


def test_a_potential_change_parses_round_trips_and_writes_its_declaration():
    """H1: the declaration's round trip, its sets in place order, the operator among the run's
    components, a change at the horizon and one of size zero admitted (a paired control)."""
    d = with_change(carrier(), [{"B@pool": LN3}, {}])
    spec = parse_spec(d)
    (schedule,) = spec.experiment.schedules
    assert schedule.kind == "potential_change" and schedule.sets == ((("B@pool", LN3),), ())
    again = parse_spec(spec.to_dict())
    assert again == spec and again.fingerprint == spec.fingerprint
    assert spec.to_dict()["experiment"]["schedules"] == d["experiment"]["schedules"]
    assert model.components(spec)["operators"] == ["cells.operator.potential_change@1"]
    assert (
        "cells.operator.potential_change@1"
        not in model.components(parse_spec(definition(carrier())))["operators"]
    )  # written only where declared
    parse_spec(with_change(carrier(), [{"B@pool": LN3}, {}], times=(10.0, 30.0)))  # the horizon
    parse_spec(with_change(carrier(), [{}, {}]))  # size zero: +0.0, only the crossing redrawn
    two = carrier()
    two["phases"]["pool"]["species"].append({"id": "C", "kind": "finite"})
    two["species"].append(species_v("C", {"c": 1}, solution=0.5))
    two["founder"]["C@pool"] = 0
    order = parse_spec(with_change(two, [{"C@pool": 1.0, "A@pool": 0.5}, {}]))
    assert order.experiment.schedules[0].sets[0] == (("A@pool", 0.5), ("C@pool", 1.0))


def _held(w):
    w["phases"]["pool"]["species"].append({"id": "F", "kind": "held", "held_mM": 20.0})
    w["species"].append(species_v("F", {"c": 1}, solution=2.0))


def _bilayer(w):
    w.update({k: v for k, v in vesicle(WARM, AT_WARM).items() if k != "units"})


CHANGE_REFUSALS = {
    "a held place": (_held, [{"F@pool": 1.0}, {}], {}, "a held place"),
    "an unknown place": (None, [{"Q@pool": 1.0}, {}], {}, "not a place"),
    "a value that is not a number": (None, [{"B@pool": "1"}, {}], {}, "is a finite number"),
    "a boolean value": (None, [{"B@pool": True}, {}], {}, "is a finite number"),
    "a value that is not finite": (None, [{"B@pool": float("inf")}, {}], {}, "finite number"),
    "fewer sets than times": (None, [{"B@pool": 1.0}], {}, "one set per time"),
    "a set that is not an object": (None, [["B@pool", 1.0], {}], {}, "is an object"),
    "a step's change beyond the event domain": (
        None, [{"B@pool": 81.0}, {}], {}, "beyond ±80"),
    "a time that is not positive": (None, [{"B@pool": 1.0}, {}], {"times": (0.0, 20.0)},
                                    "finite and positive"),
    "times that do not rise": (None, [{"B@pool": 1.0}, {}], {"times": (20.0, 10.0)},
                               "strictly increasing"),
    "a time beyond the horizon": (None, [{"B@pool": 1.0}, {}], {"times": (10.0, 31.0)},
                                  "beyond the horizon"),
    "a bilayer geometry beside it": (_bilayer, [{"L@pool": 1.0}, {}], {}, "refused in version 1"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(CHANGE_REFUSALS))
def test_every_potential_change_refusal_is_by_name(name):
    """H1: §5's refusals at the parse, each planted as a declaration."""
    edit, sets, kw, match = CHANGE_REFUSALS[name]
    w = carrier()
    if edit is not None:
        edit(w)
    with pytest.raises(ConfigError, match=match):
        parse_spec(with_change(w, sets, **kw))


def test_a_potential_change_is_refused_beside_what_reads_f_and_by_the_rate_equations():
    """H1: one schedule of the kind; no time another stop shares; and refused beside a size
    division, a tension hold and a serial transfer, and in
    cells.assembly_representation.rate_equations@1, each by name. A hazard and shear need a bilayer
    geometry, whose refusal (CHANGE_REFUSALS) fires first."""
    d = with_change(carrier(), [{"B@pool": 1.0}, {}])
    d["experiment"]["schedules"].append(change([{"A@pool": 1.0}], times=(5.0,), index=1))
    with pytest.raises(ConfigError, match="one potential change schedule"):
        parse_spec(d)
    shell = shell_population()
    shared = with_change(shell, [{"S@pool": 1.0}, {}], mode="population", times=(1.0, 2.0),
                         more=[{"index": 1, "kind": "replacement", "times_s": [2.0],
                                "pool": [8]}])  # fmt: skip
    with pytest.raises(ConfigError, match="shares the time 2.0 s"):
        parse_spec(shared)
    transfer = with_change(shell, [{"S@pool": 1.0}, {}], mode="population", times=(1.0, 2.0),
                           more=[{"index": 1, "kind": "transfer", "times_s": [1.5], "K_keep": 1,
                                  "fresh_pool": [8]}])  # fmt: skip
    with pytest.raises(ConfigError, match="refused in version 1 beside"):
        parse_spec(transfer)
    parse_spec(with_change(shell, [{"S@pool": 1.0}, {}], mode="population", times=(1.0, 2.0),
                           more=[{"index": 1, "kind": "replacement", "times_s": [1.5],
                                  "pool": [8]}]))  # control: a wash at another time  # fmt: skip
    held = with_change(carrier(), [{"B@pool": 1.0}, {}])
    held["experiment"]["tension_holds"] = [{"index": 0, "sigma_N_per_m": 1e-3, "start_s": 0.0,
                                            "end_s": 5.0}]  # fmt: skip
    with pytest.raises(ConfigError, match="refused in version 1 beside"):
        parse_spec(held)
    from tests.unit.test_assembly_lineages_v2_size_division import world as sized_world

    sized = with_change(sized_world(), [{"a@membrane": 1.0}, {}])
    with pytest.raises(ConfigError, match="refused in version 1 beside"):
        parse_spec(sized)
    rate_equations = with_change(carrier(), [{"B@pool": 1.0}, {}])
    rate_equations["execution"] = {
        "backend": "cpu", "precision": "float64", "mode": "single_lineage",
        "stream": {"seed": 1, "environment": 0, "lineage": 0, "branch": 0},
        "representation": {"id": "cells.assembly_representation.rate_equations@1",
                           "envelope": {"min_count": 10.0, "provenance": "test"},
                           "integrator": {"id": "cells.solver.rosenbrock_rodas4_dense@1",
                                          "rtol": 1e-10, "atol_count": 1e-6,
                                          "step_limit": 1000}}}  # fmt: skip
    with pytest.raises(ConfigError, match="potential_change@1 is refused in version 1"):
        parse_spec(rate_equations)


def shell_population(slots=2):
    """FR-47's shell (validation/assembly_lineages_v2/fr47_worlds.py) at small counts, two slots: a
    tracer S in the pool and the lumen, the wall's subunit B."""
    from validation.assembly_lineages_v2 import fr47_worlds

    w = fr47_worlds.shell_world({"solution": 0.0}, 12, 6)
    w["population"]["slots"] = slots
    w["population"]["founders"] = [{"S@lumen": 1, "B@membrane": 6},
                                   {"S@lumen": 0, "B@membrane": 6}]  # fmt: skip
    return w


def _lumen_shell(**kw):
    from tests.unit.test_assembly_lineages_v2_shell_interior import lumen_shell

    return lumen_shell(**kw)


def _gated_shell():
    from tests.unit.test_assembly_lineages_v2_geometry import shell_world

    return shell_world()


def _inner_face():
    from tests.unit.test_assembly_lineages_v2_shell_interior import face_world

    return face_world("separate")


def _raised(the_world, potentials):
    """The world declared at the segment: each species' potential at its place raised by u."""
    out = copy.deepcopy(the_world)
    by = {s["id"]: s for s in out["species"]}
    phase_key = {"pool": "solution", "lumen": "lumen", "membrane": "bilayer"}
    for place, u in potentials.items():
        name, phase = place.split("@")
        mu = by[name]["standard_mu_RT"]
        key = phase_key[phase]
        if key == "lumen" and "lumen" not in mu:
            mu["lumen"] = mu["solution"]
        mu[key] = mu[key] + u
    return out


# (world, the set, whether the species' potential at the place is its own alone, so the twin is a
# species declaration): the request's carrier, OL1's world (regular mixing and the
# transition-state factor), FR-48's lumen potential, FR-21's sites and gate factor, FR-46's face.
TWINS = {
    "the carrier": (carrier, {"B@pool": LN3}),
    "regular mixing and the transition-state factor": (world, {"L@membrane": 0.7,
                                                               "D@membrane": -0.4}),
    "a lumen potential (FR-48)": (lambda: _lumen_shell(lumen=1.4), {"S@lumen": 0.5,
                                                                    "S@pool": 0.2}),
    "sites and the gate factor (FR-21)": (_gated_shell, {"XR@membrane": 1.0, "G@membrane": 0.3}),
    "the inner face (FR-46)": (_inner_face, {"XRi@membrane": 0.8}),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(TWINS))
def test_each_segment_has_the_arrays_of_the_world_declared_at_it(name, monkeypatch):
    """H2: a segment's layout, tables and structure, leaf by leaf, are those of the world declared
    at it, and the empty set's are the world's without it; H3: the pair rule holds at every set
    (balance.world_report, keyed by the set). Planted: one copy not remade (tables.mu0 left at the
    start's), and the report's cache keyed by the world alone (report_key_world_only), under
    which a segment is served the start's report."""
    from cells.models.assembly_lineages_v2 import balance
    from cells.models.assembly_lineages_v2 import potential_change as pc

    build, raised = TWINS[name]
    the_world = build()
    mode = "population" if "population" in the_world else None
    spec = parse_spec(with_change(the_world, [raised, {}], mode=mode))
    twin = definition(_raised(the_world, raised), horizon=30.0)
    plain = definition(copy.deepcopy(the_world), horizon=30.0)
    for d in (twin, plain):
        if mode:
            d["execution"]["mode"] = mode
    twin, plain = parse_spec(twin), parse_spec(plain)
    schedule = spec.experiment.schedules[0]
    capacity = spec.execution.place_capacity
    ext = pc.external(spec.model.world, capacity, schedule.sets[0])

    def arrays(s, external=None):
        return model.layout(s, external), model.tables(s, external), model.structure(s)

    def same(a, b):
        return [k for x, y, label in zip(a, b, ("layout", "tables", "structure"), strict=True)
                for k in (differing_trees(x, y, label))]  # fmt: skip

    def differing_trees(x, y, label):
        if label == "structure":
            return [] if x == y else ["structure"]
        xs, ys = dict(leaves(x, label)), dict(leaves(y, label))
        return [k for k in sorted(set(xs) | set(ys))
                if (xs[k].dtype, xs[k].shape, xs[k].tobytes()) != (ys[k].dtype, ys[k].shape,
                                                                    ys[k].tobytes())]  # fmt: skip

    assert same(arrays(spec, ext), arrays(twin)) == []
    assert pc.external(spec.model.world, capacity, schedule.sets[1]) is None  # {} is none
    assert same(arrays(spec), arrays(plain)) == []
    zero = np.zeros(capacity)  # a set of zeros is the world without it, bit for bit
    assert same(arrays(spec, zero), arrays(plain)) == []
    report = balance.world_report(spec, external=ext)
    assert report["pairs"] > 0 and report["max_abs_deviation_ln"] <= report["tolerance_ln"]
    assert report == balance.world_report(twin)  # the segment's pairs are the twin's
    tables = model.tables
    monkeypatch.setattr(model, "tables", lambda s, external=None: tables(s))  # Planted.
    assert "tables.mu0" in same(arrays(spec, ext), arrays(twin))
    monkeypatch.undo()
    if name == "the carrier":  # Planted: the report's cache keyed by the world alone
        monkeypatch.setattr(balance, "_WORLD_REPORTS", {})
        monkeypatch.setattr(balance, "world_report", report_key_world_only)
        start = balance.world_report(spec)
        assert balance.world_report(spec, external=ext) == start  # the start's, served again
        assert start != balance.world_report(twin)  # caught: the segment's own report differs


def report_key_world_only(spec, *, states=None, external=None):
    """Planted (the independent acceptance's): balance.world_report with the set removed from its
    cache key, so a segment's report is the first one computed for its world, the start's."""
    from cells.models.assembly_lineages_v2 import balance

    x = spec.execution
    states = balance.STATES if states is None else states
    key = (v2_spec.world_id(spec.model.world), x.molecule_capacity, x.place_capacity,
           x.step_capacity, states)  # fmt: skip
    if key not in balance._WORLD_REPORTS:
        balance._WORLD_REPORTS[key] = balance._world_report(spec, states, external)
    return copy.deepcopy(balance._WORLD_REPORTS[key])


def _rates_at(spec, counts, external=None):
    """(forward, reverse) of every step at `counts` from the kernel's own rates, on the host."""
    from cells.models.assembly_lineages_v2 import kernel

    structure, layout = model.structure(spec), model.layout(spec, external)
    c = np.zeros(structure.places, dtype=np.int64)
    for place, n in counts.items():
        c[spec.model.world.place_index(place)] = n
    totals = kernel.totals_of(c, layout, np)
    f, t = kernel.states(c, totals, layout, structure, np)
    a = kernel.rates(c, totals, f, t, layout, structure, np)
    R = structure.steps
    return a[:R], a[R:]


@pytest.mark.parametrize("d, u, expected", [(0.0, LN3, 1 / 4), (LN2, LN3, 1 / 7)])
def test_the_stationary_law_and_a_passive_loop_follow_the_set_in_force(d, u, expected):
    """H3: from the kernel's own rates, one carrier's stationary law is 1/(1 + e^(d + u)) (1/4 in
    R, 1/7 in U), and a three-state loop stays passive at every set: u is a function of places, so
    it sums to zero round a closed loop. Planted: the change on A instead of B (3/4 in R)."""
    from cells.models.assembly_lineages_v2 import potential_change as pc

    spec = parse_spec(with_change(carrier(d), [{"B@pool": u}, {}]))
    capacity = spec.execution.place_capacity

    def p_b(the_set):
        ext = pc.external(spec.model.world, capacity, the_set)
        forward = _rates_at(spec, {"A@pool": 1, "M@membrane": 1}, ext)[0][0]
        reverse = _rates_at(spec, {"B@pool": 1, "M@membrane": 1}, ext)[1][0]
        return forward / (forward + reverse)

    assert p_b(spec.experiment.schedules[0].sets[0]) == pytest.approx(expected, rel=1e-12, abs=0)
    assert p_b(()) == pytest.approx(1 / (1 + math.exp(d)), rel=1e-12, abs=0)  # {} restored
    if d == 0.0:
        assert p_b((("A@pool", u),)) == pytest.approx(3 / 4, rel=1e-12, abs=0)  # caught: not 1/4
    loop = carrier(steps=[step("ab", {"A": 1}, {"B": 1}, 1.0, phase="pool"),
                          step("bc", {"B": 1}, {"C": 1}, 2.0, phase="pool"),
                          step("ca", {"C": 1}, {"A": 1}, 0.5, phase="pool")])  # fmt: skip
    loop["species"].append(species_v("C", {"c": 1}, solution=-0.3))
    loop["phases"]["pool"]["species"].append({"id": "C", "kind": "finite"})
    loop["founder"]["C@pool"] = 0
    loop_spec = parse_spec(with_change(loop, [{"B@pool": u, "C@pool": -0.7}, {}]))
    for the_set in (loop_spec.experiment.schedules[0].sets[0], ()):
        ext = pc.external(loop_spec.model.world, loop_spec.execution.place_capacity, the_set)
        affinity = 0.0
        for r, (start, end) in enumerate((("A@pool", "B@pool"), ("B@pool", "C@pool"),
                                          ("C@pool", "A@pool"))):  # fmt: skip
            forward = _rates_at(loop_spec, {start: 1, "M@membrane": 1}, ext)[0][r]
            reverse = _rates_at(loop_spec, {end: 1, "M@membrane": 1}, ext)[1][r]
            affinity += math.log(forward) - math.log(reverse)
        assert abs(affinity) <= 1e-12  # passive at every set


def _unapplied():
    """A schedule of a kind no stop applies, as if the table of kinds let one through."""
    from cells.models.assembly_lineages_v2 import division

    return division.Schedule(7, "unapplied", None, (1.0,), None, None)


def _at_the_population_s_stop():
    from types import SimpleNamespace

    from cells.models.assembly_lineages_v2 import population

    schedule = _unapplied()
    spec = SimpleNamespace(model=SimpleNamespace(world=SimpleNamespace(places=())))
    ctx = SimpleNamespace(by_index={schedule.index: schedule})
    state = SimpleNamespace(alive=np.zeros(1, dtype=bool))
    population._shear_stop(spec, None, state, ctx, None, None, 1.0,
                           [(1.0, schedule.index, None, None)], 0)  # fmt: skip


def _at_a_single_lineage_s_stop():
    from collections import namedtuple
    from types import SimpleNamespace

    from cells.models.assembly_lineages_v2 import runner

    schedule = _unapplied()
    lanes = namedtuple("Lanes", "status age occupant generation next_carrier counts")(
        *(np.zeros(1, dtype=np.int64) for _ in range(5)), np.zeros((1, 2), dtype=np.int64)
    )
    spec = SimpleNamespace(
        model=SimpleNamespace(world=SimpleNamespace(places=())),
        experiment=SimpleNamespace(schedules=(schedule,), time_horizon_s=2.0),
    )
    holder = SimpleNamespace(observe=lambda t: None, diagnostic=None, counters={})
    layout = SimpleNamespace(horizon=np.ones(1))
    runner._shear([spec], [None], [holder], [[(1.0, [(1.0, schedule.index, None, None)])]], lanes,
                  layout, [0], None, None)  # fmt: skip


def _at_the_rate_equations_stop():
    from types import SimpleNamespace

    from cells.models.assembly_lineages_v2 import rate_equations

    schedule = _unapplied()
    run = SimpleNamespace(e=SimpleNamespace(schedules=(schedule,)), status=None)
    rate_equations._Run.stop_events(run, [(1.0, schedule.index, None, None)])


UNAPPLIED = {
    "the population's stop": (_at_the_population_s_stop, "reached the shear stop"),
    "a single lineage's stop": (_at_a_single_lineage_s_stop, "reached a single lineage's shear"),
    "the rate equations' stop": (_at_the_rate_equations_stop, "reached a stop"),
}


@pytest.mark.parametrize("name", sorted(UNAPPLIED))
def test_a_kind_a_stop_does_not_apply_is_refused_there_not_taken_for_a_shear(name):
    """The table of schedule kinds (division.SCHEDULE_KINDS): each of the three places that apply a
    stop refuses, by name, a kind it does not apply, planted as a schedule of a kind no stop
    applies. Host only: each stop is called directly, on stand-ins for its run's state."""
    call, match = UNAPPLIED[name]
    with pytest.raises(ConfigError, match=match):
        call()


# ------------------------------------------------------------------ FR-39 Phase B, landing 1


def _permeating():
    """R1's world (FR-39 Phase B; the permeating lumen's test file builds it from the sheet's
    values) and a (d) definition of it."""
    from tests.unit import test_assembly_lineages_v2_permeating_lumen as permeating

    return permeating


def test_a_permeating_world_parses_round_trips_and_names_its_mechanics():
    """FR-39 Phase B: the mechanics block parses in its declared order, the definition is a fixed
    point of parse and to_dict, the world id moves with a declared value (planted: K × 1.01), and
    the lumen's counts pass the old founder bound (2^31 − 1) only under the permeating lumen."""
    permeating = _permeating()
    raw = permeating.representation(permeating.r1_world(pores=True), horizon=1.0, observations=())
    spec = parse_spec(raw)
    world = spec.model.world
    assert [law_id for law_id, _ in world.mechanics] == [
        "cells.assembly_mechanics.permeating_lumen@1", "cells.assembly_mechanics.area_elasticity@1"]
    assert world.conventions.lumen_volume == "permeating" and world.volume("lumen") is None
    again = parse_spec(v2_spec.to_dict(spec))
    assert v2_spec.to_dict(again) == v2_spec.to_dict(spec)
    assert v2_spec.world_id(again.model.world) == v2_spec.world_id(world)
    planted = copy.deepcopy(raw)
    planted["model"]["world"]["mechanics"][1]["area_modulus_N_per_m"]["value"] *= 1.01
    assert v2_spec.world_id(parse_spec(planted).model.world) != v2_spec.world_id(world)
    assert max(world.founder) > 2**31 - 1  # R1's 5e11 lumen sucrose molecules
    components = __import__("cells.models.assembly_lineages_v2.rate_equations",
                            fromlist=["components"]).components(spec)  # fmt: skip
    assert components["laws"][-2:] == [law_id for law_id, _ in world.mechanics]


def _founder_bound(w):
    w["founder"]["S@lumen"] = 2**53 + 1


def _osmotic_bound(w):
    w["conventions"]["lumen_volume"] = "osmotic"
    w.pop("mechanics")
    w["free_energy"].append({"law": OSMOTIC_LUMEN,
                             "outside_osmolarity_mM": {"value": 151.0, "provenance": "test"}})


def _no_geometry(w):
    w.pop("geometry")
    w["conventions"].pop("exchange_encounter")


def _shell(w):
    w["geometry"] = {"law": PRESCRIBED_SHELL}
    w["conventions"].pop("exchange_encounter")


def _mechanics_under(lumen_volume):
    def plant(w):  # on a 1 µm vesicle, whose counts the old founder bound admits
        w.update(_permeating().r1_world(radius=1e-6))
        w["conventions"]["lumen_volume"] = lumen_volume
        if lumen_volume == "osmotic":
            w["free_energy"].append({"law": OSMOTIC_LUMEN, "outside_osmolarity_mM": {
                "value": 151.0, "provenance": "test"}})  # fmt: skip
        else:
            w["phases"]["lumen"]["volume_L"] = 1e-12
            w["geometry"].pop("sigma_max_N_per_m")

    return plant


def _value(index, key, value):
    def plant(w):
        w["mechanics"][index][key]["value"] = value

    return plant


def _lumen_step(locus):
    def plant(w):
        if locus == "lumen":
            w["steps"].append({"id": "dimerise", "phase": "lumen", "reactants": {"S": 2},
                               "products": {"G": 1}, "law": MASS_ACTION,
                               "forward_rate_per_s": 1.0})  # fmt: skip
            w["species"][1]["moieties"] = {"s": 1}
            w["species"][2]["moieties"] = {"s": 2}
        else:
            w["steps"].append({"id": "exit", "locus": "membrane", "reactants": {"S@lumen": 1},
                               "products": {"S@membrane": 1}, "law": MASS_ACTION,
                               "forward_rate_per_s": 1.0})  # fmt: skip
            w["phases"]["membrane"]["species"].append("S")
            w["species"][1]["standard_mu_RT"]["bilayer"] = 0.0
            w["geometry"]["area_per_leaflet"]["S"] = {"quanta": 1, "provenance": "test"}
            w["founder"]["S@membrane"] = 0

    return plant


def _homeless(w):
    w["phases"]["pool"]["species"] = [s for s in w["phases"]["pool"]["species"] if s["id"] != "G"]


def _thermal(w):
    """Rows whose change admits R1's quantum by FR-56's 2% rule (26 quanta, beyond its limit of
    25), at the first row's temperature: FR-56's parse passes, and the permeating lumen's refusal
    is reached."""
    q = w["geometry"]["area_quantum_m2"]
    entry = w["geometry"]["area_per_leaflet"]["L"]
    entry.update(sourced_m2=q, source="test", thermal_rows=[[298.15, q], [308.15, 27 * q]])


def _episode(change=None):
    """R1 with the pore law and landing 2's episode law (its test file's world), then `change`."""

    def plant(w):
        from tests.unit import test_assembly_lineages_v2_pore_episode as episode

        w.clear()
        w.update(episode.episode_world())
        if change is not None:
            change(w)

    return plant


def _finite_bath(w):
    w["phases"]["pool"]["species"][2] = {"id": "G", "kind": "finite"}
    w["founder"]["G@pool"] = 1000
    w["mechanics"][0]["outside_osmolarity_mM"]["value"] = 152.0


MECHANICS_REFUSALS = {
    "the episode law before the elasticity": (
        _episode(lambda w: w["mechanics"].insert(1, w["mechanics"].pop(2))),
        "may add cells.assembly_mechanics.pore_episode@1 after them"),
    "the episode law without the pore law": (_episode(lambda w: w.pop("hazard")),
                                             "so the world declares that hazard"),
    "a crossing species' finite bath": (_episode(_finite_bath),
                                        "G crosses the pore, so its bath place is held"),
    "a lumen species without its D": (
        _episode(lambda w: w["mechanics"][2]["diffusivity_m2_per_s"].pop("G")),
        "missing=\\['G'\\]"),
    "a D for a species not in the lumen": (
        _episode(lambda w: w["mechanics"][2]["diffusivity_m2_per_s"].update(
            L={"value": 1e-10, "provenance": "test"})), "unknown=\\['L'\\]"),
    "an episode value that is not positive": (_episode(_value(2, "aqueous_friction_C", 0.0)),
                                              "aqueous_friction_C must be finite and positive"),
    "a reseal radius not below R/2": (_episode(_value(2, "reseal_radius_m", 6e-6)),
                                      "is not below the burst radius R/2"),
    "an unknown episode key": (_episode(lambda w: w["mechanics"][2].update(
        line_tension_N={"value": 1e-11, "provenance": "test"})),
        "unknown=\\['line_tension_N'\\]"),
    "a count beyond 2^53": (_founder_bound, "world: founder S@lumen must be an integer in \\[0, "
                            "9007199254740992\\]"),
    "R1's counts under the osmotic lumen (the old bound stands)": (
        _osmotic_bound, "must be an integer in \\[0, 2147483647\\]"),
    "permeating without a geometry": (_no_geometry, "lumen_volume permeating takes the membrane's "
                                      "reference area from a bilayer geometry"),
    "permeating in a prescribed shell": (_shell, "a prescribed shell's lumen is declared, not "
                                         "permeating"),
    "permeating without its mechanics": (lambda w: w.pop("mechanics"), "under lumen_volume "
                                         "permeating the world declares its mechanics"),
    "mechanics under the osmotic lumen": (
        _mechanics_under("osmotic"), "needs the lumen's volume as a coordinate.*under lumen_volume "
        "osmotic"),
    "mechanics under a declared lumen": (
        _mechanics_under("declared"), "needs the lumen's volume as a coordinate.*under "
        "lumen_volume declared"),
    "the elastic law alone": (lambda w: w["mechanics"].pop(0), "world: mechanics lists "
                              "cells.assembly_mechanics.permeating_lumen@1, then"),
    "the laws in the other order": (lambda w: w["mechanics"].reverse(), "each once, in version 1"),
    "a law twice": (lambda w: w["mechanics"].append(copy.deepcopy(w["mechanics"][1])),
                    "lists a law twice"),
    "a law of another interface": (lambda w: w["mechanics"][1].update(law=OSMOTIC_LUMEN),
                                   "is not a cells.assembly_mechanics@1"),
    "a missing value": (lambda w: w["mechanics"][0].pop("founder_reduced_volume"),
                        "missing=\\['founder_reduced_volume'\\]"),
    "an unknown key": (lambda w: w["mechanics"][1].update(kappa_kT=1.0),
                       "unknown=\\['kappa_kT'\\]"),
    "a modulus that is not positive": (_value(1, "area_modulus_N_per_m", 0.0),
                                       "area_modulus_N_per_m must be finite and positive"),
    "a bare permeability": (lambda w: w["mechanics"][0].update(
        hydraulic_permeability_m_per_Pa_s=2.551e-13), "hydraulic_permeability_m_per_Pa_s is "
        "\\{value, provenance\\}"),
    "a reduced volume that is not positive": (_value(0, "founder_reduced_volume", -1.0),
                                              "founder_reduced_volume must be finite and positive"),
    "the osmotic lumen's term under the permeating one": (
        lambda w: w["free_energy"].append({"law": OSMOTIC_LUMEN, "outside_osmolarity_mM": {
            "value": 151.0, "provenance": "test"}}), "is declared only under lumen_volume osmotic"),
    "a lumen that declares its volume": (
        lambda w: w["phases"]["lumen"].update(volume_L=1e-12),
        "under lumen_volume permeating the lumen's volume is a coordinate"),
    "no sigma_max": (lambda w: w["geometry"].pop("sigma_max_N_per_m"), "under lumen_volume "
                     "permeating the geometry declares sigma_max_N_per_m"),
    "a founder beyond sigma_max": (_value(0, "founder_reduced_volume", 1.07),
                                   "the founder's tension, .* is beyond sigma_max"),
    "a founder beyond alpha_max": (lambda w: (_value(0, "founder_reduced_volume", 1.08)(w),
                                              w["geometry"]["sigma_max_N_per_m"].update(value=1.0)),
                                   "the founder's areal strain, .* is beyond alpha_max = 0.05"),
    "a founder's lumen beyond 0.25 M": (_value(0, "founder_reduced_volume", 0.8),
                                        "beyond the dilute lumen's 0.25 M"),
    "an empty lumen": (lambda w: w["founder"].update({"S@lumen": 0, "G@lumen": 0}),
                       "the founder's lumen holds solutes"),
    "c_ext below the pool's solutes": (_value(0, "outside_osmolarity_mM", 150.0),
                                       "is below its declared pool solutes' total"),
    "two lumen reactants": (_lumen_step("lumen"), "has 2 lumen reactant molecules; under "
                            "lumen_volume permeating"),
    "a membrane-locus step with a lumen reactant": (
        _lumen_step("membrane"), "membrane-locus step with a lumen reactant; under lumen_volume "
        "permeating"),
    "a lumen species with no pool place": (_homeless, "G has none"),
    "thermal rows": (_thermal, "thermal_rows beside lumen_volume permeating are refused"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MECHANICS_REFUSALS))
def test_every_permeating_refusal_is_by_name(name):
    """FR-39 Phase B (D327): each refusal by name at the world's parse, planted as a declaration
    on R1's world. Host only."""
    permeating = _permeating()
    plant, match = MECHANICS_REFUSALS[name]
    w = permeating.r1_world()
    plant(w)
    with pytest.raises(ConfigError, match=match):
        parse_spec(permeating.representation(w, horizon=1.0, observations=()))


def _with_hold(d):
    d["model"]["world"] = _permeating().r1_world(pores=True)
    d["experiment"]["tension_holds"] = [{"index": 0, "sigma_N_per_m": 3e-3, "start_s": 0.0,
                                         "end_s": 1.0}]  # fmt: skip


def _beyond_beta(d):
    w = _permeating().r1_world(pores=True)
    w["geometry"]["sigma_max_N_per_m"]["value"] = 0.04  # σ_β/4 = 0.0385 N/m at Γ = 14.2 pN
    d["model"]["world"] = w


def _transfer(d):
    """A population of two 1 µm vesicles (a transfer needs one) with a serial transfer."""
    permeating = _permeating()
    w = permeating.r1_world(radius=1e-6)
    vesicle = {name: w["founder"].pop(name) for name in ("L@membrane", "S@lumen", "G@lumen")}
    w["founder"] |= {name: 0 for name in vesicle}
    w["population"] = {"structure": SHARED_POOL, "slots": 2, "founders": [vesicle, vesicle]}
    d["model"]["world"] = w
    d["execution"]["mode"] = "population"
    d["experiment"]["schedules"] = [{"index": 0, "kind": "transfer", "times_s": [0.5],
                                     "K_keep": 1, "fresh_pool": [1000, 1000]}]  # fmt: skip


def _exact(d):
    d["execution"] = {"backend": "cpu", "precision": "float64", "mode": "single_lineage",
                      "stream": {"seed": 1, "environment": 0, "lineage": 0, "branch": 0},
                      "molecule_capacity": 1 << 20}  # fmt: skip


RUN_REFUSALS = {
    "exact events": (_exact, "run in cells.assembly_representation.rate_equations@1 only: the "
                     "exact kernel has no volume coordinate"),
    "a tension hold": (_with_hold, "a world with a hold refuses lumen_volume permeating"),
    "a serial transfer": (_transfer, "a serial transfer \\(schedule 0\\) beside lumen_volume "
                          "permeating is refused"),
    "sigma_max beyond sigma_beta/4": (_beyond_beta, "beyond sigma_beta/4"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(RUN_REFUSALS))
def test_every_permeating_definition_refusal_is_by_name(name):
    """FR-39 Phase B (D327): what the definition beside the world is refused, each by name: exact
    events (D287), a hold, a serial transfer (the sheet's §8.6) and σ_max beyond σ_β/4 with σ
    from the elastic F. Host only."""
    permeating = _permeating()
    d = permeating.representation(permeating.r1_world(), horizon=1.0, observations=())
    plant, match = RUN_REFUSALS[name]
    plant(d)
    with pytest.raises(ConfigError, match=match):
        parse_spec(d)


MOVED = {
    "sigma_max under a declared lumen": (
        lambda w: w["geometry"].update(sigma_max_N_per_m={"value": 1e-3, "provenance": "test"}),
        "sigma_max_N_per_m is declared only under lumen_volume osmotic or permeating"),
    "a division under a declared lumen": (
        lambda w: w.update(division={"law": "cells.operator.shear_fission@1",
                                     "continuation": "uniform"}),
        "division needs a geometry and an osmotic or a permeating lumen"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(MOVED))
def test_the_moved_refusals_name_the_permeating_lumen(name):
    """FR-39 Phase B: the two refusals whose wording gains the permeating lumen, on a declared
    lumen's bilayer world (the moved strings of the landing's D148 list)."""
    from tests.unit.test_assembly_lineages_v2_rate_equations_pores import held_world

    w = held_world()
    w.pop("hazard")
    plant, match = MOVED[name]
    plant(w)
    refused(w, match)
