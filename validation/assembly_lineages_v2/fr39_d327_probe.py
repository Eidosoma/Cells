"""D327's probe for FR-39 Phase B, landings 1 and 2: what newly parses, and what each such
combination's check is (host only: parses, nothing is run).

It enumerates the representation (exact events, cells.assembly_representation.rate_equations@1)
× the lumen token (`declared`, `osmotic`, `permeating`) × the mechanics declared (none, the
permeating lumen with its area elasticity, either alone, and landing 2's three, the pore's episode
after them) × the pieces beside them (PLAN §7): the
pore law and a hold, a population, a shear, a serial transfer, a size division, FR-47's washes
and its shell (where E2 lives), FR-56's thermal rows, FR-60's schedule kind and the event-level
readouts, alone and in the pairs that the landing's rows cover. Each definition is parsed by the
tree on PYTHONPATH, and its outcome recorded: parsed, or refused with its message.

    python -B validation/assembly_lineages_v2/fr39_d327_probe.py probe OUT.json
    python -B validation/assembly_lineages_v2/fr39_d327_probe.py compare BASE HEAD OUT.json

`compare` lists the combinations the head newly parses, each with its check (CHECKS, the
landing's rows) or flagged as unchecked; those it newly refuses (none expected); and, among the
combinations without the new pieces (no mechanics, a declared or an osmotic lumen), those whose
refusal's message moved: the landing's moved strings.
Its exit status is 1 when a combination newly parses with no check, or one newly refuses. The
worlds are a 100 nm vesicle with R1's laws (docs/VESICLE_PORES_PHASE_B_LAWS.md §11.3) and a lumen
just below the bath's osmolarity, so every lumen token's world fits exact events' molecule
capacity and the osmotic lumen's σ_max, and the base tree can parse it.
"""

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

NA = 6.02214076e23
Q, R0 = 0.683e-18, 1e-7
U = "fr39 D327 probe"
PERMEATING_LUMEN = "cells.assembly_mechanics.permeating_lumen@1"
AREA_ELASTICITY = "cells.assembly_mechanics.area_elasticity@1"
PORE_EPISODE = "cells.assembly_mechanics.pore_episode@1"  # landing 2
LUMENS = ("declared", "osmotic", "permeating")
MECHANICS = ("none", "both", "elasticity alone", "lumen alone", "with the episode")
REPRESENTATIONS = ("exact", "rate_equations")
SINGLE = ("none", "hazard", "hold", "population", "shear", "transfer", "size division",
          "replacement", "withdrawal", "shell", "thermal rows", "potential change", "trace",
          "diagnostic", "join", "permeation", "membrane step", "regular mixing",
          "rate factor")  # fmt: skip
COMPOSED = ("permeating_lumen: the composed world (a join, a permeant, a membrane conversion that "
            "changes A_ref, regular mixing and the transition-state factor beside the permeating "
            "lumen): its kink's restart, its strain stop, its books and margins, and the world's "
            "own check with the mechanics, planted three ways")
PAIRS = (("hazard", "population"), ("hazard", "shear"), ("population", "shear"))
# The landing's checks for each combination expected to newly parse (PLAN §7, the plan step's
# D327 list): (d) × permeating × both mechanics laws, with these pieces.
CHECKS = {
    "none": "permeating_lumen: R1's swelling to sigma_max (V, sigma and the lysis time against the "
    "solve; release, books, records); R1-limit against the landed osmotic law",
    "hazard": "permeating_lumen: the twin identity, the opening at the elastic sigma, H and the "
    "opening's time against the solve",
    "population": "permeating_lumen: a population of two vesicles on three slots, each with its "
    "own volume (the shear row's world, before its shear); and 32 slots of R1's founder, bit for "
    "bit until each opens, each equal to its single-lineage twin",
    "shear": "permeating_lumen: a tense parent refused; the floppy split by its mean with V, its "
    "work (k - 1) C_close, the volume book (and its plant)",
    "hazard + population": "permeating_lumen: 32 slots with the pore law, each at its own draw's "
    "H = E, the fixed-seed band",
    "hazard + shear": "permeating_lumen: R1's twin pair, each with a shear refused on the tense "
    "vesicle",
    "population + shear": "permeating_lumen: a shear in a population splits the floppy slot by its "
    "mean, each daughter's V in its own slot, at (k - 1) C_close, and refuses the tense one",
    "join": COMPOSED,
    "permeation": COMPOSED,
    "membrane step": COMPOSED,
    "regular mixing": COMPOSED,
    "rate factor": COMPOSED,
}
# Landing 2's checks for each combination expected to newly parse with the episode law: (d) ×
# permeating × the three mechanics laws, with these pieces (it needs the pore law).
EPISODE = ("pore_episode: R1's episode against the independent solve from the engine's "
           "recorded opening (r, V and counts at the engine's rows, the reseal, the peak, the "
           "largest Re and r/R, the books by channel, F6's closed form and q_reseal's definition; "
           "planted C, dr and rho), a planted burst, a planted Re bound, the turn-back world, and "
           "the world's own check (planted: the printed convective heat)")  # fmt: skip
EPISODE_CHECKS = {
    "hazard": EPISODE,
    "hazard + population": "pore_episode: two slots, each opening at its own draw, each its own "
    "episode, every book closed",
    "hazard + shear": "pore_episode: R1's episode with a shear while its pore is open, refused "
    "(refused_open_pore)",
}


def species(name, moieties, **mu):
    return {"id": name, "moieties": moieties, "standard_mu_RT": mu, "catalogue": None,
            "evidence": None}  # fmt: skip


def base_world(lumen):
    """R1's laws on a 100 nm vesicle, under the lumen token `lumen`, with no mechanics."""
    n_lipid = int(round(8.0 * math.pi * R0**2 / Q))
    area = Q * n_lipid / 2.0
    volume_L = area**1.5 / (6.0 * math.sqrt(math.pi)) * 1e3
    w = {
        "units": {"time": "s", "temperature_K": 298.15, "standard_concentration_mM": 1000.0},
        "conventions": {"free_energy_form": "discrete", "condensed_measure": "multinomial",
                        "membrane_kinetics": "count_on_m", "lumen_volume": lumen,
                        "empty_catalyst_phase": "uncatalysed", "last_molecule": "kept",
                        "exchange_encounter": "insertion_area"},
        "species": [species("L", {"l": 1}, solution=0.0, bilayer=0.0),
                    species("S", {"s": 1}, solution=0.0), species("X", {"x": 1}, solution=0.0),
                    species("Y", {"x": 1}, solution=0.0)],
        "phases": {"pool": {"volume_L": 1e-6, "species": [
            {"id": "L", "kind": "held", "held_mM": 1e-6},
            {"id": "S", "kind": "held", "held_mM": 151.0},
            {"id": "X", "kind": "finite"}, {"id": "Y", "kind": "finite"}]},
            "membrane": {"species": ["L"]}, "lumen": {"species": ["S"]}},
        "steps": [{"id": "pair", "phase": "pool", "reactants": {"X": 1}, "products": {"Y": 1},
                   "law": "cells.reaction.stochastic_mass_action@1", "forward_rate_per_s": 1.0}],
        "free_energy": [{"law": "cells.free_energy.ideal_mixing@1"}],
        "founder": {"X@pool": 1000, "Y@pool": 1000, "L@membrane": n_lipid,
                    "S@lumen": int(round(0.150 * volume_L * NA))},
        "geometry": {"law": "cells.assembly_geometry.bilayer_geometry@1", "area_quantum_m2": Q,
                     "area_per_leaflet": {"L": {"quanta": 1, "provenance": U}},
                     "vesicle_floor": {"quanta": 1, "provenance": U},
                     "closure_cost_kT": {"value": 250.0, "provenance": U},
                     "sigma_max_N_per_m": {"value": 6e-3, "provenance": U}},
    }  # fmt: skip
    if lumen == "declared":
        w["phases"]["lumen"]["volume_L"] = volume_L
        w["geometry"].pop("sigma_max_N_per_m")
    if lumen == "osmotic":
        w["free_energy"].append({"law": "cells.free_energy.osmotic_lumen@1",
                                 "outside_osmolarity_mM": {"value": 151.0001, "provenance": U}})
    return w


def mechanics(w, which):
    lumen = {"law": PERMEATING_LUMEN,
             "outside_osmolarity_mM": {"value": 151.0001, "provenance": U},
             "hydraulic_permeability_m_per_Pa_s": {"value": 2.551e-13, "provenance": U},
             "founder_reduced_volume": {"value": 1.0, "provenance": U}}  # fmt: skip
    elastic = {"law": AREA_ELASTICITY, "area_modulus_N_per_m": {"value": 0.14, "provenance": U}}
    episode = {"law": PORE_EPISODE, **{name: {"value": value, "provenance": U} for name, value in (
        ("aqueous_friction_C", 8.085), ("solvent_viscosity_Pa_s", 1.069e-3),
        ("membrane_thickness_m", 3e-9), ("reseal_radius_m", 5e-9),
        ("liquid_density_kg_per_m3", 1024.0), ("reynolds_max", 1.0))},
        "diffusivity_m2_per_s": {"S": {"value": 5.04e-10, "provenance": U}}}  # fmt: skip
    laws = {"none": [], "both": [lumen, elastic], "elasticity alone": [elastic],
            "lumen alone": [lumen],
            "with the episode": [lumen, elastic, episode]}[which]  # fmt: skip
    if laws:
        w["mechanics"] = laws


def definition(w, representation):
    d = {"schema_version": 1, "model": {"id": "cells.model.assembly_lineages@2", "world": w},
         "experiment": {"time_horizon_s": 2.0, "event_limit": 1000, "row_every_events": 100,
                        "observation_times_s": [], "trace": False, "uniforms": False},
         "execution": {"backend": "cpu", "precision": "float64", "mode": "single_lineage",
                       "stream": {"seed": 1, "environment": 0, "lineage": 0, "branch": 0}}}
    if representation == "exact":
        d["execution"]["molecule_capacity"] = 1 << 24
    else:
        d["execution"]["representation"] = {
            "id": "cells.assembly_representation.rate_equations@1",
            "envelope": {"min_count": 98.0, "provenance": U},
            "integrator": {"id": "cells.solver.rosenbrock_rodas4_dense@1", "rtol": 1e-10,
                           "atol_count": 1e-6, "step_limit": 1000}}  # fmt: skip
    return d


def piece(d, name):
    """`name` added to definition `d` (in place)."""
    w, e = d["model"]["world"], d["experiment"]
    if name in ("hazard", "hold"):
        w["hazard"] = {"law": "cells.assembly_hazard.pore_nucleation@1", **{
            k: {"value": v, "provenance": U} for k, v in (
                ("nu_A", 9.27e37), ("gamma_N", 14.2e-12), ("E_A_J_per_mol", 27e3),
                ("eta_298_Pa_s_m", 3e-10))}}  # fmt: skip
    if name == "hold":
        e["tension_holds"] = [{"index": 0, "sigma_N_per_m": 3e-3, "start_s": 0.0, "end_s": 1.0}]
    if name == "population":
        vesicle = {p: w["founder"].pop(p) for p in ("L@membrane", "S@lumen")}
        w["founder"] |= {p: 0 for p in vesicle}
        w["population"] = {"structure": "cells.population.shared_pool@1", "slots": 4,
                           "founders": [dict(vesicle), dict(vesicle)]}  # fmt: skip
        d["execution"]["mode"] = "population"
    if name == "shear":
        w["division"] = {"law": "cells.operator.shear_fission@1"}
        if d["execution"]["mode"] != "population":
            w["division"]["continuation"] = "uniform"
        e.setdefault("schedules", []).append({"index": 0, "kind": "shear", "k": 2,
                                              "times_s": [1.0]})  # fmt: skip
    if name == "transfer":
        e["schedules"] = [{"index": 0, "kind": "transfer", "times_s": [1.0], "K_keep": 1,
                           "fresh_pool": [1000, 1000]}]  # fmt: skip
    if name == "size division":
        w["division"] = {"law": "cells.operator.size_threshold_division@1", "size": 2**20,
                         "partition": {"rule": "exact_fraction", "fraction": 0.5},
                         "continuation": "first"}  # fmt: skip
    if name == "replacement":
        e["schedules"] = [{"index": 0, "kind": "replacement", "times_s": [1.0],
                           "pool": [1000, 1000]}]  # fmt: skip
    if name == "withdrawal":
        e["schedules"] = [{"index": 0, "kind": "withdrawal", "times_s": [1.0], "fraction": 0.5,
                           "buffer": [10, 10]}]  # fmt: skip
    if name == "shell":
        w["geometry"] = {"law": "cells.assembly_geometry.prescribed_shell@1",
                         "area_m2": {"value": 1e-12, "provenance": U}}  # fmt: skip
        w["conventions"].pop("exchange_encounter")
    if name == "thermal rows":
        entry = w["geometry"]["area_per_leaflet"]["L"]
        entry.update(sourced_m2=Q, source=U, thermal_rows=[[298.15, Q], [308.15, 27 * Q]])
    if name == "potential change":
        e["schedules"] = [{"index": 0, "kind": "potential_change", "times_s": [1.0],
                           "external_kT": [{"S@lumen": 0.1}]}]  # fmt: skip
    if name in ("trace", "diagnostic"):
        e[name] = True
    if name == "join":  # L joins from the pool (finite there, held before)
        _finite(w, "L", 10**6)
        w["steps"].append({"id": "join", "locus": "membrane", "reactants": {"L@pool": 1},
                           "products": {"L@membrane": 1},
                           "law": "cells.reaction.phase_exchange@1",
                           "insertion_velocity_m_per_s": {"value": 1e-6, "provenance": U}})
    if name == "permeation":  # a permeant P enters the lumen from the pool
        w["species"].append(species("P", {"p": 1}, solution=0.0))
        w["phases"]["pool"]["species"].append({"id": "P", "kind": "finite"})
        w["phases"]["lumen"]["species"].append("P")
        w["founder"] |= {"P@pool": 10**6, "P@lumen": 1000}
        w["steps"].append({"id": "enter", "locus": "membrane", "reactants": {"P@pool": 1},
                           "products": {"P@lumen": 1},
                           "law": "cells.reaction.membrane_permeation@1",
                           "permeability_m_per_s": {"value": 1e-7, "provenance": U}})
    if name in ("membrane step", "regular mixing", "rate factor"):
        _second_lipid(w)
    if name == "regular mixing":
        w["free_energy"].append({"law": "cells.free_energy.regular_mixing@1",
                                 "chi_kT": [{"pair": ["L", "M"], "chi": 0.5}]})
    if name == "rate factor":
        w["rate_factor"] = {"law": "cells.rate_factor.transition_state_factor@1",
                            "catalysing_phase": "membrane",
                            "entries": [{"catalyst": "M", "step": "convert", "ddG_kT": 0.3}]}


def _finite(w, species_id, count):
    """`species_id`'s pool place made finite, with `count` molecules."""
    for entry in w["phases"]["pool"]["species"]:
        if entry["id"] == species_id:
            entry.clear()
            entry |= {"id": species_id, "kind": "finite"}
    w["founder"][f"{species_id}@pool"] = count


def _second_lipid(w):
    """A second membrane species M (two quanta) and a slow conversion L -> M at the membrane,
    which changes the footprint, so A_ref moves with it."""
    w["species"].append(species("M", {"l": 1}, solution=0.0, bilayer=-0.2))
    w["phases"]["pool"]["species"].append({"id": "M", "kind": "held", "held_mM": 1e-6})
    w["phases"]["membrane"]["species"].append("M")
    w["geometry"]["area_per_leaflet"]["M"] = {"quanta": 2, "provenance": U}
    w["founder"]["M@membrane"] = 1000
    w["steps"].append({"id": "convert", "phase": "membrane", "reactants": {"L": 1},
                       "products": {"M": 1}, "law": "cells.reaction.stochastic_mass_action@1",
                       "forward_rate_per_s": 1e-4})


def combinations():
    pieces = [(name,) for name in SINGLE] + list(PAIRS)
    for representation in REPRESENTATIONS:
        for lumen in LUMENS:
            for which in MECHANICS:
                for names in pieces:
                    yield representation, lumen, which, names


def key(representation, lumen, which, names):
    return f"{representation} | {lumen} | {which} | {' + '.join(names)}"


def probe(out):
    from cells.definitions.specs import ConfigError, parse_spec

    rows = {}
    for representation, lumen, which, names in combinations():
        w = base_world(lumen)
        mechanics(w, which)
        d = definition(w, representation)
        for name in names:
            if name != "none":
                piece(d, name)
        try:
            parse_spec(copy.deepcopy(d))
            rows[key(representation, lumen, which, names)] = {"parsed": True}
        except ConfigError as error:
            rows[key(representation, lumen, which, names)] = {"parsed": False,
                                                              "message": str(error)}
    import cells

    root = Path(cells.__file__).resolve().parents[2]  # the tree under test, not this file's
    revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()  # fmt: skip
    dirty = subprocess.run(["git", "-C", str(root), "status", "--short"], capture_output=True,
                           text=True).stdout.splitlines()  # fmt: skip
    record = {"format": "cells.fr39_d327_probe@1", "tree": str(root), "revision": revision,
              "dirty": dirty, "rows": rows}  # fmt: skip
    Path(out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"{sum(r['parsed'] for r in rows.values())} of {len(rows)} combinations parse")


def compare(base_path, head_path, out):
    base = json.loads(Path(base_path).read_text())["rows"]
    head = json.loads(Path(head_path).read_text())["rows"]
    newly, refused, moved, unchecked = [], [], [], []
    for name in sorted(head):
        b, h = base[name], head[name]
        if h["parsed"] and not b["parsed"]:
            representation, lumen, which, pieces = (s.strip() for s in name.split("|"))
            table = {"both": CHECKS, "with the episode": EPISODE_CHECKS}.get(which, {})
            check = table.get(pieces) if (representation, lumen) == (
                "rate_equations", "permeating") else None  # fmt: skip
            newly.append({"combination": name, "check": check})
            if check is None:
                unchecked.append(name)
        elif b["parsed"] and not h["parsed"]:
            refused.append({"combination": name, "message": h["message"]})
        elif not b["parsed"] and not h["parsed"] and b["message"] != h["message"]:
            _, lumen, which, _ = (s.strip() for s in name.split("|"))
            if which == "none" and lumen != "permeating":  # a world without the new pieces
                moved.append({"combination": name, "base": b["message"], "head": h["message"]})
    record = {"newly_parsing": newly, "unchecked": unchecked, "newly_refused": refused,
              "moved_messages": moved, "combinations": len(head)}  # fmt: skip
    Path(out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"{len(newly)} newly parse ({len(unchecked)} unchecked), {len(refused)} newly refused, "
          f"{len(moved)} messages moved, of {len(head)}")
    return 1 if unchecked or refused else 0


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe(sys.argv[2])
    elif sys.argv[1] == "compare":
        sys.exit(compare(*sys.argv[2:5]))
    else:
        raise SystemExit(__doc__)
