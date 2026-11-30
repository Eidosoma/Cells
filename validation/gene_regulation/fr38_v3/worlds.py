"""FR-38 v3's worlds: every run's engine definition, built from an inputs file of the schema
`cells.fr38_v3.inputs@1`, and its echo read back from the definition the engine parsed.

**One builder for every file of the schema.** The registered file is the spec folder's
`inputs.json` (INPUTS, the default; it resolves at the registration's head). Development, the
smokes, the format sample and the rehearsal pass an invented file of the same schema (the
references' `out/invented_inputs.json` for the rehearsal, the builder's own `invented.py` for the
smokes and the sample), with its path and sha256 recorded beside each run. Nothing here steps a
world: definition() writes a declaration and parse_check() parses and binds them, no step taken
(CRITERIA.md §9's first-run rule).

**A run's definition** (definition(inputs, name, step, part=None)) is its family block's world:
- the tissue `cells.model.resolved_pump_tissue@3` under `cells.model.resolved_pump_composite@1`,
  K and Y the background, every patch at zero permeability, the held bath's closure (no gauge);
- every neutral row an inventory species, each start the file's fmol literal at its place, exactly;
- `cells.operator.templated_polymerisation@1`: the pools, chains with their §9 releases,
  degradations, exports and outside degradations, its rates as controls from t = 0, and in family
  A the template's newcomer rates;
- in a labelled run `cells.operator.neutral_arrival_labels@1`: each labelled row with the declared
  labels, `pool0`'s share at every cell and finite node, each chain a derived producer with the
  family's windows (amendment G), and each row's label in force from t = 0;
- in family A `cells.operator.scheduled_cell_replacement@1` with its junction formation law, the
  registered replacement and the template's starts;
- the family's one set of execution keys (family_execution): every key but the step and the energy
  check is the same across a family's honest runs and plants (CRITERIA.md §3.7). X2
  (`cells.execution.step_doubled_energy@1` at the cap 2 × 10⁻³) is on every honest run and on no
  plant run (D417).

**The roles' variants,** as `inputs.json` registers them:
- reordered: the cells, patches, pools, chains (with their releases), degradations, exports and
  outside degradations declared in reverse; the nodes, species, the label owner's entries and the
  experiment's controls keep their order;
- twin: no label owner and no label arrivals; each release keeps its label field;
- restart: part 1 the family's world with the horizon at the checkpoint; part 2 the whole world,
  which the driver resumes from part 1's checkpoint;
- `D rate0`: the zero-rate route declared, at rate 0; a world-data plant: its honest run's with its
  registered change (`Pa1`: the labels; `Pd1`: the zero-rate route's rate).

The in-process patches' worlds are their honest runs' (fr38_v3/plants/ holds their patches).
"""

import copy
import hashlib
import json
from pathlib import Path

from cells.definitions import pump_composite_spec as cs
from cells.registry.inventory_species import add_inventory_species

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "validation/gene_regulation/fr38_v3/spec/inputs.json"
SCHEMA = "cells.fr38_v3.inputs@1"
POLY = "cells.operator.templated_polymerisation@1"
LABELS = "cells.operator.neutral_arrival_labels@1"
REPLACEMENT = "cells.operator.scheduled_cell_replacement@1"
TISSUE = "cells.model.resolved_pump_tissue@3"
IMEX = "cells.solver.imex_ars222_face_electromigration@1"
FIELD = "cells.solver.capacitive_reduction_gauged_damped_newton@2"
CLOSURE = "cells.field_closure.resolved_capacitor_components_current_continuity@1"
PASSIVE = "cells.route.constant_field@1"
X2 = {"check": "cells.execution.step_doubled_energy@1", "integration_error_cap": 2e-3}
BACKGROUND = ("K", "Y")
CAPACITANCE_F_PER_M2 = 0.01  # The patches' (no ion moves: every permeability is 0).
FLOOR_FMOL = 1e-20
DIFFUSIVITY_M2_PER_S = 1e-10  # A row of a cell with no face moves nothing by it.
ATOL_BACKGROUND_FMOL, ATOL_ROW_FMOL = 1e-10, 1e-16
FINEST_STEP_S = 0.25  # The retry's finest rung: max_steps covers it at every family's horizon.
# The family's one trace-storage cap (CRITERIA.md §3.7, the lead's ruling on R06): its admission
# estimate at 0.25 s from the start, the largest over its runs, on the registered definitions,
# with the working size W it was computed from (parse_check recomputes both and refuses a cap
# below any run's estimate).
# Computed by fr38_v3/parse_check.py on the registered inputs.json at 4bb0ae30 (sha256 f198bb47…),
# parse only: each family's largest whole-grid estimate at 0.25 s, its labelled honest run's.
MAX_TRACE_BYTES = {"A": 5_589_095_792, "C": 1_111_661_808, "D": 668_460_656}
WORKING_SIZE = {"A": 14_480, "C": 3_176, "D": 2_144}
# The family's one max_steps (amendment 1, item 1): its registered horizon at the retry's finest
# step, ceil(horizon / FINEST_STEP_S) + 8, fixed for every inputs file. So an invented world's
# execution keys are its family's filed ones, and a ceiling above a shorter world's steps is
# harmless (parse_check checks both).
MAX_STEPS = {"A": 48_008, "C": 43_208, "D": 38_408}


def load(path=None):
    """(inputs, path, the sha256 of its bytes) of an inputs file of SCHEMA (INPUTS by default)."""
    path = Path(INPUTS if path is None else path)
    data = path.read_bytes()
    inputs = json.loads(data)
    if inputs.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {inputs.get('schema')!r}, not {SCHEMA}")
    return inputs, path, hashlib.sha256(data).hexdigest()


def run_of(inputs, name):
    """The run's entry of the file (its `runs`), by name."""
    found = [r for r in inputs["runs"] if r["name"] == name]
    if len(found) != 1:
        raise ValueError(f"run {name!r} is registered {len(found)} times, not once")
    return found[0]


def honest_base(inputs, name):
    """The honest run a run's world is (a plant's `judged_as`; itself otherwise)."""
    run = run_of(inputs, name)
    return run["judged_as"] or run["name"]


def keys(inputs, name, retry=False):
    """The run's keys: its steps' reprs, or the restart's two parts."""
    run = run_of(inputs, name)
    if retry:
        if run["role"] == "plant":
            return []
        if run["role"] == "restart":
            return list(run["keys"])
        return [repr(s) for s in inputs["families"][run["family"]]["grid"]["retry_rungs_s"]]
    return list(run["keys"])


def family_execution(inputs, family, step):
    """The family's execution keys at a step (module docstring)."""
    b = inputs["families"][family]
    places = b["places"]
    cells = [p for p, v in places.items() if v["kind"] == "cell"]
    outside = [p for p, v in places.items() if v["kind"] != "cell"]
    atol = {row: ATOL_BACKGROUND_FMOL for row in BACKGROUND}
    atol |= {row: ATOL_ROW_FMOL for row in b["species"] if row not in BACKGROUND}
    return dict(
        dt=float(step),
        capacity=len(cells),
        extracellular_capacity=len(outside),
        membrane_capacity=len(b["patches"]),
        edge_capacity=0,
        face_capacity=1,
        channel_capacity=0,
        backend="cpu",
        jit=True,
        precision="float64",
        solver=IMEX,
        field_solver=FIELD,
        max_steps=int(MAX_STEPS[family]),
        max_trace_bytes=int(MAX_TRACE_BYTES[family]),
        material_balance_atol_fmol=atol,
    )


def _labels_of(block, change):
    """The label owner's declared labels, producers and hand-written source entries."""
    lab = block["labels"]
    declared, producers, schedules = list(lab["declared"]), dict(lab["producers"]), []
    if change is not None and "producers" in change:
        declared, producers = list(change["declared"]), dict(change["producers"])
        entry = change["source_entry"]
        schedules.append(
            dict(
                species=entry["species"],
                source=entry["source"],
                schedule=[
                    dict(time=float(s["time"]), label=s["label"]) for s in change["schedule"]
                ],
            )
        )
    return declared, producers, schedules


def definition(inputs, name, step, part=None):
    """The engine declaration of run `name` at `step` (module docstring); part "part 1" or
    "part 2" for a restart's."""
    run = run_of(inputs, name)
    family = run["family"]
    b = copy.deepcopy(inputs["families"][family])
    role = run["role"]
    base = run_of(inputs, honest_base(inputs, name))
    change = run["change"] if run["plant_kind"] == "world data" else None
    labelled = run["labelled"]
    x2 = role != "plant"
    reverse = base["role"] == "reordered"
    if (base["role"] == "restart") != (part is not None):
        raise ValueError(f"run {name!r}: part {part!r} for role {base['role']}")
    horizon = b["grid"]["horizon_s"]
    if part == "part 1":
        horizon = float(b["restart"]["checkpoint_s"])
    elif part not in (None, "part 2"):
        raise ValueError(f"part {part!r}")
    degradations = dict(b["degradations"])
    if name in ("D rate0",) or base["name"] == "D rate0":
        degradations |= copy.deepcopy(b["zero_rate_route"])
    if change is not None:
        for path, value in change.items():
            if path.startswith("zero_rate_route."):
                _, route, key = path.split(".")
                degradations[route][key] = dict(value)
    raw = _world(b, degradations, step=step, horizon=horizon, family=family, inputs=inputs)
    poly = next(o for o in raw["model"]["operators"] if o["law"] == POLY)
    if labelled:
        declared, producers, schedules = _labels_of(b, change)
        lab = b["labels"]
        places = [p for p, v in b["places"].items() if v["kind"] in ("cell", "finite node")]
        species = []
        for row in lab["rows"]:
            species.append(
                dict(
                    id=row,
                    labels=list(declared),
                    initial=[dict(node=place, shares=dict(lab["initial"])) for place in places],
                    producers=[
                        dict(
                            source=chain,
                            windows=[
                                dict(
                                    label=w,
                                    **{
                                        "from": b["windows"][w]["from_s"],
                                        "to": b["windows"][w]["to_s"],
                                    },
                                )
                                for w in ws
                            ],
                        )
                        for chain, ws in producers.items()
                    ],
                )
            )
        raw["model"]["operators"].append(dict(law=LABELS, species=species))
        raw["experiment"]["label_arrivals"] = [
            dict(species=row, schedule=[dict(time=0.0, label=lab["in_force"])])
            for row in lab["rows"]
        ] + schedules
    if b["replacements"]:
        raw = _with_replacements(raw, b)
        poly = next(o for o in raw["model"]["operators"] if o["law"] == POLY)
        poly["templates"] = [
            dict(template_id=tid, rates={k: float(v["value"]) for k, v in t["rates"].items()})
            for tid, t in b["templates"].items()
        ]
    if x2:
        raw["execution"]["energy_check"] = dict(X2)
    if reverse:
        m = raw["model"]
        m["cells"] = list(reversed(m["cells"]))
        m["membranes"] = list(reversed(m["membranes"]))
        poly = next(o for o in m["operators"] if o["law"] == POLY)
        for key in ("pools", "chains", "degradations", "exports", "outside_degradations"):
            if key in poly:
                poly[key] = list(reversed(poly[key]))
    return raw


def _world(b, degradations, *, step, horizon, family, inputs):
    """The tissue, its rows and the gene unit, without labels, replacement or X2."""
    places = b["places"]
    cells = [p for p, v in places.items() if v["kind"] == "cell"]
    nodes = [p for p, v in places.items() if v["kind"] == "finite node"]
    baths = [p for p, v in places.items() if v["kind"] == "held bath"]
    starts = b["starts"]
    every = b["grid"]["output_every_s"]

    def background(place):
        return {row: float(starts[place][row]["fmol"]) for row in BACKGROUND}

    model = dict(
        id=TISSUE,
        temperature_K=float(inputs["constants"]["temperature_K"]),
        species=[dict(id=row, valence=int(b["species"][row]["valence"])) for row in BACKGROUND],
        cells=[
            dict(
                id=c,
                volume_pL=float(places[c]["volume_pL"]),
                initial_amount_fmol=background(c),
                fixed_charge_equivalent_fmol=0.0,
                initial_charge_C=0.0,
            )
            for c in cells
        ],
        extracellular=[
            dict(
                id=o,
                volume_pL=float(places[o]["volume_pL"]),
                initial_amount_fmol=background(o),
                fixed_charge_equivalent_fmol=0.0,
                initial_charge_C=0.0,
                reservoir=o in baths,
                boundary_potential_V=0.0,
            )
            for o in [*nodes, *baths]
        ],
        membranes=[
            dict(
                id=pid,
                inside=pt["inside"],
                outside=pt["outside"],
                area_m2=float(pt["area_m2"]),
                capacitance_F=CAPACITANCE_F_PER_M2 * float(pt["area_m2"]),
                permeability_m_per_s={row: float(pt["permeability"]) for row in BACKGROUND},
                law=PASSIVE,
                pump=None,
                calcium_pump=None,
            )
            for pid, pt in b["patches"].items()
        ],
        junctions=[],
        faces=[],
        channels=[],
        closure=dict(law=CLOSURE, gauge_reference=None),
    )
    steps_out = int(round(horizon / every))
    raw = dict(
        schema_version=1,
        model=model,
        experiment=dict(
            end_time=float(horizon),
            observation_times=[k * every for k in range(steps_out + 1)],
            membrane_controls=[
                dict(membrane_id=pid, schedule=[dict(time=0.0, availability=1.0)])
                for pid in b["patches"]
            ],
            junction_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            channel_controls=[],
        ),
        execution=family_execution(inputs, family, step),
    )
    rows = [row for row in b["species"] if row not in BACKGROUND]
    for row in rows:
        conc = {p: float(starts[p][row]["fmol"]) / float(places[p]["volume_pL"]) for p in places}
        raw = add_inventory_species(
            raw,
            row,
            trace_mM=float(inputs["constants"]["trace_mM"]),
            diffusivity_m2_per_s=DIFFUSIVITY_M2_PER_S,
            floor_fmol=FLOOR_FMOL,
            concentrations_mM=conc,
        )
    # add_inventory_species writes each row's floor as its balance tolerance; the family's own
    # (family_execution) govern, the same at every run.
    raw["execution"]["material_balance_atol_fmol"] = family_execution(inputs, family, step)[
        "material_balance_atol_fmol"
    ]
    m = raw["model"]
    for entry in (*m["cells"], *m["extracellular"]):
        for row in rows:  # Each start is the file's fmol literal, exactly (SPEC.md §0).
            entry["initial_amount_fmol"][row] = float(starts[entry["id"]][row]["fmol"])
    m["standard_concentration_mM"] = float(inputs["constants"]["standard_concentration_mM"])
    for entry in m["species"]:
        s = b["species"][entry["id"]]
        if "standard_mu_RT" in s:
            entry["standard_mu_RT"] = float(s["standard_mu_RT"])
    moieties = {}
    for row, s in b["species"].items():
        for moiety, weight in s.get("moieties", {}).items():
            moieties.setdefault(moiety, {})[row] = int(weight)
    m["moieties"] = [dict(id=k, weights=v) for k, v in moieties.items()]
    raw = cs.frozen_definition(raw)
    residues = {c["product"]: int(c["residues"]) for c in b["chains"].values()}
    for c in b["chains"].values():
        for fate in c["release"]["fates"].values():
            residues.setdefault(fate, int(c["residues"]))
    chains, rates = [], []
    for c in b["chains"].values():
        r = c["release"]
        chains.append(
            dict(
                id=c["id"],
                pool=c["pool"],
                template=dict(copies=int(c["template_copies"])),
                product=c["product"],
                residues=int(c["residues"]),
                stages=int(c["stages"]),
                speed_per_s=float(c["speed_nt_per_s"]),
                draws={k: int(v) for k, v in c["draws"].items()},
                releases={k: int(v) for k, v in c["releases"].items()},
                saturation_mM={k: float(v) for k, v in c["saturation_mM"].items()},
                release=dict(
                    id=r["id"],
                    dwell_s=float(r["dwell_s"]),
                    machine=r["machine"],
                    durable_fraction=float(r["durable_fraction"]),
                    fates=[
                        dict(durable=r["fates"]["durable"], short_lived=r["fates"]["short_lived"])
                    ],
                    label=dict(at=r["label_at"]),
                    initial_copies=[float(r["initial_copies"])],
                ),
            )
        )
        rates.append((c["id"], float(c["k_I_per_mM_s"])))
    degs = []
    for did, d in degradations.items():
        degs.append(
            dict(
                id=did,
                cell=d["place"],
                polymer=d["row"],
                residues=residues[d["row"]],
                monomers={d["monomer"]: 1},
                standard_free_energy=None,
            )
        )
        rates.append((did, float(d["k_per_s"]["value"])))
    block = dict(
        law=POLY,
        standard_concentration_mM=float(inputs["constants"]["standard_concentration_mM"]),
        species=[
            dict(
                id=row,
                catalogue=None,
                evidence=None,
                standard_mu_RT=float(b["species"][row]["standard_mu_RT"]),
            )
            for row in rows
        ],
        pools=[
            dict(id=k, cell=p["cell"], machines=float(p["machines_copies"]))
            for k, p in b["pools"].items()
        ],
        chains=chains,
        degradations=degs,
        transfers=[],
    )
    if b["exports"]:
        block["exports"] = [
            dict(
                id=e,
                row=x["row"],
                patch=x["patch"],
                coupling={k: int(v) for k, v in x["coupling"].items()},
                saturation_mM={k: float(v) for k, v in x["saturation_mM"].items()},
            )
            for e, x in b["exports"].items()
        ]
        rates += [(e, float(x["k_E_per_s"]["value"])) for e, x in b["exports"].items()]
    if b["outside_degradations"]:
        block["outside_degradations"] = [
            dict(
                id=d,
                node=x["node"],
                polymer=x["row"],
                residues=residues[x["row"]],
                monomers={x["monomer"]: 1},
                standard_free_energy=None,
            )
            for d, x in b["outside_degradations"].items()
        ]
        rates += [(d, float(x["k_per_s"]["value"])) for d, x in b["outside_degradations"].items()]
    raw["model"]["operators"] = [block]
    raw["experiment"]["polymerisation_controls"] = [
        dict(route_id=r, schedule=[dict(time=0.0, value=v)]) for r, v in rates
    ]
    return raw


def _with_replacements(raw, b):
    """Family A's replacement (cells.operator.scheduled_cell_replacement@1), each template's starts
    the file's fmol literals."""
    from validation.tissue import secreted_species_fixtures as sfx

    templates = []
    for tid, t in b["templates"].items():
        tmpl = sfx.template(raw, t["slot"], tid)
        for row, v in t["starts_fmol"].items():
            tmpl["amounts_fmol"][row] = float(v["fmol"])
        templates.append(tmpl)
    events = [
        (float(r["time_s"]), r["slot"], r["template"], f"{r['slot']}_g{int(r['generation'])}")
        for r in sorted(b["replacements"], key=lambda r: r["time_s"])
    ]
    return sfx.with_replacement(raw, templates, events)
