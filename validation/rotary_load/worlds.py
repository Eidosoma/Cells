"""The rotary-load worlds (rotary-load-v1; its spec folder's SPEC.md §1 and TABLE.md §4): a world's block of
`inputs.json` as the engine's definition at a step, and the echo read back from the definition the engine parsed.

**Arms 3 to 5**, on `cells.model.resolved_pump_tissue@3` alone, solved by ARS(2,2,2). Every world has one cell, end a of
its one membrane patch and the population's P side, and one outside node, end b and N (orientation `{"N": "b"}`). Its one
rotor entity sits on the patch. Everything else is inert: no permeability, pump, channel, junction or face.
- **A held drive** (arms 3 and 5): the ion is neutral and its two rows are held (`held_rows`), so its levels are the
  block's `start_mM` at each end, every stage. The outside node is a held bath.
- **Finite pools** (arm 4): an ion of the block's valence in the cell (P) and one finite outside node (N), no held bath,
  the outside node the closure's gauge (`closure.gauge_reference`). Each node's charge anchor is ±C V₀, the cell's +C V₀
  and the node's −C V₀, so that V_PN(0) = V₀ (B15). An impermeant counter-ion of the opposite valence, at no other
  node, holds each node's inventory charge to its anchor: its amount is (z n_ion − anchor / e) / z, in fmol, as the
  double it is computed to, which JSON writes as the decimal that round-trips it.
- **A free rotor** has no population (a population axis of length zero) and an outside agent; a turned rotor has the
  population `cells.cycle.ion_rotary_step@1` with one-way records, and an outside agent only where its torque is ever
  non-zero. A lock schedule is declared where the block's lock is ever 1. TABLE §4's projections echo an omitted
  torque or lock as `[[0.0, 0.0]]` and `[[0.0, 0]]`.
- **X2** is declared where the run's `energy_check` is, with its two keys (`check`, `integration_error_cap`).
- **The rows** are t = 0 and every registered output the step divides (TABLE §3).

**Arm 6, the register,** on `cells.model.assembly_lineages@2` with `cells.reaction.stochastic_mass_action@1`, exact
events: one definition per lane ℓ (stream lineage ℓ, the run's seed, the molecule starting in state ℓ mod 3). The
three states are finite species of the pool, each step R_i + D_hi + L_lo → R_(i+1) + D_lo + L_hi, the four held at
activities a = c/c° that carry the drive and the load with their shares: ln a(D_hi) = σA, ln a(D_lo) = −(1 − σ)A,
ln a(L_lo) = −λw, ln a(L_hi) = (1 − λ)w, every standard potential 0. So κ⁺ = k₀ e^(σA − λw) and κ⁻ = k₀ e^(−(1 − σ)A
+ (1 − λ)w) (LAWS.md §8), and the echo reads every number of the block back from the lane's definition.

`registered(block)` recognises a registered world by value (the first-run rule, the protocol's §8): its block equals
one of the registered `inputs.json`'s blocks, whatever the run's name.
"""

import copy
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "cells.model.resolved_pump_tissue@3"
SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
FIELD_SOLVER = "cells.solver.capacitive_reduction_gauged_damped_newton@2"
CLOSURE = "cells.field_closure.resolved_capacitor_components_current_continuity@1"
ROUTE_LAW = "cells.route.constant_field@1"
KIND = "cells.kind.transporter@1"
LAW = "cells.cycle.ion_rotary_step@1"
X2 = "cells.execution.step_doubled_energy@1"
REGISTER_MODEL = "cells.model.assembly_lineages@2"
REGISTER_REACTION = "cells.reaction.stochastic_mass_action@1"
REGISTER_FREE_ENERGY = "cells.free_energy.ideal_mixing@1"

CELL, NODE, PATCH = "cell_P", "node_N", "patch_PN"
POPULATION, ROTOR, AGENT = "rotary_step", "rotor", "torque_agent"
ION, COUNTER, INERT = "ion", "counter_ion", "inert"
CELL_VOLUME_PL = 1.0  # A held drive's and a free rotor's cell (held rows read their declared levels).
NODE_VOLUME_PL = 1.0
PATCH_AREA_M2 = 1e-10
PATCH_CAPACITANCE_F = 1e-12  # A held drive's or a free rotor's patch: no charge moves across it.
CHARGE_PER_FMOL = 6.02214076e23 * 1.602176634e-19 * 1e-15  # C per fmol, as the engine's (laws/electrochemistry).

C0_MM = 1000.0  # The register's standard concentration.
REGISTER_CONVENTIONS = {
    "free_energy_form": "discrete", "condensed_measure": "multinomial", "membrane_kinetics": "count_on_m",
    "lumen_volume": "declared", "empty_catalyst_phase": "uncatalysed", "last_molecule": "kept",
}  # fmt: skip
REGISTER_POOL_L = 1e-21
DRIVE, LOAD = ("D_hi", "D_lo"), ("L_lo", "L_hi")
ECHO_KEYS = ("end_s", "ion", "lock", "membrane", "population", "register", "rotor", "temperature_K",
             "torque_pN_nm")  # fmt: skip


class WorldError(ValueError):
    """A block this registration's worlds do not hold."""


# ------------------------------------------------------------------ times


def on_grid(t, dt):
    """The step index of time t on the grid of step dt, or None where t is not a multiple of dt."""
    k = round(t / dt)
    return int(k) if abs(k * dt - t) <= 1e-12 * max(1.0, abs(t)) else None


def output_times(block, dt):
    """TABLE §3's rows: t = 0 and every registered output the step divides."""
    out = [0.0]
    for t in block.get("outputs_s") or ():
        if t > 0 and on_grid(t, dt) is not None:
            out.append(float(t))
    return out


# ------------------------------------------------------------------ the first-run rule


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def registered_inputs():
    """The registered inputs.json: the spec folder's, else ROTARY_LOAD_INPUTS's path; None where neither exists."""
    for path in (HERE / "spec" / "inputs.json", os.environ.get("ROTARY_LOAD_INPUTS")):
        if path and Path(path).is_file():
            return json.loads(Path(path).read_text(encoding="utf-8"))
    return None


def registered(block):
    """The registered world whose block equals `block` by value, or None. Raises where no registered inputs are found,
    so that the rule fails closed."""
    data = registered_inputs()
    if data is None:
        raise WorldError(
            "the first-run rule needs the registered inputs.json: the spec folder's, or ROTARY_LOAD_INPUTS's path"
        )
    mine = canonical(block)
    for name, other in data["worlds"].items():
        if canonical(other) == mine:
            return name
    return None


# ------------------------------------------------------------------ arms 3 to 5


def _node(name, volume, amounts, charge, *, outside, reservoir=False):
    node = dict(id=name, volume_pL=volume, initial_amount_fmol=dict(amounts), fixed_charge_equivalent_fmol=0.0,
                initial_charge_C=charge)  # fmt: skip
    return node | (dict(reservoir=reservoir, boundary_potential_V=0.0) if outside else {})


def _schedule(series, value_key):
    return [{"time": float(t), value_key: v} for t, v in series]


def rotor_entry(block):
    """The rotor's declaration (one entity): turned by the population where `turned`, with an outside agent where
    the rotor is free or its torque is ever non-zero."""
    rotor = block["rotor"]
    entry = dict(id=ROTOR, host=PATCH, count=rotor["count"], drag=dict(value=rotor["drag"]["value"],
                                                                       per=rotor["drag"]["per"]))  # fmt: skip
    if rotor["turned"]:
        entry["turned_by"] = POPULATION
    if needs_agent(block):
        entry["external_source"] = AGENT
    return entry


def needs_agent(block):
    return not block["rotor"]["turned"] or any(v != 0.0 for _, v in block["torque_pN_nm"])


def rotor_controls(block):
    entry = {"rotor_id": ROTOR}
    if needs_agent(block):
        entry["torque"] = _schedule(block["torque_pN_nm"], "torque_pN_nm")
    if any(v != 0 for _, v in block["lock"]):
        entry["lock"] = _schedule(block["lock"], "locked")
    return [entry] if len(entry) > 1 else []


def population_entry(block):
    population, ion = block["population"], block["ion"]
    if population.get("slip") is not None:
        raise WorldError("a slip mode is P3's plant, which its patch declares")
    return dict(
        id=POPULATION, host=PATCH, law=LAW, orientation={"N": "b"},
        capacity_fmol_s=population["capacity_fmol_s"], roles={"ion": ION},
        parameters=dict(steps_per_turn=population["steps_per_turn"], load_share=population["load_share"],
                        voltage_share=population["voltage_share"]),
        held_rows=[["ion", "P"], ["ion", "N"]] if ion["held"] else [],
        one_way=True,
    )  # fmt: skip


def _pools(block):
    """(species, cell, node, closure gauge): the nodes of a world, its ion's and counter-ion's amounts and anchors."""
    ion, membrane = block["ion"], block["membrane"]
    if ion is None:  # A free rotor: one inert species, at no voltage.
        species = [dict(id=INERT, valence=0)]
        cell = _node(CELL, CELL_VOLUME_PL, {INERT: CELL_VOLUME_PL}, 0.0, outside=False)
        node = _node(NODE, NODE_VOLUME_PL, {INERT: NODE_VOLUME_PL}, 0.0, outside=True, reservoir=True)
        return species, cell, node, None, PATCH_CAPACITANCE_F
    z = ion["valence"]
    if ion["held"]:
        if z != 0:
            raise WorldError("a held ion is neutral (a held row is neutral in version 1)")
        species = [dict(id=ION, valence=0)]
        cell = _node(CELL, CELL_VOLUME_PL, {ION: ion["start_mM"]["P"] * CELL_VOLUME_PL}, 0.0, outside=False)
        node = _node(NODE, NODE_VOLUME_PL, {ION: ion["start_mM"]["N"] * NODE_VOLUME_PL}, 0.0, outside=True,
                     reservoir=True)  # fmt: skip
        return species, cell, node, None, PATCH_CAPACITANCE_F
    if membrane is None or ion["volumes_pL"] is None:
        raise WorldError("finite pools declare their volumes and the membrane")
    if z == 0:
        raise WorldError("finite pools here carry a charged ion")
    capacitance = membrane["capacitance_pF"] * 1e-12
    anchor = capacitance * membrane["start_voltage_mV"] * 1e-3  # The cell's, +C V0; the node's, -C V0.
    species = [dict(id=ION, valence=z), dict(id=COUNTER, valence=-z)]
    nodes = []
    for name, side, charge in ((CELL, "P", anchor), (NODE, "N", -anchor)):
        volume = ion["volumes_pL"][side]
        n_ion = ion["start_mM"][side] * volume
        counter = (z * n_ion - charge / CHARGE_PER_FMOL) / z  # Its inventory charge is its anchor.
        if not counter > 0:
            raise WorldError(f"the {side} pool cannot hold its anchor with a positive counter-ion amount")
        nodes.append(_node(name, volume, {ION: n_ion, COUNTER: counter}, charge, outside=name == NODE))
    return species, nodes[0], nodes[1], NODE, capacitance


def definition(block, step_s, *, energy_check=None):
    """The engine's definition of an arm 3 to 5 world at step `step_s` (the module docstring). energy_check: the
    run's {"cap": ...} or None."""
    for key in ("end_s", "rotor", "torque_pN_nm", "lock", "temperature_K", "execution"):
        if key not in block:
            raise WorldError(f"a rotor world's block holds {key}")
    if on_grid(block["end_s"], step_s) is None:
        raise WorldError("the step divides the horizon")
    for series in (block["torque_pN_nm"], block["lock"]):
        if any(on_grid(t, step_s) is None for t, _ in series):
            raise WorldError("every schedule time is a multiple of the step")
    species, cell, node, gauge, capacitance = _pools(block)
    ids = [s["id"] for s in species]
    patch = dict(id=PATCH, inside=CELL, outside=NODE, area_m2=PATCH_AREA_M2, capacitance_F=capacitance,
                 permeability_m_per_s=dict.fromkeys(ids, 0.0), law=ROUTE_LAW, pump=None, calcium_pump=None)  # fmt: skip
    populations = [] if block["population"] is None else [population_entry(block)]
    if (block["population"] is None) == block["rotor"]["turned"]:
        raise WorldError("a turned rotor has its population and a free rotor none")
    tolerance = block["execution"]["material_tolerance_fmol"]
    steps = on_grid(block["end_s"], step_s)
    model = dict(
        id=MODEL, temperature_K=block["temperature_K"], species=species, cells=[cell], extracellular=[node],
        membranes=[patch], junctions=[], faces=[], closure=dict(law=CLOSURE, gauge_reference=gauge), channels=[],
        transporters={"populations": populations, "rotors": [rotor_entry(block)]},
    )  # fmt: skip
    experiment = dict(
        end_time=block["end_s"], observation_times=output_times(block, step_s),
        membrane_controls=[dict(membrane_id=PATCH, schedule=[dict(time=0.0, availability=1.0)])],
        junction_controls=[], pump_controls=[], calcium_pump_controls=[], channel_controls=[],
    )  # fmt: skip
    controls = rotor_controls(block)
    if controls:
        experiment["rotor_controls"] = controls
    execution = dict(
        dt=step_s, capacity=1, extracellular_capacity=1, membrane_capacity=1, edge_capacity=0, face_capacity=1,
        channel_capacity=0, backend="cpu", jit=True, precision="float64", solver=SOLVER, field_solver=FIELD_SOLVER,
        max_steps=steps + 8, max_trace_bytes=2**31, material_balance_atol_fmol=dict.fromkeys(ids, tolerance),
    )  # fmt: skip
    if energy_check is not None:
        execution["energy_check"] = dict(check=X2, integration_error_cap=energy_check["cap"])
    return dict(schema_version=1, model=model, experiment=experiment, execution=execution)


# ------------------------------------------------------------------ arm 6


def register_world(block, lane):
    """One lane's world of the register (the module docstring)."""
    reg = block["register"]
    if reg["states"] != 3:
        raise WorldError("the register has three states")
    A, w, sigma, lam = reg["drive_kBT"], reg["load_kBT"], reg["drive_share"], reg["load_share"]
    logs = {DRIVE[0]: sigma * A, DRIVE[1]: -(1.0 - sigma) * A, LOAD[0]: -lam * w, LOAD[1]: (1.0 - lam) * w}

    def species(name, moiety, phase):
        return {"id": name, "moieties": {moiety: 1}, "standard_mu_RT": {phase: 0.0}, "catalogue": None,
                "evidence": None}  # fmt: skip

    held = [{"id": n, "kind": "held", "held_mM": C0_MM * math.exp(logs[n])} for n in (*DRIVE, *LOAD)]
    steps = [
        {"id": f"step_{i}", "phase": "pool", "law": REGISTER_REACTION, "forward_rate_per_s": reg["rate_per_s"],
         "reactants": {f"R{i}": 1, DRIVE[0]: 1, LOAD[0]: 1},
         "products": {f"R{(i + 1) % 3}": 1, DRIVE[1]: 1, LOAD[1]: 1}}
        for i in range(3)
    ]  # fmt: skip
    return {
        "units": {"time": "s", "temperature_K": block["temperature_K"], "standard_concentration_mM": C0_MM},
        "conventions": dict(REGISTER_CONVENTIONS),
        "species": [*(species(f"R{i}", "r", "solution") for i in range(3)), species(DRIVE[0], "d", "solution"),
                    species(DRIVE[1], "d", "solution"), species(LOAD[0], "l", "solution"),
                    species(LOAD[1], "l", "solution"), species("M", "m", "bilayer")],
        "phases": {"pool": {"volume_L": REGISTER_POOL_L,
                            "species": [*({"id": f"R{i}", "kind": "finite"} for i in range(3)), *held]},
                   "membrane": {"species": ["M"]}},
        "steps": steps,
        "free_energy": [{"law": REGISTER_FREE_ENERGY}],
        "founder": {**{f"R{i}@pool": int(i == lane % 3) for i in range(3)}, "M@membrane": 1},
    }  # fmt: skip


def register_definition(block, lane, seed):
    return {
        "schema_version": 1,
        "model": {"id": REGISTER_MODEL, "world": register_world(block, lane)},
        "experiment": {"time_horizon_s": block["end_s"], "event_limit": 2**40, "row_every_events": 2**40,
                       "observation_times_s": [], "trace": False, "uniforms": False},
        "execution": {"backend": "cpu", "precision": "float64", "mode": "single_lineage",
                      "stream": {"seed": seed, "environment": 0, "lineage": lane, "branch": 0},
                      "molecule_capacity": 8, "chunk_events": 32},
    }  # fmt: skip


# ------------------------------------------------------------------ the echo (TABLE §4)


def _series(entries, key, cast):
    return [[float(e["time"]), cast(e[key])] for e in entries]


def echo(definition_ran, block):
    """TABLE §4's echo: the block's keys but outputs_s, compare_s and execution, read back from the definition the
    engine parsed and ran (its spec.to_dict()), with null where the block has null, and `step_s` added."""
    if "register" in block:
        return register_echo(definition_ran, block)
    m, x, e = definition_ran["model"], definition_ran["execution"], definition_ran["experiment"]
    declared = m["transporters"]
    (rotor,) = declared["rotors"]
    nodes = {n["id"]: n for n in (*m["cells"], *m["extracellular"])}
    sides = {"P": nodes[CELL], "N": nodes[NODE]}
    out = {"end_s": float(e["end_time"]), "temperature_K": float(m["temperature_K"])}
    out["rotor"] = {"count": int(rotor["count"]),
                    "drag": {"per": rotor["drag"]["per"], "value": float(rotor["drag"]["value"])},
                    "turned": rotor.get("turned_by") is not None}  # fmt: skip
    controls = {c["rotor_id"]: c for c in e.get("rotor_controls", [])}.get(rotor["id"], {})
    out["torque_pN_nm"] = _series(controls["torque"], "torque_pN_nm", float) if "torque" in controls else [[0.0, 0.0]]
    out["lock"] = _series(controls["lock"], "locked", int) if "lock" in controls else [[0.0, 0]]
    populations = declared["populations"]
    if not populations:
        out["population"], out["ion"] = None, None
    else:
        (pop,) = populations
        parameters = pop["parameters"]
        out["population"] = {"capacity_fmol_s": float(pop["capacity_fmol_s"]),
                             "load_share": float(parameters["load_share"]), "slip": None,
                             "steps_per_turn": int(parameters["steps_per_turn"]),
                             "voltage_share": float(parameters["voltage_share"])}  # fmt: skip
        ion_id = pop["roles"]["ion"]
        valence = {s["id"]: s["valence"] for s in m["species"]}[ion_id]
        held = sorted(map(tuple, pop.get("held_rows", []))) == [("ion", "N"), ("ion", "P")]
        levels = {side: node["initial_amount_fmol"][ion_id] / node["volume_pL"] for side, node in sides.items()}
        out["ion"] = {"held": held, "start_mM": {"N": float(levels["N"]), "P": float(levels["P"])},
                      "valence": float(valence),
                      "volumes_pL": None if held else {side: float(n["volume_pL"]) for side, n in sides.items()}}  # fmt: skip
    if block.get("membrane") is None:
        out["membrane"] = None
    else:
        (patch,) = m["membranes"]
        capacitance = patch["capacitance_F"]
        out["membrane"] = {"capacitance_pF": float(capacitance * 1e12),
                           "start_voltage_mV": float(sides["P"]["initial_charge_C"] / capacitance * 1e3)}  # fmt: skip
    out = {k: v for k, v in out.items() if k in block}
    out["step_s"] = float(x["dt"])
    return out


def register_echo(lane_definition, block, lanes=None):
    """Arm 6's echo from lane 0's definition: every number of the register's block read back (the module docstring);
    `lanes` the number of lane definitions the run ran."""
    world = lane_definition["model"]["world"]
    held = {s["id"]: s["held_mM"] for s in world["phases"]["pool"]["species"] if s["kind"] == "held"}
    c0 = world["units"]["standard_concentration_mM"]
    A = math.log(held[DRIVE[0]] / held[DRIVE[1]])
    w = math.log(held[LOAD[1]] / held[LOAD[0]])
    rates = {s["forward_rate_per_s"] for s in world["steps"]}
    if len(rates) != 1:
        raise WorldError("the register's three steps share one rate")
    register = {
        "drive_kBT": A, "drive_share": math.log(held[DRIVE[0]] / c0) / A if A else None,
        "lanes": int(lanes) if lanes is not None else None,
        "load_kBT": w, "load_share": -math.log(held[LOAD[0]] / c0) / w if w else None,
        "rate_per_s": float(rates.pop()),
        "states": sum(1 for s in world["phases"]["pool"]["species"] if s["kind"] == "finite"),
    }  # fmt: skip
    out = {"end_s": float(lane_definition["experiment"]["time_horizon_s"]), "register": register,
           "temperature_K": float(world["units"]["temperature_K"])}  # fmt: skip
    out = {k: v for k, v in out.items() if k in block}
    out["step_s"] = None
    return out


def expected_echo(block, step_s):
    """The echo of a run refused at parse (TABLE §4): the world's block as registered, key for key, with step_s."""
    out = {k: copy.deepcopy(v) for k, v in block.items() if k in ECHO_KEYS}
    out["step_s"] = None if "register" in block else float(step_s)
    return out
