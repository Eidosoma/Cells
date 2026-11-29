"""Liquid routing's smokes: invented worlds at every registered step and heat (the protocol's §5 step 6), so that a
step the engine refuses is found before the registration tag.

**Invented** (SPEC §8; the lead's rule for the first-run rule, 28 November 2026): each world has the builder's own
volumes, flows, times and concentrations, none of the spec folder's, and differs from every registered world by a
factor of at least 2 in one dimensionless group its outputs depend on, or has a different network. The groups a
refusal depends on (kh, rho, chi) keep their registered values, at the registered steps and heats. Here:
- **the two-well worlds** (arm 1, the expected stops, arm 2's form): volumes 9 and 3.6 pL, so V2/V1 = 0.4 where
  the registration has 1 and 4; PA = 9/28 pL/s (k = 1/8 per s, arm 1's) or 9/224 pL/s (k = 1/64 per s, arm 2's),
  so kh is the registered kh at every registered step (asserted); arm 2's form over 41 s; the level kinds of the
  registered starts (a background far below the difference, a ratio of 4, a ratio near 1, a trace at 3e-12 mM), at
  the builder's own levels. With the lower level in the smaller well, chi lies above its registered value at the
  same kh and level ratio (about 1.4 times the equal-volume case): the smokes test the registered kh at a harder
  chi. The held host's trace (the cell and the bath, 1e-12 mM) is the world builder's form for every world (SPEC
  §0), not a smoke's value.
The router's arms (3 to 6, and arm 2's exchange) join once lr-engine's c2 and c3 run.

Usage (PYTHONPATH=src:., JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu; the CPUs the lead allots: 22 and 23 from 28 November 2026):
  python -B -m validation.liquid_routing.smoke jobs OUT [--arms 1 2]
  python -B -m validation.liquid_routing.jobs run OUT --cpus 22,23
  python -B -m validation.liquid_routing.smoke summary OUT
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from validation.liquid_routing import jobs

V1, V2 = 9.0, 3.6  # pL: V2/V1 = 0.4.
PA_ARM1 = 9.0 / 28.0  # pL/s: k = PA (1/V1 + 1/V2) = 1/8 per s, arm 1's.
PA_ARM2 = 9.0 / 224.0  # pL/s: k = 1/64 per s, arm 2's.
ARM2_END = 41.0  # s: the builder's own horizon (arm 2's registered one is 48 s).
LEVELS = {  # mM in wells 1 and 2: the registered starts' kinds, the builder's own levels.
    "lo": (3.86, 0.02),  # A background far below the difference.
    "mid": (5.2, 1.3),  # A ratio of 4.
    "hi": (20.9, 17.6),  # A ratio near 1.
    "tr": (5.2, 3e-12),  # An empty well: a trace, the builder's own.
}
EXACT_STEPS = (2.0, 1.0, 0.5, 0.25, 0.125)  # Arm 1's exact j = 0 ... 3 and the retry's j = 4.
DEFAULT_STEPS = (0.125, 0.0625, 0.03125, 0.015625, 0.0078125)  # Arm 1's default j = 0 ... 3, the retry's j = 4.
ARM2_STEPS = (1.0, 0.5, 0.25, 0.125)  # Arm 2's j = 0 ... 2 and the retry's j = 3.
STOPS = (("tr", 0.4), ("mid", 0.8))  # The expected stops' starts and steps.
JUDGED_DEFAULT = ("mid", "hi")  # The kinds of the judged default starts (eq-mid, eq-hi, r4-mid, r4-hi).


def rate(pa):
    """k = PA (1/V1 + 1/V2), per s."""
    return pa * (1.0 / V1 + 1.0 / V2)


assert abs(rate(PA_ARM1) - 1.0 / 8.0) <= 1e-15 and abs(rate(PA_ARM2) - 1.0 / 64.0) <= 1e-16  # Registered k.


def two_wells(levels, pa, *, end="one step", outputs="one step"):
    c1, c2 = levels
    return dict(collectors=[], end_s=end, events=[], faces_pL_per_s=[["1", "2", {"T": pa}]], inlets_mM={},
                labels=None, links_pL_per_s=[], outputs_s=outputs, sites=None,
                start_fmol={"T": {"1": c1 * V1, "2": c2 * V2}}, temperature_K=298.15,
                volumes_pL={"1": V1, "2": V2})  # fmt: skip


def arm1_jobs():
    out = []
    for kind, levels in LEVELS.items():
        block = two_wells(levels, PA_ARM1)
        for h in EXACT_STEPS:
            out.append(jobs.job(f"smoke-{kind} exact h={h!r}", 1, world=f"smoke-{kind}", block=block, step_s=h,
                                heat="exact"))  # fmt: skip
        for h in DEFAULT_STEPS:  # The registration judges the default heat at mid and hi; lo and tr are recorded.
            role = "judged" if kind in JUDGED_DEFAULT else "recorded"
            out.append(jobs.job(f"smoke-{kind} default h={h!r}", 1, world=f"smoke-{kind}", block=block, step_s=h,
                                heat="default", role=role))  # fmt: skip
    return out


def arm2_jobs():
    """Arm 2's no-exchange form at its steps under both heats (48 s at k = 1/64, every step an output), and the
    two expected stops. The exchange's worlds wait for the router."""
    out = []
    block = two_wells((2.6, 0.65), PA_ARM2, end=ARM2_END, outputs="every step")
    for heat in ("exact", "default"):
        for h in ARM2_STEPS:
            out.append(jobs.job(f"smoke-N {heat} h={h!r}", 2, world="smoke-N", block=block, step_s=h, heat=heat))
    for kind, h in STOPS:
        out.append(jobs.job(f"smoke-{kind} default stop h={h!r}", 2, world=f"smoke-{kind}",
                            block=two_wells(LEVELS[kind], PA_ARM1), step_s=h, heat="default", role="expected stop",
                            expects=dict(kind="check", status="refused")))  # fmt: skip
    return out


def block(*, volumes, start, end, outputs="every step", links=(), inlets=None, collectors=(), events=(), faces=(),
          labels=None, sites=None):  # fmt: skip
    """A world block in the spec's schema (inputs.json's keys)."""
    return dict(collectors=list(collectors), end_s=end, events=list(events), faces_pL_per_s=list(faces),
                inlets_mM=dict(inlets or {}), labels=labels, links_pL_per_s=[list(x) for x in links],
                outputs_s=outputs, sites=sites, start_fmol=start, temperature_K=298.15, volumes_pL=dict(volumes))  # fmt: skip


TRACE = 3e-12  # mM: the builder's own trace for an empty chamber or a clean inlet.


def arm2_router_jobs():
    """Arm 2's exchange at its steps under both heats, and P8 event: the two wells of arm 2's form, an exchange of
    well 1 at 51 s by 0.4, its buffer at 0.8 mM (buffered) or at the trace (clean), over 104 s; the registered
    exchange is a half one at 16 s over 48 s."""
    out = []
    for kind, x in (("buffered", 0.8), ("clean", TRACE)):
        world = block(volumes={"1": V1, "2": V2}, start={"T": {"1": 2.6 * V1, "2": 0.65 * V2}}, end=104.0,
                      faces=[["1", "2", {"T": PA_ARM2}]],
                      events=[{"buffer_mM": {"T": x}, "fraction": 0.4, "kind": "exchange", "node": "1",
                               "time_s": 51.0}])  # fmt: skip
        for heat in ("exact", "default"):
            for h in ARM2_STEPS:
                out.append(jobs.job(f"smoke-N-{kind} {heat} h={h!r}", 2, world=f"smoke-N-{kind}", block=world,
                                    step_s=h, heat=heat))  # fmt: skip
        if kind == "buffered":
            out.append(jobs.job("smoke-P8 event", 2, world=f"smoke-N-{kind}", block=world, step_s=0.25, heat="exact",
                                variant="event heat not booked", role="plant",
                                expects=dict(kind="check", status="refused")))  # fmt: skip
    return out


def arm2_q7_jobs():
    """The run-time refusal of a default-heat exchange outside Q7's domain (A4; amendment 7, item 16): two wells of
    0.7 and 7 pL at 2.2 mM, a face at 0.12727 pL/s (kh = 0.05 at 1/4 s, admitted at parse), and at 51 s an exchange
    of the small well by 0.95 with a 0.1 mM buffer, after which chi is about 0.43, above 0.25. Expected: refused,
    kind domain, named "a default-heat exchange outside its domain", with no time_s."""
    world = block(volumes={"1": 0.7, "2": 7.0}, start={"T": {"1": 2.2 * 0.7, "2": 2.2 * 7.0}}, end=56.0,
                  faces=[["1", "2", {"T": 0.12727}]],
                  events=[{"buffer_mM": {"T": 0.1}, "fraction": 0.95, "kind": "exchange", "node": "1", "time_s": 51.0}])  # fmt: skip
    return [jobs.job("smoke-Q7 default h=0.25", 2, world="smoke-Q7", block=world, step_s=0.25, heat="default",
                     role="expected refusal", expects=dict(kind="domain", status="refused"))]  # fmt: skip


def _chain(order, volumes, q, *, end, species=("T", "U"), inlet_mM=None):
    """I -> first -> second -> K at a constant q, T in the first chamber and U in the second."""
    a, b = order
    links = [["I", a, [[0.0, q]]], [a, b, [[0.0, q]]], [b, "K", [[0.0, q]]]]
    level = {("T", a): 4.2, ("U", b): 1.7}  # mM: T in the first chamber, U in the second, the rest at the trace.
    start = {s: {n: level.get((s, n), TRACE) * volumes[n] for n in volumes} for s in species}
    inlets = {"I": {s: [[0.0, (inlet_mM or {}).get(s, TRACE)]] for s in species}}
    return block(volumes=volumes, start=start, end=end, links=links, inlets=inlets, collectors=["K"])


CHAIN_V = {"A": 6.4, "B": 1.6}  # V_B/V_A = 0.25 where the registration has 1 and 2.5.
CHAIN_Q = 0.225  # pL/s: rho = 0.5625 at B at h = 8 (the registered chains' largest is 0.5).


def arm3_jobs():
    """Arm 3's networks at its steps: the chain both ways (8, 1, 1/8 s), a split and merge into two outlets and a
    four-node ring with a side outlet (2, 1, 1/8 s; the registration's are a merge through D and a three-node ring),
    the ring at 4 s refused (rho 1.17 at B), sites at a node no link touches with the no-router twin, and P8 flow.
    Every rate is dyadic, so that every node balances exactly on the declared doubles (A1)."""
    out = []
    for name, order in (("chain", ("A", "B")), ("chain-reversed", ("B", "A"))):
        world = _chain(order, CHAIN_V, CHAIN_Q, end=56.0)
        for h in (8.0, 1.0, 0.125):
            out.append(jobs.job(f"smoke-{name} h={h!r}", 3, world=f"smoke-{name}", block=world, step_s=h, heat="exact"))
    split = block(volumes={"A": 3.3, "B": 1.1, "C": 2.2}, end=50.0, collectors=["K"],
                  start={"T": {"A": 7.5, "B": TRACE * 1.1, "C": TRACE * 2.2},
                         "U": {"A": TRACE * 3.3, "B": TRACE * 1.1, "C": 4.73}},
                  inlets={"I": {"T": [[0.0, TRACE]], "U": [[0.0, TRACE]]}},
                  links=[["I", "A", [[0.0, 0.4375]]], ["A", "B", [[0.0, 0.15625]]], ["A", "C", [[0.0, 0.28125]]],
                         ["B", "K", [[0.0, 0.15625]]], ["C", "K", [[0.0, 0.28125]]]])  # fmt: skip  # Dyadic: exact.
    ring = block(volumes={"A": 3.3, "B": 1.6, "C": 2.2, "D": 2.7}, end=52.0, collectors=["K"],
                 start={"T": {"A": 7.5, "B": TRACE * 1.6, "C": TRACE * 2.2, "D": TRACE * 2.7},
                        "U": {"A": TRACE * 3.3, "B": 3.1, "C": TRACE * 2.2, "D": TRACE * 2.7}},
                 inlets={"I": {"T": [[0.0, TRACE]], "U": [[0.0, TRACE]]}},
                 links=[["I", "A", [[0.0, 0.375]]], ["A", "B", [[0.0, 0.9375]]], ["B", "C", [[0.0, 0.9375]]],
                        ["C", "D", [[0.0, 0.9375]]], ["D", "A", [[0.0, 0.5625]]], ["D", "K", [[0.0, 0.375]]]])  # fmt: skip
    for name, world in (("split", split), ("ring", ring)):
        for h in (2.0, 1.0, 0.125):
            out.append(jobs.job(f"smoke-{name} h={h!r}", 3, world=f"smoke-{name}", block=world, step_s=h, heat="exact"))
    out.append(jobs.job("smoke-ring h=4.0 refused", 3, world="smoke-ring", block=ring, step_s=4.0, heat="exact",
                        role="expected refusal", expects=dict(kind="domain", status="refused")))  # fmt: skip
    sites = _chain(("A", "B"), CHAIN_V, CHAIN_Q, end=56.0, species=("L", "T", "U"))
    sites["volumes_pL"]["S"] = 0.8
    for s, at_s in (("L", 0.0045), ("T", TRACE * 0.8), ("U", TRACE * 0.8)):
        sites["start_fmol"][s]["S"] = at_s
    sites["start_fmol"]["L"].update({"A": TRACE * CHAIN_V["A"], "B": TRACE * CHAIN_V["B"]})
    sites["sites"] = {"copies": 2709963.0, "k_off_per_s": 0.03, "k_on_per_mM_s": 7.0, "ligand": "L", "node": "S",
                      "sites_per_copy": 1, "start_occupancy": 0.0}  # fmt: skip
    out.append(jobs.job("smoke-sites h=1.0", 3, world="smoke-sites", block=sites, step_s=1.0, heat="exact"))
    out.append(jobs.job("smoke-sites h=1.0 no router", 3, world="smoke-sites", block=sites, step_s=1.0, heat="exact",
                        variant="no router", role="support"))  # fmt: skip
    out.append(jobs.job("smoke-P8 flow", 3, world="smoke-chain", block=_chain(("A", "B"), CHAIN_V, CHAIN_Q, end=56.0),
                        step_s=1.0, heat="exact", variant="flow heat not booked", role="plant",
                        expects=dict(kind="check", status="refused")))  # fmt: skip
    return out


def arm4_jobs():
    """Arm 4's growing collector: portions of 0.6 pL at 2.2 mM and 1.4 pL at 0.7 mM, both orders, and three
    portions, at 1 s (from 49 s); a flow of 0.3 pL/s from an inlet switching from 0.65 to 4.2 mM at 52 s, over 60 s,
    at 4, 1 and 1/8 s, and its restart at the switch (the registration's switch is at 4 s over 8 s)."""
    out = []
    inlets = {"Pa": {"T": [[0.0, 2.2]]}, "Pb": {"T": [[0.0, 0.7]]}}
    orders = {"forward": (("Pa", 0.6), ("Pb", 1.4)), "reversed": (("Pb", 1.4), ("Pa", 0.6)),
              "three": (("Pa", 0.6), ("Pb", 1.4), ("Pb", 1.4))}  # fmt: skip
    for name, portions in orders.items():
        events = [{"inlet": i, "kind": "delivery", "time_s": 49.0 + 2.0 * k, "to": "K", "volume_pL": v}
                  for k, (i, v) in enumerate(portions)]  # fmt: skip
        world = block(volumes={}, start={"T": {}}, end=55.0, inlets=inlets, collectors=["K"], events=events)
        out.append(jobs.job(f"smoke-G-{name} h=1.0", 4, world=f"smoke-G-{name}", block=world, step_s=1.0, heat="exact"))
    flow = block(volumes={}, start={"T": {}}, end=60.0, collectors=["K"], inlets={"I": {"T": [[0.0, 0.65], [52.0, 4.2]]}},
                 links=[["I", "K", [[0.0, 0.3]]]])  # fmt: skip
    for h in (4.0, 1.0, 0.125):
        out.append(jobs.job(f"smoke-G-flow h={h!r}", 4, world="smoke-G-flow", block=flow, step_s=h, heat="exact"))
    out.append(jobs.job("smoke-G-flow h=1.0 restart", 4, world="smoke-G-flow", block=flow, step_s=1.0, heat="exact",
                        variant="restart at 52.0 s", role="support"))  # fmt: skip
    return out


def arm5_jobs():
    """Arm 5's chain heats at 1/4, 1/8, 1/16 and the retry's 1/32 s: levels of the builder's own, the second
    chamber empty at three traces of its own (3e-10, 3e-13, 3e-16 mM; the registration's are 1e-9, 1e-12, 1e-15),
    and a uniform stream at 1/8 s, over 17 s."""
    out = []
    chains = {"H-levels": _chain(("A", "B"), CHAIN_V, CHAIN_Q, end=17.0, species=("T",), inlet_mM={"T": 0.35})}
    chains["H-levels"]["start_fmol"]["T"].update({"A": 1.9 * CHAIN_V["A"], "B": 0.55 * CHAIN_V["B"]})
    for label, eps in (("H-trace-a", 3e-10), ("H-trace-b", 3e-13), ("H-trace-c", 3e-16)):
        world = _chain(("A", "B"), CHAIN_V, CHAIN_Q, end=17.0, species=("T",), inlet_mM={"T": eps})
        world["start_fmol"]["T"].update({"A": 1.9 * CHAIN_V["A"], "B": eps * CHAIN_V["B"]})
        chains[label] = world
    for name, world in chains.items():
        for h in (0.25, 0.125, 0.0625, 0.03125):
            out.append(jobs.job(f"smoke-{name} h={h!r}", 5, world=f"smoke-{name}", block=world, step_s=h, heat="exact"))
    uniform = _chain(("A", "B"), CHAIN_V, CHAIN_Q, end=17.0, inlet_mM={"T": 0.7, "U": 1.9})
    uniform["start_fmol"] = {"T": {"A": 0.7 * CHAIN_V["A"], "B": 0.7 * CHAIN_V["B"]},
                             "U": {"A": 1.9 * CHAIN_V["A"], "B": 1.9 * CHAIN_V["B"]}}
    out.append(jobs.job("smoke-H-uniform h=0.125", 5, world="smoke-H-uniform", block=uniform, step_s=0.125,
                        heat="exact"))  # fmt: skip
    return out


def arm6_jobs():
    """Arm 6, run from the lift branch: the chain of arm 3's volumes beside a face A-B carrying T at 1/12 pL/s and U
    at 0 (V_B/V_A = 0.25 where J1 has 1.5), at 1/2, 1/4, 1/8 and the retry's 1/16 s, and the same with every flow off
    at 1/4 s, with its no-router twin, over 17 s."""
    out = []
    flowing = _chain(("A", "B"), CHAIN_V, CHAIN_Q, end=17.0, inlet_mM={"T": 0.45, "U": 0.45})
    flowing["start_fmol"] = {"T": {"A": 5.1 * CHAIN_V["A"], "B": 0.8 * CHAIN_V["B"]},
                             "U": {"A": 2.3 * CHAIN_V["A"], "B": 0.4 * CHAIN_V["B"]}}
    flowing["faces_pL_per_s"] = [["A", "B", {"T": 1.0 / 12.0, "U": 0.0}]]
    off = json.loads(json.dumps(flowing))
    off["links_pL_per_s"] = [[a, b, [[0.0, 0.0]]] for a, b, _ in off["links_pL_per_s"]]
    for h in (0.5, 0.25, 0.125, 0.0625):
        out.append(jobs.job(f"smoke-J-flow h={h!r}", 6, world="smoke-J-flow", block=flowing, step_s=h, heat="exact"))
    out.append(jobs.job("smoke-J-off h=0.25", 6, world="smoke-J-off", block=off, step_s=0.25, heat="exact"))
    out.append(jobs.job("smoke-J-off h=0.25 no router", 6, world="smoke-J-off", block=off, step_s=0.25, heat="exact",
                        variant="no router", role="support"))  # fmt: skip
    return out


ARMS = {1: arm1_jobs, 2: lambda: arm2_jobs() + arm2_router_jobs() + arm2_q7_jobs(), 3: arm3_jobs, 4: arm4_jobs,
        5: arm5_jobs, 6: arm6_jobs}  # fmt: skip
ROUTER_ARMS = {2: lambda: arm2_router_jobs() + arm2_q7_jobs(), 3: arm3_jobs, 4: arm4_jobs, 5: arm5_jobs, 6: arm6_jobs}


def _numbers(block):
    """(kind, value) of every volume, flow, time, concentration and permeance a block declares, the start
    concentrations n / V among them (amendment 7, item 15's first bullet)."""
    out = [("volume", v) for v in block["volumes_pL"].values()]
    for _, _, schedule in block["links_pL_per_s"]:
        out += [("time", t) for t, _ in schedule] + [("flow", q) for _, q in schedule]
    for given in block["inlets_mM"].values():
        for schedule in given.values():
            out += [("time", t) for t, _ in schedule] + [("concentration", c) for _, c in schedule]
    for event in block["events"]:
        out.append(("time", event["time_s"]))
        out += [("volume", event["volume_pL"])] if "volume_pL" in event else []
        out += [("concentration", c) for c in event.get("buffer_mM", {}).values()]
    for _, _, permeance in block["faces_pL_per_s"]:
        out += [("flow", v) for v in permeance.values()]
    out += [] if block["end_s"] == "one step" else [("time", block["end_s"])]
    for at in block["start_fmol"].values():
        out += [("concentration", n / block["volumes_pL"][node]) for node, n in at.items()]
    return [(kind, float(v)) for kind, v in out]


def folder_literals():
    """{kind: values} of the spec folder's worlds (inputs.json), their output and compared times among them."""
    inputs = json.loads((Path(__file__).resolve().parent / "spec" / "inputs.json").read_text())
    out = {}
    for world in inputs["worlds"].values():
        for kind, v in _numbers(world):
            out.setdefault(kind, set()).add(v)
        listed = world["outputs_s"] if isinstance(world["outputs_s"], list) else []
        out.setdefault("time", set()).update(float(t) for t in listed + world.get("compare_s", []))
    return out


def folder_hits(block, literals=None):
    """The block's numbers that equal one of the folder's of the same kind (zero excepted: a flow off), so that the
    world is not invented (amendment 7, item 15). The registered steps are kept on purpose and are not checked."""
    literals = folder_literals() if literals is None else literals
    hits = []
    for kind, v in _numbers(block):
        pool = literals.get(kind, set())
        if v != 0.0 and any(abs(v - x) <= 1e-12 * max(abs(v), abs(x)) for x in pool):
            hits.append((kind, v))
    return hits


def summary(out):
    """Each smoke's outcome: completed, or refused with its kind and the head of its message. No value."""
    out = Path(out)
    lines, counts = [], Counter()
    for one in jobs.load_jobs(out):
        path = out / "records" / f"{one['run']}.json"
        if not path.exists():
            lines.append(f"{one['run']}: no record")
            counts["no record"] += 1
            continue
        entry = json.loads(path.read_text())["entry"]
        refusal = entry["refusal"]
        what = "completed" if refusal is None else f"refused {refusal['kind']}: {refusal['message'][:90]}"
        expected = one["expects"]
        if one["role"] == "recorded":  # Its outcome is reported, never expected (CRITERIA §8).
            counts["recorded"] += 1
            lines.append(f"r {one['run']}: {what}")
            continue
        ok = (refusal is None) if expected is None else (refusal is not None and refusal["kind"] == expected["kind"])
        counts["as expected" if ok else "NOT as expected"] += 1
        lines.append(f"{'  ' if ok else '! '}{one['run']}: {what}")
    return lines, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("jobs")
    one.add_argument("out")
    one.add_argument("--arms", nargs="+", type=int, default=sorted(ARMS))
    two = sub.add_parser("summary")
    two.add_argument("out")
    args = parser.parse_args(argv)
    if args.command == "jobs":
        made = [j for arm in args.arms for j in ARMS[arm]()]
        literals = folder_literals()
        for j in made:  # The first-run rule's guard, by value, before any job is written (amendment 7, item 15).
            if driver_registered(j):
                raise SystemExit(f"refused: {j['run']} is a registered world")
            hits = folder_hits(j["block"], literals)
            if hits:
                raise SystemExit(f"refused: {j['run']} uses the folder's numbers {sorted(set(hits))}")
        print(f"{len(made)} jobs in {jobs.write_jobs(made, args.out)}")
        return 0
    lines, counts = summary(args.out)
    print("\n".join(lines))
    print(dict(counts))
    return 0


def driver_registered(job):
    from validation.liquid_routing import driver

    return driver.registered_world(job) is not None


if __name__ == "__main__":
    sys.exit(main())
