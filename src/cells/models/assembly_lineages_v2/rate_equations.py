"""cells.assembly_representation.rate_equations@1: the deterministic representation of the family's laws (OL6, D304).

The design is docs/OL6_DETERMINISTIC_REPRESENTATION_DESIGN.md (tag ol6-design-note-2026-11-22).
A definition chooses it by `execution.representation`, over the same world as exact events: the
world id, its laws, terms and founder are the world's; the representation is the definition's
choice, made before the run and recorded with it. A definition that declares none runs as exact
events, as before.

**The flux** (the note's §1.3). Every step r keeps its exact pair's rule in the large-count limit:

    J_r(n) = s_r(n) θ⁺_r(n) (1 − e^{ΔF_r}),   ΔF_r = ν_r·μ(n) − w_r,   μ = ∇F_cont,

with s, θ⁺ from each law's declared limit (arithmetic A: ff(n, a) → n^a, ff(N − c, r) → (N − c)^r,
m → n; a geometric law's extent at the real footprint W(n)) and F_cont the terms' declared limits
(Stirling's form of the declared F; the osmotic lumen's closed form at real N_L and W). μ is
F_cont's gradient by differentiation; w_r is the held places' work, as the exact kernel's. So
−J_r ΔF_r ≥ 0 for every step at every state. J is evaluated in the factored form (i), with
−expm1, which has no cancellation near equilibrium; the limit's check compares it with the
products' law (ii).

**The state** (§1.6): y = [pool, vesicles, supplied, Q, W]. In a single lineage `pool` is the
world's every place and there is no vesicle block (S1's layout); in a population
(cells.population.shared_pool@1, at most 64 slots, §6.9) `pool` holds the pool's places and each slot holds
its vesicle's membrane and lumen places. `supplied` is each held place's net supply, Q the heat
and W the reservoir work (k_BT), all integrated by the same stages; the counts, Q and W under the
step control, the supplies not (a linear quadrature, kept exactly). Every slot's flux is the
single assembly's at its vesicle with the pool, the pool's own steps at the pool with an empty
vesicle (as population.py's rates).

**The integrator** is declared apart (cells.solver.rosenbrock_rodas4_dense@1, numerics/rosenbrock_dense.py),
with its Jacobian the forward derivative of this module's right-hand side, so linear invariants (the
moieties) are kept to rounding.

**Stops and crossings** (§3.1, §3.2). The integrator lands exactly on every observation time,
schedule time (declared or drawn) and the horizon; at a stop the schedule's operators act in
schedule-index order, and an observation at that time sees the state after them. A crossing is a
guard with a direction: an enveloped place's count − min_count (downward: the run stops
`outside_envelope`), a vesicle's footprint − W_floor (downward: the exact floor is a barrier the
rate equations do not carry, so the same stop), its tension − σ_max (upward: lysis, §3.3) and
ln V_osm − ln V_sph (either way: the lumen's kink, a restart, so the method keeps its order past
μ's kink). After each accepted step every guard is evaluated on the step's dense output at its ends
and 8 interior points; the earliest bracket's root is located by the Illinois method, the step is
re-taken from its start to the root, and the guard is evaluated again at the re-stepped state (a
secant on the step repeats it, at most 4 times, or the run stops `stalled`). Two crossings within
clock_instants.same_instant of each other, or a crossing at a stop, are refused (FR-20's rule).

**The operators** (§3.3, §3.4): a lysis is the release (the vesicle's molecules to their pool
places, a held place's reservoir taking them back with its work, the closure cost released), one
booking q = −(F_cont(after) − F_cont(before)) + w_r; a single lineage ends `lysed`, a population's
slot frees. Shear fission at its stops: the exact operator's admission on the continuous state,
then the mean split (each daughter n/k of every vesicle place, the last the complement), the floor
test (refused, the parent kept), keys and continuation as the exact operator's (domain 3), and the
booking Σ_j F_v(d_j) − F_v(parent). A serial transfer draws as the exact operator does (domain 6)
and books F_cont.

**The envelope** (§1.5, E1): every finite place a rate reads holds at least `min_count`, at the
founder (else refused at parse) and at every accepted step (else the run stops `outside_envelope`
at the located crossing). A step whose end state is below min_count/2 is rejected and retried.

**The ledger** (§2): at every row F_cont(n_t) − F_cont(n_0) = W − Q − S (W summed over payers, S
the sinks), to the integrator's tolerance; every moiety to rounding; and the second law per step,
−J_r ΔF_r ≥ 0, at every accepted state. A run whose books do not close is refused.

**The pore clock** (§3.5, S3; cells.assembly_hazard.pore_nucleation@1 and cells.operator.tension_hold@1). Each vesicle
draws E_v = −ln u from domain 7 (its key, counter 0) when the run first holds it: a founder at the
start, a daughter at its birth, with H_v = 0 then. H_v = ∫ k_v dt, k_v the law's rate at the
vesicle's real area A = q·W/2 and tension: the hold's over [start_s, end_s) (whose edges are stops),
or, with no hold, the osmotic lumen's σ(N_L, W) (σ from F; 0 while floppy). H is carried by each
step's own stages (rosenbrock_dense.quadrature), never appended to y, so it stays out of step
selection and a pore world takes exactly its pore-free twin's steps until its first opening; its
embedded error estimate U^H is monitored at every accepted step, per vesicle, and a run where
|U^H| passes 1e-10 + 2e-3·|ΔH| (ΔH the step's own clock increment; D309, which replaced the
absolute 1e-10) is refused. The opening is the crossing H_v = E_v (upward), located as every
guard is; Phase A's outcome follows, the rupture through the release (cause `pore`), booked as two
parts whose ΔF_open cancels: the opening q_open = −ΔF_open + w (under a hold w = σ_β/σ, paid by
source:tension_hold/<i>, ΔF_open = 2σ_β/σ − ln(A·n_s); with σ from F w = 0 and
ΔF_open = σ_β/σ − ln(A·n_s), the note's §2.1) and the release from the open state. The hazard and
σ_max both stand: whichever crosses first acts. Under a hold, a step that changes a membrane
place's count is refused (T2); with σ from F, σ_max ≤ σ_β/4 is required at parse.

**FR-47 (D323, D327): the prescribed shell, its washes and E2.**
- **The shell** (cells.assembly_geometry.prescribed_shell@1): each cells.reaction.shell_permeation@1 step's extent is the
  shell's constant A_sh·ρ0, dispatched by the geometry kind as the exact kernel does; a shell has
  no bilayer quantities, closure cost, floor, tension or lysis. Its permeation's limit is its exact
  form (one molecule a step), and cells.rate_factor.gate_factor@1's is g at m = n. A shell world's own check
  adds parity with the exact kernel's rates (the extent's dispatch).
- **The washes** (in a shell's world, version 1), host operators beside the transfer: a
  replacement is the same map (the sink F_cont of the old pool, the schedule's work column F_cont
  of the fresh one); a withdrawal is its mean, n → (1 − f)·n + b on the pool's finite places,
  booked as the exact operator books with F_cont (the sink F(n; V) − F((1 − f)n; (1 − f)V), the
  work F(b; fV), the mixing heat F((1 − f)n; (1 − f)V) + F(b; fV) − F(after; V)).
- **E2, true zeros at first-order places** (in a shell's world, version 1): a finite dilute place
  that every step reading it reads at first order (at most one finite molecule a side, by no excess
  term) and that some founder holds below min_count or a declared wash acts on. Such a place is
  outside E1's envelope; each step reading it takes the difference form J = a⁺ − a⁻, each
  direction its law's at the place's count 1 times that count: the first-order law's linear form,
  exact at any real count, with an exact derivative at 0 (the factored form gives J = −0 there).
  A step that starts with an E2 place at or below 0 books its heat by the closure identity, since
  μ = ln n diverges there (integrably); its heat leaves that step's error control. A step result
  with an E2 place below −10·atol_count is rejected and retried at h/4, or the run stops
  `stalled`. A world without E2 places traces its program as before.
- **Refused by name in version 1,** each until a qualification covers it: washes and the gate
  factor outside a shell's world, site binding in a shell's world, a gate driven by anything but
  its own forms (bound states included), and FR-46's inner face.
- **Status:** qualified: FR-47's independent check passed at its registered tag (D373).
  The registered declaration's `qualified` says so, and each run that uses these paths records
  it (representation.qualification in run.json).

**FR-39 Phase B, landing 1 (D430, D432): the permeating lumen and its area elasticity**
(docs/VESICLE_PORES_PHASE_B_LAWS.md, tagged fr39-phase-b-laws-2026-11-28; under
`lumen_volume: permeating`, with cells.assembly_mechanics.permeating_lumen@1 and
cells.assembly_mechanics.area_elasticity@1, in this representation only).
- **The state:** each slot's lumen volume V is a coordinate, carried as x = ρ0·V after [Q, W], then
  ∫ρ0·J_w dt and the water channel's heat, both out of step selection like the supplies. Every
  other world's layout, programs and records are unchanged (static dispatch).
- **F_cont** adds each living vesicle's F_lumen(N_L, V) + F_el(α; A_ref), so μ reads V, and a
  membrane molecule joining a stretched membrane relieves it. The water's flow and heat are the
  water operator's flux law in its one home (numerics/osmotic_water), J_w = A_proj·L_p·1·drive with
  drive = Δπ − 2σ/R = −k_BT ∂F_cont/∂V, and the heat J_w·drive/k_BT joins Q.
- **The tension** is K max(0, α), α = A_proj/A_ref − 1: the pore law's tension with no hold, w = 0
  at an opening (Phase A's rupture), and σ_max's lysis (cause `threshold`), whichever crosses first.
- **The guards:** α = 0 (either way, a restart: σ's slope jumps), σ = σ_max (lysis), and the
  domains α = α_max and Σ c_in = 0.25 M (each a stop, `outside_domain`, which these worlds add to
  their lifecycle). A step result with V ≤ 0 is retried at h/4.
- **The operators:** a lysis releases V to the bath with the molecules; a shear's admission reads
  v = V/V_sph(A_ref), and its mean split gives each daughter V/k, the last the complement. A serial
  transfer is refused (it would change the bath under a held c_ext), and so is a hold.
- **The books:** the volume's, Σ V(t) + V released − Σ V(0) = ∫J_w dt, closes to rounding (a linear
  invariant of the exact Jacobian), or the run is refused; the water's margin, J_w·drive ≥ 0, joins
  the second law's. The world's own check reads the mechanics on both sides of α = 0.
- **The pore clock's margin** (the lead's ruling of 29 November 2026): H stays out of step
  selection, so a pore world keeps its twin's steps until its opening. Water sets long steps while
  k_v e-folds within a fraction of a second near an opening, so R1's swelling needs rtol 1e-13,
  the floor of RTOL_RANGE (1e-12 was refused by D309's bound in a development run). The floor
  leaves no finer rtol: D309's bound guards it, and refuses, naming its cause, any world that
  would need more margin; `largest_clock_error_fraction` records the margin used.

**FR-39 Phase B, landing 2: the pore's episode** (cells.assembly_mechanics.pore_episode@1, the
sheet's §5.3 and §6-§10 with amendments 1-3; validation/assembly_lineages_v2/
FORMAT_RATE_EQUATIONS.md).
- **The state:** each slot's episode block (EPISODE): r/r_min, controlled at rtol, and its books;
  whether a pore is open is a flag of the compiled step, as `alive` is. Every other world's
  programs are unchanged (static dispatch).
- **The flow while open:** A_proj less πr², the edge in F_cont, the radius law, the leak of volume
  and of each lumen species to its held bath (with its reservoir work), and the three channels'
  heats in Q; H frozen at E_k exactly.
- **The events:** the opening (H = E_k, in place of the rupture), the reseal (armed by the upward
  crossing of r_min), the turn-back before arming and Re > Re_max (`outside_domain`), the burst at
  R/2 (the release from the open state), each at its own located crossing and row; the radius's
  maximum, the largest Re and r/R refined on the dense output without a restart.
- **The bookings,** exact local forms of q_settle and q_reseal at each event, checked by the
  closure at every row; the world's own check ties the channels' heats to F_cont's gradients.
- **The linear books** (the moieties' and the volume's) hold to amendment 5's rounding bound,
  max(1e-12, ε(4N + 2n_c)·S) (rounding_tolerance), where every other world keeps the fixed 1e-12;
  each row records the run's accepted steps and located crossings.

**Slices:** S1 (OL1's laws), S2 (vesicles: geometry, the osmotic lumen, lysis, the shared pool,
shear fission, serial transfer) and S3 (the pore clock and held tensions); FR-47 (the shell); FR-39
Phase B, landing 1 (the permeating lumen) and landing 2 (the pore's episode).
"""

import functools
import math
from dataclasses import dataclass, field
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError, SimulationSpec, bounded_integer, require_fields
from cells.models.assembly_lineages_v2 import (
    AREA_ELASTICITY,
    BILAYER_GEOMETRY,
    GATE_FACTOR,
    IDEAL_MIXING,
    MODE,
    MODEL_ID,
    PERMEATING_LUMEN,
    POPULATION,
    PORE_EPISODE,
    PORE_NUCLEATION,
    PRESCRIBED_SHELL,
    RATE_EQUATIONS,
    SIZE_THRESHOLD_DIVISION,
    area_elasticity,
    geometry,
    kernel,
    lumen,
    model,
    permeating_lumen,
    pore_clock,
    pore_episode,
    pore_nucleation,
    streams,
    tension_hold,
)
from cells.models.assembly_lineages_v2 import world as world_rules
from cells.models.assembly_lineages_v2.interfaces import AssemblyRepresentation
from cells.modules import Citation, CitedWork
from cells.numerics import rosenbrock_dense as rd
from cells.numerics.clock_instants import same_instant

# The registration call is the registry's own (the surface exports it in module stage 1).
from cells.registry import laws as law_registry

TEST = "tests/unit/test_assembly_lineages_v2_rate_equations.py"
METHODS = (rd.METHOD_ID,)
STATUSES = ("complete", "lysed", "outside_envelope", "stalled", "step_limit", "slots_full")
# FR-39 Phase B: a permeating world's own lifecycle adds the laws' domain stop, written in its run
# record only (FR-47's precedent); the registered STATUSES stay as they are.
PERMEATING = "permeating"  # conventions.PERMEATING
PERMEATING_STATUSES = (*STATUSES, "outside_domain")
READOUTS = (
    "the counts of every place, real, at the start, each observation time, each event and the end",
    "each held place's net supply",
    "the heat Q and the work W by payer (k_BT), the sinks, and F_cont at each row",
    "vesicle-level events with their times: lysis, division, transfer",
)
REFUSED_READOUTS = (
    "event traces and their uniforms (trace, uniforms)",
    "the diagnostic record of draws",
    "channel counts",
    "H similarity, F12, composomes and extinction statistics (they measure discreteness)",
)
NOT_APPLICABLE = ("event_limit", "row_every_events")  # the experiment's event-based keys
EXECUTION_KEYS = {"backend", "precision", "mode", "stream", "place_capacity", "step_capacity",
                  "representation"}  # fmt: skip
EXECUTION_REQUIRED = {"backend", "precision", "mode", "stream", "representation"}
EXACT_ONLY = ("molecule_capacity", "chunk_events", "unroll")
RTOL_RANGE = (1e-13, 1e-3)
EPS = float(np.finfo(np.float64).eps)
MAX_SLOTS = 64  # §6.9: a population's linear algebra is dense in version 1
WASHES = ("replacement", "withdrawal")  # FR-47: admitted in a prescribed shell's world only
BELOW_ZERO = 10.0  # FR-47's E2: a step result below −BELOW_ZERO·atol_count is retried at h/4
FR47_STATUS = (
    "qualified: FR-47's independent check passed at its registered tag (D373)"  # the lead's words
)
FR47_PROTOCOL = "fr47-shell-exchange-registered-2026-11-24"  # FR-47's registered tag (D323)
H_ERROR = 1e-10  # §3.5: the pore clock's bound per accepted step, its absolute part
H_RELATIVE = 2e-3  # D309: its relative part, |U^H| <= H_ERROR + H_RELATIVE |dH| per vesicle

FORMULAS = {
    "flux": "J_r = s_r(n) theta+_r(n) (1 - exp(dF_r)), dF_r = nu_r . mu(n) - w_r, mu = grad F_cont",
    "limit": "arithmetic A: ff(n, a) -> n^a, ff(N - c, r) -> (N - c)^r, m -> n; F_cont is "
    "Stirling's form of the declared F (each law's and term's declared limit)",
    "state": "dn/dt = sum_r nu_r J_r; d supplied_p/dt = -sum_r nu_r,p J_r (held p); "
    "dQ/dt = -sum_r J_r dF_r >= 0; dW/dt = sum_r J_r w_r",
    "closure": "F_cont(n_t) - F_cont(n_0) = W - Q - S at every row, to the integrator's tolerance",
    "envelope": "every finite place a rate reads holds at least min_count",
    "geometry": "cells.assembly_geometry.bilayer_geometry@1 at real W = sum_i k_i n_i: the extents at W(n) (consumed "
    "0, so W(m) = W(n)); the closure cost once per living vesicle, in F_cont's value; the floor "
    "refuses a fission with a daughter below W_floor, and a vesicle reaching W_floor stops the run "
    "outside_envelope",
    "population": "F_cont = F(pool) + sum over living slots of [F(pool + slot) - F(pool) + C]; a "
    "slot's flux is the single assembly's at its vesicle with the pool, the pool's steps at the "
    "pool with an empty vesicle",
    "crossings": "guards on the dense output at a step's ends and 8 interior points; the earliest "
    "root by the Illinois method, the step re-taken to it, the guard checked again (a secant, at "
    "most 4 times)",
    "lysis": "the crossing sigma = sigma_max; the release, booked q = -(F_cont(after) - "
    "F_cont(before)) + w_r",
    "fission": "the mean split: each daughter n/k of every vesicle place, the last the complement; "
    "shear work sum_j F_v(d_j) - F_v(parent), F_v with the closure cost",
    "pores": "E_v = -ln u (domain 7, the vesicle's key, counter 0) at its founding or birth, "
    "H_v = 0 then; dH_v/dt = k_v(A_v, sigma_v, T), A_v = q W_v / 2 real, sigma_v the hold's "
    "over [start_s, end_s) or the osmotic lumen's sigma(N_L, W) (0 while floppy); H carried by "
    "the step's stages, out of step selection; the opening at H_v = E_v, upward; q_open = "
    "-dF_open + w, then the release from the open state, so dF_open cancels",
}
PORE_LIMIT = {  # the pore law in this representation: the same law at real counts (§1.4)
    "rule": "the same closed form at the vesicle's real area A = q W / 2 and tension (the hold's, "
    "or the osmotic lumen's sigma(N_L, W) at real N_L and W); its clock H integrated with the "
    "state",
}
FR47_FORMULAS = {  # FR-47 (D323): written into a run's record only where its world uses them
    "shell": "cells.assembly_geometry.prescribed_shell@1: each cells.reaction.shell_permeation@1 step's extent is the "
    "constant A_sh rho0, as the exact kernel's; no bilayer quantities, closure cost, floor, "
    "tension or lysis",
    "washes": "cells.operator.pool_replacement@1: the same map, the sink F_cont(old pool), the work "
    "F_cont(fresh pool); cells.operator.pool_withdrawal@1's mean, n -> (1 - f) n + b on the pool's "
    "finite "
    "places: the sink F(n; V) - F((1 - f) n; (1 - f) V), the work F(b; f V), the mixing heat "
    "F((1 - f) n; (1 - f) V) + F(b; f V) - F((1 - f) n + b; V), with F(c; g V) = F_cont(c) - "
    "F_cont(0) - (sum c) ln g",
    "e2": "at a first-order place that some founder holds below min_count or that a wash acts on: "
    "J_r = a+_r - a-_r, each direction its law's at the place's count 1 times that count, exact at "
    "any real count; a step from such a place at or below 0 books its heat by closure, Q1 = Q0 + "
    "(W1 - W0) - (F_cont(y1) - F_cont(y0)); a step result below -10 atol_count is retried at h/4",
}

REPRESENTATION = law_registry.BUILTIN.register(
    AssemblyRepresentation(
        RATE_EQUATIONS,
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "Kurtz (1972), J Chem Phys 57:2976 (the large-system limit of a chemical master "
            "equation), cited from memory in docs/ORIGIN_OF_LIFE_ENGINE_DESIGN.md §1.2 (d); "
            "docs/OL6_DETERMINISTIC_REPRESENTATION_DESIGN.md §1",
            "the reaction-rate equations of the same declared laws, in their large-count limit",
            "no numbers taken",
            (
                "a declared representation over the same world, chosen at definition (D304)",
                "valid only inside its envelope: every count a rate reads is large",
            ),
            (
                CitedWork(
                    ("T. G. Kurtz",),
                    1972,
                    "The relationship between stochastic and deterministic models for chemical "
                    "reactions",
                    doi="10.1063/1.1678692",
                ),
            ),
        ),
        test=TEST,
        represents={
            "detailed": f"{MODEL_ID}'s exact events (the default representation)",
            "scope": "the whole world: one representation per run (refused when mixed)",
            "reduction": "the large-count limit of the same declared laws, term by term",
        },
        preserves={
            "exactly": (
                "the world id, its laws, terms, founder and units",
                "every moiety, to rounding",
                "F_cont's minima, and so every end state that is one",
            ),
            "to_tolerance": ("the ledger's closure, F_cont(n_t) - F_cont(n_0) = W - Q - S",),
        },  # fmt: skip
        supports={"readouts": READOUTS, "refused": REFUSED_READOUTS},
        qualified={
            "envelope": "execution.representation.envelope.min_count, declared with provenance",
            "error_budget": "Protocol D's criterion B: b = 2 on the mean, c_r = 5 per replica "
            "(docs/OL6_DETERMINISTIC_REPRESENTATION_DESIGN.md §5.1)",
            "record": "Protocol D v2 passed its independent check at its registered tag "
            "ol6-protocol-d-v2-registered-2026-11-24 (D368)",
            "fr47": FR47_STATUS + ": the prescribed shell, its washes, E2 and autonomous gates, "
            "in a prescribed shell's world only, registered for FR-47's protocol (tag "
            "fr47-shell-exchange-registered-2026-11-24); its independent check passed (D373), "
            "and each run that uses them records this status (representation.qualification)",
            "checker": "an independent checker runs each protocol at its tag (D304)",
        },
        methods=METHODS,
        readouts=READOUTS,
        refused_readouts=REFUSED_READOUTS,
        statuses=STATUSES,
        pair={
            "world": "the same world id: one world, two representations",
            "interface": "the counts of every place, held supplies, heat and work by payer, "
            "vesicle-level events and their times, in the world's units",
            "streams": "what stays stochastic draws on the same domains and keys (pores 7, "
            "schedules 6, continuation 3); exact events alone draw domains 1, 2 and 5",
            "qualification": "a registered protocol, against exact events where both run",
        },
        formulas=FORMULAS,
    )
)
assert REPRESENTATION.law_id == RATE_EQUATIONS


# ------------------------------------------------------------------ the definition


@dataclass(frozen=True)
class RepresentationExecution:
    """A definition's execution in this representation. The last three fields are fixed: what the
    exact layout builders read, unused here (no log-factorial table, no chunks)."""

    backend: str
    precision: str
    mode: str
    seed: int
    environment: int
    lineage: int
    branch: int
    place_capacity: int
    step_capacity: int
    representation: str
    min_count: float
    envelope_provenance: str
    method: str
    rtol: float
    atol_count: float
    step_limit: int
    molecule_capacity: int = 1
    chunk_events: int = 1
    unroll: int = 1


def parse_execution(raw, model_spec):
    """`execution` with a `representation` block (spec.parse calls it before the exact parser)."""
    from cells.models.assembly_lineages_v2 import spec as spec_rules

    if not isinstance(raw, dict):
        raise ConfigError("execution is an object")
    present = sorted(set(raw) & set(EXACT_ONLY))
    if present:
        raise ConfigError(
            f"execution: {', '.join(present)} does not apply in {RATE_EQUATIONS}: it builds no "
            "log-factorial table and draws no event chunks"
        )
    spec_rules._keys(raw, EXECUTION_KEYS, EXECUTION_REQUIRED, "execution")
    if raw["backend"] not in ("cpu", "gpu") or raw["precision"] != "float64":
        raise ConfigError("execution: backend cpu or gpu, precision float64")
    if raw["mode"] not in (MODE, POPULATION):
        raise ConfigError(f"execution: {RATE_EQUATIONS} runs mode {MODE} or {POPULATION}")
    stream = raw["stream"]
    require_fields(stream, spec_rules.STREAM_KEYS, "execution: stream")
    words = {}
    for key in sorted(spec_rules.STREAM_KEYS):
        try:
            words[key] = streams.check_word(stream[key], f"execution: stream {key}")
        except ValueError as error:
            raise ConfigError(str(error)) from error
    world = model_spec.world
    places = bounded_integer(
        raw.get("place_capacity", spec_rules.bucket(len(world.places))),
        "execution: place_capacity",
        minimum=len(world.places),
        maximum=spec_rules.BUCKETS[-1],
    )
    steps = bounded_integer(
        raw.get("step_capacity", spec_rules.bucket(len(world.steps))),
        "execution: step_capacity",
        minimum=len(world.steps),
        maximum=spec_rules.BUCKETS[-1],
    )
    block = raw["representation"]
    require_fields(block, {"id", "envelope", "integrator"}, "execution: representation")
    if set(block) != {"id", "envelope", "integrator"}:
        raise ConfigError("execution: representation is {id, envelope, integrator}")
    if block["id"] != RATE_EQUATIONS:
        raise ConfigError(f"execution: representation's id is {RATE_EQUATIONS}")
    envelope = block["envelope"]
    if not isinstance(envelope, dict) or set(envelope) != {"min_count", "provenance"}:
        raise ConfigError("execution: representation: envelope is {min_count, provenance}")
    min_count = _number(envelope["min_count"], "envelope: min_count", low=1.0)
    if not isinstance(envelope["provenance"], str) or not envelope["provenance"]:
        raise ConfigError("execution: representation: envelope states its provenance")
    method = block["integrator"]
    keys = {"id", "rtol", "atol_count", "step_limit"}
    if not isinstance(method, dict) or set(method) != keys:
        raise ConfigError(f"execution: representation: integrator is {{{', '.join(sorted(keys))}}}")
    if method["id"] not in METHODS:
        raise ConfigError(f"execution: representation: integrator's id is one of {METHODS}")
    rtol = _number(method["rtol"], "integrator: rtol", low=RTOL_RANGE[0], high=RTOL_RANGE[1])
    atol = _number(method["atol_count"], "integrator: atol_count", low=1e-300)
    limit = bounded_integer(method["step_limit"], "integrator: step_limit", maximum=10**9)
    return RepresentationExecution(
        backend=raw["backend"],
        precision=raw["precision"],
        mode=raw["mode"],
        place_capacity=places,
        step_capacity=steps,
        representation=block["id"],
        min_count=min_count,
        envelope_provenance=envelope["provenance"],
        method=method["id"],
        rtol=rtol,
        atol_count=atol,
        step_limit=limit,
        **words,
    )


def _number(value, name, *, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"execution: representation: {name} is a finite number")
    value = float(value)
    if (low is not None and value < low) or (high is not None and value > high):
        raise ConfigError(f"execution: representation: {name} is in [{low}, {high}]")
    return value


def execution_to_dict(x):
    return {
        "backend": x.backend,
        "precision": x.precision,
        "mode": x.mode,
        "stream": {"seed": x.seed, "environment": x.environment, "lineage": x.lineage,
                   "branch": x.branch},
        "place_capacity": x.place_capacity,
        "step_capacity": x.step_capacity,
        "representation": {
            "id": x.representation,
            "envelope": {"min_count": x.min_count, "provenance": x.envelope_provenance},
            "integrator": {"id": x.method, "rtol": x.rtol, "atol_count": x.atol_count,
                           "step_limit": x.step_limit},
        },
    }  # fmt: skip


def refusals(world, experiment, execution):
    """Version 1's refusals (the note's §4), each by name, after the world and the experiment
    parse as they do for exact events."""
    from cells.models.assembly_lineages_v2 import spec as spec_rules

    spec_rules._mode_refusals(world, execution.mode)
    if any(s.kind == "potential_change" for s in experiment.schedules):  # FR-60 (D430, Q4 (a))
        raise ConfigError(
            f"{RATE_EQUATIONS}: cells.operator.potential_change@1 is refused in version 1: one "
            "carrier is below the representation's envelope, and its program closes over the "
            "arrays' values (FR-60's design §4)"
        )
    if world.size_division is not None:  # OL6 S7
        raise ConfigError(
            f"{RATE_EQUATIONS}: {SIZE_THRESHOLD_DIVISION} is refused in version 1: its trigger is "
            "a count reaching a size, and the GARD limit's scale, its first use, lies outside the "
            "envelope (the note's §6.8)"
        )
    if world.hazard is not None or experiment.tension_holds:
        _pore_refusals(world, experiment.tension_holds)
    if world.conventions.lumen_volume == PERMEATING:  # FR-39 Phase B
        _permeating_refusals(experiment)
    if world.inner_sites:  # FR-46 (D323): binding from the lumen, until a qualification covers it
        raise ConfigError(
            f"{RATE_EQUATIONS}: inner-face site binding is refused in version 1 (FR-46): with a "
            "finite lumen ligand it is bimolecular, and no qualification covers it yet"
        )
    shell = world.geometry is not None and world.geometry[0] == PRESCRIBED_SHELL
    if shell:  # FR-47 (D323, R9): site binding in a shell's world, until W3 or another covers it
        from cells.models.assembly_lineages_v2 import spec as spec_rules

        by_name = {p.name: p for p in world.places}
        for step in world.steps:
            if spec_rules._declared_binding(step, world, by_name):
                raise ConfigError(
                    f"{RATE_EQUATIONS}: site binding in a {PRESCRIBED_SHELL} world (step "
                    f"{step.id}) is refused in version 1 (FR-47, D323), until a qualification "
                    "covers it: it is bimolecular at the wall, and FR-47's does not cover it"
                )
    if world.rate_factor is not None and world.rate_factor[0] == GATE_FACTOR:
        if not shell:
            raise ConfigError(
                f"{RATE_EQUATIONS}: {GATE_FACTOR} is refused in version 1 outside a "
                f"{PRESCRIBED_SHELL} world, until a qualification covers it: FR-47's covers a "
                "gate in a shell's world only"
            )
        _gate_refusals(world)  # FR-47 (D323, R7): autonomous switching only
    if world.geometry is not None and world.geometry[0] not in (BILAYER_GEOMETRY, PRESCRIBED_SHELL):
        raise ConfigError(
            f"{RATE_EQUATIONS}: the geometry {world.geometry[0]} is refused in version 1: this "
            f"representation carries {BILAYER_GEOMETRY} and {PRESCRIBED_SHELL} only"
        )
    if world.population is not None and world.population["slots"] > MAX_SLOTS:
        raise ConfigError(
            f"{RATE_EQUATIONS}: a population of {world.population['slots']} slots is refused: at "
            f"most {MAX_SLOTS} in version 1 (dense linear algebra, the note's §6.9)"
        )
    for schedule in experiment.schedules:
        if schedule.kind in WASHES and not shell:
            raise ConfigError(
                f"{RATE_EQUATIONS}: a {schedule.kind} schedule is refused in version 1 outside a "
                f"{PRESCRIBED_SHELL} world, until a qualification covers it: FR-47's covers "
                "washes in a shell's world only"
            )
    if world.role is not None:
        raise ConfigError(
            f"{RATE_EQUATIONS}: a world with world_role {world.role!r} is refused: its singular "
            "rate is a statement about integer states"
        )
    for name in ("trace", "uniforms", "diagnostic"):
        if getattr(experiment, name):
            raise ConfigError(
                f"{RATE_EQUATIONS}: experiment.{name} is an event-level readout, refused here"
            )
    registry = law_registry.active()
    laws = [step.law for step in world.steps] + [law_id for law_id, _ in world.terms]
    if world.rate_factor is not None:
        laws.append(world.rate_factor[0])
    for law_id in dict.fromkeys(laws):
        if getattr(registry.lookup(law_id), "limit", None) is None:
            raise ConfigError(
                f"{RATE_EQUATIONS}: {law_id} declares no large-count limit, so it is refused "
                "in this representation"
            )
    envelope = enveloped(world, exempt=e2_places(world, experiment, execution.min_count))
    for label, counts in _founders(world):
        for i, place in enumerate(world.places):
            if envelope[i] and counts[i] < execution.min_count:
                raise ConfigError(
                    f"{RATE_EQUATIONS}: {label}'s {place.name} holds {counts[i]}, below the "
                    f"envelope's min_count {execution.min_count:g}: the representation is valid "
                    "only where every count a rate reads is large (a place rising from 0 is "
                    "refused in version 1, but at E2's first-order places in a shell's world, "
                    "until a qualification covers it elsewhere)"
                )


def _permeating_refusals(experiment):
    """FR-39 Phase B's refusals by name beside the permeating lumen (the sheet's §8.6): a serial
    transfer would change the bath under a held c_ext. (A hold is refused by tension_hold's
    cross-checks, FR-60's schedule kind by its own name, and a shell's paths with the shell.)"""
    for schedule in experiment.schedules:
        if schedule.kind == "transfer":
            raise ConfigError(
                f"{RATE_EQUATIONS}: a serial transfer (schedule {schedule.index}) beside "
                "lumen_volume permeating is refused in version 1: it would change the bath under "
                "the permeating lumen's held c_ext (the sheet's §8.6; FR-39 Phase B)"
            )


def _founders(world):
    """[(label, whole-world counts)]: the founder, or each population founder with the pool's."""
    if world.population is None:
        return [("the founder", world.founder)]
    pool = np.asarray(world.founder)
    return [(f"founder {i}", pool + np.asarray(v))
            for i, v in enumerate(world.population["founders"])]  # fmt: skip


def _gate_refusals(world):
    """FR-47 (D323, R7): a gate's forms switch autonomously, by steps among themselves. A step
    that changes a form's count and reads any other place (a bound state, a ligand, another wall
    species, the form in another phase) couples the gate to what it gates: refused by name, since
    FR-47 qualifies autonomous switching only."""
    forms = set(world.rate_factor[1]["forms"])
    by_name = {p.name: p for p in world.places}

    def form(name):
        return by_name[name].phase == world_rules.MEMBRANE and by_name[name].species in forms

    for step in world.steps:
        change = {}
        for name, k in step.reactants:
            change[name] = change.get(name, 0) - k
        for name, k in step.products:
            change[name] = change.get(name, 0) + k
        changed = sorted(n for n, c in change.items() if c != 0 and form(n))
        others = sorted(n for n in change if not form(n))
        if changed and others:
            raise ConfigError(
                f"{RATE_EQUATIONS}: step {step.id} changes the gate's form {changed[0]} and reads "
                f"{others[0]}: a gate driven by bound states, or by anything but its own forms, is "
                "refused in version 1 (FR-47, D323), until a qualification covers it: FR-47's "
                "covers autonomous switching only, forms interconverting by wall steps among "
                "themselves"
            )


def _pore_refusals(world, holds):
    """S3's rules for the pore law and held tensions (the note's §3.5; §4 items 6 and 7). The
    tension is a hold's or the osmotic lumen's: tension_hold's cross-checks stand as they are when
    a hold is declared (its reader, no osmotic lumen, σ ≤ σ_β/4), and under a hold a step that
    changes a membrane place's count is refused (T2); with no hold, the lumen is osmotic (σ from
    F) and σ_max ≤ σ_β/4, so the law's domain holds on every trajectory that has not lysed."""
    if world.hazard is not None and world.hazard[0] != PORE_NUCLEATION:
        raise ConfigError(f"{RATE_EQUATIONS}: the hazard {world.hazard[0]} is refused: this "
                          f"representation carries {PORE_NUCLEATION}'s clock only")  # fmt: skip
    if holds:
        tension_hold.cross_checks(world, holds)
        changed = pore_nucleation.membrane_changes(world)
        if changed:
            step, place = changed[0]
            raise ConfigError(
                f"{RATE_EQUATIONS}: step {step} changes {place}'s count under a held tension: the "
                "hold would do sigma dA of work on every such step, which the laws sheet books "
                "only at an opening, so area-changing steps are refused under a hold (T2, the "
                "note's §2.3 and §6.7)"
            )
        return
    if world.conventions.lumen_volume not in ("osmotic", PERMEATING):
        raise ConfigError(
            f"{RATE_EQUATIONS}: {PORE_NUCLEATION} reads a tension: a held one (the experiment's "
            "tension_holds), the osmotic lumen's (sigma from F, under lumen_volume osmotic) or the "
            "elastic membrane's (sigma from F, under lumen_volume permeating with "
            f"{AREA_ELASTICITY})"
        )
    _, gamma, _, _ = pore_nucleation.parameters(world)
    beta = pore_nucleation.sigma_beta(gamma, world.units.temperature_K)
    sigma_max = world.geometry[1]["sigma_max_N_per_m"][0]
    if not sigma_max <= tension_hold.SIGMA_BETA_FRACTION * beta:
        raise ConfigError(
            f"{RATE_EQUATIONS}: with sigma from F the tension reaches sigma_max = "
            f"{sigma_max:g} N/m, beyond sigma_beta/4 = "
            f"{tension_hold.SIGMA_BETA_FRACTION * beta:.6g} N/m (sigma_beta = "
            "pi Gamma^2/(k_B T)): the law needs sigma_beta >> sigma on every trajectory that has "
            "not lysed (the note's §3.5)"
        )


def enveloped(world, exempt=None):
    """[places] bool: the finite places whose count some rate or the geometry reads (§1.5), less
    `exempt`'s places (E2's, FR-47), when given. Held places hold no count. A place is read:
    1. **as a step's reactant or product,** by its law's activity (mass_action.limit_log_direction,
       exchange.geometric_log_direction);
    2. **through the membrane total N, which sums every finite membrane place,** where a law reads
       N:
       - a step with a membrane place on either side: the reverse or forward direction's
         membrane normalisation 1/ff(N − c, r) (both laws), and ideal mixing's −ln(N − c) in that
         place's μ, which the step's ΔF reads;
       - a mass-action step at the membrane locus: its extent (N − c + 1)/(N − c)^r
         (mass_action.limit_log_direction). A geometric law's extent comes from the geometry
         instead (kernel.encounter_extent, kernel.shell_extent);
       - the transition-state factor: its fractions m_j/N over every membrane molecule
         (transition_state.log_factor);
    3. **by the gate factor, only its forms' places:** its fractions are over the gate's own forms
       (gate_factor.log_factor), so no other wall species dilutes or reads it;
    4. **by a bilayer's footprint W(n) = Σ k_i n_i,** which sums every membrane place: the
       extents, the floor, the lumen's tension and kink, and the pore law (kernel.encounter_extent,
       lumen.tension).

    **A prescribed shell reads no wall count.** Its extent is the constant A_sh·ρ0
    (kernel.shell_extent; prescribed_shell.py: the wall's counts set neither its area nor its
    lumen), and cells.reaction.shell_permeation@1 moves no membrane molecule. So a wall species that no step,
    factor or law reads (an inert marker) is outside the envelope (FR-47's inert-wall fix). Every
    other world's places are enveloped as before."""
    index = {p.name: i for i, p in enumerate(world.places)}
    membrane = [i for i, p in enumerate(world.places) if p.phase == world_rules.MEMBRANE]
    out = [False] * len(world.places)
    total_read = world.geometry is not None and world.geometry[0] == BILAYER_GEOMETRY  # rule 4
    for step in world.steps:
        names = [name for name, _ in (*step.reactants, *step.products)]
        for name in names:  # rule 1
            out[index[name]] = True
        if any(index[name] in membrane for name in names):  # rule 2: its normalisation and μ
            total_read = True
        elif step.locus == world_rules.MEMBRANE and not total_read:
            # rule 2: a law at the membrane locus reads N through its extent unless the extent is
            # the geometry's. Only this case reads the registry, so a world whose steps are on a
            # scoped (planted) law is read the same outside the scope.
            law = law_registry.active().lookup(step.law)
            total_read = getattr(law, "extent", "locus") != "geometric"
    if world.rate_factor is not None:
        if world.rate_factor[0] == GATE_FACTOR:  # rule 3
            forms = set(world.rate_factor[1]["forms"])
            for i in membrane:
                out[i] |= world.places[i].species in forms
        else:  # rule 2: a factor over the membrane's composition reads N
            total_read = True
    for i, place in enumerate(world.places):
        if place.phase == world_rules.MEMBRANE and total_read:
            out[i] = True
        if place.held:
            out[i] = False
    if exempt is not None:
        out = [on and not e for on, e in zip(out, exempt, strict=True)]
    return out


def first_order(world):
    """[places] bool (FR-47's E2, D323): a finite dilute place whose every reading step reads it at
    first order: each step that has it as a reactant or a product carries at most one finite
    molecule on each side (so the place at coefficient 1, on one side), it lies in no phase that
    an excess term reads, and a lumen place lies in a declared lumen. The family's laws read a
    dilute place through its activity n/X alone (a rate factor reads the membrane only, an extent
    the wall), so such a place's rates are linear in its count; each E2 world's own check confirms
    it (each direction's linear form equals its law's direction at positive states)."""
    registry = law_registry.active()
    excess = set()
    for law_id, _ in world.terms:
        term = registry.lookup(law_id)
        if term.part == "excess":
            excess |= set(term.phases)
    by_name = {p.name: p for p in world.places}
    read, out = set(), []
    unimolecular = {}
    for step in world.steps:
        sides = (step.reactants, step.products)
        finite = [sum(k for n, k in side if not by_name[n].held) for side in sides]
        both = {n for n, _ in step.reactants} & {n for n, _ in step.products}
        for name, _ in (*step.reactants, *step.products):
            read.add(name)
            unimolecular[name] = unimolecular.get(name, True) and max(finite) <= 1 and not both
    osmotic = world.conventions.lumen_volume == "osmotic"
    for place in world.places:
        out.append(
            place.name in read
            and unimolecular[place.name]
            and not place.held
            and place.phase in world_rules.DILUTE
            and place.phase not in excess
            and not (place.phase == world_rules.LUMEN and osmotic)
        )
    return out


def e2_places(world, experiment, min_count):
    """[places] bool: E2's places (FR-47, D323), in a prescribed shell's world (version 1): the
    first-order places that some founder holds below min_count and, when a wash is declared, the
    pool's first-order places. Every other place keeps E1's envelope, so a world without E2 places
    (every world before FR-47) traces its program as before. None (an exact spec) has none."""
    out = [False] * len(world.places)
    if min_count is None or world.geometry is None or world.geometry[0] != PRESCRIBED_SHELL:
        return out
    order = first_order(world)
    washed = any(s.kind in WASHES for s in experiment.schedules)
    founders = [np.asarray(counts) for _, counts in _founders(world)]
    for i, place in enumerate(world.places):
        low = any(counts[i] < min_count for counts in founders)
        out[i] = order[i] and (low or (washed and place.phase == world_rules.POOL))
    return out


# ------------------------------------------------------------------ the arithmetic


class Problem:
    """One assembly's arithmetic in this representation, at a whole-world state n [P]: its layout
    (the exact builders', reused), its laws' limits and the ODE's matrices. Built from any parsed
    spec of the world, exact or not (the limit's check uses exact specs too)."""

    def __init__(self, spec):
        world = spec.model.world
        self.spec, self.world = spec, world
        self.structure = model.structure(spec)
        self.layout = model.layout(spec)
        self.tables = model.tables(spec)
        self.P, self.R = self.structure.places, self.structure.steps
        self.offset = world.conventions.offset
        registry = law_registry.active()
        self.reactions = kernel.reactions(self.structure)
        self.factor, excess = kernel.laws(self.structure)
        self.terms = (registry.lookup(IDEAL_MIXING), *excess)
        self.term_layouts = ((), *self.layout.terms)
        lay = self.layout
        nu = np.zeros((self.R, self.P))
        for r in range(self.R):
            for k in range(kernel.ENTRIES):
                if lay.entry_alpha[r, k] + lay.entry_beta[r, k] > 0:
                    nu[r, lay.entry_place[r, k]] += lay.entry_beta[r, k] - lay.entry_alpha[r, k]
        held = np.asarray(lay.place_held, dtype=bool)
        self.nu_finite = np.where(held[None, :], 0.0, nu)
        self.nu_held = np.where(held[None, :], nu, 0.0)
        self.held = held
        self.held_mu = model.place_arrays(world, self.P)[5]
        self.membrane = np.asarray(self.tables.membrane, dtype=bool)
        self.finite = np.asarray(self.tables.finite, dtype=bool)
        # FR-47's E2 (D323): its places, out of E1's envelope, and per step its E2 reactant and
        # product ([R, P] one-hot rows); static, so a world without E2 places is as it was.
        e2 = np.zeros(self.P, dtype=bool)
        e2[: len(world.places)] = e2_places(
            world, spec.experiment, getattr(spec.execution, "min_count", None)
        )
        self.e2 = e2
        self.e2_in, self.e2_out = np.zeros((self.R, self.P)), np.zeros((self.R, self.P))
        index = {p.name: i for i, p in enumerate(world.places)}
        for r, step in enumerate(world.steps):
            for side, rows in ((step.reactants, self.e2_in), (step.products, self.e2_out)):
                for name, _ in side:
                    if e2[index[name]]:
                        rows[r, index[name]] = 1.0
        self.e2_step = (self.e2_in.sum(axis=1) + self.e2_out.sum(axis=1)) > 0
        mask = np.zeros(self.P, dtype=bool)
        mask[: len(world.places)] = enveloped(world, exempt=e2[: len(world.places)])
        self.enveloped = mask
        # Moieties: C = sum_finite m n - sum_held m supplied is conserved (§2.4).
        names = sorted({m for s in world.species for m in s.moiety_counts()})
        matrix = np.zeros((len(names), self.P))
        for i, place in enumerate(world.places):
            for name, count in world.species_by_id(place.species).moiety_counts().items():
                matrix[names.index(name), i] = count
        self.moiety_names, self.moieties = tuple(names), matrix
        # S2: a vesicle's places, its footprint, its lumen and its closure cost.
        vesicle = np.zeros(self.P, dtype=bool)
        pool_of = np.full(self.P, -1, dtype=np.int64)
        pools = {p.species: i for i, p in enumerate(world.places) if p.phase == world_rules.POOL}
        for i, place in enumerate(world.places):
            if place.phase in (world_rules.MEMBRANE, world_rules.LUMEN) and not place.held:
                vesicle[i] = True
                pool_of[i] = pools.get(place.species, -1)
        self.vesicle, self.pool_of = vesicle, pool_of
        self.bilayer = world.geometry is not None and world.geometry[0] == BILAYER_GEOMETRY
        self.shell = world.geometry is not None and world.geometry[0] == PRESCRIBED_SHELL
        self.osmotic = self.bilayer and world.conventions.lumen_volume == "osmotic"
        self.closure = geometry.closure_kT(world) if self.bilayer else 0.0
        if self.bilayer:
            g = lay.geometry
            self.quanta = np.asarray(g[0], dtype=np.float64)
            self.floor = float(g[6])
            self.lumen_mask = np.asarray(g[7], dtype=np.float64)
            self.lumen_c = np.asarray(g[8], dtype=np.float64)
            self.sigma_max, self.kT, self.q = float(g[9]), float(g[10]), float(g[11])
        # S3: the pore law's constants; a hold's tension, or the osmotic lumen's (σ from F).
        self.pores = world.hazard is not None and world.hazard[0] == PORE_NUCLEATION
        self.held_tension = bool(spec.experiment.tension_holds)
        if self.pores:
            self.pore_parameters = pore_nucleation.parameters(world)
            self.temperature = world.units.temperature_K
        # FR-39 Phase B: the permeating lumen's coordinate and its area elasticity. The exact
        # layout's lysis arrays hold no σ_max here (lumen_volume is not osmotic), so it is read
        # from the geometry's declaration.
        self.permeating = self.bilayer and world.conventions.lumen_volume == PERMEATING
        if self.permeating:
            self.rho0, self.c_ratio, self.lp, _, self.v0 = permeating_lumen.constants(world)
            self.modulus = area_elasticity.modulus(world)
            self.sigma_max = float(world.geometry[1]["sigma_max_N_per_m"][0])
        # FR-39 Phase B, landing 2: the pore's episode (pore_episode.py). Its line tension and
        # membrane friction are the pore law's; each lumen place leaks to its species' held bath
        # place, at that place's concentration (molecules per m³; mM is mol/m³) and potential.
        self.episodes = self.permeating and pore_episode.declared(world) is not None
        if self.episodes:
            data = pore_episode.declared(world)
            _, self.gamma, e_a, eta_298 = self.pore_parameters
            self.eta_m = pore_nucleation.eta_m(self.temperature, e_a, eta_298)
            self.drag_c = data["aqueous_friction_C"][0]
            self.eta_s = data["solvent_viscosity_Pa_s"][0]
            self.h_m = data["membrane_thickness_m"][0]
            self.r_min = data["reseal_radius_m"][0]
            self.liquid_rho = data["liquid_density_kg_per_m3"][0]
            self.re_max = data["reynolds_max"][0]
            baths = {pl.species: i for i, pl in enumerate(world.places)
                     if pl.phase == world_rules.POOL}  # fmt: skip
            lumen_places = [i for i, pl in enumerate(world.places)
                            if pl.phase == world_rules.LUMEN and vesicle[i]]  # fmt: skip
            self.lumen_places = np.asarray(lumen_places, dtype=np.int64)
            self.lumen_bath = np.asarray([baths[world.places[i].species] for i in lumen_places],
                                         dtype=np.int64)  # fmt: skip
            table = data[pore_episode.DIFFUSIVITY]
            self.diffusivity = np.asarray([table[world.places[i].species][0]
                                           for i in lumen_places])  # fmt: skip
            self.bath_conc = np.asarray([world.places[j].held_mM * pore_episode.AVOGADRO
                                         for j in self.lumen_bath])  # fmt: skip
            self.bath_mu = np.asarray(self.held_mu, dtype=np.float64)[self.lumen_bath]
            self.bath_total = self.rho0 * self.c_ratio  # N_A c_ext, molecules per m³

    # -- the terms and the forces
    def free_energy(self, n, xp=jnp, terms=None):
        """F_cont(n) (k_BT): the declared terms' limits (no closure cost); `terms` selects a
        subset by index."""
        chosen = range(len(self.terms)) if terms is None else terms
        total = 0.0
        for i in chosen:
            total = total + self.terms[i].limit(n, self.tables, self.term_layouts[i], xp)
        return total

    def potentials(self, n, x=None, r=None):
        """μ = ∇F_cont by reverse differentiation (traceable); with a permeating vesicle's volume
        count `x` (FR-39 Phase B), of F_cont with its mechanics, at that volume (and, in an episode
        world, its pore's radius r in m, 0 when closed)."""
        if x is not None:
            return jax.grad(lambda m: self.total_energy(m, x, r))(n)
        return jax.grad(lambda m: self.free_energy(m))(n)

    def excess_potentials(self, n, x=None, r=None):
        if x is not None:  # FR-39 Phase B: the mechanics read the counts too (N_L, and A_ref)
            return jax.grad(
                lambda m: self.free_energy(m, terms=range(1, len(self.terms)))
                + self.mechanics_energy(m, x, r=r)
            )(n)
        if len(self.terms) == 1:
            return jnp.zeros_like(n)
        return jax.grad(lambda m: self.free_energy(m, terms=range(1, len(self.terms))))(n)

    # -- FR-39 Phase B: one vesicle's mechanics at counts n [..., P] and volume count x [...]
    def vesicle_shape(self, n, x, xp=jnp, r=None):
        """(A_ref, V, R, A_proj, α): A_ref = q·W(n)/2 (the physical area first, as the lumen's
        tension forms it), V = x/ρ0, R and A_proj the sphere's of V, α = A_proj/A_ref − 1; with a
        pore of radius r (m; FR-39 Phase B, landing 2), A_proj = 4πR² − πr²."""
        area_ref = self.q * (n @ self.quanta) / 2.0
        volume = x / self.rho0
        radius, area_proj = area_elasticity.sphere(volume, xp)
        if r is not None:
            area_proj = area_proj - math.pi * r * r
        return area_ref, volume, radius, area_proj, area_elasticity.dilation(area_proj, area_ref)

    def mechanics_energy(self, n, x, xp=jnp, r=None):
        """F_lumen + F_el (k_BT) of one living vesicle (traceable): the permeating lumen's and the
        area elasticity's parts of F_cont, which read the volume; with a pore's radius r (landing
        2), its edge 2πrΓ/k_BT too (0 at r = 0, a closed vesicle)."""
        area_ref, _, _, _, alpha = self.vesicle_shape(n, x, xp, r)
        out = permeating_lumen.energy(n @ self.lumen_mask, x, self.c_ratio, xp) + (
            area_elasticity.energy(alpha, area_ref, self.modulus, self.kT, xp)
        )
        if r is not None:
            out = out + pore_episode.edge_energy(r, self.gamma, self.kT)
        return out

    def total_energy(self, n, x, r=None):
        """F_cont of one vesicle's whole-world state with its mechanics (no closure cost)."""
        return self.free_energy(n) + self.mechanics_energy(n, x, r=r)

    def elastic_tension(self, n, x, xp=jnp, r=None):
        """σ = K max(0, α) (N/m)."""
        return area_elasticity.tension(self.vesicle_shape(n, x, xp, r)[4], self.modulus, xp)

    def water(self, n, x, xp=jnp, r=None):
        """(J_w in m³/s, its heat in k_BT/s, the drive in Pa) of one vesicle: the water operator's
        flux law in its one home, at conductance A_proj·L_p, availability 1 and drive = ψ_bath −
        ψ_lumen = Δπ − 2σ/R (permeating_lumen.py); A_proj less an open pore's πr²."""
        _, _, radius, area_proj, alpha = self.vesicle_shape(n, x, xp, r)
        sigma = area_elasticity.tension(alpha, self.modulus, xp)
        drive = permeating_lumen.drive(n @ self.lumen_mask, x, 2.0 * sigma / radius, self.rho0,
                                       self.c_ratio, self.kT)  # fmt: skip
        flow = permeating_lumen.flow(area_proj, drive, self.lp)
        return flow, permeating_lumen.heat(flow, drive, self.kT), drive

    def lumen_concentration_M(self, n, x):
        """Σ_s c_s,in (mol/L), on the host."""
        return permeating_lumen.concentration_M(np.asarray(n) @ self.lumen_mask, x, self.world)

    def founder_volume_m3(self, n):
        """V₀ = v₀·V_sph(A_ref) (m³) of a founder vesicle's whole-world counts n [P]."""
        area_ref = self.q * float(np.asarray(n, dtype=np.float64) @ self.quanta) / 2.0
        return permeating_lumen.founder_volume_m3(self.world, area_ref)

    def founder_volume(self, n):
        """x₀ = ρ0·V₀ of a founder vesicle's whole-world counts n [P], V₀ = v₀·V_sph(A_ref)."""
        return self.rho0 * self.founder_volume_m3(n)

    def view(self, n, forward):
        """The laws' View at real counts n with the common state m = n (consumed 0), and, with a
        bilayer, each geometric law's extent at the real footprint W(n) = W(m)."""
        totals = jnp.stack([
            jnp.sum(jnp.where(self.finite & (np.asarray(self.layout.place_phase) == p), n, 0.0))
            for p in range(3)
        ])  # fmt: skip
        v = kernel.view(n, totals, self.layout, self.offset, forward, jnp)
        v = v._replace(consumed=jnp.zeros_like(v.consumed))
        if self.bilayer:
            footprint = jnp.sum(n * self.quanta)
            v = v._replace(log_encounter=kernel.encounter_extent(footprint, self.layout, v, jnp))
        elif self.shell:  # FR-47: the shell's constant extent, by the geometry kind, as exact's
            v = v._replace(log_encounter=kernel.shell_extent(self.layout, jnp))
        return v

    def log_direction(self, n, forward):
        """ln (a / k_f) of each step's direction at n, from each law's limit and the factor's."""
        lay = self.layout
        v = self.view(n, forward)
        log_a = jnp.full(self.R, -jnp.inf)
        for k, law in enumerate(self.reactions):
            log_k = law.limit(v, lay.locus_membrane, lay.log_extent, self.offset, jnp)
            log_a = jnp.where(np.asarray(lay.step_law) == k, log_k, log_a)
        if self.factor is not None:
            state = self.factor.state(n, lay.factor, jnp)
            log_a = log_a + self.factor.limit(state, lay.factor, v, jnp)
        return jnp.where(np.asarray(lay.step_active), log_a, -jnp.inf)

    def flux(self, n, x=None, r=None):
        """(J [R], ΔF [R]) at n: the factored form (i); at E2's steps the difference form. With a
        permeating vesicle's volume count `x` (FR-39 Phase B), μ is F_cont's with its mechanics
        (and an episode world's pore radius r)."""
        lay = self.layout
        mu = self.potentials(n, x, r)
        d_f = jnp.asarray(self.nu_finite) @ mu - np.asarray(lay.step_work)
        log_a = self.log_direction(n, True)
        active = np.asarray(lay.step_active)
        safe = jnp.where(active, log_a, 0.0)
        rate = np.asarray(lay.kf) * jnp.exp(safe)
        j = jnp.where(active, rate * -jnp.expm1(d_f), 0.0)
        if self.e2_step.any():  # FR-47's E2, static: a world without E2 places is as it was
            forward, reverse = self.difference(n)
            j = jnp.where(self.e2_step, forward - reverse, j)
        return j, jnp.where(active, d_f, 0.0)

    def difference(self, n):
        """(a⁺ [R], a⁻ [R]) at n in E2's linear form (FR-47): each direction's law at the state
        with every E2 place at one molecule, times the count of the direction's E2 place where it
        has one. The directions are the factored form's own (log_direction, log_reverse), so the
        identity check and a planted law act on the rates the flux uses; no logarithm or
        feasibility test sees an E2 count, so the form holds at any real count and its derivative
        at an empty place is the first-order law's."""
        lay = self.layout
        active = np.asarray(lay.step_active)
        kf = np.asarray(lay.kf)
        unit = jnp.where(self.e2, 1.0, n)

        def rate(log_a, rows):
            count = jnp.asarray(rows) @ n + (1.0 - rows.sum(axis=1))
            return jnp.where(active, kf * jnp.exp(jnp.where(active, log_a, 0.0)) * count, 0.0)

        return (rate(self.log_direction(unit, True), self.e2_in),
                rate(self.log_reverse(unit), self.e2_out))  # fmt: skip

    def e2_margin(self, n, j, margin):
        """[R] the second law's margin at n (a sign, §2) with E2's steps read as the difference
        form needs: a step whose E2 place is at or below 0 holds (its potential is ∓inf there and
        the linear form's rates are not negative), and |J| within the difference's rounding,
        8 eps (a⁺ + a⁻), counts as equilibrium, 0."""
        forward, reverse = self.difference(n)
        empty = (jnp.asarray(self.e2_in + self.e2_out) @ (n <= 0).astype(n.dtype)) > 0
        level = jnp.abs(j) <= 8.0 * EPS * (jnp.abs(forward) + jnp.abs(reverse))
        margin = jnp.where(self.e2_step & level, 0.0, margin)
        return jnp.where(self.e2_step & empty, 1.0, margin)

    def log_reverse(self, n, x=None, r=None):
        """ln (a⁻ / k_f) of each step from the products' law (ii): the law's limit on the reverse
        view, k⁻ = k_f exp(Σ ν μ°), the same factor, and exp(ν·∇F_ex) for the excess terms (with a
        permeating vesicle's `x`, the mechanics' gradient among them)."""
        log_a = self.log_direction(n, False) + np.asarray(self.layout.log_ratio)
        return log_a + jnp.asarray(self.nu_finite) @ self.excess_potentials(n, x, r)

    # -- FR-39 Phase B, landing 2: one open vesicle's pore (pore_episode.py), traceable
    def pore_margins(self, n, x, r):
        """[3] the friction's, the convection's and the diffusion's heat over its terms'
        magnitudes at one open vesicle: each ≥ −64 eps where the second law holds (§7.3)."""
        _, q, _, diffusive, heats, _ = self.pore_terms(n, x, r)
        inside = n[self.lumen_places] / (x / self.rho0)
        outside = jnp.asarray(self.bath_conc)
        mixing = pore_episode.mixing(inside, outside, jnp)
        convection = jnp.abs(q) * (jnp.sum(jnp.abs(mixing)) + self.bath_total
                                   + jnp.sum(outside)) + jnp.abs(heats[1])  # fmt: skip
        diffusion = jnp.sum(jnp.abs(diffusive * jnp.log(inside / outside)))
        return jnp.stack((heats[0] / (jnp.abs(heats[0]) + 1e-300),
                          heats[1] / (convection + 1e-300), heats[2] / (diffusion + 1e-300)))

    def pore_terms(self, n, x, r, xp=jnp):
        """At whole-world counts n [..., P], volume counts x [...] and pore radii r [...] > 0 (m):
        (dr/dt, Q in m³/s, the leak [..., S] by convection and by diffusion in molecules/s out of
        the lumen, the friction's, convection's and diffusion's heats in k_BT/s, Re). The
        concentrations are in molecules per m³: each lumen place's n/V, its bath's held c_out, and
        the bath's c_ext."""
        r, x = xp.asarray(r), xp.asarray(x)
        _, volume, radius, _, alpha = self.vesicle_shape(n, x, xp, r)
        sigma = area_elasticity.tension(alpha, self.modulus, xp)
        laplace = 2.0 * sigma / radius
        rate = pore_episode.radius_rate(sigma, r, self.gamma, self.eta_m, self.drag_c, self.eta_s)
        q = pore_episode.leak_flow(r, laplace, self.eta_s)
        inside = n[..., self.lumen_places] / volume[..., None]
        outside = xp.asarray(self.bath_conc)
        convective = q[..., None] * inside
        diffusive = pore_episode.diffusion_flux(r[..., None], self.h_m,
                                                xp.asarray(self.diffusivity), inside,
                                                outside)  # fmt: skip
        heats = (
            pore_episode.friction_heat(sigma, r, self.gamma, self.eta_m, self.drag_c, self.eta_s,
                                       self.kT),  # fmt: skip
            pore_episode.convection_heat(q, laplace, inside, outside, self.bath_total, self.kT,
                                         xp),  # fmt: skip
            pore_episode.diffusion_heat(diffusive, inside, outside, xp),
        )
        return rate, q, convective, diffusive, heats, pore_episode.reynolds(
            q, r, self.liquid_rho, self.eta_s)

    # -- a vesicle's derived quantities, on the host (numpy), of whole-world states [..., P]
    def footprint(self, n):
        return np.asarray(n) @ self.quanta

    def tension(self, n):
        n = np.asarray(n, dtype=np.float64)
        return lumen.tension(n @ self.lumen_mask, n @ self.quanta, self.kT, self.q, self.lumen_c,
                             np)  # fmt: skip

    def kink(self, n):
        """ln V_osm − ln V_sph: positive where tense, negative where floppy."""
        n = np.asarray(n, dtype=np.float64)
        log_osm, log_sph = lumen.log_branches(n @ self.lumen_mask, n @ self.quanta, self.lumen_c,
                                              np)  # fmt: skip
        return log_osm - log_sph

    def volume_L(self, n):
        n = np.asarray(n, dtype=np.float64)
        return float(np.exp(lumen.log_volume(n @ self.lumen_mask, n @ self.quanta, self.lumen_c,
                                             np)))  # fmt: skip

    # -- the pore law (S3), at whole-world states of one vesicle [..., P]
    def pore_tension(self, n, sigma_hold, xp=jnp, x=None):
        """σ (N/m): the hold's (`sigma_hold`, 0 outside a hold) or, with no hold, the lumen's: the
        osmotic lumen's, or under the permeating lumen the elastic membrane's at volume count x."""
        if self.held_tension:
            return xp.broadcast_to(sigma_hold, n.shape[:-1])
        if self.permeating:  # FR-39 Phase B
            return self.elastic_tension(n, x, xp)
        return lumen.tension(n @ self.lumen_mask, n @ self.quanta, self.kT, self.q, self.lumen_c,
                             xp)  # fmt: skip

    def pore_rate(self, n, sigma_hold, xp=jnp, x=None):
        """k_v (1/s) of one vesicle's whole-world state: the law at A = q·W(n)/2 (A_ref under the
        permeating lumen, the sheet's §5.1) and its σ."""
        log_nu, gamma, e_a, _ = self.pore_parameters
        area = self.q * (n @ self.quanta) / 2.0
        return pore_nucleation.rate_at(area, self.pore_tension(n, sigma_hold, xp, x),
                                       self.temperature, log_nu, gamma, e_a, xp)  # fmt: skip


# ------------------------------------------------------------------ the limit's check


CHECK_SEED = 20261123
CHECK_STATES = 16
IDENTITY_ATOL = 1e-9  # ln units, as the exact kernel's check (balance.ATOL)


def limit_check(problem, rng, states=CHECK_STATES, low=1e2, high=1e4, draw=None):
    """The limit's check (§1.4) on one problem: (1) the factored form equals the products' law,
    (2) μ equals central differences of F_cont, (3) −J_r ΔF_r ≥ 0. Returns the worst of each;
    raises ConfigError if one fails. Eager evaluation (no compile). `draw(rng)` gives a state [P]
    (default: every finite place uniform in [low, high])."""
    worst = {"identity": 0.0, "potential": 0.0, "dissipation_margin": math.inf, "states": 0}
    places = len(problem.world.places)
    finite = np.flatnonzero(problem.finite[:places])
    active = np.asarray(problem.layout.step_active)
    drawn = []
    for _ in range(states):
        if draw is None:
            n = np.zeros(problem.P)
            n[finite] = rng.uniform(low, high, finite.size)
        else:
            n = draw(rng)
        drawn.append(n)
    out = _check_program(problem, tuple(finite.tolist()))(jnp.asarray(np.stack(drawn)))
    j, d_f, forward, reverse, mu, numeric = (np.asarray(a) for a in out)
    both = active[None, :] & np.isfinite(forward) & np.isfinite(reverse)
    gap = np.abs(reverse[both] - forward[both] - d_f[both])  # masked first: no inf - inf
    worst["identity"] = float(gap.max(initial=0.0))
    mu = mu[:, finite]
    worst["potential"] = float(np.max(np.abs(mu - numeric) / (1 + np.abs(mu)), initial=0.0))
    product = -(j * d_f)
    worst["dissipation_margin"] = float(np.min(product / (np.abs(product) + 1e-300), initial=1.0))
    worst["states"] = len(drawn)
    failed = []
    if problem.e2_step.any():  # FR-47's E2: its linear form is each direction's law, at n > 0
        a_plus, a_minus = (
            np.asarray(a) for a in _e2_program(problem)(jnp.asarray(np.stack(drawn)))
        )
        kf = np.asarray(problem.layout.kf)
        gaps = [0.0]
        for rates, logs in ((a_plus, forward), (a_minus, reverse)):
            on = problem.e2_step[None, :] & (rates > 0) & np.isfinite(logs)
            with np.errstate(divide="ignore"):
                gap = np.abs(np.log(np.where(on, rates, 1.0)) - np.log(np.where(on, kf, 1.0))
                             - np.where(on, logs, 0.0))  # fmt: skip
            gaps.append(float(gap[on].max(initial=0.0)))
        worst["e2_linearity"] = max(gaps)
        if worst["e2_linearity"] > IDENTITY_ATOL:
            failed.append(f"E2's first-order form is not its law's direction (largest gap "
                          f"{worst['e2_linearity']:.3g} in ln units)")  # fmt: skip
    if worst["identity"] > IDENTITY_ATOL:
        failed.append(f"the factored flux is not the products' law (largest gap "
                      f"{worst['identity']:.3g} in ln units)")  # fmt: skip
    if worst["potential"] > 1e-6:
        failed.append(
            f"mu is not F_cont's gradient (largest relative gap {worst['potential']:.3g})"
        )
    if worst["dissipation_margin"] < -64 * EPS:
        failed.append("a step's -J dF is negative")
    if failed:
        raise ConfigError(f"{RATE_EQUATIONS}: the limit's check fails: {'; '.join(failed)}")
    return worst


def _check_program(problem, finite):
    """The check's arithmetic at a batch of states [S, P], compiled once per call (the planted
    tests change a problem's laws in place, so nothing is cached): the flux and ΔF, both forms'
    logarithms, μ by differentiation, and μ by central differences of F_cont's value at
    δ = 10⁻⁴ n at each finite place."""
    places = np.asarray(finite, dtype=np.int64)

    def one(n):
        j, d_f = problem.flux(n)
        forward = problem.log_direction(n, True)
        reverse = problem.log_reverse(n)
        mu = problem.potentials(n)
        delta = 1e-4 * n[places]
        shift = jnp.zeros((places.size, n.shape[0])).at[jnp.arange(places.size), places].set(delta)
        f_up = jax.vmap(problem.free_energy)(n[None, :] + shift)
        f_down = jax.vmap(problem.free_energy)(n[None, :] - shift)
        return j, d_f, forward, reverse, mu, (f_up - f_down) / (2.0 * delta)

    return jax.jit(jax.vmap(one))


DRIVE_RTOL = 1e-9  # FR-39 Phase B: the drive against -k_BT ρ0 ∂F/∂x, on the pressures' scale
STRAINS = (-0.04, -0.002, 0.002, 0.045)  # the draws' α: both sides of α = 0, away from the kink


def mechanics_check(problem, rng, states=CHECK_STATES, low=1e3, high=1e5):
    """FR-39 Phase B: a permeating world's own check, at drawn states (n, x): every finite place
    uniform in [low, high], then the volume count x at a strain α uniform on [−0.04, −0.002] or
    [0.002, 0.045], so the draws lie on both sides of α = 0 and the central differences do not
    straddle it. Items (1) to (3) are the limit's check with the mechanics in F_cont: (1) the
    factored flux equals the products' law; (2) μ = ∇_n F_cont(n, x), against central differences
    at δ = 10⁻⁴ n; (3) −J_r ΔF_r ≥ 0. And (4) the drive, the closed form ψ_bath − ψ_lumen with σ =
    K max(0, α), equals −k_BT ρ0 ∂F_cont/∂x by differentiation (to 1e-9 of the pressures' scale,
    Π_lumen + Π_bath + 2σ/R) and by central differences at δ = 10⁻⁴ x (1e-6), which ties the
    tension and the Laplace pressure to F_el; (5) the water's heat J_w·drive ≥ 0. Raises
    ConfigError if one fails."""
    places = len(problem.world.places)
    finite = np.flatnonzero(problem.finite[:places])
    active = np.asarray(problem.layout.step_active)
    counts, volumes = [], []
    for i in range(states):
        n = np.zeros(problem.P)
        n[finite] = rng.uniform(low, high, finite.size)
        side = i % 2  # alternate: floppy, then stretched
        alpha = rng.uniform(*STRAINS[2 * side : 2 * side + 2])
        area_ref = problem.q * float(n @ problem.quanta) / 2.0
        radius = math.sqrt(area_ref * (1.0 + alpha) / (4.0 * math.pi))
        counts.append(n)
        volumes.append(problem.rho0 * 4.0 / 3.0 * math.pi * radius**3)
    out = _mechanics_program(problem, tuple(finite.tolist()))(
        jnp.asarray(np.stack(counts)), jnp.asarray(np.asarray(volumes))
    )
    j, d_f, forward, reverse, mu, numeric, drive, auto, by_difference, scale, heat = (
        np.asarray(a) for a in out
    )
    both = active[None, :] & np.isfinite(forward) & np.isfinite(reverse)
    worst = {
        "identity": float(np.abs(reverse[both] - forward[both] - d_f[both]).max(initial=0.0)),
        "potential": float(np.max(np.abs(mu[:, finite] - numeric) / (1 + np.abs(mu[:, finite])),
                                  initial=0.0)),  # fmt: skip
        "dissipation_margin": float(np.min(-(j * d_f) / (np.abs(j * d_f) + 1e-300), initial=1.0)),
        "drive": float(np.max(np.abs(drive - auto) / scale)),
        "drive_difference": float(np.max(np.abs(drive - by_difference) / scale)),
        "water_margin": float(np.min(heat / (np.abs(heat) + 1e-300))),
        "states": states,
        "strains": [float(v) for v in STRAINS],
    }
    failed = []
    if worst["identity"] > IDENTITY_ATOL:
        failed.append(f"the factored flux is not the products' law (largest gap "
                      f"{worst['identity']:.3g} in ln units)")  # fmt: skip
    if worst["potential"] > 1e-6:
        failed.append(
            f"mu is not F_cont's gradient (largest relative gap {worst['potential']:.3g})"
        )
    if worst["dissipation_margin"] < -64 * EPS:
        failed.append("a step's -J dF is negative")
    if worst["drive"] > DRIVE_RTOL or worst["drive_difference"] > 1e-6:
        failed.append(
            f"the water's drive is not -k_BT dF_cont/dV (largest gaps {worst['drive']:.3g} by "
            f"differentiation, {worst['drive_difference']:.3g} by differences, of the pressures' "
            "scale)"
        )
    if worst["water_margin"] < -64 * EPS:
        failed.append("the water's heat J_w drive is negative")
    if failed:
        raise ConfigError(f"{RATE_EQUATIONS}: the permeating world's check fails: "
                          f"{'; '.join(failed)}")  # fmt: skip
    return worst


def _mechanics_program(problem, finite):
    """mechanics_check's arithmetic at a batch of states (n [S, P], x [S]), compiled once per call
    (a planted law changes a problem in place, so nothing is cached)."""
    places = np.asarray(finite, dtype=np.int64)

    def one(n, x):
        j, d_f = problem.flux(n, x)
        forward = problem.log_direction(n, True)
        reverse = problem.log_reverse(n, x)
        mu = problem.potentials(n, x)
        delta = 1e-4 * n[places]
        shift = jnp.zeros((places.size, n.shape[0])).at[jnp.arange(places.size), places].set(delta)
        f_up = jax.vmap(lambda m: problem.total_energy(m, x))(n[None, :] + shift)
        f_down = jax.vmap(lambda m: problem.total_energy(m, x))(n[None, :] - shift)
        flow, heat, drive = problem.water(n, x)
        auto = -problem.kT * problem.rho0 * jax.grad(lambda z: problem.total_energy(n, z))(x)
        dx = 1e-4 * x
        by_difference = -problem.kT * problem.rho0 * (
            problem.total_energy(n, x + dx) - problem.total_energy(n, x - dx)
        ) / (2.0 * dx)
        _, _, radius, _, alpha = problem.vesicle_shape(n, x)
        lumen_pi, bath_pi = permeating_lumen.osmotic_pressures(
            n @ problem.lumen_mask, x, problem.rho0, problem.c_ratio, problem.kT
        )
        sigma = area_elasticity.tension(alpha, problem.modulus, jnp)
        scale = lumen_pi + bath_pi + 2.0 * sigma / radius
        return (j, d_f, forward, reverse, mu, (f_up - f_down) / (2.0 * delta), drive, auto,
                by_difference, scale, heat)  # fmt: skip

    return jax.jit(jax.vmap(one))


EPISODE_RTOL = 1e-9  # the episode check's identities, of their terms' scale (FR-39 Phase B)


def episode_check(problem, rng, states=CHECK_STATES):
    """FR-39 Phase B, landing 2: an episode world's own check at drawn open states (n, x, r) about
    its first founder: each finite place at the founder's count times exp(u), u uniform on
    [−0.2, 0.2], x at a closed strain uniform on [0.002, 0.045], and r log-uniform on [r_min, R/5].
    (1) The radius law is the gradient form, 2π(2η_m + Cη_s·r)·dr/dt = −k_BT ∂F_cont/∂r, by
    differentiation; (2) the three channels' heats are what the pore's flows release of F_cont
    against the baths' reservoir work, friction + convection + diffusion = Σ_s (μ_s − μ_bath,s)·J_s
    + ρ0·Q·∂F_cont/∂x − ∂F_cont/∂r·dr/dt with J_s each lumen place's leak and every gradient by
    differentiation: this ties amendment 2's general convective form, its c_ext − Σ c_out term
    among them, to F_cont; each to EPISODE_RTOL of its terms' scale; (3) each channel's heat ≥ 0,
    to 64 eps of its terms. Raises ConfigError if one fails."""
    world = problem.world
    places = len(world.places)
    finite = np.flatnonzero(problem.finite[:places])
    base = np.zeros(problem.P)
    base[:places] = np.asarray(world.founder, dtype=np.float64)
    if world.population is not None:
        base[:places] += np.asarray(world.population["founders"][0], dtype=np.float64)
    counts, volumes, radii = [], [], []
    for _ in range(states):
        n = base.copy()
        n[finite] = base[finite] * np.exp(rng.uniform(-0.2, 0.2, finite.size))
        alpha = rng.uniform(0.002, 0.045)
        area_ref = problem.q * float(n @ problem.quanta) / 2.0
        radius = math.sqrt(area_ref * (1.0 + alpha) / (4.0 * math.pi))
        counts.append(n)
        volumes.append(problem.rho0 * 4.0 / 3.0 * math.pi * radius**3)
        radii.append(problem.r_min * (radius / 5.0 / problem.r_min) ** rng.uniform(0.0, 1.0))
    out = _episode_program(problem)(jnp.asarray(np.stack(counts)), jnp.asarray(volumes),
                                    jnp.asarray(radii))  # fmt: skip
    friction_gap, released, heats, scale, margins = (np.asarray(a) for a in out)
    worst = {
        "radius_law": float(np.max(friction_gap)),
        "heat_identity": float(np.max(np.abs(heats - released) / scale)),
        "channel_margin": float(np.min(margins)),
        "states": states,
    }
    failed = []
    if worst["radius_law"] > EPISODE_RTOL:
        failed.append(f"the radius law is not the gradient form (largest relative gap "
                      f"{worst['radius_law']:.3g})")  # fmt: skip
    if worst["heat_identity"] > EPISODE_RTOL:
        failed.append(f"the channels' heats are not the flows' release of F_cont (largest "
                      f"relative gap {worst['heat_identity']:.3g})")  # fmt: skip
    if worst["channel_margin"] < -64 * EPS:
        failed.append("a pore channel's heat is negative")
    if failed:
        raise ConfigError(f"{RATE_EQUATIONS}: the episode world's check fails: "
                          f"{'; '.join(failed)}")  # fmt: skip
    return worst


def _episode_program(problem):
    """episode_check's arithmetic at a batch of states (n [S, P], x [S], r [S]), compiled once
    per call (a planted law changes a problem in place, so nothing is cached)."""

    def one(n, x, r):
        rate, q, convective, diffusive, heats, _ = problem.pore_terms(n, x, r)
        leak = convective + diffusive
        mu = problem.potentials(n, x, r)[problem.lumen_places]
        f_x = jax.grad(lambda z: problem.total_energy(n, z, r))(x)
        f_r = jax.grad(lambda z: problem.total_energy(n, x, z))(r)
        drag = 2.0 * math.pi * pore_episode.friction(r, problem.eta_m, problem.drag_c,
                                                     problem.eta_s)  # fmt: skip
        friction_gap = jnp.abs(drag * rate + problem.kT * f_r) / (
            jnp.abs(drag * rate) + jnp.abs(problem.kT * f_r))
        terms = jnp.concatenate(((mu - problem.bath_mu) * leak,
                                 jnp.stack((problem.rho0 * q * f_x, -f_r * rate))))
        released = jnp.sum(terms)
        total = heats[0] + heats[1] + heats[2]
        scale = jnp.sum(jnp.abs(terms)) + jnp.abs(heats[0]) + jnp.abs(heats[1]) + jnp.abs(
            heats[2])
        margins = problem.pore_margins(n, x, r)
        return friction_gap, released, total, scale, jnp.min(margins)

    return jax.jit(jax.vmap(one))


def _e2_program(problem):
    """E2's two directions at a batch of states [S, P] (FR-47), compiled once per call, as the
    check's own program is."""
    return jax.jit(jax.vmap(problem.difference))


def shell_parity(spec, rng):
    """FR-47: a shell world's own parity (item 4) with the exact kernel's forward rates, on its
    exact twin (the same world and experiment as exact events): the shell's extent is dispatched
    by the geometry kind in both, and parity reads it, where the identity check does not (the
    extent cancels between the two directions)."""
    from cells.models.assembly_lineages_v2 import spec as spec_rules

    raw = spec_rules.to_dict(spec)
    x = raw["execution"]
    raw["execution"] = {"backend": x["backend"], "precision": x["precision"], "mode": x["mode"],
                        "stream": x["stream"], "molecule_capacity": 1 << 20}  # fmt: skip
    return parity(raw, rng)


def vesicle_draw(problem, low=1e3, high=1e5):
    """A state draw for a vesicle world's check: every finite place uniform in [low, high], then
    the lumen's solutes scaled so that ln V_osm − ln V_sph is uniform in [−1, 1], so the draws lie
    on both sides of the lumen's kink (the osmotic term's μ is checked on both branches)."""
    places = len(problem.world.places)
    finite = np.flatnonzero(problem.finite[:places])
    lumen_places = np.flatnonzero(problem.lumen_mask[:places] > 0) if problem.osmotic else []

    def draw(rng):
        n = np.zeros(problem.P)
        n[finite] = rng.uniform(low, high, finite.size)
        if len(lumen_places):
            n[lumen_places] *= math.exp(rng.uniform(-1.0, 1.0) - problem.kink(n))
        return n

    return draw


def parity(problem_spec, rng, scales=(1e2, 1e3, 1e4)):
    """Item 4 (§1.4): each law's limit against the exact kernel's forward rates at integer states
    scaled by λ: the largest gap in ln a⁺ falls as 1/λ (fitted order at least 0.9), or is
    rounding at every λ (identical forms). `problem_spec` is an exact spec's definition dict, parsed
    once at the largest state's molecule capacity (the forward rates take their logarithms
    directly, so the capacity selects no value)."""
    from cells.definitions.specs import parse_spec
    from cells.models.assembly_lineages_v2 import balance

    raw = dict(problem_spec)
    raw["execution"] = dict(problem_spec["execution"])
    places = parse_spec(raw).model.world.places
    base = rng.integers(3, 13, len(places))
    states = [(base * scale).astype(np.int64) for scale in scales]
    membrane = max(sum(int(c) for c, p in zip(counts, places, strict=True) if p.phase == "membrane")
                   for counts in states)  # fmt: skip
    raw["execution"]["molecule_capacity"] = int(max(max(c.max() for c in states), membrane)) + 8
    problem = Problem(parse_spec(raw))
    kf = np.asarray(problem.layout.kf)
    active = np.asarray(problem.layout.step_active) & (kf > 0)
    fulls = np.zeros((len(states), problem.P), dtype=np.int64)
    fulls[:, : len(places)] = np.stack(states)
    fulls[:, problem.held] = 0
    limits = jax.jit(jax.vmap(lambda n: problem.log_direction(n, True)))(
        jnp.asarray(fulls.astype(np.float64))
    )
    gaps = []
    for full, log_a in zip(fulls, np.asarray(limits), strict=True):
        exact = balance.host_log_rates(full, problem.layout, problem.structure)[: problem.R]
        limit = np.log(np.where(active, kf, 1.0)) + log_a
        both = active & np.isfinite(exact) & np.isfinite(limit)
        gaps.append(float(np.max(np.abs(exact[both] - limit[both]), initial=0.0)))
    if max(gaps) <= 1e-12:
        return {"gaps": gaps, "order": None, "identical": True}
    order = math.log(gaps[0] / gaps[-1]) / math.log(scales[-1] / scales[0])
    if order < 0.9:
        raise ConfigError(
            f"{RATE_EQUATIONS}: a law's limit does not tend to its exact form (gaps {gaps}, "
            f"order {order:.3g} < 0.9)"
        )
    return {"gaps": gaps, "order": order, "identical": False}


def generic_probes():
    """The exact check's probe worlds (balance.PROBES) that differ in what a limit reads: both
    measures, with regular mixing and catalysis and without. The `last_molecule` token governs only
    an empty membrane, outside every envelope, so one value per measure covers it."""
    from cells.models.assembly_lineages_v2 import balance

    firsts, out = set(), []
    for measure, last, regular, catalysis in balance.PROBES:
        if regular != catalysis:
            continue
        if (measure, regular) in firsts:
            continue
        firsts.add((measure, regular))
        out.append((measure, last, regular, catalysis))
    return tuple(out)


OSMOTIC_PROBES = ("multinomial", "multinomial_less_one")  # with regular mixing and catalysis


@functools.cache
def _generic_verdict():
    """The limit's four items (§1.4) on generic probe worlds, before every run (cached per
    process): items 1-3 at real states and item 4, parity with the exact kernel at λ-scaled
    integer states, on generic_probes() (every order up to three, held species, both measures,
    regular mixing and catalysis) and on balance's osmotic probe in both measures (the geometric
    laws' extents, the lumen's mass action and the osmotic term, its check's states on both sides
    of the kink). Refuses (ConfigError) when an item fails."""
    from cells.definitions.specs import parse_spec
    from cells.models.assembly_lineages_v2 import balance

    rng = np.random.default_rng(CHECK_SEED)
    out = {"identity": 0.0, "potential": 0.0, "dissipation_margin": math.inf, "worlds": 0,
           "parity_orders": [], "parity_identical": 0}  # fmt: skip
    worlds = [(balance.probe_world(rng, measure, last, regular=regular, catalysis=catalysis),
               False) for measure, last, regular, catalysis in generic_probes()]  # fmt: skip
    worlds += [(balance.osmotic_probe_world(rng, measure, "insertion_area", regular=True,
                                            catalysis=True), True)
               for measure in OSMOTIC_PROBES]  # fmt: skip
    for raw, vesicle in worlds:
        problem = Problem(parse_spec(raw))
        draw = vesicle_draw(problem) if vesicle else None
        worst = limit_check(problem, rng, states=4, draw=draw)
        out["identity"] = max(out["identity"], worst["identity"])
        out["potential"] = max(out["potential"], worst["potential"])
        out["dissipation_margin"] = min(out["dissipation_margin"], worst["dissipation_margin"])
        tends = parity(raw, rng)
        if tends["identical"]:
            out["parity_identical"] += 1
        else:
            out["parity_orders"].append(tends["order"])
        out["worlds"] += 1
    return out


def verdict():
    return dict(_generic_verdict())


# ------------------------------------------------------------------ the continuous state


class Shape:
    """The continuous state's layout over a Problem (the note's §1.6): y = [pool (P), slots (K × V),
    supplied (P), Q, W]. A single lineage has no slot block, and its `pool` is the whole world (S1's
    layout); a population's pool holds the pool's places and each slot its vesicle's V places."""

    def __init__(self, problem):
        p, world = problem, problem.world
        self.problem = p
        self.population = world.population is not None
        self.K = world.population["slots"] if self.population else 1
        self.places = np.flatnonzero(p.vesicle) if self.population else np.zeros(0, dtype=int)
        self.V = self.places.size
        P = p.P
        self.blocks = self.K * self.V if self.population else 0
        self.size = 2 * P + self.blocks + 2
        self.supply_at, self.heat_at = P + self.blocks, 2 * P + self.blocks
        pool_place = np.zeros(P, dtype=bool)
        pool_place[: len(world.places)] = [pl.phase == world_rules.POOL for pl in world.places]
        self.pool_place = pool_place if self.population else np.ones(P, dtype=bool)
        lay = p.layout
        vesicle_step = np.zeros(p.R, dtype=bool)
        for r, step in enumerate(world.steps):
            names = [name for name, _ in (*step.reactants, *step.products)]
            vesicle_step[r] = any(world.places[world.place_index(n)].phase != world_rules.POOL
                                  for n in names)  # fmt: skip
        self.vesicle_step = vesicle_step & np.asarray(lay.step_active)
        self.pool_step = ~vesicle_step & np.asarray(lay.step_active)
        self.nu_pool = np.where(self.pool_place[None, :], p.nu_finite, 0.0)
        self.nu_slot = p.nu_finite[:, self.places]
        founders = world.population["founders"] if self.population else ()
        self.safe = np.zeros(P)  # a dead slot's stand-in state (constant: no derivative)
        if founders:
            self.safe[: len(world.places)] = np.asarray(world.founder) + np.asarray(founders[0])
        # FR-39 Phase B: each slot's volume count x = ρ0·V after [Q, W], then the water's two
        # quadratures (∫ρ0·J_w dt and the water channel's heat); a dead slot's stand-in volume is
        # the stand-in state's founder volume. No other world has these entries.
        self.permeating = p.permeating
        if self.permeating:
            self.volume_at = self.size
            self.water_at = self.size + self.K
            self.size += self.K + 2
            self.safe_x = p.founder_volume(self.safe if founders else self._founder_state())
        # FR-39 Phase B, landing 2: each slot's episode block after the water's books (EPISODE
        # names its columns): r/r_min, the pore's radius over the reseal radius (0 while closed;
        # controlled at rtol, so r at rtol·r_min), then the slot's quadratures, cumulative: ρ0·∫Q,
        # ρ0·∫J_w, the heat of the water, the friction, the convection and the diffusion, and each
        # lumen place's leaked count by convection, then by diffusion.
        self.episodes = p.episodes
        if self.episodes:
            self.S = int(p.lumen_places.size)
            self.episode_width = len(EPISODE) + 2 * self.S
            self.episode_at = self.size
            self.size += self.K * self.episode_width
            self.lumen_in_block = (np.searchsorted(self.places, p.lumen_places)
                                   if self.population else None)  # fmt: skip

    def _founder_state(self):
        n = np.zeros(self.problem.P)
        n[: len(self.problem.world.places)] = np.asarray(self.problem.world.founder)
        return n

    def volumes(self, y):
        """[K] each slot's volume count x = ρ0·V (FR-39 Phase B; 0 in an empty slot)."""
        return y[self.volume_at : self.volume_at + self.K]

    def episode_block(self, y):
        """[K, width] each slot's episode block (landing 2; EPISODE names its first columns)."""
        width = self.episode_width
        return y[self.episode_at : self.episode_at + self.K * width].reshape((self.K, width))

    def radii(self, y):
        """[K] each slot's pore radius r (m), 0 while closed (landing 2)."""
        return self.episode_block(y)[:, 0] * self.problem.r_min

    def atol_vector(self, atol, rtol):
        """[size] the step control's absolute tolerances: atol (the counts') on every component
        and, in an episode world, rtol on each slot's r/r_min, so r's is rtol·r_min: A2's scale for
        r (the sheet's amendment 2, §A2.2)."""
        out = np.full(self.size, float(atol))
        if self.episodes:
            out[self.episode_at + np.arange(self.K) * self.episode_width] = rtol
        return out

    def split(self, y):
        """(pool [P], slots [K, V], supplied [P], Q, W)."""
        P, b = self.problem.P, self.blocks
        slots = y[P : P + b].reshape((self.K, self.V)) if self.population else None
        return y[:P], slots, y[P + b : 2 * P + b], y[2 * P + b], y[2 * P + b + 1]

    def full(self, pool, slots, xp=jnp):
        """[K, P]: each slot's whole-world state, its vesicle with the pool."""
        out = xp.zeros((self.K, self.problem.P), dtype=pool.dtype) + pool[None, :]
        if xp is jnp:
            return out.at[:, self.places].add(slots)
        out[:, self.places] += slots
        return out

    def assemblies(self, y, alive):
        """[(slot, whole-world state [P])] of the living assemblies, on the host."""
        y = np.asarray(y)
        pool, slots = self.split(y)[:2]
        if not self.population:
            return [(0, pool)] if alive[0] else []
        full = self.full(pool, slots, np)
        return [(int(k), full[k]) for k in np.flatnonzero(alive)]

    def rhs(self, y, alive, open_=None):
        p = self.problem
        if self.episodes:  # FR-39 Phase B, landing 2: `open_` [K], each slot's pore open
            return self._rhs_episode(y, alive, open_)
        if self.permeating:  # FR-39 Phase B: a static branch; every other world as before
            return self._rhs_permeating(y, alive)
        pool, slots, _, _, _ = self.split(y)
        work = np.asarray(p.layout.step_work)
        if not self.population:
            j, d_f = p.flux(pool)
            dn = jnp.asarray(p.nu_finite).T @ j
            supplied = -(jnp.asarray(p.nu_held).T @ j)
            heat = -jnp.sum(j * d_f)
            return jnp.concatenate((dn, supplied, jnp.stack((heat, jnp.sum(j * work)))))
        full = self.full(pool, slots)
        safe = jnp.where(alive[:, None], full, jnp.asarray(self.safe)[None, :])
        j, d_f = jax.vmap(p.flux)(safe)
        on = alive[:, None] & self.vesicle_step[None, :]
        j, d_f = jnp.where(on, j, 0.0), jnp.where(on, d_f, 0.0)
        pool_only = jnp.where(jnp.asarray(self.pool_place), pool, 0.0)
        j0, d0 = p.flux(pool_only)
        j0, d0 = jnp.where(self.pool_step, j0, 0.0), jnp.where(self.pool_step, d0, 0.0)
        total = j0 + jnp.sum(j, axis=0)
        d_pool = jnp.asarray(self.nu_pool).T @ total
        d_slots = (j @ jnp.asarray(self.nu_slot)).reshape(-1)
        supplied = -(jnp.asarray(p.nu_held).T @ total)
        heat = -(jnp.sum(j0 * d0) + jnp.sum(j * d_f))
        books = jnp.stack((heat, jnp.sum(total * work)))
        return jnp.concatenate((d_pool, d_slots, supplied, books))

    def _rhs_permeating(self, y, alive):
        """FR-39 Phase B's right-hand side: each living vesicle's flux with μ at its own volume,
        dx/dt = ρ0·J_w, Q gaining the water's heat; then ∫ρ0·J_w and the water channel's heat."""
        p = self.problem
        pool, slots, _, _, _ = self.split(y)
        x = self.volumes(y)
        work = np.asarray(p.layout.step_work)
        if not self.population:
            j, d_f = p.flux(pool, x[0])
            flow, water_heat, _ = p.water(pool, x[0])
            dn = jnp.asarray(p.nu_finite).T @ j
            supplied = -(jnp.asarray(p.nu_held).T @ j)
            heat = -jnp.sum(j * d_f) + water_heat
            dx = jnp.stack((p.rho0 * flow,))
            water = jnp.stack((dx[0], water_heat))
            return jnp.concatenate((dn, supplied, jnp.stack((heat, jnp.sum(j * work))), dx, water))
        full = self.full(pool, slots)
        safe = jnp.where(alive[:, None], full, jnp.asarray(self.safe)[None, :])
        safe_x = jnp.where(alive, x, self.safe_x)
        j, d_f = jax.vmap(p.flux)(safe, safe_x)
        on = alive[:, None] & self.vesicle_step[None, :]
        j, d_f = jnp.where(on, j, 0.0), jnp.where(on, d_f, 0.0)
        flow, water_heat, _ = jax.vmap(p.water)(safe, safe_x)
        flow, water_heat = jnp.where(alive, flow, 0.0), jnp.where(alive, water_heat, 0.0)
        pool_only = jnp.where(jnp.asarray(self.pool_place), pool, 0.0)
        j0, d0 = p.flux(pool_only)
        j0, d0 = jnp.where(self.pool_step, j0, 0.0), jnp.where(self.pool_step, d0, 0.0)
        total = j0 + jnp.sum(j, axis=0)
        d_pool = jnp.asarray(self.nu_pool).T @ total
        d_slots = (j @ jnp.asarray(self.nu_slot)).reshape(-1)
        supplied = -(jnp.asarray(p.nu_held).T @ total)
        heat = -(jnp.sum(j0 * d0) + jnp.sum(j * d_f)) + jnp.sum(water_heat)
        books = jnp.stack((heat, jnp.sum(total * work)))
        dx = p.rho0 * flow
        water = jnp.stack((jnp.sum(dx), jnp.sum(water_heat)))
        return jnp.concatenate((d_pool, d_slots, supplied, books, dx, water))

    def _rhs_episode(self, y, alive, open_):
        """FR-39 Phase B, landing 2's right-hand side: the permeating lumen's at each vesicle's
        open geometry (A_proj less πr²), with each open pore (pore_episode.py): dr/dt, the leak of
        volume (dx/dt = ρ0(J_w − Q)) and of each lumen species to its held bath place, with that
        place's reservoir work −μ_bath per molecule taken; the three channels' heats in Q; and
        each slot's episode books. A closed slot's pore is read at r_min and masked to zero."""
        p = self.problem
        pool, slots, _, _, _ = self.split(y)
        x = self.volumes(y)
        on = alive & open_
        r = jnp.where(on, self.radii(y), 0.0)
        probe = jnp.where(on, r, p.r_min)
        work = np.asarray(p.layout.step_work)
        lumen, bath = jnp.asarray(p.lumen_places), jnp.asarray(p.lumen_bath)
        if not self.population:
            j, d_f = p.flux(pool, x[0], r[0])
            flow, water_heat, _ = p.water(pool, x[0], r=r[0])
            rate, q, convective, diffusive, heats, _ = p.pore_terms(pool, x[0], probe[0])
            o = on[0]
            rate, q = jnp.where(o, rate, 0.0), jnp.where(o, q, 0.0)
            convective, diffusive = jnp.where(o, convective, 0.0), jnp.where(o, diffusive, 0.0)
            friction, convection, diffusion = (jnp.where(o, h, 0.0) for h in heats)
            leak = convective + diffusive
            dn = (jnp.asarray(p.nu_finite).T @ j).at[lumen].add(-leak)
            supplied = (-(jnp.asarray(p.nu_held).T @ j)).at[bath].add(-leak)
            heat = -jnp.sum(j * d_f) + water_heat + friction + convection + diffusion
            books = jnp.stack((heat, jnp.sum(j * work) - jnp.sum(jnp.asarray(p.bath_mu) * leak)))
            dx = jnp.stack((p.rho0 * (flow - q),))
            water = jnp.stack((p.rho0 * flow, water_heat))
            episode = jnp.concatenate((jnp.stack((rate / p.r_min, p.rho0 * q, p.rho0 * flow,
                                                  water_heat, friction, convection,
                                                  diffusion)), convective, diffusive))  # fmt: skip
            return jnp.concatenate((dn, supplied, books, dx, water, episode))
        full = self.full(pool, slots)
        safe = jnp.where(alive[:, None], full, jnp.asarray(self.safe)[None, :])
        safe_x = jnp.where(alive, x, self.safe_x)
        j, d_f = jax.vmap(p.flux)(safe, safe_x, r)
        step_on = alive[:, None] & self.vesicle_step[None, :]
        j, d_f = jnp.where(step_on, j, 0.0), jnp.where(step_on, d_f, 0.0)
        flow, water_heat, _ = jax.vmap(lambda n, v, z: p.water(n, v, r=z))(safe, safe_x, r)
        flow, water_heat = jnp.where(alive, flow, 0.0), jnp.where(alive, water_heat, 0.0)
        rate, q, convective, diffusive, heats, _ = jax.vmap(p.pore_terms)(safe, safe_x, probe)
        rate, q = jnp.where(on, rate, 0.0), jnp.where(on, q, 0.0)
        convective = jnp.where(on[:, None], convective, 0.0)
        diffusive = jnp.where(on[:, None], diffusive, 0.0)
        friction, convection, diffusion = (jnp.where(on, h, 0.0) for h in heats)
        leak = convective + diffusive  # [K, S]
        pool_only = jnp.where(jnp.asarray(self.pool_place), pool, 0.0)
        j0, d0 = p.flux(pool_only)
        j0, d0 = jnp.where(self.pool_step, j0, 0.0), jnp.where(self.pool_step, d0, 0.0)
        total = j0 + jnp.sum(j, axis=0)
        d_pool = jnp.asarray(self.nu_pool).T @ total
        d_slots = (j @ jnp.asarray(self.nu_slot)).at[:, jnp.asarray(self.lumen_in_block)].add(-leak)
        supplied = (-(jnp.asarray(p.nu_held).T @ total)).at[bath].add(-jnp.sum(leak, axis=0))
        heat = -(jnp.sum(j0 * d0) + jnp.sum(j * d_f)) + jnp.sum(water_heat) + jnp.sum(
            friction + convection + diffusion)
        books = jnp.stack((heat, jnp.sum(total * work)
                           - jnp.sum(jnp.asarray(p.bath_mu)[None, :] * leak)))  # fmt: skip
        dx = p.rho0 * (flow - q)
        water = jnp.stack((jnp.sum(p.rho0 * flow), jnp.sum(water_heat)))
        episode = jnp.concatenate((jnp.stack((rate / p.r_min, p.rho0 * q, p.rho0 * flow,
                                              water_heat, friction, convection, diffusion),
                                             axis=1), convective, diffusive), axis=1)  # fmt: skip
        return jnp.concatenate((d_pool, d_slots.reshape(-1), supplied, books, dx, water,
                                episode.reshape(-1)))  # fmt: skip

    def initial(self):
        """(y, alive): the founders."""
        p, world = self.problem, self.problem.world
        n = np.zeros(p.P)
        n[: len(world.places)] = np.asarray(world.founder, dtype=np.float64)
        n[p.held] = 0.0
        if not self.population:
            y = np.concatenate((n, np.zeros(p.P), np.zeros(2)))
            if self.permeating:  # FR-39 Phase B: the founder's V₀ = v₀ V_sph(A_ref), as x₀
                self.founder_m3 = [p.founder_volume_m3(n)]  # V₀ itself, A2's scale for V
                y = np.concatenate((y, [p.founder_volume(n)], np.zeros(2)))
            if self.episodes:  # landing 2: every pore closed, every book at 0
                y = np.concatenate((y, np.zeros(self.K * self.episode_width)))
            return y, np.ones(1, dtype=bool)
        founders = world.population["founders"]
        slots = np.zeros((self.K, self.V))
        volumes = np.zeros(self.K)
        self.founder_m3 = []
        for i, vesicle in enumerate(founders):
            full = np.zeros(p.P)
            full[: len(world.places)] = vesicle
            slots[i] = full[self.places]
            if self.permeating:
                volumes[i] = p.founder_volume(n + full)
                self.founder_m3.append(p.founder_volume_m3(n + full))
        alive = np.arange(self.K) < len(founders)
        y = np.concatenate((n, slots.reshape(-1), np.zeros(p.P), np.zeros(2)))
        if self.permeating:
            y = np.concatenate((y, volumes, np.zeros(2)))
        if self.episodes:  # landing 2: every pore closed, every book at 0
            y = np.concatenate((y, np.zeros(self.K * self.episode_width)))
        return y, alive

    def pore_rates(self, y, alive, sigma_hold):
        """[K] each slot's k_v (S3; 0 in an empty slot), traceable: what H's stages carry."""
        p = self.problem
        pool, slots = self.split(y)[:2]
        if self.permeating:  # FR-39 Phase B: the elastic σ at each slot's own volume
            x = self.volumes(y)
            if not self.population:
                return jnp.where(alive, p.pore_rate(pool[None, :], sigma_hold, x=x), 0.0)
            full = jnp.where(alive[:, None], self.full(pool, slots),
                             jnp.asarray(self.safe)[None, :])  # fmt: skip
            safe_x = jnp.where(alive, x, self.safe_x)
            return jnp.where(alive, p.pore_rate(full, sigma_hold, x=safe_x), 0.0)
        if not self.population:
            return jnp.where(alive, p.pore_rate(pool[None, :], sigma_hold), 0.0)
        full = jnp.where(alive[:, None], self.full(pool, slots), jnp.asarray(self.safe)[None, :])
        return jnp.where(alive, p.pore_rate(full, sigma_hold), 0.0)

    def weight(self, heat=True):
        """The step control's weights: the finite counts, Q and W; not the supplies. `heat`
        False leaves Q out (FR-47: a step from an E2 zero books its heat by closure)."""
        p = self.problem
        pool = (p.finite & self.pool_place).astype(np.float64)
        out = np.concatenate((pool, np.ones(self.blocks), np.zeros(p.P),
                              np.asarray([1.0 if heat else 0.0, 1.0])))  # fmt: skip
        if self.permeating:  # FR-39 Phase B: each volume controlled, the two water books not
            out = np.concatenate((out, np.ones(self.K), np.zeros(2)))
        if self.episodes:  # landing 2: each slot's radius controlled, its episode books not
            row = np.zeros(self.episode_width)
            row[0] = 1.0
            out = np.concatenate((out, np.tile(row, self.K)))
        return out

    def e2_counts(self, y, alive):
        """FR-47: the E2 places' counts of the pool and of each living slot, on the host."""
        p = self.problem
        pool, slots = self.split(np.asarray(y, dtype=np.float64))[:2]
        if not self.population:
            return pool[p.e2] if alive[0] else pool[:0]
        living = slots[np.asarray(alive, dtype=bool)][:, p.e2[self.places]]
        return np.concatenate((pool[p.e2 & self.pool_place], living.ravel()))

    def free_energy(self, y, alive, f, mechanics=None):
        """F_cont of a world state, with the closure cost per living vesicle (host floats); `f` is
        the compiled Problem.free_energy, and `mechanics` the compiled Problem.mechanics_energy of
        a permeating world (FR-39 Phase B), each living vesicle's at its own volume."""
        p = self.problem
        if self.permeating:
            return self._free_energy_permeating(y, alive, f, mechanics)
        if not self.population:
            pool = np.asarray(self.split(y)[0])
            return float(f(pool)) + (p.closure if p.bilayer and alive[0] else 0.0)
        pool, slots = (np.asarray(a) for a in self.split(y)[:2])
        pool_only = np.where(self.pool_place, pool, 0.0)
        base = float(f(pool_only))
        full = self.full(pool, slots, np)
        parts = [base] + [float(f(full[k])) - base + p.closure for k in np.flatnonzero(alive)]
        return math.fsum(parts)

    def _free_energy_permeating(self, y, alive, f, mechanics):
        p = self.problem
        y = np.asarray(y)
        x = self.volumes(y)
        pool, slots = self.split(y)[:2]
        # landing 2: each slot's pore radius (0 while closed) reaches its mechanics, edge included
        r = self.radii(y) if self.episodes else None

        def mech(n, k):
            return mechanics(n, x[k]) if r is None else mechanics(n, x[k], r[k])

        if not self.population:
            if not alive[0]:
                return float(f(pool))
            return math.fsum((float(f(pool)), float(mech(pool, 0)), p.closure))
        pool_only = np.where(self.pool_place, pool, 0.0)
        base = float(f(pool_only))
        full = self.full(pool, slots, np)
        parts = [base]
        for k in np.flatnonzero(alive):
            parts += [float(f(full[k])) - base, float(mech(full[k], k)), p.closure]
        return math.fsum(parts)


# ------------------------------------------------------------------ crossings


@dataclass(frozen=True)
class Crossing:
    """A located root of a guard (§3.2): its name, the slot, θ in the step and the time."""

    guard: str
    slot: int
    theta: float
    time: float


# FR-39 Phase B, landing 2: the first columns of each slot's episode block (Shape), then each lumen
# place's leaked count by convection and by diffusion
EPISODE = ("radius", "pore_out", "water_in", "water_heat", "friction_heat", "convection_heat",
           "diffusion_heat")  # fmt: skip

GUARDS = {  # name: (direction, the handler's kind)
    "envelope": ("down", "stop"),
    "floor": ("down", "stop"),
    "lysis": ("up", "lysis"),
    "kink": ("either", "restart"),
    "pore": ("up", "rupture"),  # S3: H_v − E_v, the opening (then the rupture)
    # FR-39 Phase B (permeating worlds only): the laws' domains, α − α_max and Σ c_in over 0.25 M
    # less 1; each stops the run outside_domain. (Under the permeating lumen `kink` is α itself.)
    "strain": ("up", "domain"),
    "dilute": ("up", "domain"),
    # FR-39 Phase B, landing 2 (episode worlds only): a closed vesicle's clock H − E_k opens its
    # pore (in place of the rupture); an open pore's r/r_min − 1 reseals once armed, r/r_0 − 1
    # before arming stops the run, r/(R/2) − 1 bursts it, Re/Re_max − 1 stops the run; and the
    # extrema, located on the dense output without a restart: the radius's maximum (σr/Γ − 1, the
    # sign of dr/dt), the largest Re and the largest r/R (their time derivatives, `slopes`).
    "opening": ("up", "opening"),
    "reseal": ("down", "reseal"),
    "turnback": ("down", "domain"),
    "terminal": ("up", "burst"),
    "reynolds": ("up", "domain"),
    "peak": ("down", "extremum"),
    "peak_reynolds": ("down", "extremum"),
    "peak_aspect": ("down", "extremum"),
}
EVENTS = ("lysis", "rupture")  # the handlers that are events (FR-20's rule refuses their ties)
EPISODE_EVENTS = ("opening", "reseal", "burst")  # landing 2's, tie-refused with EVENTS
EXTREMA = {"peak": None, "peak_reynolds": 0, "peak_aspect": 1}  # the slopes' column, if any
EXTREMUM_RECORDS = {"peak": ("peak_radius_m", "peak_time_s"),  # an episode's record: (value, time)
                    "peak_reynolds": ("largest_reynolds", "largest_reynolds_time_s"),
                    "peak_aspect": ("largest_r_over_R", "largest_r_over_R_time_s")}  # fmt: skip
THETAS = np.linspace(0.0, 1.0, 10)  # a step's ends and 8 interior points
RESTEPS = 4


def _crosses(direction, a, b):
    if direction == "down":
        return a >= 0 > b
    if direction == "up":
        return a <= 0 < b
    return (a > 0) != (b > 0)


def _dense_clock(start, carried, thetas):
    """[T, K] the carried clock's dense output (rosenbrock_dense.dense_carried), on the host."""
    theta = np.asarray(thetas, dtype=np.float64)[:, None]
    end = start + carried["increment"]
    return (1.0 - theta) * start + theta * (end + (1.0 - theta) * (carried["k1"]
                                                                   + theta * carried["k2"]))


def _locate(guard_at, theta_low, theta_high, g_low, g_high, tolerance=1e-13):
    """The Illinois method on θ in [theta_low, theta_high], where g_low and g_high have opposite
    sides: the root of a guard on the dense output (§3.2). Returns the θ on g_high's side."""
    side = 0
    for _ in range(200):
        theta = (theta_low * g_high - theta_high * g_low) / (g_high - g_low)
        g = guard_at(theta)
        if (g > 0) == (g_low > 0) and g != 0:
            theta_low, g_low = theta, g
            if side == -1:
                g_high /= 2.0
            side = -1
        else:
            theta_high, g_high = theta, g
            if side == 1:
                g_low /= 2.0
            side = 1
        if theta_high - theta_low <= tolerance:
            break
    return theta_high


# ------------------------------------------------------------------ the run


@dataclass
class RateEquationsRun:
    spec: object
    status: str
    rows: dict
    statistics: dict
    ledger: dict
    moieties: dict
    dissipation: dict
    check: dict
    events: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    volume: dict | None = None  # FR-39 Phase B: the volume book of a permeating world

    def check_books(self):
        """Raise if the books, the moieties or a permeating world's volume book did not close (a
        fault, never repaired)."""
        if not self.ledger["closes"]:
            raise ConfigError(f"{RATE_EQUATIONS}: the ledger did not close: {self.ledger}")
        if not self.moieties["closes"]:
            raise ConfigError(f"{RATE_EQUATIONS}: a moiety did not close: {self.moieties}")
        if self.volume is not None and not self.volume["closes"]:
            raise ConfigError(f"{RATE_EQUATIONS}: the volume book did not close: {self.volume}")


_PROGRAMS = {}


def _program(spec):
    """The compiled pieces of one world at one execution's capacities and tolerances, kept by
    them (as the exact kernel keeps a program per structure; the experiment and the stream are the
    run's, read on the host), with the world's own limit check."""
    from cells.models.assembly_lineages_v2 import spec as spec_rules

    x = spec.execution
    world = spec.model.world
    e2 = tuple(e2_places(world, spec.experiment, x.min_count))  # FR-47: the mask, in the key
    key = (spec_rules.world_id(world), x.place_capacity, x.step_capacity, x.rtol,
           x.atol_count, e2)  # fmt: skip
    if key not in _PROGRAMS:
        problem = Problem(spec)
        shape = Shape(problem)
        x = spec.execution
        weight = jnp.asarray(shape.weight())
        rtol, atol = x.rtol, x.atol_count

        def one_step(y, h, alive):
            def f(z):
                return shape.rhs(z, alive)

            return rd.step(f, jax.jacfwd(f), y, h)

        if shape.episodes:  # FR-39 Phase B, landing 2: each slot's pore open or closed, a flag

            def one_step(y, h, alive, open_):  # noqa: F811
                def f(z):
                    return shape.rhs(z, alive, open_)

                return rd.step(f, jax.jacfwd(f), y, h)

            atol = jnp.asarray(shape.atol_vector(atol, rtol))  # r/r_min's at rtol

        def dissipation(y, alive):
            if shape.permeating:  # FR-39 Phase B: every channel's margin, the water's among them
                return min_margin_permeating(y, alive)
            pool, slots = shape.split(y)[:2]
            if not shape.population:
                j, d_f = problem.flux(pool)
                on = jnp.ones_like(j, dtype=bool)
            else:
                full = jnp.where(alive[:, None], shape.full(pool, slots),
                                 jnp.asarray(shape.safe)[None, :])  # fmt: skip
                j, d_f = jax.vmap(problem.flux)(full)
                on = alive[:, None] & shape.vesicle_step[None, :]
            product = jnp.where(on, -(j * d_f), 0.0)
            margin = product / (jnp.abs(product) + 1e-300)
            if problem.e2_step.any():  # FR-47: E2's steps, as the difference form needs
                if shape.population:
                    margin = jax.vmap(problem.e2_margin)(full, j, margin)
                else:
                    margin = problem.e2_margin(pool, j, margin)
            return jnp.min(jnp.where(on, margin, 1.0))

        def min_margin_permeating(y, alive):
            pool, slots = shape.split(y)[:2]
            x = shape.volumes(y)
            if not shape.population:
                j, d_f = problem.flux(pool, x[0])
                water = problem.water(pool, x[0])[1][None]
                on, living = jnp.ones_like(j, dtype=bool), jnp.ones(1, dtype=bool)
            else:
                full = jnp.where(alive[:, None], shape.full(pool, slots),
                                 jnp.asarray(shape.safe)[None, :])  # fmt: skip
                safe_x = jnp.where(alive, x, shape.safe_x)
                j, d_f = jax.vmap(problem.flux)(full, safe_x)
                water = jax.vmap(problem.water)(full, safe_x)[1]
                on, living = alive[:, None] & shape.vesicle_step[None, :], alive
            product = jnp.where(on, -(j * d_f), 0.0)
            margin = jnp.min(jnp.where(on, product / (jnp.abs(product) + 1e-300), 1.0))
            water_margin = jnp.min(jnp.where(living, water / (jnp.abs(water) + 1e-300), 1.0))
            return jnp.minimum(margin, water_margin)

        def dissipation_episode(y, alive, open_):
            """Landing 2: the permeating world's margins at each open vesicle's geometry, and each
            open pore's three channels'."""
            pool, slots = shape.split(y)[:2]
            x = shape.volumes(y)
            on = alive & open_
            r = jnp.where(on, shape.radii(y), 0.0)
            probe = jnp.where(on, r, problem.r_min)
            if not shape.population:
                full, safe_x, living = pool[None, :], x, jnp.ones(1, dtype=bool)
                step_on = jnp.ones((1, problem.R), dtype=bool)
            else:
                full = jnp.where(alive[:, None], shape.full(pool, slots),
                                 jnp.asarray(shape.safe)[None, :])  # fmt: skip
                safe_x = jnp.where(alive, x, shape.safe_x)
                step_on, living = alive[:, None] & shape.vesicle_step[None, :], alive
            j, d_f = jax.vmap(problem.flux)(full, safe_x, r)
            product = jnp.where(step_on, -(j * d_f), 0.0)
            margin = jnp.min(jnp.where(step_on, product / (jnp.abs(product) + 1e-300), 1.0))
            water = jax.vmap(lambda n, v, z: problem.water(n, v, r=z)[1])(full, safe_x, r)
            water_margin = jnp.min(jnp.where(living, water / (jnp.abs(water) + 1e-300), 1.0))
            pore = jnp.min(jax.vmap(problem.pore_margins)(full, safe_x, probe), axis=1)
            pore_margin = jnp.min(jnp.where(on, pore, 1.0))
            return jnp.minimum(jnp.minimum(margin, water_margin), pore_margin)

        if problem.permeating:  # FR-39 Phase B: the world's own check reads its mechanics
            own = mechanics_check(problem, np.random.default_rng(CHECK_SEED))
            if problem.episodes:  # landing 2: and its pore's episode
                own = {**own, "episode": episode_check(problem, np.random.default_rng(CHECK_SEED))}
        else:
            draw = vesicle_draw(problem) if problem.bilayer else None
            own = limit_check(problem, np.random.default_rng(CHECK_SEED), draw=draw)
        if problem.shell:  # FR-47: the shell's extent against the exact kernel's, in shells only
            own = {**own, "parity": shell_parity(spec, np.random.default_rng(CHECK_SEED))}
        carry = None
        if problem.pores:

            def carry(y, h, stages, alive, sigma_hold):
                def rate(z):
                    return shape.pore_rates(z, alive, sigma_hold)

                return rd.quadrature(rate, jax.jacrev(rate), y, h, stages)

            carry = jax.jit(carry)
            own = {**own, "pore": _pore_check(spec, problem)}
        _PROGRAMS[key] = {
            "problem": problem,
            "shape": shape,
            "step": jax.jit(one_step),
            "norm": jax.jit(lambda err, y0, y1: rd.error_norm(err, y0, y1, rtol, atol, weight)),
            "dense": jax.jit(jax.vmap(rd.dense, in_axes=(None, None, 0))),
            "free_energy": jax.jit(problem.free_energy),
            "dissipation": jax.jit(dissipation_episode if shape.episodes else dissipation),
            "carry": carry,
            "check": own,
        }
        if problem.permeating:  # FR-39 Phase B: each vesicle's mechanics, for the books
            _PROGRAMS[key]["mechanics_energy"] = jax.jit(problem.mechanics_energy)
        if problem.episodes:  # landing 2: with its pore's radius (0 closed), and the extrema

            def slopes(y, alive, open_):
                """[K, 2] each slot's dRe/dt and d(r/R)/dt along the flow, by a forward
                derivative of Re and r/R in the direction of the right-hand side."""

                def views(z):
                    pool, slots = shape.split(z)[:2]
                    x = shape.volumes(z)
                    r = jnp.where(open_, shape.radii(z), problem.r_min)
                    if shape.population:
                        full = jnp.where(alive[:, None], shape.full(pool, slots),
                                         jnp.asarray(shape.safe)[None, :])  # fmt: skip
                        x = jnp.where(alive, x, shape.safe_x)
                    else:
                        full = pool[None, :]
                    radius = jax.vmap(lambda n, v: problem.vesicle_shape(n, v)[2])(full, x)
                    re = jax.vmap(problem.pore_terms)(full, x, r)[5]
                    return jnp.stack((re, r / radius), axis=1)

                return jax.jvp(views, (y,), (shape.rhs(y, alive, open_),))[1]

            _PROGRAMS[key]["mechanics_energy"] = jax.jit(
                lambda n, x, r: problem.mechanics_energy(n, x, r=r))
            _PROGRAMS[key]["slopes"] = jax.jit(jax.vmap(slopes, in_axes=(0, None, None)))
        if problem.e2.any():  # FR-47: a step from an E2 zero keeps its heat out of the control
            opened = jnp.asarray(shape.weight(heat=False))
            _PROGRAMS[key]["norm_open"] = jax.jit(
                lambda err, y0, y1: rd.error_norm(err, y0, y1, rtol, atol, opened)
            )
    return _PROGRAMS[key]


LOG_TINY = math.log(np.finfo(np.float64).tiny)  # ln of float64's smallest normal number


def _pore_check(spec, problem):
    """The pore law's traced rate against its host form (pore_nucleation.log_rate) at each
    founder's area and tension (the hold's; with σ from F the lumen's where tense, σ_max/2 and
    σ_max): equal to 1e-12 in ln k_v, or the world is refused."""
    world = spec.model.world
    log_nu, gamma, e_a, _ = problem.pore_parameters
    founders = [np.asarray(world.founder, dtype=np.float64)]
    if world.population is not None:
        founders = [founders[0] + np.asarray(v, dtype=np.float64)
                    for v in world.population["founders"]]  # fmt: skip
    sigmas = [h.sigma for h in spec.experiment.tension_holds]
    worst, points = 0.0, 0
    for counts in founders:
        n = np.zeros(problem.P)
        n[: len(world.places)] = counts
        if problem.permeating:  # FR-39 Phase B: the elastic σ at the founder's V₀
            founder = float(problem.elastic_tension(n, problem.founder_volume(n), np))
        else:
            founder = float(problem.tension(n)) if not sigmas else None
        tensions = sigmas or [founder, problem.sigma_max / 2, problem.sigma_max]
        for sigma in tensions:
            if not sigma > 0:
                continue
            area = problem.q * float(n @ problem.quanta) / 2.0
            host = pore_nucleation.log_rate(area, sigma, problem.temperature, log_nu, gamma, e_a)
            rate = pore_nucleation.rate_at(jnp.asarray(area), jnp.asarray(sigma),
                                           problem.temperature, log_nu, gamma, e_a,
                                           jnp)  # fmt: skip
            if problem.permeating and host < LOG_TINY:  # FR-39 Phase B: a founder at α ≈ 0,
                # whose rounding-level σ gives a rate below float64's range: it underflows to 0
                worst = worst if float(rate) == 0.0 else math.inf
                points += 1
                continue
            traced = float(np.log(rate))
            worst, points = max(worst, abs(traced - host) / max(1.0, abs(host))), points + 1
    if worst > 1e-12:
        raise ConfigError(f"{RATE_EQUATIONS}: the pore law's traced rate is not its host form "
                          f"(largest relative gap {worst:.3g} in ln k_v)")  # fmt: skip
    return {"largest_relative_gap": worst, "points": points}


class _Run:
    """One run's host loop (§3): stops, crossings, the operators and the books."""

    def __init__(self, spec):
        self.spec, self.x, self.e = spec, spec.execution, spec.experiment
        prog = _program(spec)
        self.prog, self.p, self.shape = prog, prog["problem"], prog["shape"]
        self.world = spec.model.world
        x = self.x
        self.base_key = streams.base_key_data(x.seed, x.environment, x.lineage, x.branch)
        self.y, self.alive = self.shape.initial()
        self.y = jnp.asarray(self.y)
        self.t, self.status, self.stop_reason = 0.0, None, None
        self.accepted = self.rejected = self.restarts = self.located = 0
        self.dissipation = math.inf
        self.horizon = float(self.e.time_horizon_s)
        # The host's bookings (k_BT): event heat, reservoir work at events, shear and transfer
        # work by schedule, and the sinks.
        self.booked = {"heat": 0.0, "reservoir": 0.0, "shear": {}, "transfer": {}, "sink": 0.0}
        self.moiety_out = np.zeros(len(self.p.moiety_names))  # what left with the sinks, net
        self.events, self.rows = [], []
        self.keys = np.where(self.alive, np.arange(self.shape.K, dtype=np.int64) << 32, -1)
        self.next_key = 1  # a single lineage's next carrier key (kernel.initial's)
        self.count = {i: 0 for i in range(int(self.alive.sum()))}  # sub-lineages' last counts
        self.lineage = np.where(self.alive, np.arange(self.shape.K), -1)
        self.next_sub = int(self.alive.sum())
        self.generation = np.zeros(self.shape.K, dtype=np.int64)
        self.transfer_counter = {}
        self.h = None
        self.just = set()  # guards crossed at the current time (no immediate re-crossing)
        self.tied = []  # crossings at the located one's instant
        # S3: each slot's pore clock (H, its threshold E; inf in an empty slot), the holds' work by
        # index, the tension of the segment in progress, and the clock's largest error estimate.
        self.holds = tuple(self.e.tension_holds)
        self.booked["hold"] = {h.index: 0.0 for h in self.holds}
        self.H = np.zeros(self.shape.K)
        self.E = np.full(self.shape.K, np.inf)
        self.draws = []  # (key, counter, u, E, time drawn)
        self.sigma_hold = 0.0
        self.clock_error = 0.0
        self.clock_fraction = 0.0  # the largest |U^H| / (H_ERROR + H_RELATIVE |dH|), D309
        self.carried = None  # the accepted step's carried clock (a crossing's dense H)
        # FR-39 Phase B: the volume (count x = ρ0·V) released with lysed or removed vesicles.
        self.volume_out = 0.0
        # FR-47's E2: whether the world has E2 places, its steps from a zero (heat by closure)
        # and its step results rejected below zero.
        self.e2 = bool(self.p.e2.any())
        self.zero_starts = self.below_rejected = 0
        # FR-39 Phase B, landing 2: each slot's pore (open, armed for its reseal, its start radius
        # r_0) and counter c; the episodes' records in order, each slot's open one (or −1) with
        # its episode books at the opening; the step control's absolute tolerances.
        K = self.shape.K
        self.open = np.zeros(K, dtype=bool)
        self.armed = np.zeros(K, dtype=bool)
        self.r_start = np.zeros(K)
        self.counter = np.zeros(K, dtype=np.int64)
        self.episodes, self.episode_of, self.episode_books = [], np.full(K, -1), {}
        self.atol = (self.shape.atol_vector(x.atol_count, x.rtol) if self.p.episodes
                     else x.atol_count)  # fmt: skip
        self.arming = {}  # landing 2: θ of each unarmed pore's first sample above r_min, a step's
        self.last_extremum, self._ended = {}, {}  # each extremum's last time; each slot's ended
        self._flags = None  # flags()'s device copy, by the open pores' bytes
        self.samples = None  # the accepted step's guard samples (states, clocks, values)
        if self.p.pores:
            for slot in np.flatnonzero(self.alive):
                self.draw_threshold(int(slot))

    def draw_threshold(self, slot, counter=0):
        """A vesicle's pore threshold E = −ln u (domain 7, its key, the counter) when the run first
        holds it (a founder at the start, a daughter at its birth: counter 0) or, in an episode
        world, at each reseal (counter c + 1), with H = 0 then (§3.5; the sheet's §5.3)."""
        key = int(self.keys[slot])
        u, energy = pore_clock.threshold(self.base_key, key, counter)
        self.H[slot], self.E[slot] = 0.0, energy
        self.counter[slot] = counter
        self.draws.append((key, counter, u, energy, self.t))

    def flags(self):
        """The compiled step's traced flags beyond `alive`: an episode world's open pores (kept on
        the device until they change)."""
        if not self.p.episodes:
            return ()
        key = self.open.tobytes()
        if self._flags is None or self._flags[0] != key:
            self._flags = (key, (jnp.asarray(self.open),))
        return self._flags[1]

    def running(self):
        """[K] the slots whose clock runs: living, and in an episode world closed (H is frozen at
        E_k while a pore is open; amendment 3)."""
        return self.alive & ~self.open

    def drop_clock(self, slot):
        self.H[slot], self.E[slot] = 0.0, np.inf

    # -- rows and books
    def row(self, kind, *, time=None, y=None, clock=None, counts=None):
        extra = {"H": (self.H if clock is None else clock).copy(),
                 "hold": [self.booked["hold"][h.index] for h in self.holds],
                 "volume_out": self.volume_out}  # fmt: skip
        if self.p.episodes:  # landing 2: each slot's counter and whether its pore is open, and the
            # steps and located crossings the row's state and time carry (amendment 5, §A5.6's n
            # and n_x): the run's so far, or a peak row's own `counts`
            steps, crossings = (self.accepted, self.located) if counts is None else counts
            extra |= {"counter": self.counter.copy(), "open": self.open.copy(),
                      "accepted": steps, "crossings": crossings}  # fmt: skip
        self.rows.append((kind, self.t if time is None else time,
                          np.asarray(self.y if y is None else y, dtype=np.float64).copy(),
                          self.alive.copy(), self.keys.copy(), self._booked_total(),
                          self.moiety_out.copy(), extra))  # fmt: skip

    def _booked_total(self):
        """(event heat, reservoir work at events, shear, transfer, sink, the holds' work)."""
        b = self.booked
        return (b["heat"], b["reservoir"], math.fsum(b["shear"].values()),
                math.fsum(b["transfer"].values()), b["sink"],
                math.fsum(b["hold"].values()))  # fmt: skip

    def world_f(self, y=None, alive=None):
        y = self.y if y is None else y
        alive = self.alive if alive is None else alive
        return self.shape.free_energy(np.asarray(y), alive, self.prog["free_energy"],
                                      self.prog.get("mechanics_energy"))  # fmt: skip

    def vesicle_f(self, pool, vesicle, x=None):
        """F_v: a vesicle's own F_cont with the pool, less the pool's alone, plus its closure cost
        (whole-world vectors; the pool's places of `vesicle` are ignored); with a permeating
        vesicle's volume count `x` (FR-39 Phase B), its mechanics at that volume too."""
        f = self.prog["free_energy"]
        pool_only = np.where(self.p.vesicle, 0.0, pool)
        with_vesicle = pool_only + np.where(self.p.vesicle, vesicle, 0.0)
        if x is not None:  # (a closed vesicle: an episode world's mechanics read r = 0)
            closed = (0.0,) if self.p.episodes else ()
            mechanics = float(self.prog["mechanics_energy"](with_vesicle, x, *closed))
            return math.fsum((float(f(with_vesicle)), -float(f(pool_only)), mechanics,
                              self.p.closure))  # fmt: skip
        return float(f(with_vesicle)) - float(f(pool_only)) + self.p.closure

    def slot_volume(self, slot, y=None):
        """FR-39 Phase B: a slot's volume count x = ρ0·V, on the host."""
        y = np.asarray(self.y if y is None else y)
        return float(y[self.shape.volume_at + slot])

    def slot_tension(self, slot, n):
        """FR-39 Phase B: a living slot's elastic σ (N/m) at its counts n and own volume (and, in
        an episode world, its pore's radius, 0 closed)."""
        return float(self.p.elastic_tension(np.asarray(n, dtype=np.float64),
                                            self.slot_volume(slot), np,
                                            self.slot_radius(slot)))  # fmt: skip

    def slot_radius(self, slot, y=None):
        """Landing 2: a slot's pore radius r (m), 0 closed; None outside an episode world."""
        if not self.p.episodes:
            return None
        return float(self.shape.radii(np.asarray(self.y if y is None else y))[slot])

    # -- guards
    def guards(self, states, clocks=None, envelope_only=False):
        """{name: [T, C] values} of every guard at whole-world states [T, ...] of y; `clocks` [T, K]
        holds the pore clocks H at the same points (S3); `envelope_only`, the envelope's alone."""
        T = states.shape[0]
        shape, p = self.shape, self.p
        out = {}
        pools, slots = [], []
        for y in states:
            pool, s = shape.split(y)[:2]
            pools.append(pool)
            slots.append(s)
        pools = np.stack(pools)
        living = np.flatnonzero(self.alive)
        if shape.population:
            full = np.stack([shape.full(pool, s, np) for pool, s in zip(pools, slots,
                                                                         strict=True)])  # fmt: skip
            full = full[:, living]  # [T, L, P]
        else:
            full = pools[:, None, :] if self.alive[0] else np.zeros((T, 0, p.P))
        margin = full - self.x.min_count
        env = np.where(p.enveloped[None, None, :], margin, np.inf)
        if shape.population:
            pool_env = np.where((p.enveloped & shape.pool_place)[None, :],
                                pools - self.x.min_count, np.inf)  # fmt: skip
            env = np.where(shape.pool_place[None, None, :], np.inf, env)
            columns = [pool_env.min(axis=1)] + [env[:, i].min(axis=1) for i in range(len(living))]
            out["envelope"] = (np.stack(columns, axis=1), [-1, *living.tolist()])
        else:
            out["envelope"] = (env.min(axis=2) if full.shape[1] else np.full((T, 0), np.inf),
                               [0] if full.shape[1] else [])  # fmt: skip
        if envelope_only:
            return out
        if p.bilayer and full.shape[1]:
            slots_of = living.tolist() if shape.population else [0]
            out["floor"] = (full @ p.quanta - p.floor, slots_of)
            if p.osmotic:
                out["lysis"] = (p.tension(full) - p.sigma_max, slots_of)
                out["kink"] = (p.kink(full), slots_of)
            if p.permeating:  # FR-39 Phase B: at each living slot's own volume
                xs = np.stack([shape.volumes(y) for y in states])[:, slots_of]  # [T, L]
                # landing 2: and its own pore's radius (0 closed), A_proj less πr²
                rs = (np.stack([shape.radii(y) for y in states])[:, slots_of] if p.episodes
                      else None)  # fmt: skip
                _, _, radius, _, alpha = p.vesicle_shape(full, xs, np, rs)
                sigma = area_elasticity.tension(alpha, p.modulus, np)
                out["lysis"] = (sigma - p.sigma_max, slots_of)
                out["kink"] = (alpha, slots_of)
                out["strain"] = (alpha - area_elasticity.ALPHA_MAX, slots_of)
                bound = permeating_lumen.DILUTE_BOUND_M
                out["dilute"] = (p.lumen_concentration_M(full, xs) / bound - 1.0, slots_of)
                if p.episodes:
                    out |= self._episode_guards(full, xs, rs, radius, sigma, slots_of)
            if clocks is not None:
                gap = clocks[:, slots_of] - self.E[slots_of][None, :]
                if p.episodes:  # landing 2: a closed vesicle's clock opens its pore
                    out["opening"] = (np.where(self.open[slots_of][None, :], -1.0, gap), slots_of)
                else:
                    out["pore"] = (gap, slots_of)
        return out

    def _episode_guards(self, full, xs, rs, radius, sigma, slots_of):
        """Landing 2's guards of the open pores at [T, L] states (each closed slot's held where it
        cannot cross): the reseal once armed, the turn-back before, the burst, the Reynolds bound
        and the radius's maximum (EXTREMA's other two read `slopes`, in extrema())."""
        p = self.p
        opened = self.open[slots_of][None, :]
        unarmed = opened & ~self.armed[slots_of][None, :]
        probe = np.where(opened, rs, p.r_min)
        re = p.pore_terms(full, xs, probe, np)[5]
        start = np.where(self.r_start[slots_of] > 0, self.r_start[slots_of], 1.0)[None, :]
        return {
            "reseal": (np.where(opened, rs / p.r_min - 1.0, 1.0), slots_of),
            "turnback": (np.where(unarmed, rs / start - 1.0, 1.0), slots_of),
            "terminal": (np.where(opened, rs / (pore_episode.TERMINAL_FRACTION * radius) - 1.0,
                                  -1.0), slots_of),  # fmt: skip
            "reynolds": (np.where(opened, re / p.re_max - 1.0, -1.0), slots_of),
            "peak": (np.where(opened, sigma * probe / p.gamma - 1.0, 1.0), slots_of),
        }

    def tolerance(self, name, slot=0):
        """A guard's tolerance at the re-stepped state (§3.2 step 4): ten times the step control's
        own tolerance on the guard's scale (counts for the envelope and the floor, σ_max for
        lysis, 1 for the kink's logarithm; for the pore clock its threshold E, with the clock's
        own bound H_ERROR as its absolute part)."""
        p, x = self.p, self.x
        if name in ("pore", "opening"):
            return 10.0 * (H_ERROR + x.rtol * max(1.0, float(self.E[slot])))
        scale = {"envelope": x.min_count, "floor": getattr(p, "floor", 1.0),
                 "lysis": getattr(p, "sigma_max", 1.0), "kink": 1.0,
                 "strain": area_elasticity.ALPHA_MAX, "dilute": 1.0, "reseal": 1.0,
                 "turnback": 1.0, "terminal": 1.0, "reynolds": 1.0}[name]  # fmt: skip
        absolute = x.atol_count if name in ("envelope", "floor") else 0.0
        return 10.0 * (absolute + x.rtol * scale)

    def carry(self, y, hh, result):
        """The pore clocks' step over the step from y (its stages), as host arrays, or None."""
        if self.prog["carry"] is None:
            return None
        c = self.prog["carry"](y, hh, result.stages, jnp.asarray(self.alive), self.sigma_hold)
        return {name: np.asarray(getattr(c, name), dtype=np.float64)
                for name in ("increment", "error", "k1", "k2")}  # fmt: skip

    def advance_clock(self, carried):
        """H += the accepted step's increment; its error estimate monitored per vesicle (§3.5,
        D309): a run where |U^H_v| passes H_ERROR + H_RELATIVE |dH_v|, dH_v the step's own
        increment of that vesicle's clock, is refused, never silently inaccurate."""
        if carried is None:
            return
        running = self.running()  # landing 2: an open pore's H is frozen, its estimate unread
        error = np.abs(np.where(running, carried["error"], 0.0))
        increment = np.abs(np.where(running, carried["increment"], 0.0))
        bound = H_ERROR + H_RELATIVE * increment
        self.clock_error = max(self.clock_error, float(np.max(error, initial=0.0)))
        self.clock_fraction = max(self.clock_fraction, float(np.max(error / bound, initial=0.0)))
        if np.any(error > bound):
            slot = int(np.argmax(error - bound))
            raise ConfigError(
                f"{RATE_EQUATIONS}: the pore clock's error estimate, {error[slot]:.3g}, passes "
                f"its bound {H_ERROR:g} + {H_RELATIVE:g} |dH| = {bound[slot]:.3g} (dH = "
                f"{increment[slot]:.3g}, slot {slot}; D309) at t = {self.t!r} s: the run is "
                "refused, never silently inaccurate (the note's §3.5); smaller tolerances (rtol "
                "and atol_count together) are the remedy"
            )
        self.H = np.where(running, self.H + carried["increment"], self.H)

    def crossing(self, y, result, hh, landing, stop):
        """The earliest crossing within an accepted step, or None (§3.2 steps 1 and 2)."""
        states = np.array(self.prog["dense"](y, result, jnp.asarray(THETAS)))
        states[0], states[-1] = np.asarray(y), np.asarray(result.y)
        carried = self.carried
        clocks = None
        if carried is not None:
            clocks = self._frozen(_dense_clock(self.H, carried, THETAS))
            clocks[0], clocks[-1] = self.H, self._frozen(self.H + carried["increment"])
        values = self.guards(states, clocks)
        self.samples = (states, clocks, values)
        windows = self._arming(values)  # landing 2: the reseal after arming, the turn-back before
        found = []
        for name, (g, slots) in values.items():
            direction = GUARDS[name][0]
            if GUARDS[name][1] == "extremum":
                continue  # located in extrema(), never a stop
            for c, slot in enumerate(slots):
                col = g[:, c]
                low, high = windows.get((name, slot), (0, len(THETAS) - 1))
                for i in range(low, high):
                    a, b = col[i], col[i + 1]
                    if i == 0 and (name, slot) in self.just:
                        continue  # the crossing just handled at this time
                    if _crosses(direction, a, b):
                        found.append((name, c, slot, i))
                        break
        if not found:
            return None
        located = []
        for name, c, slot, i in found:

            def at(theta, name=name, c=c):
                state = np.asarray(self.prog["dense"](y, result, jnp.asarray([theta])))
                clock = None if carried is None else self._frozen(
                    _dense_clock(self.H, carried, [theta]))
                return float(self.guards(state, clock)[name][0][0, c])

            ga, gb = values[name][0][i, c], values[name][0][i + 1, c]
            theta = THETAS[i + 1] if gb == 0 else _locate(at, THETAS[i], THETAS[i + 1], ga, gb)
            located.append(Crossing(name, slot, float(theta), self.t + float(theta) * hh))
        located.sort(key=lambda c: (c.time, c.guard, c.slot))
        first = located[0]
        tied = [c for c in located if same_instant(c.time, first.time)]
        events = [c for c in tied if GUARDS[c.guard][1] in EVENTS + EPISODE_EVENTS]
        episode = any(GUARDS[c.guard][1] in EPISODE_EVENTS for c in events)
        if len(events) > 1:
            if episode:  # landing 2: an opening, a reseal or a burst among them (the sheet's §8.5)
                raise ConfigError(
                    f"{RATE_EQUATIONS}: two events at one instant ({events[0].guard} of slot "
                    f"{events[0].slot} and {events[1].guard} of slot {events[1].slot}, t = "
                    f"{first.time!r} s): ties are refused (FR-20's rule; the sheet's §8.5)"
                )
            raise ConfigError(
                f"{RATE_EQUATIONS}: two lyses at one instant (slots {events[0].slot} and "
                f"{events[1].slot}, t = {first.time!r} s): relations have no order between "
                "same-time events (FR-20's rule)"
            )
        if events and landing and same_instant(first.time, stop):
            if episode:
                raise ConfigError(
                    f"{RATE_EQUATIONS}: the {events[0].guard} of slot {events[0].slot} falls at "
                    f"the stop t = {stop!r} s: a crossing at a stop is refused (the sheet's §8.5)"
                )
            raise ConfigError(
                f"{RATE_EQUATIONS}: a lysis of slot {events[0].slot} falls at the stop "
                f"t = {stop!r} s: relations have no order between same-time events"
            )
        self.tied = tied[1:]  # crossings at the same instant, handled with the first
        return first

    def _frozen(self, clocks):
        """Clock values [..., K] with each open pore's H held at its own (landing 2)."""
        if not self.p.episodes or not self.open.any():
            return clocks
        return np.where(self.open, self.H, clocks)

    def _arming(self, values):
        """Landing 2: {(guard, slot): (first, last) sample interval} for each unarmed open pore,
        from its first sample above r_min (its arming; recorded in self.arming as θ): the reseal is
        searched only after it, and the turn-back only before it (amendment 1, §A1.6)."""
        self.arming = {}
        if "reseal" not in values:
            return {}
        g, slots = values["reseal"]
        out = {}
        for c, slot in enumerate(slots):
            if not self.open[slot] or self.armed[slot]:
                continue
            above = np.flatnonzero(g[:, c] > 0.0)
            if above.size:
                self.arming[slot] = float(THETAS[above[0]])
                out[("reseal", slot)] = (int(above[0]), len(THETAS) - 1)
                out[("turnback", slot)] = (0, int(above[0]))
            else:
                out[("reseal", slot)] = (0, 0)
        return out

    def restep(self, y, hh, crossing):
        """The step re-taken from its start to the root (§3.2 steps 3 and 4): (state, θ, the pore
        clocks' carried step) with the guard within its tolerance, or None (the run stops
        stalled)."""
        name, slot = crossing.guard, crossing.slot
        tolerance = self.tolerance(name, slot)
        theta, previous = crossing.theta, None
        for _ in range(RESTEPS + 1):
            again = self.prog["step"](y, theta * hh, jnp.asarray(self.alive), *self.flags())
            carried = self.carry(y, theta * hh, again)
            clocks = None if carried is None else self._frozen(
                self.H + carried["increment"])[None, :]
            values = self.guards(np.asarray(again.y)[None, :], clocks)[name]
            g = float(values[0][0, values[1].index(slot)])
            if abs(g) <= tolerance and bool(again.finite):
                return again.y, theta, carried
            if previous is not None and g != previous[1]:
                theta, previous = theta - g * (theta - previous[0]) / (g - previous[1]), (theta, g)
            else:
                previous = (theta, g)
                theta = theta * (1.0 - 1e-6) if theta > 0 else 1e-9
            theta = min(max(theta, 0.0), 1.0)
        return None

    # -- the loop
    def integrate(self, stop):
        """Advance to `stop` (or to the run's end), locating every crossing on the way."""
        x, prog = self.x, self.prog
        while self.t < stop and self.status is None:
            opened = self.e2 and self.at_zero(self.y)  # FR-47: a step from an E2 zero
            if self.h is None:
                flags = self.flags()
                self.h = rd.initial_step(lambda z, flags=flags: self.shape.rhs(
                                             z, jnp.asarray(self.alive), *flags),
                                         self.y, x.rtol, self.atol,
                                         self.shape.weight(heat=not opened),
                                         stop - self.t)  # fmt: skip
            landing = self.t + self.h >= stop
            hh = stop - self.t if landing else self.h
            alive = jnp.asarray(self.alive)
            result = prog["step"](self.y, hh, alive, *self.flags())
            err = float(prog["norm_open" if opened else "norm"](result.error, self.y, result.y))
            ok = bool(result.finite) and err <= 1.0
            if ok and self._below_half(result.y):
                ok, err = False, 4.0**rd.ORDER  # inside the envelope's half: retry at h/4
            below = ok and self.e2 and self.below_zero(result.y)
            if not ok or below:
                self.rejected += 1
                self.below_rejected += int(below)
                if below:  # FR-47's E2: an E2 place below −10 atol_count, retried at h/4
                    self.h = hh / 4.0
                else:
                    self.h = rd.next_step(hh, err if math.isfinite(err) else math.inf, True)
                if self.h <= 16 * EPS * max(abs(self.t), self.horizon):
                    self.status = "stalled"
                continue
            self.carried = self.carry(self.y, hh, result)
            crossing = self.crossing(self.y, result, hh, landing, stop)
            self.h = rd.next_step(hh, err, False)
            if crossing is not None:
                located = self.restep(self.y, hh, crossing)
                if located is None:
                    self.status = "stalled"
                    break
                y, theta, carried = located
                self.extrema(self.y, result, hh, theta)  # landing 2: rows before the event's
                self.arm(theta)
                self.y = self.closed_heat(self.y, y) if opened else y
                self.advance_clock(carried)
                self.t = self.t + theta * hh
                self.accepted += 1
                self.located += 1
                self.handle(crossing)
                continue
            self.extrema(self.y, result, hh, 1.0)  # landing 2: an open pore's, none a stop
            self.arm(1.0)
            self.advance_clock(self.carried)
            self.t = stop if landing else self.t + hh
            self.y = self.closed_heat(self.y, result.y) if opened else result.y
            self.just = set()
            self.accepted += 1
            self.dissipation = min(self.dissipation,
                                   float(prog["dissipation"](self.y, alive,
                                                             *self.flags())))  # fmt: skip
            if self.accepted >= x.step_limit:
                self.status = "step_limit"

    def _below_half(self, y):
        if self.p.permeating:  # FR-39 Phase B: V > 0 on every accepted step, or a retry at h/4
            x = self.shape.volumes(np.asarray(y))
            if np.any(np.where(self.alive, x, 1.0) <= 0.0) or not np.all(np.isfinite(x)):
                return True
        for name, (g, _) in self.guards(np.asarray(y)[None, :], envelope_only=True).items():
            if name == "envelope" and g.size and g.min() < -0.5 * self.x.min_count:
                return True
        return False

    # -- FR-47's E2
    def at_zero(self, y):
        """Whether an E2 place of the pool or of a living slot is at or below 0 at y."""
        return bool(np.any(self.shape.e2_counts(y, self.alive) <= 0.0))

    def below_zero(self, y):
        """The rule below zero: whether a step result holds an E2 place below −10·atol_count."""
        counts = self.shape.e2_counts(y, self.alive)
        return bool(np.any(counts < -BELOW_ZERO * self.x.atol_count))

    def closed_heat(self, y0, y1):
        """y1 with the step's heat booked by the closure identity (E2, FR-47): the step starts with
        an E2 place at or below 0, where μ = ln n diverges, integrably, so the heat is not
        integrated across it. Q1 = Q0 + (W1 − W0) − (F_cont(y1) − F_cont(y0)), with the step's own
        counts and work (no sink acts within a step)."""
        y0 = np.asarray(y0, dtype=np.float64)
        y1 = np.asarray(y1, dtype=np.float64).copy()
        q, w = self.shape.heat_at, self.shape.heat_at + 1
        y1[q] = y0[q] + (y1[w] - y0[w]) - (self.world_f(y1) - self.world_f(y0))
        self.zero_starts += 1
        return jnp.asarray(y1)

    def handle(self, crossing):
        """A located crossing, with any others at the same instant (restarts and stops; two events
        there are refused): the lysis acts first, then a stop ends the run."""
        tied = [crossing, *self.tied]
        self.just = {(c.guard, c.slot) for c in tied}
        kinds = [GUARDS[c.guard][1] for c in tied]
        self.restarts += kinds.count("restart")
        for c in tied:
            if GUARDS[c.guard][1] == "lysis":
                self.lyse(c.slot, "threshold")
            elif GUARDS[c.guard][1] == "rupture":
                self.rupture(c.slot)
            elif GUARDS[c.guard][1] == "opening":  # FR-39 Phase B, landing 2
                self.open_pore(c.slot)
            elif GUARDS[c.guard][1] == "reseal":
                self.reseal(c.slot)
            elif GUARDS[c.guard][1] == "burst":
                self.lyse(c.slot, "pore")
        stops = [c for c in tied if GUARDS[c.guard][1] == "stop"]
        if stops and self.status is None:
            self.row("outside_envelope")
            self.status, self.stop_reason = "outside_envelope", stops[0].guard
        domains = [c for c in tied if GUARDS[c.guard][1] == "domain"]  # FR-39 Phase B
        if domains and self.status is None:
            self.close_episodes("outside_domain")  # landing 2: every open pore's episode ends
            self.row("outside_domain")
            self.status, self.stop_reason = "outside_domain", domains[0].guard

    # -- the operators
    def release(self, slot):
        """A vesicle's molecules to their pool places (a held place's reservoir takes them back,
        with its work) and its slot emptied; returns (returned {place: amount}, w_r)."""
        p, shape, world = self.p, self.shape, self.world
        y = np.asarray(self.y, dtype=np.float64).copy()
        pool, slots = shape.split(y)[:2]
        pool, supplied = pool.copy(), y[shape.supply_at : shape.supply_at + p.P].copy()
        if shape.population:
            vesicle = np.zeros(p.P)
            vesicle[shape.places] = slots[slot]
        else:
            vesicle = np.where(p.vesicle, pool, 0.0)
            pool = np.where(p.vesicle, 0.0, pool)
        returned, work = {}, 0.0
        for i in np.flatnonzero(p.vesicle):
            amount = float(vesicle[i])
            j = int(p.pool_of[i])
            if amount == 0.0:
                continue
            name = world.places[j].name
            returned[name] = returned.get(name, 0.0) + amount
            if p.held[j]:
                supplied[j] -= amount
                work -= amount * float(p.held_mu[j])
            else:
                pool[j] += amount
        y[: p.P] = pool
        if shape.population:
            block = y[p.P : p.P + shape.blocks].reshape((shape.K, shape.V))
            block[slot] = 0.0
            y[p.P : p.P + shape.blocks] = block.reshape(-1)
        y[shape.supply_at : shape.supply_at + p.P] = supplied
        if p.permeating:  # FR-39 Phase B: the lumen's water returns to the bath
            self.volume_out += float(y[shape.volume_at + slot])
            y[shape.volume_at + slot] = 0.0
        if p.episodes:  # landing 2: its pore with it (its slot's episode books stay, cumulative)
            y[shape.episode_at + slot * shape.episode_width] = 0.0
            self.open[slot] = self.armed[slot] = False
        self.y = jnp.asarray(y)
        return returned, work

    def lyse(self, slot, cause, *, at_birth=False, opening=None):
        """§3.3: the release, booked as one row, q = −(F_cont(after) − F_cont(before)) + w_r; after
        a pore's opening (`opening`, S3) the release is from the open state, F(open) = F(n) + ΔF,
        and the opening's own heat and work are booked with it, so ΔF cancels in the event's
        total. In an episode world (landing 2) a vesicle whose pore is open is released from its
        open state, its edge included: a burst at R/2 (cause `pore`) or a σ_max lysis (the
        builder's reading, FORMAT_PORES.md), its episode ending first."""
        was_open = bool(self.p.episodes and self.open[slot])
        if was_open:
            self.end_episode(slot, "ruptured" if cause == "pore" else "threshold")
        before = self.world_f()
        sigma = volume = counts = None
        for s, n in self.shape.assemblies(self.y, self.alive):
            if s == slot:
                sigma = float(self.p.tension(n)) if self.p.osmotic else None
                if self.p.permeating:  # FR-39 Phase B: the elastic σ, and the volume released
                    sigma = self.slot_tension(slot, n)
                    volume = self.slot_volume(slot) / self.p.rho0
                    # every place's count at the event, before the release (amendment 2, §A2.1)
                    counts = np.asarray(n, dtype=np.float64)[: len(self.world.places)].tolist()
        returned, w = self.release(slot)
        self.alive = self.alive.copy()
        self.alive[slot] = False
        record = {"kind": "lysis", "time_s": self.t, "slot": int(slot), "key": int(self.keys[slot]),
                  "cause": cause, "at_birth": at_birth}  # fmt: skip
        if opening is None:
            q = -(self.world_f() - before) + w
            self.booked["heat"] += q
            record |= {"sigma_N_per_m": sigma, "sigma_max_N_per_m": getattr(self.p, "sigma_max",
                                                                             None)}  # fmt: skip
            if self.p.permeating and self.p.pores:  # FR-39 Phase B: the vesicle's E and its H
                record |= {"threshold_E": float(self.E[slot]), "clock_H": float(self.H[slot])}
            if self.p.episodes:  # landing 2: its counter, and whether its pore was open
                record |= {"counter": int(self.counter[slot]), "open": was_open}
        else:
            q = -(self.world_f() - (before + opening["delta_F_kT"])) + w
            self.booked["heat"] += opening["opening_heat_kT"] + q
            if opening["hold"] is not None:
                self.booked["hold"][opening["hold"]] += opening["work_kT"]
            record |= opening
        self.booked["reservoir"] += w
        record |= {"returned": returned, "release_heat_kT": q, "release_reservoir_work_kT": w}
        if volume is not None:  # FR-39 Phase B: the lumen's water, back to the bath
            record["volume_released_m3"] = volume
            record["counts"] = counts
        self.events.append(record)
        self.keys[slot] = -1
        self.drop_clock(slot)
        self.row("lysis")
        if not self.shape.population:
            self.status = "lysed"

    def rupture(self, slot):
        """§3.5: the opening at H = E, then Phase A's outcome, the rupture through the release
        (cause `pore`): q_open = −ΔF_open + w, under a hold w = σ_β/σ paid by the hold
        (pore_clock.opening), with σ from F w = 0 (pore_clock.opening_from_f)."""
        p = self.p
        (n,) = [n for s, n in self.shape.assemblies(self.y, self.alive) if s == slot]
        area = p.q * float(n @ p.quanta) / 2.0
        hold = self.hold_in_force()
        if p.held_tension:
            sigma = hold.sigma
            work, heat, delta_f = pore_clock.opening(self.world, area, sigma)
        else:
            sigma = self.slot_tension(slot, n) if p.permeating else float(p.tension(n))
            work, heat, delta_f = pore_clock.opening_from_f(self.world, area, sigma)
        x = jnp.asarray(self.slot_volume(slot)) if p.permeating else None  # FR-39 Phase B
        rate = float(p.pore_rate(jnp.asarray(n), self.sigma_hold, x=x))
        self.lyse(slot, "pore", opening={
            "hold": None if hold is None else hold.index, "sigma_N_per_m": sigma, "area_m2": area,
            "rate_per_s": rate, "threshold_E": float(self.E[slot]), "counter": 0,
            "clock_H": float(self.H[slot]), "work_kT": work, "opening_heat_kT": heat,
            "delta_F_kT": delta_f})  # fmt: skip

    # -- FR-39 Phase B, landing 2: the pore's episode (pore_episode.py)
    def _pore_view(self, slot, y=None):
        """A slot's vesicle at state y (the current one by default): its whole-world counts n, x,
        r (0 closed), and V, R, A_ref, α, σ and Re (0 closed), host floats."""
        p, y = self.p, np.asarray(self.y if y is None else y)
        (n,) = [n for s, n in self.shape.assemblies(y, self.alive) if s == slot]
        x, r = self.slot_volume(slot, y), self.slot_radius(slot, y)
        area_ref, volume, radius, _, alpha = p.vesicle_shape(np.asarray(n), x, np, r)
        sigma = float(area_elasticity.tension(alpha, p.modulus, np))
        re = float(p.pore_terms(np.asarray(n), x, r, np)[5]) if r > 0 else 0.0
        return {"n": np.asarray(n, dtype=np.float64), "x": x, "r": r, "volume": float(volume),
                "radius": float(radius), "area_ref": float(area_ref), "alpha": float(alpha),
                "sigma": sigma, "re": re}  # fmt: skip

    def _state_record(self, view):
        return {"volume_m3": view["volume"],
                "counts": view["n"][: len(self.world.places)].tolist()}  # fmt: skip

    def open_pore(self, slot):
        """The opening at H = E_k (the sheet's §5.3, amendment 1's G13): σ_open the closed state's;
        r_0 = r_c + δr; q_open = −ΔF_open (w = 0, the pore law's pair) and q_settle, each booked at
        this event in its exact local form (pore_episode.settle_heat); H frozen at E_k exactly
        (amendment 3); the episode's record begun; the integration restarted."""
        p = self.p
        view = self._pore_view(slot)
        sigma, area_ref = view["sigma"], view["area_ref"]
        log_nu, gamma, e_a, eta = p.pore_parameters
        _, q_open, delta_f = pore_clock.opening_from_f(self.world, area_ref, sigma)
        log_density = pore_nucleation.log_site_density(log_nu, gamma, e_a, eta)
        log_sites = math.log(area_ref) + log_density
        r_c, _, r0 = pore_episode.start(sigma, p.gamma, p.kT)
        q_settle = pore_episode.settle_heat(sigma, p.gamma, r0, r_c, view["alpha"], area_ref,
                                            log_sites, p.modulus, p.kT)  # fmt: skip
        rate = float(p.pore_rate(jnp.asarray(view["n"]), self.sigma_hold, x=jnp.asarray(view["x"])))
        energy, located = float(self.E[slot]), float(self.H[slot])
        y = np.asarray(self.y, dtype=np.float64).copy()
        y[self.shape.episode_at + slot * self.shape.episode_width] = r0 / p.r_min
        self.y = jnp.asarray(y)
        self.open[slot], self.armed[slot], self.r_start[slot] = True, r0 >= p.r_min, r0
        self.H[slot] = energy
        self.booked["heat"] += q_open + q_settle
        record = {"kind": "opening", "time_s": self.t, "slot": int(slot),
                  "key": int(self.keys[slot]), "counter": int(self.counter[slot]),
                  "threshold_E": energy, "clock_H": located, "sigma_N_per_m": sigma,
                  "rate_per_s": rate, "area_m2": area_ref, "log_site_density_per_m2": log_density,
                  "critical_radius_m": r_c, "start_radius_m": r0, "opening_heat_kT": q_open,
                  "settle_heat_kT": q_settle, "delta_F_kT": delta_f,
                  **self._state_record(view)}  # fmt: skip
        self.events.append(record)
        start = self._pore_view(slot)
        self.episode_books[slot] = self.shape.episode_block(np.asarray(self.y))[slot].copy()
        self.episode_of[slot] = len(self.episodes)
        self.episodes.append({
            "slot": int(slot), "key": record["key"], "counter": record["counter"],
            "threshold_E": energy,
            "opening": {k: record[k] for k in ("time_s", "clock_H", "sigma_N_per_m", "rate_per_s",
                                               "area_m2", "log_site_density_per_m2",
                                               "critical_radius_m", "start_radius_m",
                                               "opening_heat_kT", "settle_heat_kT", "delta_F_kT",
                                               "volume_m3", "counts")},
            "peak_radius_m": r0, "peak_time_s": self.t,
            "largest_reynolds": start["re"], "largest_reynolds_time_s": self.t,
            "largest_r_over_R": r0 / start["radius"], "largest_r_over_R_time_s": self.t,
            "extrema": [], "reseal_heat_kT": None,
        })  # fmt: skip
        self.h = None  # a restart: the coordinates changed (the sheet's §8.5)
        self.row("opening")

    def reseal(self, slot):
        """The reseal at the located downward crossing of r_min after arming (§8.1, amendment 1
        §A1.6): q_reseal = −(F_cont(closed) − F_cont(r)) at the engine's own r, booked in its exact
        local form (pore_episode.reseal_heat); the pore removed, the counts and V kept; the counter
        c ← c + 1 and E_c+1 drawn, H ← 0; the episode's record ended; the integration restarted."""
        p = self.p
        view = self._pore_view(slot)
        q_reseal = pore_episode.reseal_heat(view["r"], p.gamma, view["alpha"], view["area_ref"],
                                            p.modulus, p.kT)  # fmt: skip
        self.end_episode(slot, "resealed")
        self.episodes[self._ended[slot]]["reseal_heat_kT"] = q_reseal
        y = np.asarray(self.y, dtype=np.float64).copy()
        y[self.shape.episode_at + slot * self.shape.episode_width] = 0.0
        self.y = jnp.asarray(y)
        self.open[slot] = self.armed[slot] = False
        self.booked["heat"] += q_reseal
        counter = int(self.counter[slot])
        self.draw_threshold(slot, counter + 1)
        self.events.append({"kind": "reseal", "time_s": self.t, "slot": int(slot),
                            "key": int(self.keys[slot]), "counter": counter,
                            "radius_m": view["r"], "reseal_heat_kT": q_reseal,
                            "next_threshold_E": float(self.E[slot]),
                            **self._state_record(view)})  # fmt: skip
        self.h = None  # a restart: the coordinates changed (the sheet's §8.5)
        self.row("reseal")

    def end_episode(self, slot, fate):
        """An open pore's episode ends with `fate` (pore_episode.FATES, or the run's own stop):
        its end's time, state and radius, its duration, its books over the episode (∫J_w, ∫Q, the
        heat by channel, each lumen place's leak by channel and its count's change, and any other
        law's part of that change) and its extrema, the end's own values among them (§10, G21)."""
        p, shape = self.p, self.shape
        index = int(self.episode_of[slot])
        entry = self.episodes[index]
        view = self._pore_view(slot)
        self._record_extremum(entry, "peak", view["r"], self.t)
        self._record_extremum(entry, "peak_reynolds", view["re"], self.t)
        self._record_extremum(entry, "peak_aspect", view["r"] / view["radius"], self.t)
        delta = shape.episode_block(np.asarray(self.y))[slot] - self.episode_books[slot]
        S, width = shape.S, len(EPISODE)
        names = [self.world.places[i].name for i in p.lumen_places]
        before = np.asarray(entry["opening"]["counts"], dtype=np.float64)
        after = view["n"][: len(self.world.places)]
        leaked = {}
        for i, name in enumerate(names):
            place = int(p.lumen_places[i])
            change = float(after[place] - before[place])
            convective, diffusive = float(delta[width + i]), float(delta[width + S + i])
            leaked[name] = {"convective": convective, "diffusive": diffusive,
                            "count_change": change,
                            "other": change + convective + diffusive}  # fmt: skip
        entry |= {
            "end": {"time_s": self.t, "fate": fate, "radius_m": view["r"],
                    **self._state_record(view)},
            "duration_s": self.t - entry["opening"]["time_s"],
            "water_in_m3": float(delta[EPISODE.index("water_in")]) / p.rho0,
            "pore_out_m3": float(delta[EPISODE.index("pore_out")]) / p.rho0,
            "leaked": leaked,
            "heat_kT": {"water": float(delta[EPISODE.index("water_heat")]),
                        "friction": float(delta[EPISODE.index("friction_heat")]),
                        "convection": float(delta[EPISODE.index("convection_heat")]),
                        "diffusion": float(delta[EPISODE.index("diffusion_heat")])},
        }  # fmt: skip
        self._ended[slot] = index
        self.episode_of[slot] = -1

    def close_episodes(self, fate):
        """Every open pore's episode ends with `fate` (a domain stop, or the run's end)."""
        if not self.p.episodes:
            return
        for slot in np.flatnonzero(self.open & self.alive):
            if self.episode_of[slot] >= 0:
                self.end_episode(int(slot), fate)

    def _record_extremum(self, entry, name, value, time):
        key, at = EXTREMUM_RECORDS[name]
        if value > entry[key]:
            entry[key], entry[at] = value, time

    def arm(self, theta_end):
        """Landing 2: an unarmed pore whose sample above r_min lies within [0, θ_end] is armed."""
        for slot, theta in self.arming.items():
            if theta <= theta_end and self.open[slot]:
                self.armed[slot] = True
        self.arming = {}

    def extrema(self, y, result, hh, theta_end):
        """Landing 2: each open pore's refined extrema within [0, θ_end] of the accepted step
        (amendment 1, §A1.4, G20): the roots from + to − of the radius's σr/Γ − 1 (the sign of
        dr/dt) and of Re's and r/R's time derivatives (`slopes`), by the crossing method on the
        dense output (the samples' brackets, the Illinois method, then one re-step for the state
        there). Each is recorded in its episode, and the radius's maximum is its own row (an event
        row, amendment 3). None stops or restarts the integration."""
        if not self.p.episodes or self.samples is None or not (self.open & self.alive).any():
            return
        states, _, values = self.samples
        alive, flags = jnp.asarray(self.alive), self.flags()
        slopes = np.asarray(self.prog["slopes"](jnp.asarray(states), alive, *flags))
        found = []
        for name, column in EXTREMA.items():
            for slot in (int(k) for k in np.flatnonzero(self.open & self.alive)):
                if column is None:
                    g, slots = values["peak"]
                    col = g[:, slots.index(slot)]
                else:
                    col = slopes[:, slot, column]

                def at(theta, name=name, slot=slot, column=column):
                    state = np.asarray(self.prog["dense"](y, result, jnp.asarray([theta])))
                    if column is None:
                        g, slots = self.guards(state)["peak"]
                        return float(g[0, slots.index(slot)])
                    rates = self.prog["slopes"](jnp.asarray(state), alive, *flags)
                    return float(np.asarray(rates)[0, slot, column])

                for i in range(len(THETAS) - 1):
                    if THETAS[i] >= theta_end:
                        break
                    a, b = col[i], col[i + 1]
                    if not _crosses("down", a, b):
                        continue
                    theta = THETAS[i + 1] if b == 0 else _locate(at, THETAS[i], THETAS[i + 1], a, b)
                    time = self.t + float(theta) * hh
                    last = self.last_extremum.get((name, slot))
                    if theta <= theta_end and not (last is not None and same_instant(last, time)):
                        found.append((float(theta), name, slot))
                    break
        for theta, name, slot in sorted(found):
            again = np.asarray(self.prog["step"](y, theta * hh, alive, *flags).y)
            time = self.t + theta * hh
            self.last_extremum[(name, slot)] = time
            view = self._pore_view(slot, again)
            value = {"peak": view["r"], "peak_reynolds": view["re"],
                     "peak_aspect": view["r"] / view["radius"]}[name]  # fmt: skip
            entry = self.episodes[int(self.episode_of[slot])]
            entry["extrema"].append({"kind": name, "time_s": time, "value": value})
            self._record_extremum(entry, name, value, time)
            if name == "peak":  # the refined peak's own row, its state the re-step's
                clock = self._frozen(_dense_clock(self.H, self.carried, [theta])[0])
                # its state is a step from the step's start, and its time t + θh, as a
                # crossing's: one step and one crossing more than the run's before its step
                self.row("peak", time=time, y=again, clock=clock,
                         counts=(self.accepted + 1, self.located + 1))  # fmt: skip

    def hold_in_force(self):
        """The hold whose interval [start_s, end_s) holds the segment in progress, or None."""
        for hold in self.holds:
            if hold.start <= self.t < hold.end:
                return hold
        return None

    def stop_events(self, events):
        """A stop's scheduled events, in schedule-index order (§3.1), on the assemblies alive at
        each one's start."""
        by_index = {s.index: s for s in self.e.schedules}
        for event in events:
            schedule = by_index[event[1]]
            if schedule.kind == "transfer":
                self.transfer(schedule)
            elif schedule.kind == "replacement":  # FR-47
                self.replacement(schedule)
            elif schedule.kind == "withdrawal":  # FR-47
                self.withdrawal(schedule)
            elif schedule.kind == "shear":
                self.shear(event)
            else:  # the table's (division.SCHEDULE_KINDS): no other kind is taken for a shear
                raise ConfigError(
                    f"{RATE_EQUATIONS}: schedule {schedule.index}'s kind {schedule.kind!r} reached "
                    "a stop: a fault of the table of schedule kinds"
                )
            if self.status is not None:
                return

    def shear(self, event):
        """§3.4: each living assembly's attempt at a shear event, in slot order."""
        from cells.models.assembly_lineages import keys as keys_rules
        from cells.models.assembly_lineages_v2 import division

        time, index, k, stress = event
        p, shape, world = self.p, self.shape, self.world
        critical = world.division["critical_stress_Pa"]
        for slot, n in self.shape.assemblies(self.y, self.alive):
            parent = int(self.keys[slot])
            parent_clock = (float(self.H[slot]), float(self.E[slot]))  # before a daughter draws
            parent_counter = int(self.counter[slot])
            record = {"kind": "fission", "time_s": time, "schedule": index, "k": k,
                      "slot": slot, "parent": parent,
                      "parent_counts": n[: len(world.places)].tolist()}  # fmt: skip
            if critical is not None and not stress >= critical[0]:
                self.events.append(record | {"outcome": "refused_stress"})
                continue
            if p.episodes and self.open[slot]:  # landing 2: no shear while a pore is open (§8.6)
                self.events.append(record | {"outcome": "refused_open_pore"})
                continue
            footprint = float(p.footprint(n))
            # FR-39 Phase B: under the permeating lumen v reads the coordinate, V = x/ρ0
            x = self.slot_volume(slot) if p.permeating else None
            volume_L = x / p.rho0 * 1e3 if p.permeating else p.volume_L(n)
            if not division.admitted_volume(volume_L, footprint, p.q, k):
                self.events.append(record | {"outcome": "refused_volume"})
                continue
            free = [int(s) for s in np.flatnonzero(~self.alive)] if shape.population else []
            if shape.population and len(free) < k - 1:
                self.events.append(record | {"outcome": "slots_full"})
                self.row("slots_full")
                self.status = "slots_full"
                return
            vesicle = np.where(p.vesicle, n, 0.0)
            share = vesicle / k
            daughters = [share.copy() for _ in range(k - 1)]
            daughters.append(vesicle - (k - 1) * share)  # the last takes the complement
            volumes = [None] * k  # FR-39 Phase B: the mean split of V, the last the complement
            if p.permeating:
                volumes = [x / k] * (k - 1) + [x - (k - 1) * (x / k)]
            if any(float(d @ p.quanta) < p.floor for d in daughters):
                self.events.append(record | {"outcome": "refused_floor"})
                continue
            pool = np.where(p.vesicle, 0.0, n)
            if shape.population:
                followed = -1
                next_key = keys_rules.key(int(self.lineage[slot]),
                                          self.count[int(self.lineage[slot])] + 1)  # fmt: skip
            else:
                followed = 0
                if world.division["continuation"] == "uniform":
                    key = streams.stream_key_data(self.base_key, parent, "continuation")
                    followed = int(np.floor(float(streams.uniforms(key, 0, 1)[0]) * k))
                next_key = self.next_key
            keys = [next_key + j for j in range(k)]
            energies = [self.vesicle_f(pool, d, v) for d, v in zip(daughters, volumes, strict=True)]
            work = math.fsum(energies) - self.vesicle_f(pool, vesicle, x)
            if p.permeating:  # FR-39 Phase B: each daughter's elastic σ at its own volume
                lysed = [bool(float(p.elastic_tension(pool + d, v, np)) > p.sigma_max)
                         for d, v in zip(daughters, volumes, strict=True)]  # fmt: skip
            else:
                lysed = [bool(p.tension(pool + d) > p.sigma_max) for d in daughters]
            sink = 0.0
            if not shape.population:
                sink = math.fsum(e for j, e in enumerate(energies) if j != followed)
                for j, d in enumerate(daughters):
                    if j != followed:
                        self.moiety_out += p.moieties @ d
                y = np.asarray(self.y).copy()
                y[: p.P] = pool + daughters[followed]
                if p.permeating:  # the followed daughter's V; the others' leave with the sink
                    y[shape.volume_at] = volumes[followed]
                    self.volume_out += math.fsum(v for j, v in enumerate(volumes) if j != followed)
                self.y = jnp.asarray(y)
                self.keys[0] = keys[followed]
                self.next_key += k
                homes = [0]
                if p.pores:  # the followed daughter's own clock (§3.5); the parent's ends here
                    self.draw_threshold(0)
            else:
                sub = int(self.lineage[slot])
                self.count[sub] += k
                homes = [slot, *free[: k - 1]]
                y = np.asarray(self.y).copy()
                block = y[p.P : p.P + shape.blocks].reshape((shape.K, shape.V))
                for j, home in enumerate(homes):
                    block[home] = daughters[j][shape.places]
                    if p.permeating:  # FR-39 Phase B: each daughter's V in its slot
                        y[shape.volume_at + home] = volumes[j]
                    self.alive[home], self.keys[home] = True, keys[j]
                    self.generation[home] = self.generation[slot] + 1
                    if j > 0:
                        self.lineage[home] = self.next_sub
                        self.count[self.next_sub] = 0
                        self.next_sub += 1
                    if p.pores:  # each daughter's own clock (§3.5); the parent's ends here
                        self.draw_threshold(home)
                y[p.P : p.P + shape.blocks] = block.reshape(-1)
                self.y = jnp.asarray(y)
            self.booked["shear"][index] = self.booked["shear"].get(index, 0.0) + work
            self.booked["sink"] += sink
            split = {"outcome": "split", "keys": keys, "followed": followed, "homes": homes,
                     "shear_work_kT": work, "sink_kT": sink, "lysed_at_birth": lysed,
                     "daughters": [d[: len(world.places)].tolist() for d in daughters]}  # fmt: skip
            if p.permeating:  # FR-39 Phase B: the parent's and the daughters' volumes (m³)
                split |= {"parent_volume_m3": x / p.rho0,
                          "daughter_volumes_m3": [v / p.rho0 for v in volumes]}  # fmt: skip
                if p.pores:  # and the parent's clock, which ends here
                    split |= {"parent_threshold_E": parent_clock[1],
                              "parent_clock_H": parent_clock[0]}  # fmt: skip
                if p.episodes:  # landing 2: its counter, so its threshold's fate is `split`
                    split["parent_counter"] = parent_counter
            self.events.append(record | split)
            self.row("shear")
            living = homes if shape.population else [0]
            for j, home in enumerate(homes if shape.population else [0]):
                if lysed[j if shape.population else followed]:
                    self.lyse(home, "threshold", at_birth=True)
            if self.status is not None:
                return
            self.envelope_after(living)
            if self.status is not None:
                return

    def envelope_after(self, slots):
        """After an operator: a living assembly outside the envelope stops the run (§3.4)."""
        for name, (g, columns) in self.guards(np.asarray(self.y)[None, :]).items():
            if name not in ("envelope", "floor"):
                continue
            for c, slot in enumerate(columns):
                if (slot in slots or slot == -1) and g[0, c] < 0:
                    self.row("outside_envelope")
                    self.status, self.stop_reason = "outside_envelope", name
                    return

    def transfer(self, schedule):
        """cells.operator.serial_transfer@1 (transfer.py's draws on domain 6): the kept sample, the removed
        vesicles to the sink with the old pool, the fresh pool paid by the schedule's work."""
        from cells.models.assembly_lineages_v2 import transfer

        p, shape = self.p, self.shape
        living = [int(s) for s in np.flatnonzero(self.alive)]
        counter = self.transfer_counter.get(schedule.index, 0)
        kept, drawn, self.transfer_counter[schedule.index] = transfer.sample(
            self.base_key, schedule, counter, living, schedule.keep
        )
        y = np.asarray(self.y, dtype=np.float64).copy()
        pool, slots = shape.split(y)[:2]
        pool_only = np.where(shape.pool_place, pool, 0.0)
        old_pool = float(self.prog["free_energy"](pool_only))
        removed = [s for s in living if s not in kept]
        full = shape.full(pool, slots, np)
        vesicles = [float(self.prog["free_energy"](full[s])) - old_pool + p.closure
                    for s in removed]  # fmt: skip
        self.moiety_out += p.moieties @ pool_only
        for s in removed:
            self.moiety_out += p.moieties @ (full[s] - pool_only)
        fresh = transfer.fresh_vector(self.world, schedule, p.P).astype(np.float64)
        finite_pool = shape.pool_place & p.finite
        new_pool = np.where(finite_pool, fresh, pool)
        self.moiety_out -= p.moieties @ np.where(finite_pool, fresh, 0.0)
        y[: p.P] = new_pool
        block = y[p.P : p.P + shape.blocks].reshape((shape.K, shape.V))
        for s in removed:
            block[s] = 0.0
            self.alive[s], self.keys[s], self.lineage[s] = False, -1, -1
            self.drop_clock(s)
        y[p.P : p.P + shape.blocks] = block.reshape(-1)
        self.y = jnp.asarray(y)
        work = float(self.prog["free_energy"](np.where(shape.pool_place, new_pool, 0.0)))
        sink = math.fsum(vesicles) + old_pool
        self.booked["sink"] += sink
        self.booked["transfer"][schedule.index] = (self.booked["transfer"].get(schedule.index, 0.0)
                                                   + work)  # fmt: skip
        self.events.append({"kind": "transfer", "time_s": self.t, "schedule": schedule.index,
                            "draws": [list(d[:3]) for d in drawn], "kept": kept,
                            "removed": removed, "sink_kT": sink, "work_kT": work})  # fmt: skip
        self.row("transfer")
        self.envelope_after(kept)

    # -- FR-47: the washes, every slot kept as it stands
    def _pool_parts(self):
        """(y, the pool [P], its finite places [P] bool, F_cont of a pool vector) on the host."""
        p, shape = self.p, self.shape
        y = np.asarray(self.y, dtype=np.float64).copy()
        finite = shape.pool_place & p.finite

        def pool_f(c):
            return float(self.prog["free_energy"](np.where(shape.pool_place, c, 0.0)))

        return y, y[: p.P].copy(), finite, pool_f

    def _by_place(self, vector):
        """{place: real amount} over the pool's finite places (no integer cast: the counts are
        real in this representation)."""
        finite = self.shape.pool_place & self.p.finite
        return {self.world.places[i].name: float(vector[i])
                for i in np.flatnonzero(finite[: len(self.world.places)])}  # fmt: skip

    def _wash_done(self, y, pool, removed, supplied, record, kind):
        """The pool written back, the removed and supplied moieties booked, the record and the
        row, then the envelope (E1's places; E2's are outside it)."""
        p = self.p
        y[: p.P] = pool
        self.y = jnp.asarray(y)
        self.moiety_out += p.moieties @ removed - p.moieties @ supplied
        self.events.append(record)
        self.row(kind)
        self.envelope_after([int(s) for s in np.flatnonzero(self.alive)])

    def replacement(self, schedule):
        """cells.operator.pool_replacement@1 (replacement.py), the same deterministic map here: the pool's
        finite places take the declared composition; the sink takes F_cont of the old pool, the
        schedule's work column F_cont of the fresh one."""
        from cells.models.assembly_lineages_v2 import transfer

        y, pool, finite, pool_f = self._pool_parts()
        fresh = transfer.fresh_vector(self.world, schedule, self.p.P).astype(np.float64)
        new = np.where(finite, fresh, pool)
        old_f, work = pool_f(pool), pool_f(new)
        removed, supplied = np.where(finite, pool, 0.0), np.where(finite, fresh, 0.0)
        self.booked["sink"] += old_f
        self.booked["transfer"][schedule.index] = (self.booked["transfer"].get(schedule.index, 0.0)
                                                   + work)  # fmt: skip
        record = {"kind": "replacement", "time_s": self.t, "schedule": schedule.index,
                  "removed": self._by_place(removed), "supplied": self._by_place(supplied),
                  "sink_kT": old_f, "work_kT": work}  # fmt: skip
        self._wash_done(y, new, removed, supplied, record, "replacement")

    def withdrawal(self, schedule):
        """cells.operator.pool_withdrawal@1's mean (withdrawal.py): each finite pool place n -> (1 − f)·n
        + b, b the buffer's counts in the withdrawn volume; booked as the exact operator books,
        with F_cont and F(c; gV) = F_cont(c) − F_cont(0) − (Σc)·ln g: the sink F(n; V) −
        F(kept; (1 − f)V), the schedule's work column F(b; fV) and the heat the mixing heat
        F(kept; (1 − f)V) + F(b; fV) − F(after; V), −(1 − f)·n·ln(1 − f) for an empty buffer."""
        from cells.models.assembly_lineages_v2 import withdrawal

        f = schedule.fraction
        y, pool, finite, pool_f = self._pool_parts()
        before = np.where(finite, pool, 0.0)
        kept = (1.0 - f) * before
        removed = before - kept
        buffer = withdrawal.buffer_vector(self.world, schedule, self.p.P).astype(np.float64)
        after = kept + buffer
        zero = pool_f(np.where(finite, 0.0, pool))
        ln_f, ln_rest = math.log(f), math.log1p(-f)

        def F(c, ln_g):  # F(c; gV), an empty c 0 at any volume
            total = math.fsum(c[finite])
            return pool_f(np.where(finite, c, pool)) - zero - (total * ln_g if total else 0.0)

        f_before, f_kept, f_after = F(before, 0.0), F(kept, ln_rest), F(after, 0.0)
        sink, work = f_before - f_kept, F(buffer, ln_f)
        heat = f_kept + work - f_after
        self.booked["sink"] += sink
        self.booked["heat"] += heat
        self.booked["transfer"][schedule.index] = (self.booked["transfer"].get(schedule.index, 0.0)
                                                   + work)  # fmt: skip
        record = {"kind": "withdrawal", "time_s": self.t, "schedule": schedule.index,
                  "fraction": f, "before": self._by_place(before),
                  "removed": self._by_place(removed), "remaining": self._by_place(kept),
                  "supplied": self._by_place(buffer), "pool_loss_kT": sink, "buffer_F_kT": work,
                  "mixing_heat_kT": heat}  # fmt: skip
        self._wash_done(y, np.where(finite, after, pool), removed, buffer, record, "withdrawal")


def run(spec):
    """One world in this representation, from its founders to the end of its lifecycle."""
    from cells.models.assembly_lineages_v2 import runner

    started = perf_counter()
    generic = verdict()
    state = _Run(spec)
    setup_done = perf_counter()
    plan, draws = runner._plan(spec, state.base_key)  # domain 6's draws, as exact
    if any(s.kind in WASHES for s in spec.experiment.schedules):  # FR-47: a wash stands alone
        from cells.models.assembly_lineages_v2 import population

        population._refuse_shared_replacements(spec, plan)
    horizon = state.horizon
    observed = sorted({float(t) for t in spec.experiment.observation_times_s if 0.0 < t <= horizon})
    edges = {float(t) for h in state.holds for t in (h.start, h.end) if 0.0 < t < horizon}
    times = sorted({t for t, _ in plan} | set(observed) | {horizon} | edges)  # S3: hold edges
    scheduled = dict(plan)
    state.row("start")
    for stop in times:
        hold = state.hold_in_force()  # the segment's tension: k_v jumps only at its edges
        state.sigma_hold = 0.0 if hold is None else float(hold.sigma)
        state.integrate(stop)
        if state.status is not None:
            break
        if stop in scheduled:
            state.just = set()
            state.stop_events(scheduled[stop])
            if state.status is not None:
                break
        if stop in observed:
            state.row("observed")
    if state.status is None:
        state.status = "complete"
    # FR-39 Phase B, landing 2: a pore still open at the run's end (§10's `open at horizon`, or
    # the run's own stop) ends its episode there
    state.close_episodes("open at horizon" if state.status == "complete" else state.status)
    if state.status not in ("outside_envelope", "lysed", "slots_full", "outside_domain"):
        state.row("end")
    arrays = _arrays(state)
    ledger, moiety = _books(state)
    volume = _volume_book(state) if state.p.permeating else None  # FR-39 Phase B
    finished = perf_counter()
    out = RateEquationsRun(
        spec=spec,
        status=state.status,
        rows=arrays,
        statistics={"accepted": state.accepted, "rejected": state.rejected,
                    "restarts": state.restarts, "crossings": state.located,
                    "method": state.x.method,
                    "rtol": state.x.rtol, "atol_count": state.x.atol_count, "end_time_s": state.t,
                    "stop_reason": state.stop_reason, "schedule_draws": [list(d) for d in draws],
                    **({"pores": {"draws": [list(d) for d in state.draws],
                                  "largest_clock_error": state.clock_error,
                                  "largest_clock_error_fraction": state.clock_fraction,
                                  "clock_error_bound": H_ERROR,
                                  "clock_error_relative": H_RELATIVE,
                                  **({"vesicles": (_thresholds(state) if state.p.episodes
                                                   else _vesicles(state))}
                                     if state.p.permeating else {}),
                                  **({"episodes": state.episodes} if state.p.episodes
                                     else {})}} if state.p.pores else {}),
                    **({"e2": {"places": [pl.name for pl, on in zip(
                        state.world.places, state.p.e2, strict=False) if on],
                               "zero_starts": state.zero_starts,
                               "below_zero_rejections": state.below_rejected,
                               "below_zero_bound": -BELOW_ZERO * state.x.atol_count}}
                       if state.e2 else {})},
        ledger=ledger,
        moieties=moiety,
        dissipation={"smallest_margin": state.dissipation, "tolerance": -64 * EPS,
                     "holds": state.dissipation >= -64 * EPS},
        check={"generic": generic, "world": state.prog["check"]},
        events=state.events,
        timings={"run_seconds": finished - started,
                 "setup_seconds": setup_done - started},
        volume=volume,
    )  # fmt: skip
    out.check_books()  # a run whose books do not close is refused, as the exact runner's
    return out


def _arrays(state):
    """The rows (FORMAT_RATE_EQUATIONS.md): the counts of every place (single lineage) or the pool
    and each slot's vesicle (population), held supplies, the continuous heat and reservoir work,
    the bookings at events, and the sinks."""
    p, shape = state.p, state.shape
    places = len(p.world.places)
    kinds, times, ys, alive, keys, booked, _, extras = zip(*state.rows, strict=True)
    ys = np.stack(ys)
    booked = np.asarray(booked, dtype=np.float64)
    out = {
        "row_kind": np.asarray(kinds),
        "row_time_s": np.asarray(times),
        "supplied": ys[:, shape.supply_at : shape.supply_at + places],
        "heat_kT": ys[:, shape.heat_at] + booked[:, 0],
        "work_kT": ys[:, shape.heat_at + 1] + booked[:, 1] + booked[:, 2] + booked[:, 3]
        + booked[:, 5],
        "continuous_heat_kT": ys[:, shape.heat_at],
        "reservoir_work_kT": ys[:, shape.heat_at + 1] + booked[:, 1],
        "shear_work_kT": booked[:, 2],
        "transfer_work_kT": booked[:, 3],
        "sink_kT": booked[:, 4],
        "alive": np.stack(alive),
        "keys": np.stack(keys),
    }
    if p.pores:  # S3: each slot's pore clock H (0 in an empty slot)
        out["pore_clock_H"] = np.stack([e["H"] for e in extras])
    if state.holds:  # the holds' work, cumulative, by hold (source:tension_hold/<index>)
        out["tension_hold_work_kT"] = np.asarray([e["hold"] for e in extras], dtype=np.float64)
    if p.permeating:  # FR-39 Phase B: each slot's vesicle in SI, and the water's books
        out |= _permeating_arrays(state, ys, np.stack(alive), extras)
    if p.episodes:  # landing 2: each slot's pore and counter, and the episodes' books
        out |= _episode_arrays(state, ys, extras)
    if shape.population:
        out["pool_counts"] = ys[:, :places]
        block = ys[:, p.P : p.P + shape.blocks].reshape((len(ys), shape.K, shape.V))
        slots = np.zeros((len(ys), shape.K, p.P))
        slots[:, :, shape.places] = block
        out["slot_counts"] = slots[:, :, :places]
    else:
        out["counts"] = ys[:, :places]
    return out


def _thresholds(state):
    """Landing 2 (amendment 1, §A1.4): one entry per threshold drawn, (key, counter) in draw
    order, with its fate: `opened` at its opening, `lysed` at a σ_max lysis while it was pending
    (the pore closed), `split` at a shear, or `alive` pending at the run's end, each with its time
    and its clock H then (G22: every pending threshold, at the horizon too)."""
    fates = {}
    for e in state.events:
        if e["kind"] == "opening":
            fates[(e["key"], e["counter"])] = ("opened", e["time_s"], e["clock_H"])
        elif e["kind"] == "lysis" and not e.get("open", True):
            fates[(e["key"], e["counter"])] = ("lysed", e["time_s"], e.get("clock_H"))
        elif e["kind"] == "fission" and e.get("outcome") == "split":
            fates[(e["parent"], e["parent_counter"])] = ("split", e["time_s"],
                                                         e.get("parent_clock_H"))  # fmt: skip
    living = {int(k): int(s) for s, k in enumerate(state.keys) if state.alive[s]}
    out = []
    for key, counter, _, energy, drawn in state.draws:
        fate, time, clock = fates.get((key, counter), ("alive", state.t, None))
        if fate == "alive":
            slot = living.get(key)
            pending = slot is not None and int(state.counter[slot]) == counter
            clock = float(state.H[slot]) if pending else None
        out.append({"key": int(key), "counter": int(counter), "threshold_E": energy,
                    "drawn_s": drawn, "fate": fate, "time_s": time, "clock_H": clock})  # fmt: skip
    return out


def _vesicles(state):
    """FR-39 Phase B (the lead's note of 29 November 2026): each vesicle's threshold E and its fate,
    in draw order: `opened` at its pore's opening (Phase A's rupture, landing 1), `lysed` at
    σ_max (cause threshold), `split` at a shear, or `alive` at the run's end, each with its time
    and its clock H then. Written in a permeating pore world's statistics only."""
    fates = {}
    for e in state.events:
        if e["kind"] == "lysis":
            fate = "opened" if e["cause"] == "pore" else "lysed"
            fates[e["key"]] = (fate, e["time_s"], e.get("clock_H"))
        elif e["kind"] == "fission" and e.get("outcome") == "split":
            fates[e["parent"]] = ("split", e["time_s"], e.get("parent_clock_H"))
    out = []
    living = {int(k): int(s) for s, k in enumerate(state.keys) if state.alive[s]}
    for key, counter, _, energy, drawn in state.draws:
        fate, time, clock = fates.get(key, ("alive", state.t, None))
        if fate == "alive":
            clock = float(state.H[living[key]]) if key in living else None
        out.append({"key": int(key), "counter": int(counter), "threshold_E": energy,
                    "drawn_s": drawn, "fate": fate, "time_s": time, "clock_H": clock})  # fmt: skip
    return out


def _permeating_arrays(state, ys, alive, extras):
    """FR-39 Phase B's rows (FORMAT_RATE_EQUATIONS.md): each slot's V, R, A_proj, α and σ (SI; 0 in
    an empty slot), the water channel's heat, ∫J_w dt and the volume released, cumulative."""
    p, shape = state.p, state.shape
    x = ys[:, shape.volume_at : shape.volume_at + shape.K]  # [rows, K]
    if shape.population:
        block = ys[:, p.P : p.P + shape.blocks].reshape((len(ys), shape.K, shape.V))
        full = np.zeros((len(ys), shape.K, p.P)) + ys[:, None, : p.P]
        full[:, :, shape.places] += block
    else:
        full = ys[:, None, : p.P]
    safe = np.where(alive, x, 1.0)
    radii = None  # landing 2: each slot's pore radius (0 closed) in its projected area
    if p.episodes:
        width = shape.episode_width
        radii = ys[:, shape.episode_at : shape.episode_at + shape.K * width:width] * p.r_min
    with np.errstate(divide="ignore", invalid="ignore"):  # an empty slot's, masked below
        _, volume, radius, area_proj, alpha = p.vesicle_shape(full, safe, np, radii)
        sigma = area_elasticity.tension(alpha, p.modulus, np)

    def living(values):
        return np.where(alive, values, 0.0)

    return {
        "volume_m3": living(volume),
        "radius_m": living(radius),
        "projected_area_m2": living(area_proj),
        "dilation": living(alpha),
        "tension_N_per_m": living(sigma),
        "water_heat_kT": ys[:, shape.water_at + 1],
        "water_in_m3": ys[:, shape.water_at] / p.rho0,
        "volume_released_m3": np.asarray([e["volume_out"] for e in extras]) / p.rho0,
    }


def _episode_arrays(state, ys, extras):
    """Landing 2's rows (FORMAT_RATE_EQUATIONS.md): each slot's pore radius r (NaN while closed)
    and counter, and the episodes' books, cumulative and summed over the slots: ∫Q dt (m³), the
    friction's, convection's and diffusion's heats (inside heat_kT and continuous_heat_kT), and
    each lumen place's leaked count by convection and by diffusion; with amendment 5's terms, the
    steps and crossings each row carries and each moiety's net loss to the sinks."""
    p, shape = state.p, state.shape
    width, S = shape.episode_width, shape.S
    blocks = ys[:, shape.episode_at : shape.episode_at + shape.K * width].reshape(
        (len(ys), shape.K, width))
    opened = np.stack([e["open"] for e in extras])
    base = len(EPISODE)
    return {
        "pore_radius_m": np.where(opened, blocks[:, :, 0] * p.r_min, np.nan),
        "pore_counter": np.stack([e["counter"] for e in extras]),
        "accepted_steps": np.asarray([e["accepted"] for e in extras], dtype=np.int64),
        "crossings": np.asarray([e["crossings"] for e in extras], dtype=np.int64),
        "moiety_out": np.stack([r[6] for r in state.rows]),  # out_m, by `moieties.names`
        "pore_out_m3": blocks[:, :, EPISODE.index("pore_out")].sum(axis=1) / p.rho0,
        "friction_heat_kT": blocks[:, :, EPISODE.index("friction_heat")].sum(axis=1),
        "convection_heat_kT": blocks[:, :, EPISODE.index("convection_heat")].sum(axis=1),
        "diffusion_heat_kT": blocks[:, :, EPISODE.index("diffusion_heat")].sum(axis=1),
        "leaked_convective": blocks[:, :, base : base + S].sum(axis=1),
        "leaked_diffusive": blocks[:, :, base + S : base + 2 * S].sum(axis=1),
    }


def rounding_tolerance(state, magnitude, terms):
    """A linear book's tolerance in an episode world, relative to its scale (the laws sheet's
    amendment 5, §A5.1): max(1e-12, ε·(4N + 2n_c)·S), ε = 2⁻⁵², N the run's accepted steps, S =
    `magnitude` the book's components' largest total over its scale at the rows, n_c = `terms` the
    number of terms in the book's total. Each accepted step adds the method's six terms onto every
    component one at a time, each addition rounding by at most half an ulp of its partial sum: 3ε·S
    a step, and 4 for a step's total above S by up to a third; forming each of the two totals from
    the records adds (n_c + 1)·(ε/2)·S. The fixed 1e-12 is its floor, so a short run is judged as
    before (an episode takes about 5·10⁴ steps at rtol 1e-13)."""
    return max(1e-12, EPS * (4.0 * state.accepted + 2.0 * terms) * magnitude)


def _volume_book(state):
    """FR-39 Phase B: Σ_living V(t) + V released − Σ V(0) = ∫J_w dt at every row (and, in an episode
    world, + ∫Q dt), a linear invariant that the exact Jacobian keeps to rounding: its largest gap
    relative to max(1, Σ V(0)) in the volume count, against 1e-12, the moieties' tolerance, and in
    an episode world against rounding_tolerance (static dispatch: no other world's book moves)."""
    shape, p = state.shape, state.p
    totals, flows, sizes = [], [], []
    for _, _, y, alive, _, _, _, extra in state.rows:
        x = np.asarray(shape.volumes(y))
        if p.episodes:  # landing 2: with each slot's ρ0·∫Q, what left through its pores
            out = [float(v) for v in shape.episode_block(np.asarray(y))[:, 1]]
            parts = [*np.where(alive, x, 0.0), extra["volume_out"], *out]
            totals.append(math.fsum(parts))
        else:
            parts = [*np.where(alive, x, 0.0), extra["volume_out"]]
            totals.append(math.fsum(np.where(alive, x, 0.0)) + extra["volume_out"])
        flows.append(float(y[shape.water_at]))
        sizes.append(math.fsum(abs(float(v)) for v in parts) + abs(flows[-1]))
    totals, flows = np.asarray(totals), np.asarray(flows)
    scale = max(1.0, abs(totals[0]))
    gap = np.abs((totals - totals[0]) - flows) / scale
    identity = "sum of the living V(t) + V released - sum of V(0) = the integral of J_w"
    extra, tolerance = {}, 1e-12
    if p.episodes:  # landing 2: with what left through the pores, the integral of Q
        identity = ("sum of the living V(t) + V released + the integral of Q - sum of V(0) = the "
                    "integral of J_w")  # fmt: skip
        # amendment 5, §A5.1: n_c the terms of the total as the records give them, at the row
        # with the most: each living vesicle's V, the volume released, ∫Q summed over the slots
        # and ∫J_w
        extra = {"magnitude": max(sizes, default=0.0) / scale, "terms": _living(state) + 3,
                 "accepted_steps": int(state.accepted)}  # fmt: skip
        tolerance = rounding_tolerance(state, extra["magnitude"], extra["terms"])
    return {
        **extra,
        "identity": identity,
        "founder_volume_m3": [float(v) for v in shape.founder_m3],  # each founder's V₀, exactly
        "initial_m3": float(totals[0] / p.rho0),
        "water_in_m3": float(flows[-1] / p.rho0),
        "released_m3": float(state.rows[-1][7]["volume_out"] / p.rho0),
        "largest_relative_gap": float(gap.max(initial=0.0)),
        "tolerance": tolerance,
        "closes": bool(gap.max(initial=0.0) <= tolerance),
    }


def _books(state):
    """The closure (§2.2) and the moieties (§2.4) at every row."""
    p, shape, x = state.p, state.shape, state.x
    f = np.asarray([shape.free_energy(r[2], r[3], state.prog["free_energy"],
                                      state.prog.get("mechanics_energy"))
                    for r in state.rows])  # fmt: skip
    ys = np.stack([r[2] for r in state.rows])
    booked = np.asarray([r[5] for r in state.rows], dtype=np.float64)
    heat = ys[:, shape.heat_at] + booked[:, 0]
    work = ys[:, shape.heat_at + 1] + booked[:, 1] + booked[:, 2] + booked[:, 3] + booked[:, 5]
    sink = booked[:, 4]
    residual = (f - f[0]) - (work - heat - sink)
    scale = np.abs(ys[:, shape.heat_at]) + np.abs(ys[:, shape.heat_at + 1])
    events = np.abs(booked).sum(axis=1)
    tolerance = 100 * x.rtol * np.maximum(1.0, scale + events) + 64 * EPS * (
        np.abs(f) + abs(f[0]) + events
    )
    totals, sizes = [], []
    weights = np.abs(p.moieties)
    for _, _, y, alive, _, _, out, _ in state.rows:
        pool, slots, supplied = shape.split(y)[:3]
        total = p.moieties @ pool - p.moieties @ supplied + out
        size = weights @ np.abs(pool) + weights @ np.abs(supplied) + np.abs(out)
        if shape.population:
            full = np.zeros((shape.K, p.P))
            full[:, shape.places] = slots
            total = total + p.moieties @ full[alive].sum(axis=0)
            size = size + weights @ np.abs(full[alive]).sum(axis=0)
        totals.append(total)
        sizes.append(size)
    totals = np.asarray(totals)
    drift = np.abs(totals - totals[0]) / np.maximum(1.0, np.abs(totals[0]))
    ledger = {
        "free_energy_kT": f.tolist(),
        "residual_kT": residual.tolist(),
        "tolerance_kT": tolerance.tolist(),
        "closes": bool(np.all(np.abs(residual) <= tolerance)),
    }
    moiety = {
        "names": list(p.moiety_names),
        "largest_relative_drift": float(drift.max(initial=0.0)),
        "tolerance": 1e-12,
        "closes": bool(drift.max(initial=0.0) <= 1e-12),
    }
    if p.episodes:  # FR-39 Phase B, landing 2 (amendment 5, §A5.1): each moiety to its rounding
        moiety |= _episode_moieties(state, totals, drift, np.asarray(sizes))
    return ledger, moiety


def _living(state):
    """The most vesicles living at any row: a total's terms over the living vesicles, at the row
    with the most (amendment 5, §A5.1's n_c)."""
    return max((int(np.count_nonzero(r[3])) for r in state.rows), default=0)


def _episode_moieties(state, totals, drift, sizes):
    """Amendment 5, §A5.1's moiety book of an episode world: each moiety m held at every row to
    rounding_tolerance, with S_m the largest of Σ|a_m,i n_i| + Σ|a_m,i supplied_i| + |out_m| over
    the rows, over max(1, |T_m(0)|), and n_c the terms of its total as the records give them, at
    the row with the most: every pool place and every living vesicle's places (a single lineage's
    every place), each held place's supply and the sinks' loss. `tolerance` is then the smallest of
    the moieties' tolerances, and `closes` each moiety's own."""
    p, shape = state.p, state.shape
    places = len(p.world.places)
    vesicles = int(shape.pool_place[:places].sum()) + _living(state) * shape.V
    terms = (vesicles if shape.population else places) + int(np.asarray(p.held[:places]).sum()) + 1
    scale = np.maximum(1.0, np.abs(totals[0]))
    by_moiety, closes = [], True
    for m, name in enumerate(p.moiety_names):
        magnitude = float(np.max(sizes[:, m]) / scale[m])
        tolerance = rounding_tolerance(state, magnitude, terms)
        worst = float(drift[:, m].max(initial=0.0))
        closes = closes and worst <= tolerance
        by_moiety.append({"name": name, "largest_relative_drift": worst, "magnitude": magnitude,
                          "terms": terms, "tolerance": tolerance})  # fmt: skip
    return {"tolerance": min(m["tolerance"] for m in by_moiety), "closes": bool(closes),
            "accepted_steps": int(state.accepted), "by_moiety": by_moiety}  # fmt: skip


def components(spec):
    """The registered IDs the definition uses: the world's (its mechanics among them, FR-39 Phase
    B), and this representation."""
    out = model.components(spec)
    mechanics = spec.model.world.mechanics
    if mechanics is not None:
        out = {**out, "laws": [*out["laws"], *(law_id for law_id, _ in mechanics)]}
    return {**out, "representation": RATE_EQUATIONS}


def is_representation(spec):
    return isinstance(spec.execution, RepresentationExecution)


def simulation_spec(model_spec, experiment, execution):
    return SimulationSpec(model_spec, experiment, execution)


# ------------------------------------------------------------------ records

RUN_FORMAT = "cells.rate_equations_run@1"
PERMEATING_FORMULAS = {  # FR-39 Phase B: written into a run's record only where its world uses them
    "permeating": "V a coordinate per vesicle, as x = rho0 V; F_cont adds F_lumen(N_L, V) + "
    "F_el(alpha; A_ref); dV/dt = J_w = A_proj L_p (Delta pi - 2 sigma / R) (numerics/osmotic_water"
    "'s flux law); Q gains J_w (Delta pi - 2 sigma / R) / k_BT; sigma = K max(0, alpha) is the "
    "pore law's tension and sigma_max's; restarts at alpha = 0; stops outside_domain at alpha = "
    "alpha_max or sum c_in = 0.25 M; the volume book sum V(t) + V released - sum V(0) = the "
    "integral of J_w",
}
NO_LIMIT_HOOK = {  # the representation's rule for what declares no limit kernel (§1.4)
    BILAYER_GEOMETRY: {"rule": FORMULAS["geometry"]},
    PORE_NUCLEATION: PORE_LIMIT,
    PRESCRIBED_SHELL: {"rule": FR47_FORMULAS["shell"]},  # FR-47
    # FR-39 Phase B: laws of this representation alone (no exact form to take a limit of)
    PERMEATING_LUMEN: {"rule": "this representation's own law: no exact form (" +
                       PERMEATING_FORMULAS["permeating"] + ")"},
    AREA_ELASTICITY: {"rule": "this representation's own law: no exact form"},
    PORE_EPISODE: {"rule": "this representation's own law: no exact form (the open pore's radius "
                   "is a coordinate of the rate equations alone)"},  # landing 2
}


def fr47_paths(spec):
    """The FR-47 paths a (d) run's world uses: the shell, its washes, E2 and the gate."""
    world, experiment = spec.model.world, spec.experiment
    out = []
    if world.geometry is not None and world.geometry[0] == PRESCRIBED_SHELL:
        out.append("shell")
    if any(s.kind in WASHES for s in experiment.schedules):
        out.append("washes")
    if any(e2_places(world, experiment, spec.execution.min_count)):
        out.append("e2")
    if world.rate_factor is not None and world.rate_factor[0] == GATE_FACTOR:
        out.append("gate")
    return out


def qualification_of(spec):
    """FR-47's status for one run's record, or None: the deterministic shell paths are qualified:
    FR-47's independent check passed at its registered tag (D373), and each run that uses them
    records that status. Written only where a world uses them, so no other run's record moves."""
    paths = fr47_paths(spec)
    if not paths:
        return None
    return {"status": FR47_STATUS, "protocol": FR47_PROTOCOL, "paths": paths}


def formulas_of(spec):
    """The representation's formulas for one run's record: FORMULAS, and FR-47's only where the
    world uses them (a shell, a wash, an E2 place), so no other run's record moves."""
    out = dict(FORMULAS)
    for path in fr47_paths(spec):
        if path in FR47_FORMULAS:
            out[path] = FR47_FORMULAS[path]
    if spec.model.world.conventions.lumen_volume == PERMEATING:  # FR-39 Phase B, only there
        out |= PERMEATING_FORMULAS
    if pore_episode.declared(spec.model.world) is not None:  # landing 2, only there
        out |= {f"pore_episode.{name}": text for name, text in pore_episode.FORMULAS.items()}
    return out


def statuses_of(spec):
    """The lifecycle a run's record states: STATUSES, and a permeating world's own, which adds
    the laws' domain stop (FR-39 Phase B; FR-47's precedent: no other run's record moves)."""
    if spec.model.world.conventions.lumen_volume == PERMEATING:
        return list(PERMEATING_STATUSES)
    return list(STATUSES)


def mechanics_block(spec, run):
    """run.json's `mechanics` (FR-39 Phase B): the declared laws and values, the derived constants,
    the domains and the volume book."""
    world = spec.model.world
    rho, ratio, lp, kT, v0 = permeating_lumen.constants(world)
    registry = law_registry.active()
    laws = {law_id: registry.lookup(law_id).data_to_dict(data)
            for law_id, data in world.mechanics}  # fmt: skip
    out = {
        "laws": laws,
        "units": {**permeating_lumen.UNITS, "area_modulus_N_per_m": "N/m"},
        "derived": {"rho0_per_m3": rho, "outside_over_standard": ratio, "kT_J": kT,
                    "sigma_max_N_per_m": world.geometry[1]["sigma_max_N_per_m"][0],
                    "founder_reduced_volume": v0},  # fmt: skip
        "domain": {"alpha_max": area_elasticity.ALPHA_MAX,
                   "dilute_bound_M": permeating_lumen.DILUTE_BOUND_M},  # fmt: skip
        "volume": run.volume,
        "reads": "rows.npz: volume_m3, radius_m, projected_area_m2, dilation and tension_N_per_m "
        "per slot; water_heat_kT, water_in_m3 and volume_released_m3 cumulative; heat_kT and "
        "continuous_heat_kT include the water's heat",
    }
    if pore_episode.declared(world) is not None:  # landing 2: the episode's constants and rows
        _, gamma, e_a, eta = pore_nucleation.parameters(world)
        out["units"] |= pore_episode.UNITS
        out["derived"] |= {"line_tension_N": gamma,
                           "membrane_viscosity_Pa_s_m": pore_nucleation.eta_m(
                               world.units.temperature_K, e_a, eta)}  # fmt: skip
        out["domain"] |= {"reynolds_max": pore_episode.declared(world)["reynolds_max"][0],
                          "burst_radius_over_R": pore_episode.TERMINAL_FRACTION}  # fmt: skip
        out["reads"] += (
            "; an episode world's rows add pore_radius_m (NaN closed) and pore_counter per slot, "
            "and pore_out_m3, friction_heat_kT, convection_heat_kT, diffusion_heat_kT, "
            "leaked_convective and leaked_diffusive (by lumen place) cumulative; statistics."
            "pores.episodes holds each episode"
        )
    return out


def write_run(directory, run, *, provenance=None):
    """run.json and rows.npz (validation/assembly_lineages_v2/FORMAT_RATE_EQUATIONS.md)."""
    import json
    from pathlib import Path

    from cells.models.assembly_lineages_v2 import conventions as conventions_rules
    from cells.models.assembly_lineages_v2 import records as exact_records
    from cells.models.assembly_lineages_v2 import spec as spec_rules

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    spec = run.spec
    world = spec.model.world
    used = components(spec)
    registry = law_registry.active()
    laws = []
    for law_id in used["laws"]:
        formulas = getattr(registry.lookup(law_id), "limit_formulas", None)
        laws.append({**exact_records._law(law_id),
                     "limit_formulas": formulas or NO_LIMIT_HOOK[law_id]})  # fmt: skip
    block = execution_to_dict(spec.execution)["representation"]
    qualification = qualification_of(spec)  # FR-47: qualified: its independent check passed (D373)
    record = {
        "format": RUN_FORMAT,
        "world": spec_rules.world_id(world),
        "model": MODEL_ID,
        "engine_models": used,
        "definition_sha256": spec.fingerprint,
        "representation": {
            **block,
            "formulas": formulas_of(spec),
            "statuses": statuses_of(spec),
            "not_applicable": list(NOT_APPLICABLE),
            "statistics": run.statistics,
            **({"qualification": qualification} if qualification else {}),
        },
        "conventions": conventions_rules.to_dict(world.conventions),
        "laws": laws,
        "status": run.status,
        "events": run.events,
        "ledger": run.ledger,
        "moieties": run.moieties,
        "dissipation": run.dissipation,
        "check": run.check,
        "rows": {"count": int(run.rows["row_time_s"].shape[0]),
                 "kinds": run.rows["row_kind"].tolist(),
                 "places": [p.name for p in world.places]},
        "timings": run.timings,
        "provenance": provenance,
    }  # fmt: skip
    if world.hazard is not None:  # S3: the pore law's block, as an exact run's (pore_clock.block)
        ruptures = [e for e in run.events if e.get("cause") == "pore"]
        causes = {}
        for e in run.events:
            if e["kind"] == "lysis":
                causes[e["cause"]] = causes.get(e["cause"], 0) + 1
        record["pores"] = pore_clock.block(spec, ruptures, causes)
        record["pores"]["reads"] = (
            "this representation's ruptures are its lysis events with cause pore: each one's heat "
            "is opening_heat_kT + release_heat_kT, its work work_kT (the hold's column; 0 with "
            "sigma from F) + release_reservoir_work_kT; the opening's delta_F_kT cancels across "
            "the two; clock_H is H at the located crossing, threshold_E its E"
        )
    if spec.experiment.tension_holds:
        record["tension_hold"] = pore_clock.holds_block(spec)
    if world.mechanics is not None:  # FR-39 Phase B: written only where declared
        record["mechanics"] = mechanics_block(spec, run)
    text = json.dumps(record, indent=1, sort_keys=True, default=float)
    (out / "run.json").write_text(text + "\n")
    np.savez(out / "rows.npz", **{k: np.asarray(v) for k, v in run.rows.items()})
    return out
