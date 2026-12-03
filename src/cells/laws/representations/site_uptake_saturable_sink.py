"""cells.operator_representation.site_uptake_saturable_sink@1: static QSS reduction of site binding
and internalisation to saturable patch uptake (docs/STATIC_LOD_CONTRACT_DESIGN.md, D142, D175,
D299 item 4, D301, D454 B3 item 2, D462).

Pairs ``cells.operator.site_occupancy@1`` (detailed single-occupancy site binding plus
site-conserving internalisation) with ``cells.operator.scheduled_species_exchange@1``
(``direction="import"``, ``law="saturable"``) through one physical parameter interface, a
definition-time validity envelope (E1-E4), named refusals, and static host-side lowering before
compilation.

Exact fine-to-coarse QSS parameter map (Segel & Slemrod 1989; ``docs/SITE_OCCUPANCY_DESIGN.md``
Appendix A.5) over the union of ``binding`` (``m_b``) and ``internalisation`` (``m_i``) schedule
breakpoints ``t_e``:

    S = alpha * nu * N / N_f                           (N_f = 602,214,076 sites/fmol, exact)
    a_e = m_{i,e} * k_int * S                          [fmol/s]
    V_{max,e} = a_e / A_p                              [fmol s^-1 m^-2]
    K_{M,e} = (m_{b,e} k_off + m_{i,e} k_int) / (m_{b,e} k_on)     if m_{b,e} > 0
            = (k_off + k_int) / k_on                               if m_{b,e} = m_{i,e} = 0

Inert law module (``CORE_SEAMS_DESIGN.md`` §8.2): imports from Cells only through
``cells.modules`` and declares its one ``LAW`` at module level for the law registry loader.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass

from cells.modules import Citation, CitedWork, ConfigError, OperatorRepresentation

LAW_ID = "cells.operator_representation.site_uptake_saturable_sink@1"
COMPOSITE_MODEL = "cells.model.resolved_pump_composite@1"
FINE_OPERATOR = "cells.operator.site_occupancy@1"
COARSE_OPERATOR = "cells.operator.scheduled_species_exchange@1"
SCOPE_KIND = "patch_saturable_uptake"
TEST = "tests/unit/test_static_lod_site_sink_runs.py"

SITES_PER_FMOL = 602_214_076.0  # Exact SI 2019: N_A * 1e-15 mol.
QUALIFIED_MAX_EPSILON = 0.05
QUALIFIED_MIN_RELAXATIONS = 10.0
TRACE_LIMIT = 1e-6
TRACE_RTOL = 1e-12

# ------------------------------------------------------------------ named refusals (§4)

EMPTY_REPRESENTATIONS = "EMPTY_REPRESENTATIONS"
UNKNOWN_REPRESENTATION_LAW = "UNKNOWN_REPRESENTATION_LAW"
INVALID_REPRESENTATION_SCHEMA = "INVALID_REPRESENTATION_SCHEMA"
RUNTIME_SWITCHING_UNSUPPORTED = "RUNTIME_SWITCHING_UNSUPPORTED"
INVALID_ENVELOPE_BOUNDS = "INVALID_ENVELOPE_BOUNDS"
EMPTY_OR_DUPLICATE_POPULATIONS = "EMPTY_OR_DUPLICATE_POPULATIONS"
UNKNOWN_REDUCED_POPULATION = "UNKNOWN_REDUCED_POPULATION"
NON_PATCH_OUTWARD_OWNER = "NON_PATCH_OUTWARD_OWNER"
MISSING_INTERNALISATION = "MISSING_INTERNALISATION"
COMPARTMENT_FACING_REDUCED = "COMPARTMENT_FACING_REDUCED"
HELD_BATH_FACING_REDUCED = "HELD_BATH_FACING_REDUCED"
SHARED_SITE_SET_REDUCED = "SHARED_SITE_SET_REDUCED"
DYNAMIC_AREA_UNSUPPORTED = "DYNAMIC_AREA_UNSUPPORTED"
REPLACED_SLOT_UNSUPPORTED = "REPLACED_SLOT_UNSUPPORTED"
SPECIES_MISMATCH = "SPECIES_MISMATCH"
ENVELOPE_EPSILON_EXCEEDED = "ENVELOPE_EPSILON_EXCEEDED"
ENVELOPE_RELAXATION_TOO_SLOW = "ENVELOPE_RELAXATION_TOO_SLOW"
ENVELOPE_INITIAL_MISMATCH = "ENVELOPE_INITIAL_MISMATCH"
ENVELOPE_BINDING_OFF_WITH_UPTAKE = "ENVELOPE_BINDING_OFF_WITH_UPTAKE"
REPRESENTATION_CONFLICT = "REPRESENTATION_CONFLICT"
UNSUPPORTED_READOUT = "UNSUPPORTED_READOUT"

REFUSALS = (
    EMPTY_REPRESENTATIONS,
    UNKNOWN_REPRESENTATION_LAW,
    INVALID_REPRESENTATION_SCHEMA,
    RUNTIME_SWITCHING_UNSUPPORTED,
    INVALID_ENVELOPE_BOUNDS,
    EMPTY_OR_DUPLICATE_POPULATIONS,
    UNKNOWN_REDUCED_POPULATION,
    NON_PATCH_OUTWARD_OWNER,
    MISSING_INTERNALISATION,
    COMPARTMENT_FACING_REDUCED,
    HELD_BATH_FACING_REDUCED,
    SHARED_SITE_SET_REDUCED,
    DYNAMIC_AREA_UNSUPPORTED,
    REPLACED_SLOT_UNSUPPORTED,
    SPECIES_MISMATCH,
    ENVELOPE_EPSILON_EXCEEDED,
    ENVELOPE_RELAXATION_TOO_SLOW,
    ENVELOPE_INITIAL_MISMATCH,
    ENVELOPE_BINDING_OFF_WITH_UPTAKE,
    REPRESENTATION_CONFLICT,
    UNSUPPORTED_READOUT,
)

ENTRY_KEYS = frozenset({"law", "populations", "envelope"})
ENVELOPE_KEYS = frozenset({"max_epsilon", "min_horizon_relaxations", "provenance"})
RUNTIME_SWITCH_KEYS = frozenset(
    {
        "switch",
        "switch_at",
        "switch_time",
        "switch_times",
        "runtime_switch",
        "dynamic",
        "schedule",
        "mode",
        "trigger",
        "threshold",
        "adaptive",
    }
)

REFUSED_READOUT_COLUMNS = (
    "site_free_increment_fmol",
    "site_bound_increment_fmol",
    "site_bound_net_fmol",
    "site_internalised_fmol",
    "site_dissipated_energy_pJ",
    "site_outside_dissipated_energy_pJ",
    "site_work_pJ",
    "site_energy_magnitude_pJ",
    "site_occupancy",
    "site_binding_rate_fmol_per_s",
    "site_internalisation_rate_fmol_per_s",
)

READOUTS = (
    "outside and cell free-ligand amounts n_o(t), n_c(t) [fmol] and concentrations [mM]",
    "cumulative saturable import moved amount (exchange_moved_fmol) [fmol]",
    "coarse signed exchange work (exchange_work_pJ) closing Delta G_nodes - W_ex = 0",
    "envelope summary metrics epsilon_0, epsilon_cap, initial_mismatch (per node and per "
    "population), and switch_bolus (per node)",
)
REFUSED_READOUTS = (
    "site-internal pools (R, B) and site_free_increment_fmol / site_bound_increment_fmol",
    "site occupancy theta (site_occupancy) and binding flux J (site_binding_rate_fmol_per_s)",
    "site internalisation rate column (site_internalisation_rate_fmol_per_s)",
    "site free energy G_site and binding heat H (coarse books H = 0, W_ex = Delta G_nodes)",
    "cells.operator.species_regulated_availability@2 site_population R3 coupling readers",
)

PAIR = {
    "detailed": FINE_OPERATOR,
    "coarse": COARSE_OPERATOR,
    "scope": "patch_saturable_uptake keyed by (species, patch) on outward finite non-compartment patches",
    "interface": (
        "one physical parameter declaration on cells.operator.site_occupancy@1 and site_controls: "
        "copies N, sites_per_copy nu, accessible_fraction alpha, k_on, k_off, k_int, "
        "initial_occupancy theta_0, and piecewise-constant binding/internalisation multipliers"
    ),
    "static_reduction": (
        "definition-time lowering only: full reduction drops cells.operator.site_occupancy@1 "
        "completely (zero site_* state/layout leaves); mixed-detail keeps only unreduced populations"
    ),
    "qualification": (
        "independent outside-process SciPy ODE + 60-digit Decimal QSS reference, epsilon "
        "convergence ladder, six planted failures P1-P6, and D148 static-absence verification"
    ),
}

FORMULAS = {
    "capacity": "S = alpha * nu * N / N_f [fmol], N_f = 602,214,076 sites/fmol (exact SI 2019)",
    "parameter_map": (
        "a_e = m_{i,e} * k_int * S [fmol/s]; V_{max,e} = a_e / A_p [fmol s^-1 m^-2]; "
        "K_{M,e} = (m_{b,e} k_off + m_{i,e} k_int) / (m_{b,e} k_on) for m_{b,e} > 0, "
        "and (k_off + k_int) / k_on with V_{max,e} = 0 on idle epochs (m_{b,e} = m_{i,e} = 0)"
    ),
    "e1_collective_epsilon": (
        "epsilon_{node,e} = sum_{k reduced on (L, o)} held_eps_{k,e} <= max_epsilon <= 0.05, "
        "where held_eps_{k,e} = (S_k / V_o) / K_{M,k,e} on uptake-active epochs (m_b > 0, m_i > 0), "
        "max(held_eps_{k,e-1}, (S_k / V_o) / K_{d,k}) on passive-buffer epochs (m_b > 0, m_i = 0), "
        "and retained across subsequent idle epochs (m_b = m_i = 0) because dB/dt = 0 freezes "
        "previously bound ligand (initially idle populations prior to first binding contribute 0)"
    ),
    "e2_relaxation": (
        "Lambda_{min,k,e} * dt_e = (m_{b,e} k_off + m_{i,e} k_int) * dt_e "
        ">= min_horizon_relaxations >= 10.0"
    ),
    "e3_initial_qss": (
        "delta_{init,node} + switch_bolus_node <= epsilon_node = max_e epsilon_{node,e}, where "
        "delta_{init,node} = sum_k |B_{0,k} - B_{qss,k}(c_{0,o})| / n_{0,o} "
        "(theta_{qss,k} = c_{0,o}/(K_{M,k,0} + c_{0,o}) when m_{b,k,0} > 0; "
        "theta_{qss,k} = theta_{0,k} and delta = 0 when idle across the whole horizon; "
        "theta_{qss,k} = 0 and delta = B_{0,k}/n_{0,o} when idle at t = 0 and activating later; "
        "refused if n_{0,o} = 0 and any |B_{0,k} - B_{qss,k}(0)| > 0), and "
        "switch_bolus_node = sum_k sum_{e >= 1, m_{b,k,e} > 0, m_{i,k,e} > 0} "
        "max(0, held_eps_{k,e-1} - (S_k / V_o) / K_{M,k,e}) bounds cumulative downward-B_qss "
        "boluses from K_M-increasing epoch switches"
    ),
    "e4_activity_and_trace": (
        "m_{b,e} > 0 whenever m_{i,e} > 0; neutral impermeant ligand; "
        "c_declared >= trace_mM * (1 - 1e-12); trace_mM <= 1e-6 * K_d"
    ),
}


def refusal(code, detail):
    """Build a named ConfigError: ``<LAW_ID>: <code>: <detail>``."""
    return ConfigError(f"{LAW_ID}: {code}: {detail}")


# ------------------------------------------------------------------ immutable declaration records


@dataclass(frozen=True)
class RepresentationEnvelope:
    """Declared validity envelope bounds and provenance for one representation entry."""

    max_epsilon: float
    min_horizon_relaxations: float
    provenance: str

    def to_dict(self):
        return {
            "max_epsilon": self.max_epsilon,
            "min_horizon_relaxations": self.min_horizon_relaxations,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class RepresentationDeclaration:
    """One parsed entry of ``model.representations``."""

    law: str
    populations: tuple[str, ...]
    envelope: RepresentationEnvelope

    def to_dict(self):
        return {
            "law": self.law,
            "populations": list(self.populations),
            "envelope": self.envelope.to_dict(),
        }


@dataclass(frozen=True)
class EpochParameters:
    """One piecewise-constant epoch of the fine-to-coarse QSS map."""

    time: float
    dt_epoch: float
    m_b: float
    m_i: float
    a_fmol_s: float
    v_max: float
    k_m: float
    lambda_min: float


@dataclass(frozen=True)
class LoweredSaturableRoute:
    """Host-side lowered route specification handed back to pump_composite_spec."""

    route_id: str
    population_id: str
    species_id: str
    catalogue: tuple | None
    evidence: str | None
    patch_id: str
    cell_id: str
    outside_id: str
    changes: tuple  # ((time, (v_max, k_m)), ...)


@dataclass(frozen=True)
class PopulationMetrics:
    """Per-population envelope diagnostics recorded in run summaries."""

    population_id: str
    species: str
    patch: str
    outside: str
    s_fmol: float
    epsilon_0: float
    epsilon_cap: float
    initial_mismatch: float
    min_relaxations: float | None
    lowered_route_id: str

    def to_dict(self):
        return {
            "species": self.species,
            "patch": self.patch,
            "outside": self.outside,
            "S_fmol": self.s_fmol,
            "epsilon_0": self.epsilon_0,
            "epsilon_cap": self.epsilon_cap,
            "initial_mismatch": self.initial_mismatch,
            "min_relaxations": self.min_relaxations,
            "lowered_route_id": self.lowered_route_id,
        }


@dataclass(frozen=True)
class NodeMetrics:
    """Per-(species, outside_node) collective envelope diagnostics recorded in run summaries."""

    species: str
    outside: str
    epsilon_0: float
    epsilon_cap: float
    initial_mismatch: float
    switch_bolus: float
    populations: tuple[str, ...]

    def to_dict(self):
        return {
            "species": self.species,
            "outside": self.outside,
            "epsilon_0": self.epsilon_0,
            "epsilon_cap": self.epsilon_cap,
            "initial_mismatch": self.initial_mismatch,
            "switch_bolus": self.switch_bolus,
            "populations": list(self.populations),
        }


@dataclass(frozen=True)
class RepresentationSummary:
    """Immutable per-entry summary record attached to CompositeModel."""

    law: str
    populations: tuple[str, ...]
    envelope: RepresentationEnvelope
    mode: str  # "full" or "mixed"
    epsilon_0: float
    epsilon_cap: float
    min_relaxations: float | None
    max_initial_mismatch: float
    per_population: tuple[PopulationMetrics, ...]
    per_node: tuple[NodeMetrics, ...]

    def to_dict(self):
        return {
            "law": self.law,
            "populations": list(self.populations),
            "envelope": self.envelope.to_dict(),
            "mode": self.mode,
            "epsilon_0": self.epsilon_0,
            "epsilon_cap": self.epsilon_cap,
            "min_relaxations": self.min_relaxations,
            "max_initial_mismatch": self.max_initial_mismatch,
            "per_population": {m.population_id: m.to_dict() for m in self.per_population},
            "per_node": {f"{n.species}@{n.outside}": n.to_dict() for n in self.per_node},
        }


@dataclass(frozen=True)
class LoweringPlan:
    """Complete host-side lowering output for one batch of entries of this law."""

    remaining_population_ids: tuple[str, ...]
    lowered_routes: tuple[LoweredSaturableRoute, ...]
    summaries: tuple[RepresentationSummary, ...]


# ------------------------------------------------------------------ syntax parsing


def _finite_number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise refusal(INVALID_ENVELOPE_BOUNDS, f"{what} must be a finite number")
    return float(value)


def parse_entry(raw):
    """Parse and validate one entry of ``model.representations`` for this law."""
    if not isinstance(raw, dict):
        raise refusal(INVALID_REPRESENTATION_SCHEMA, "each representation entry must be an object")
    switching = sorted(set(raw) & RUNTIME_SWITCH_KEYS)
    if switching:
        raise refusal(
            RUNTIME_SWITCHING_UNSUPPORTED,
            f"runtime switching key(s) {switching} are refused: representation selection is "
            "static at definition time only",
        )
    missing = sorted(ENTRY_KEYS - set(raw))
    extra = sorted(set(raw) - ENTRY_KEYS)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unknown {extra}")
        raise refusal(
            INVALID_REPRESENTATION_SCHEMA,
            "representation entry requires exact keys {law, populations, envelope} ("
            + "; ".join(parts)
            + ")",
        )
    law_id = raw["law"]
    if law_id != LAW_ID:
        raise refusal(UNKNOWN_REPRESENTATION_LAW, f"unexpected law {law_id!r}, expected {LAW_ID!r}")
    raw_pops = raw["populations"]
    if type(raw_pops) is not list or not raw_pops:
        raise refusal(
            EMPTY_OR_DUPLICATE_POPULATIONS,
            "populations must be a non-empty list of site population IDs",
        )
    pops = []
    for pid in raw_pops:
        if not isinstance(pid, str) or not pid.strip():
            raise refusal(
                EMPTY_OR_DUPLICATE_POPULATIONS,
                f"population ID {pid!r} must be a non-empty string",
            )
        pops.append(pid)
    if len(set(pops)) != len(pops):
        seen = set()
        dup = next(p for p in pops if p in seen or seen.add(p))
        raise refusal(
            EMPTY_OR_DUPLICATE_POPULATIONS,
            f"population {dup!r} is listed more than once",
        )
    env = raw["envelope"]
    if not isinstance(env, dict):
        raise refusal(INVALID_REPRESENTATION_SCHEMA, "envelope must be an object")
    env_switching = sorted(set(env) & RUNTIME_SWITCH_KEYS)
    if env_switching:
        raise refusal(
            RUNTIME_SWITCHING_UNSUPPORTED,
            f"runtime switching key(s) {env_switching} inside envelope are refused: "
            "representation selection is static at definition time only",
        )
    env_missing = sorted(ENVELOPE_KEYS - set(env))
    env_extra = sorted(set(env) - ENVELOPE_KEYS)
    if env_missing or env_extra:
        parts = []
        if env_missing:
            parts.append(f"missing {env_missing}")
        if env_extra:
            parts.append(f"unknown {env_extra}")
        raise refusal(
            INVALID_REPRESENTATION_SCHEMA,
            "envelope requires exact keys {max_epsilon, min_horizon_relaxations, provenance} ("
            + "; ".join(parts)
            + ")",
        )
    max_epsilon = _finite_number(env["max_epsilon"], "envelope.max_epsilon")
    if not (0.0 < max_epsilon <= QUALIFIED_MAX_EPSILON):
        raise refusal(
            INVALID_ENVELOPE_BOUNDS,
            f"envelope.max_epsilon={max_epsilon:g} must lie in (0, {QUALIFIED_MAX_EPSILON:g}]",
        )
    min_relax = _finite_number(env["min_horizon_relaxations"], "envelope.min_horizon_relaxations")
    if min_relax < QUALIFIED_MIN_RELAXATIONS:
        raise refusal(
            INVALID_ENVELOPE_BOUNDS,
            f"envelope.min_horizon_relaxations={min_relax:g} must be >= "
            f"{QUALIFIED_MIN_RELAXATIONS:g}",
        )
    provenance = env["provenance"]
    if not isinstance(provenance, str) or not provenance.strip():
        raise refusal(
            INVALID_ENVELOPE_BOUNDS,
            "envelope.provenance must be a non-empty string",
        )
    return RepresentationDeclaration(
        law=law_id,
        populations=tuple(pops),
        envelope=RepresentationEnvelope(
            max_epsilon=max_epsilon,
            min_horizon_relaxations=min_relax,
            provenance=provenance,
        ),
    )


# ------------------------------------------------------------------ exact QSS map (§2.2)


def _step_value(changes, time):
    """Piecewise-constant value of ``changes = ((t_0, v_0), ...)`` in force at ``time``."""
    times = [t for t, _ in changes]
    idx = bisect_right(times, time) - 1
    return changes[max(idx, 0)][1]


def qss_epoch_parameters(
    *,
    copies,
    sites_per_copy,
    accessible_fraction,
    k_on,
    k_off,
    k_int,
    area_m2,
    binding_changes,
    internalisation_changes,
    end_time,
    population_id="<population>",
):
    """Compute accessible capacity ``S`` [fmol] and exact piecewise-constant QSS epoch parameters.

    Returns ``(S_fmol, tuple[EpochParameters, ...])``.
    Raises ``ENVELOPE_BINDING_OFF_WITH_UPTAKE`` whenever ``m_i > 0`` while ``m_b == 0``.
    """
    s_fmol = float(accessible_fraction) * int(sites_per_copy) * float(copies) / SITES_PER_FMOL
    breakpoints = sorted(
        {float(t) for t, _ in binding_changes} | {float(t) for t, _ in internalisation_changes}
    )
    epochs = []
    for idx, t_e in enumerate(breakpoints):
        m_b = float(_step_value(binding_changes, t_e))
        m_i = float(_step_value(internalisation_changes, t_e))
        if m_i > 0.0 and m_b == 0.0:
            raise refusal(
                ENVELOPE_BINDING_OFF_WITH_UPTAKE,
                f"population {population_id} has internalisation multiplier m_i={m_i:g} > 0 "
                f"with binding multiplier m_b=0 at t={t_e:g} s (E4 requires m_b > 0 whenever "
                "m_i > 0)",
            )
        t_next = breakpoints[idx + 1] if idx + 1 < len(breakpoints) else float(end_time)
        dt_epoch = max(0.0, t_next - t_e)
        a_e = m_i * float(k_int) * s_fmol
        v_max = a_e / float(area_m2)
        if m_b > 0.0:
            k_m = (m_b * float(k_off) + m_i * float(k_int)) / (m_b * float(k_on))
        else:
            # Idle epoch: m_b == 0 and m_i == 0 -> V_max = 0, K_M kept positive.
            k_m = (float(k_off) + float(k_int)) / float(k_on)
            v_max = 0.0
        lambda_min = m_b * float(k_off) + m_i * float(k_int)
        epochs.append(
            EpochParameters(
                time=t_e,
                dt_epoch=dt_epoch,
                m_b=m_b,
                m_i=m_i,
                a_fmol_s=a_e,
                v_max=v_max,
                k_m=k_m,
                lambda_min=lambda_min,
            )
        )
    return s_fmol, tuple(epochs)


def check_readout_columns(columns, *, reduced_populations=()):
    """Refuse explicit selection of site-internal readout columns on a reduced scope."""
    if not reduced_populations:
        return
    bad = sorted(set(columns) & set(REFUSED_READOUT_COLUMNS))
    if bad:
        raise refusal(
            UNSUPPORTED_READOUT,
            f"site-internal column(s) {bad} are unsupported on reduced population(s) "
            f"{list(reduced_populations)}",
        )


# ------------------------------------------------------------------ lowering & E1-E4 checks


def _check_neutral_impermeant(model, species_id):
    if species_id not in model.species_ids:
        raise refusal(SPECIES_MISMATCH, f"ligand {species_id!r} is not declared by the model")
    row = list(model.species_ids).index(species_id)
    if model.valence[row] != 0:
        raise refusal(
            SPECIES_MISMATCH,
            f"ligand {species_id!r} has valence {model.valence[row]}; only neutral ligands "
            "(valence 0) are admitted",
        )
    for patch in model.membranes:
        if patch.permeability_m_per_s[row] != 0:
            raise refusal(
                SPECIES_MISMATCH,
                f"ligand {species_id!r} is permeant across membrane {patch.id!r}",
            )
    for junction in model.junctions:
        if junction.permeability_m_per_s[row] != 0:
            raise refusal(
                SPECIES_MISMATCH,
                f"ligand {species_id!r} is permeant across junction {junction.id!r}",
            )
    for channel in model.channels:
        if any(
            i.species_id == species_id and i.relative_permeability != 0
            for i in channel.permeant_ions
        ):
            raise refusal(
                SPECIES_MISMATCH,
                f"ligand {species_id!r} is permeant through channel {channel.id!r}",
            )


def _check_trace_regime(model, ligand, pop, extra_concentrations):
    k_d = pop.k_off / pop.k_on
    if ligand.trace_mM > TRACE_LIMIT * k_d:
        raise refusal(
            SPECIES_MISMATCH,
            f"ligand {ligand.identity.id!r} trace_mM={ligand.trace_mM:g} mM exceeds "
            f"{TRACE_LIMIT:g} * K_d = {TRACE_LIMIT * k_d:g} mM of population {pop.id!r} (E4)",
        )
    row = list(model.species_ids).index(ligand.identity.id)
    threshold = ligand.trace_mM * (1.0 - TRACE_RTOL)
    checks = [
        (f"node {node.id}", node.initial_amount_fmol[row] / node.volume_pL)
        for node in (*model.cells, *model.extracellular)
    ]
    checks += [
        (where, mM) for where, name, mM in extra_concentrations if name == ligand.identity.id
    ]
    for where, conc_mM in checks:
        if conc_mM < threshold:
            raise refusal(
                SPECIES_MISMATCH,
                f"ligand {ligand.identity.id!r} is declared at {conc_mM:g} mM at {where}, below "
                f"its trace_mM={ligand.trace_mM:g} mM (E4)",
            )


def lower_site_uptake(
    base,
    declared_entries,
    rep_entries,
    *,
    compartment_nodes=frozenset(),
    replaced_cells=frozenset(),
    has_dynamic_area=False,
    has_occupant_replacement=False,
    site_population_readers=(),
    extra_concentrations=(),
):
    """Validate E1-E4 and all entity/composition refusals, then produce the static LoweringPlan.

    Parameters
    ----------
    base : SimulationSpec
        Parsed inner model definition.
    declared_entries : Sequence[tuple[str, object, object]]
        ``(operator_law_id, declaration, schedule)`` in declared order before lowering.
    rep_entries : Sequence[RepresentationDeclaration]
        All entries in ``model.representations`` that select ``LAW_ID``.
    compartment_nodes : frozenset[str]
        Outside node IDs owned by ``cells.operator.cell_owned_compartments@1``.
    replaced_cells : frozenset[str]
        Cell slot IDs targeted by replacement operators.
    has_dynamic_area : bool
        True if any declared operator provides ``membrane_area`` in ``VIEW_FIELDS``.
    has_occupant_replacement : bool
        True if ``cells.operator.site_occupant_replacement@1`` is in the composition.
    site_population_readers : Sequence[tuple[str, str, str]]
        ``(coupling_id, population_id, quantity)`` from
        ``cells.operator.species_regulated_availability@2`` site couplings.
    extra_concentrations : Sequence[tuple[str, str, float]]
        ``(where, species_id, concentration_mM)`` from replacement templates, bath schedules, or
        liquid-routing inlets.
    """
    site_entry = next(
        ((decl, sched) for law_id, decl, sched in declared_entries if law_id == FINE_OPERATOR),
        None,
    )
    if site_entry is None:
        first_pop = rep_entries[0].populations[0]
        raise refusal(
            UNKNOWN_REDUCED_POPULATION,
            f"population {first_pop!r} cannot be reduced because {FINE_OPERATOR} is not declared "
            "in model.operators",
        )
    site_decl, site_sched = site_entry
    exchange_entry = next(
        ((decl, sched) for law_id, decl, sched in declared_entries if law_id == COARSE_OPERATOR),
        None,
    )
    existing_exchange = exchange_entry[0] if exchange_entry is not None else None
    existing_exchange_species = (
        {s.id: s for s in existing_exchange.species} if existing_exchange is not None else {}
    )
    used_route_ids = (
        {r.id for r in existing_exchange.routes} if existing_exchange is not None else set()
    )

    m = base.model
    end_time = float(base.experiment.end_time)
    patches = {p.id: p for p in m.membranes}
    outside_nodes = {o.id: o for o in m.extracellular}
    species_index = {sid: idx for idx, sid in enumerate(m.species_ids)}
    ligands_by_id = {lig.identity.id: lig for lig in site_decl.species}
    pops_by_id = {p.id: p for p in site_decl.populations}
    controls_by_key = {(c.population, c.route): c.changes for c in site_sched}

    # Check global composition-level refusals that apply to any reduced population.
    if has_dynamic_area:
        raise refusal(
            DYNAMIC_AREA_UNSUPPORTED,
            "a membrane_area provider is composed; dynamic area scaling would alter "
            "A_cur * V_max != k_int * S, which version 1 refuses",
        )
    if has_occupant_replacement:
        raise refusal(
            REPLACED_SLOT_UNSUPPORTED,
            "cells.operator.site_occupant_replacement@1 is unsupported beside a reduced "
            "site-uptake representation in version 1",
        )

    # Map each reduced population ID to its owning representation entry (already deduplicated).
    reduced_order = []
    entry_of_pop = {}
    for rep in rep_entries:
        for pid in rep.populations:
            if pid in entry_of_pop:
                raise refusal(
                    EMPTY_OR_DUPLICATE_POPULATIONS,
                    f"population {pid!r} is named in multiple representation entries",
                )
            entry_of_pop[pid] = rep
            reduced_order.append(pid)
    reduced_set = frozenset(reduced_order)

    # Check unsupported R3 readouts on any reduced population before lowering.
    for coupling_id, target_pop, quantity in site_population_readers:
        if target_pop in reduced_set:
            raise refusal(
                UNSUPPORTED_READOUT,
                f"cells.operator.species_regulated_availability@2 coupling {coupling_id!r} reads "
                f"site_population {target_pop!r} ({quantity}), which is statically reduced and "
                "carries no site state",
            )

    # Per-population entity validation, QSS parameter map, E2, E3, and E4 checks.
    pop_epochs = {}  # {pid: (pop, patch, outside_node, ligand, s_fmol, epochs, route_id, init_mis, min_rel, theta_qss)}
    for pid in reduced_order:
        if pid not in pops_by_id:
            raise refusal(
                UNKNOWN_REDUCED_POPULATION,
                f"population {pid!r} is not declared by {FINE_OPERATOR}",
            )
        pop = pops_by_id[pid]
        if pop.site_set is not None:
            raise refusal(
                SHARED_SITE_SET_REDUCED,
                f"population {pid!r} belongs to shared site set {pop.site_set!r}; shared site "
                "sets are unsupported for QSS saturable sink reduction",
            )
        if pop.owner_kind != "patch" or pop.facing != "outside":
            raise refusal(
                NON_PATCH_OUTWARD_OWNER,
                f"population {pid!r} sits on {pop.owner_kind} {pop.owner_id!r} facing "
                f"{pop.facing!r}; only outward-facing patch populations may be reduced",
            )
        patch = patches[pop.owner_id]
        outside_node = outside_nodes[patch.outside]
        if outside_node.reservoir:
            raise refusal(
                HELD_BATH_FACING_REDUCED,
                f"population {pid!r} on patch {patch.id!r} faces held bath {outside_node.id!r}; "
                "only finite non-reservoir outside nodes may be reduced",
            )
        if patch.outside in compartment_nodes:
            raise refusal(
                COMPARTMENT_FACING_REDUCED,
                f"population {pid!r} on patch {patch.id!r} faces compartment node "
                f"{patch.outside!r}; compartment-facing populations may not be reduced",
            )
        if (
            pop.internalisation_rate is None
            or pop.internalisation_rate <= 0.0
            or pop.destination != "cell"
        ):
            raise refusal(
                MISSING_INTERNALISATION,
                f"population {pid!r} must declare internalisation with rate_per_s > 0 and "
                "destination='cell' to reduce to saturable uptake",
            )
        if patch.inside in replaced_cells:
            raise refusal(
                REPLACED_SLOT_UNSUPPORTED,
                f"population {pid!r} sits on patch {patch.id!r} of replaced cell slot "
                f"{patch.inside!r}; replaced slots are unsupported in version 1",
            )
        ligand = ligands_by_id[pop.ligand]
        _check_neutral_impermeant(m, pop.ligand)
        _check_trace_regime(m, ligand, pop, extra_concentrations)
        if pop.ligand in existing_exchange_species:
            other = existing_exchange_species[pop.ligand]
            if (other.catalogue, other.evidence) != (
                ligand.identity.catalogue,
                ligand.identity.evidence,
            ):
                raise refusal(
                    SPECIES_MISMATCH,
                    f"ligand {pop.ligand!r} identity on {FINE_OPERATOR} differs from "
                    f"{COARSE_OPERATOR}",
                )

        b_changes = controls_by_key[(pid, "binding")]
        i_changes = controls_by_key[(pid, "internalisation")]
        s_fmol, epochs = qss_epoch_parameters(
            copies=pop.copies,
            sites_per_copy=pop.sites_per_copy,
            accessible_fraction=pop.accessible_fraction,
            k_on=pop.k_on,
            k_off=pop.k_off,
            k_int=pop.internalisation_rate,
            area_m2=patch.area_m2,
            binding_changes=b_changes,
            internalisation_changes=i_changes,
            end_time=end_time,
            population_id=pid,
        )

        # Compute E2/E3 metrics; E1 is checked before E2/E3 so capacity bounds report first.
        min_rel = None
        for ep in epochs:
            if ep.m_i > 0.0 and ep.dt_epoch > 0.0:
                relax = ep.lambda_min * ep.dt_epoch
                min_rel = relax if min_rel is None else min(min_rel, relax)

        row = species_index[pop.ligand]
        n_0 = float(outside_node.initial_amount_fmol[row])
        v_o = float(outside_node.volume_pL)
        c_0 = n_0 / v_o if n_0 > 0.0 else 0.0
        first_binding_ep = next((ep for ep in epochs if ep.m_b > 0.0 and ep.dt_epoch > 0.0), None)
        if epochs[0].m_b > 0.0 and epochs[0].dt_epoch > 0.0:
            km_0 = epochs[0].k_m
            if n_0 > 0.0:
                theta_qss = c_0 / (km_0 + c_0)
                if pop.initial_occupancy == 0.0:
                    # Exact cancellation of c_0 guarantees IEEE-754 monotonicity
                    # (S / V_o) / (K_M + c_0) <= (S / V_o) / K_M for empty starts.
                    initial_mismatch = (s_fmol / v_o) / (km_0 + c_0)
                else:
                    initial_mismatch = s_fmol * abs(pop.initial_occupancy - theta_qss) / n_0
            else:
                theta_qss = 0.0
                abs_b_diff = s_fmol * abs(pop.initial_occupancy - theta_qss)
                initial_mismatch = math.inf if abs_b_diff > 0.0 else 0.0
        elif first_binding_ep is None:
            # Idle across the entire horizon (m_b = m_i = 0): exact zero dynamics in both forms.
            theta_qss = pop.initial_occupancy
            initial_mismatch = 0.0
        else:
            # Idle at t = 0, activates later: empty sites contribute 0 at t = 0 (E1 bounds later
            # binding), while any pre-loaded bound pool can dump once binding activates.
            theta_qss = 0.0
            abs_b_diff = s_fmol * pop.initial_occupancy
            if abs_b_diff == 0.0:
                initial_mismatch = 0.0
            else:
                initial_mismatch = abs_b_diff / n_0 if n_0 > 0.0 else math.inf

        # Deterministic, collision-free route ID for the lowered saturable import route.
        base_route_id = f"lod_site_uptake_{pid}"
        route_id = base_route_id
        suffix = 1
        while route_id in used_route_ids:
            route_id = f"{base_route_id}_{suffix}"
            suffix += 1
        used_route_ids.add(route_id)

        pop_epochs[pid] = (
            pop,
            patch,
            outside_node,
            ligand,
            s_fmol,
            epochs,
            route_id,
            initial_mismatch,
            min_rel,
            theta_qss,
        )

    # E1: Collective & per-population capacity-to-affinity bound per (ligand, outside_node),
    # evaluated chronologically over the union of schedule breakpoints across all reduced
    # populations sharing (L, o). Includes passive-buffer epochs (m_b > 0, m_i = 0, K_M = K_d)
    # and retains held bound-pool capacity across subsequent active -> idle (m_b = 0) epochs
    # because dB/dt = 0 freezes previously bound ligand rather than releasing it. Also tracks
    # cumulative downward-B_qss switching boluses across K_M-increasing transitions for E3.
    # Unreduced fine populations on the same node retain their explicit bound state in both
    # fine and coarse worlds and are outside the reduced E1 sum.
    node_groups = {}  # {(ligand, outside_id): [pid, ...]}
    for pid in reduced_order:
        pop, patch, *_ = pop_epochs[pid]
        node_groups.setdefault((pop.ligand, patch.outside), []).append(pid)

    pop_eps_0 = {}
    pop_eps_cap = {}
    pop_switch_bolus = {}
    node_metrics_map = {}
    for (ligand_id, outside_id), group_pids in node_groups.items():
        outside_node = outside_nodes[outside_id]
        v_o = float(outside_node.volume_pL)
        row = species_index[ligand_id]
        n_0 = float(outside_node.initial_amount_fmol[row])
        c_0 = n_0 / v_o if n_0 > 0.0 else 0.0

        # Per-population epsilon_0 and binding-active (m_b > 0) epoch epsilon_cap.
        eps_0_sum = 0.0
        union_times = set()
        for pid in group_pids:
            _, _, _, _, s_fmol, epochs, _, _, _, _ = pop_epochs[pid]
            e0 = (
                (s_fmol / v_o) / (epochs[0].k_m + c_0)
                if epochs[0].m_b > 0.0 and epochs[0].dt_epoch > 0.0
                else 0.0
            )
            pop_eps_0[pid] = e0
            eps_0_sum += e0
            active_caps = [
                (s_fmol / v_o) / ep.k_m for ep in epochs if ep.m_b > 0.0 and ep.dt_epoch > 0.0
            ]
            pop_eps_cap[pid] = max(active_caps, default=0.0)
            pop_switch_bolus[pid] = 0.0
            for ep in epochs:
                if ep.time < end_time:
                    union_times.add(ep.time)

        sorted_times = sorted(union_times)
        node_eps_cap = 0.0
        held_eps = {pid: 0.0 for pid in group_pids}
        for t_u in sorted_times:
            active_pids = []
            frozen_pids = []
            for pid in group_pids:
                _, _, _, _, s_fmol, epochs, _, _, _, _ = pop_epochs[pid]
                ep_times = [ep.time for ep in epochs]
                ep = epochs[max(bisect_right(ep_times, t_u) - 1, 0)]
                if ep.m_b > 0.0:
                    cur_eps = (s_fmol / v_o) / ep.k_m
                    if ep.m_i > 0.0:
                        # Uptake-active epoch (E2 ensures Lambda_min * dt_e >= 10): any drop
                        # below previously held capacity can dump a bound-state bolus into n_c.
                        drop = max(0.0, held_eps[pid] - cur_eps)
                        if drop > 0.0:
                            pop_switch_bolus[pid] += drop
                        held_eps[pid] = cur_eps
                    else:
                        # Passive-buffer epoch (m_b > 0, m_i == 0): K_M = K_d is the minimum
                        # possible K_M for this population; retain max conservatively.
                        held_eps[pid] = max(held_eps[pid], cur_eps)
                    active_pids.append(pid)
                elif held_eps[pid] > 0.0:
                    # Idle epoch after prior binding: dB/dt = 0 freezes the bound pool, so
                    # retain held_eps[pid] in the collective E1 capacity sum.
                    frozen_pids.append(pid)
            contributing_pids = [pid for pid in group_pids if held_eps[pid] > 0.0]
            if contributing_pids:
                collective = sum(held_eps[pid] for pid in group_pids)
                node_eps_cap = max(node_eps_cap, collective)
                limit = min(entry_of_pop[pid].envelope.max_epsilon for pid in contributing_pids)
                if collective > limit:
                    if frozen_pids:
                        pop_desc = (
                            f"binding-active reduced populations: {active_pids}; "
                            f"frozen bound pools: {frozen_pids}"
                        )
                    else:
                        pop_desc = f"binding-active reduced populations: {active_pids}"
                    raise refusal(
                        ENVELOPE_EPSILON_EXCEEDED,
                        f"collective epsilon_node on ({ligand_id!r}, {outside_id!r}) at "
                        f"t={t_u:g} s is {collective:.6g} > max_epsilon={limit:g} ({pop_desc})",
                    )
        node_init_mismatch = sum(pop_epochs[pid][7] for pid in group_pids)
        node_switch_bolus = sum(pop_switch_bolus[pid] for pid in group_pids)
        node_metrics_map[(ligand_id, outside_id)] = NodeMetrics(
            species=ligand_id,
            outside=outside_id,
            epsilon_0=eps_0_sum,
            epsilon_cap=node_eps_cap,
            initial_mismatch=node_init_mismatch,
            switch_bolus=node_switch_bolus,
            populations=tuple(group_pids),
        )

    # E2: Fast relaxation per uptake-active epoch.
    for pid in reduced_order:
        _, _, _, _, _, epochs, _, _, _, _ = pop_epochs[pid]
        rep = entry_of_pop[pid]
        for ep in epochs:
            if ep.m_i > 0.0 and ep.dt_epoch > 0.0:
                relax = ep.lambda_min * ep.dt_epoch
                if relax < rep.envelope.min_horizon_relaxations:
                    raise refusal(
                        ENVELOPE_RELAXATION_TOO_SLOW,
                        f"population {pid!r} at t={ep.time:g} s has Lambda_min * dt_e = "
                        f"{relax:.6g} < min_horizon_relaxations = "
                        f"{rep.envelope.min_horizon_relaxations:g} "
                        f"(Lambda_min={ep.lambda_min:.6g} 1/s, dt_e={ep.dt_epoch:.6g} s)",
                    )

    # E3: Collective initial-state QSS consistency and cumulative K_M-switching bolus bound per
    # (ligand, outside_node), tied to the actual node-level bound epsilon_node = max_e
    # epsilon_{node,e} promised in the 2 * epsilon_node error budget (not the looser ceiling
    # max_epsilon).
    for (ligand_id, outside_id), group_pids in node_groups.items():
        node_metrics = node_metrics_map[(ligand_id, outside_id)]
        node_init = node_metrics.initial_mismatch
        node_bolus = node_metrics.switch_bolus
        node_eps = node_metrics.epsilon_cap
        if node_init > node_eps:
            details = ", ".join(
                f"{pid}: theta_0={pop_epochs[pid][0].initial_occupancy:g}, "
                f"theta_qss={pop_epochs[pid][9]:.6g}, delta={pop_epochs[pid][7]:.6g}"
                for pid in group_pids
            )
            raise refusal(
                ENVELOPE_INITIAL_MISMATCH,
                f"collective initial QSS mismatch sum_k |B_{{0,k}} - B_{{qss,k}}(c_0)| / n_0 on "
                f"({ligand_id!r}, {outside_id!r}) is {node_init:.6g} > epsilon_node = "
                f"{node_eps:.6g} ({details})",
            )
        if node_init + node_bolus > node_eps:
            details = ", ".join(
                f"{pid}: delta_init={pop_epochs[pid][7]:.6g}, switch_bolus={pop_switch_bolus[pid]:.6g}"
                for pid in group_pids
            )
            raise refusal(
                ENVELOPE_EPSILON_EXCEEDED,
                f"cumulative initial mismatch + K_M-switching bolus on "
                f"({ligand_id!r}, {outside_id!r}) is "
                f"delta_init_node + switch_bolus_node = "
                f"{node_init:.6g} + {node_bolus:.6g} = {node_init + node_bolus:.6g} > "
                f"epsilon_node = {node_eps:.6g} ({details})",
            )

    # Build lowered routes and per-entry immutable summary records.
    remaining = tuple(p.id for p in site_decl.populations if p.id not in reduced_set)
    mode = "mixed" if remaining else "full"

    lowered_routes = []
    pop_metrics_by_id = {}
    for pid in reduced_order:
        pop, patch, _, ligand, s_fmol, epochs, route_id, init_mis, min_rel, _ = pop_epochs[pid]
        lowered_routes.append(
            LoweredSaturableRoute(
                route_id=route_id,
                population_id=pid,
                species_id=pop.ligand,
                catalogue=ligand.identity.catalogue,
                evidence=ligand.identity.evidence,
                patch_id=patch.id,
                cell_id=patch.inside,
                outside_id=patch.outside,
                changes=tuple((ep.time, (ep.v_max, ep.k_m)) for ep in epochs),
            )
        )
        pop_metrics_by_id[pid] = PopulationMetrics(
            population_id=pid,
            species=pop.ligand,
            patch=patch.id,
            outside=patch.outside,
            s_fmol=s_fmol,
            epsilon_0=pop_eps_0[pid],
            epsilon_cap=pop_eps_cap[pid],
            initial_mismatch=init_mis,
            min_relaxations=min_rel,
            lowered_route_id=route_id,
        )

    summaries = []
    for rep in rep_entries:
        p_metrics = tuple(pop_metrics_by_id[pid] for pid in rep.populations)
        touched_nodes = tuple(
            dict.fromkeys((m_item.species, m_item.outside) for m_item in p_metrics)
        )
        n_metrics = tuple(node_metrics_map[key] for key in touched_nodes)
        rel_values = [
            m_item.min_relaxations for m_item in p_metrics if m_item.min_relaxations is not None
        ]
        summaries.append(
            RepresentationSummary(
                law=rep.law,
                populations=rep.populations,
                envelope=rep.envelope,
                mode=mode,
                epsilon_0=max((n.epsilon_0 for n in n_metrics), default=0.0),
                epsilon_cap=max((n.epsilon_cap for n in n_metrics), default=0.0),
                min_relaxations=min(rel_values) if rel_values else None,
                max_initial_mismatch=max((n.initial_mismatch for n in n_metrics), default=0.0),
                per_population=p_metrics,
                per_node=n_metrics,
            )
        )

    return LoweringPlan(
        remaining_population_ids=remaining,
        lowered_routes=tuple(lowered_routes),
        summaries=tuple(summaries),
    )


# ------------------------------------------------------------------ registered law declaration

LAW = OperatorRepresentation(
    LAW_ID,
    FINE_OPERATOR,
    COARSE_OPERATOR,
    SCOPE_KIND,
    READOUTS,
    REFUSED_READOUTS,
    REFUSALS,
    PAIR,
    FORMULAS,
    lower_site_uptake,
    host=COMPOSITE_MODEL,
    provenance="cited",
    source=Citation(
        "Segel & Slemrod (1989), SIAM Rev 31(3):446-477; Borghans, de Boer & Segel (1996), "
        "Bull Math Biol 58(1):43-63; docs/SITE_OCCUPANCY_DESIGN.md Appendix A.5; "
        "docs/STATIC_LOD_CONTRACT_DESIGN.md",
        "quasi-steady-state saturable uptake reduction of single-occupancy Langmuir site binding "
        "with site-conserving internalisation",
        "no numbers taken: the reduction is an exact algebraic map of declared parameters",
        (
            "uniform-in-c collective node bound sum_k held_eps_{k,e} <= max_epsilon <= 0.05 "
            "(including passive-buffer epochs m_b > 0, m_i = 0 and retaining frozen bound pools "
            "across active -> idle transitions)",
            "collective initial-state + cumulative K_M-switching bolus bound "
            "delta_{init,node} + switch_bolus_node <= epsilon_node",
            "piecewise-constant breakpoint union across binding and internalisation schedules",
            "static definition-time lowering only; runtime switching refused by schema",
        ),
        (
            CitedWork(
                ("L. A. Segel", "M. Slemrod"),
                1989,
                "The quasi-steady-state assumption: a case study in perturbation",
                doi="10.1137/1031091",
            ),
            CitedWork(
                ("J. A. M. Borghans", "R. J. de Boer", "L. A. Segel"),
                1996,
                "Extending the quasi-steady state approximation by changing variables",
                doi="10.1007/BF02458281",
            ),
        ),
    ),
    test=TEST,
    represents={
        "detailed": FINE_OPERATOR,
        "coarse": COARSE_OPERATOR,
        "scope": "patch_saturable_uptake per (species, patch) on outward finite patches",
        "reduction": (
            "quasi-steady-state elimination of single-occupancy receptor binding into "
            "saturable Michaelis-Menten patch import (Segel & Slemrod 1989)"
        ),
    },
    preserves={
        "to_rounding": (
            "free-ligand conservation Delta(n_o + n_c) = 0 in a closed pair",
            "coarse energy ledger closure Delta G_nodes - W_ex = 0",
        ),
        "error_budget": (
            "closed-pair uptake (no external source raising n_o(t) > n_o(0)): "
            "max_t |n_o^coarse - n_o^fine| / n_o(0) <= 2.0 * epsilon_node and "
            "max_t |n_c^coarse - n_c^fine| / n_o(0) <= 2.0 * epsilon_node outside initial/switch "
            "fast-binding transients (t >= 5/Lambda_0 when uptake-active at t = 0 with theta_0 != "
            "theta_qss, t >= t_first + 5/Lambda_first when idle at t = 0, and 5/Lambda_e after an "
            "active K_M-changing switch; on passive-buffer epochs, 2.0 * epsilon_node holds for "
            "all t >= 0 from conservation)",
            "bound-in-transit gap |(n_o + n_c)^coarse - (n_o + n_c)^fine| <= 2.0 * epsilon_node * n_o(0)",
            "empirical convergence order in [0.85, 1.15] across epsilon in {5e-2, 1e-2, 1e-3}",
        ),
    },
    supports={"readouts": READOUTS, "refused": REFUSED_READOUTS},
    qualified={
        "envelope": (
            "E1 collective sum_k held_eps_{k,e} <= max_epsilon <= 0.05 (including passive-buffer "
            "epochs m_b > 0, m_i = 0 with K_M = K_d and retaining frozen bound pools across "
            "active -> idle transitions); "
            "E2 Lambda_min * dt_e >= min_horizon_relaxations >= 10.0 on uptake-active epochs; "
            "E3 collective delta_{init,node} + switch_bolus_node <= epsilon_node; "
            "E4 m_b > 0 whenever m_i > 0 and neutral impermeant trace regime"
        ),
        "error_budget": (
            "2.0 * epsilon_node on outside, cell, and combined free-ligand trajectories in "
            "closed-pair uptake (outside 5/Lambda_e fast-binding transients after non-QSS starts, "
            "first activation from idle, or active K_M switches; all t >= 0 on passive-buffer epochs)"
        ),
        "status": (
            "qualified (D462, D430, D454 B3 item 2): independent two-phase acceptance PASS, "
            "D148 static-absence verified; collective E1 (passive-buffer + frozen-pool retention) "
            "and collective E3 + K_M-switching bolus (<= epsilon_node) enforced"
        ),
    },
)
assert LAW.law_id == LAW_ID
