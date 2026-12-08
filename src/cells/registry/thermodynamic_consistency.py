"""Thermodynamic consistency, provenance, and loop-closure auditor (FR-68).

docs/THERMODYNAMIC_CONSISTENCY_DESIGN.md: host-side verification of standard chemical potentials,
reference-condition alignment, cited reaction free energies / equilibrium constants, and exact
Hess-law / Wegscheider loop closure across species-registry bindings, passive local reactions,
transporter cycle populations, and independent or cited reactions.

Pure host-side arithmetic (exact ``fractions.Fraction`` RREF nullspace and 50-digit
``decimal.Decimal`` energy sums): nothing here reaches any traced JAX program (D148).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

from cells.definitions.specs import ConfigError
from cells.registry import species_registry

FORMAT = "cells.thermodynamic_audit@1"
# Exact SI 2019 molar gas constant R = N_A * k_B (J / (mol K)), bit-identical to
# cells.laws.electrochemistry.R without importing JAX at host-audit time (F1).
GAS_CONSTANT_J_MOL_K = 6.02214076e23 * 1.380649e-23
FREE_ENERGY_DIGITS = species_registry.FREE_ENERGY_DIGITS
POTENTIAL_ULPS = species_registry.POTENTIAL_ULPS
EPS = species_registry.EPS
PASSIVE_REACTION_LAW = "cells.species_reaction.ideal_detailed_balance_mass_action@1"
LOCAL_REACTIONS_LAW = "cells.operator.local_species_reactions@1"
PROTON_BUFFER_KIND = "cells.kind.rapid_proton_buffer@1"
DEFAULT_C0_MM = 1000.0
CONDITION_TOLERANCES = {
    "pH": 1e-9,
    "ionic_strength_M": 1e-9,
    "free_mg_mM": 1e-9,
}
KIND_RANK = {
    "binding": 0,
    "reaction": 1,
    "cycle": 2,
    "cited_reaction": 3,
}


@dataclass(frozen=True)
class NetworkEdge:
    """One equilibrium-bearing reaction/binding/cycle edge in the unified stoichiometric network."""

    id: str
    kind: str  # "binding", "reaction", "cycle", "cited_reaction"
    stoichiometry: tuple  # ((species_or_form, Fraction), ...)
    dG_RT: Decimal  # Standard free energy / RT at the common standard concentration
    band_RT: Decimal  # Admissible non-negative band in RT units
    source: str


def _to_fraction(value) -> Fraction:
    """Exact rational representation of an int, Fraction, Decimal, or finite float."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid rational stoichiometric entry")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, (float, Decimal)):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value {value!r} is not a valid rational entry")
        return Fraction(str(value))
    raise ValueError(f"Unsupported value {value!r} for rational conversion")


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else 0


def rational_nullspace(matrix: list[list[Fraction]]) -> tuple[tuple[int, ...], ...]:
    """Exact canonical basis of ker(M) over Q as primitive integer tuples.

    Uses Gauss-Jordan RREF over ``fractions.Fraction`` so rank and nullspace vectors suffer zero
    floating-point conditioning error. Each basis vector is scaled to primitive integers with its
    first nonzero entry positive and verified against ``M @ c == 0`` identically in exact
    rational arithmetic. Raises ``ValueError`` on ragged row lengths or non-finite entries.
    """
    if not matrix:
        return ()
    m = len(matrix)
    n = len(matrix[0])
    for r_idx, row in enumerate(matrix):
        if len(row) != n:
            raise ValueError(
                f"Ragged matrix in rational_nullspace: row {r_idx} has length {len(row)}, "
                f"expected {n}"
            )
    if n == 0:
        return ()

    exact = [[_to_fraction(x) for x in row] for row in matrix]
    rref = [row[:] for row in exact]
    pivots: list[int] = []
    row_idx = 0
    for col in range(n):
        pivot_row = None
        for r in range(row_idx, m):
            if rref[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            continue
        if pivot_row != row_idx:
            rref[row_idx], rref[pivot_row] = rref[pivot_row], rref[row_idx]
        piv_val = rref[row_idx][col]
        if piv_val != 1:
            rref[row_idx] = [x / piv_val for x in rref[row_idx]]
        for r in range(m):
            if r != row_idx and rref[r][col] != 0:
                factor = rref[r][col]
                rref[r] = [rref[r][j] - factor * rref[row_idx][j] for j in range(n)]
        pivots.append(col)
        row_idx += 1
        if row_idx == m:
            break

    pivot_set = set(pivots)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis: list[tuple[int, ...]] = []
    for free_col in free_cols:
        vec = [Fraction(0)] * n
        vec[free_col] = Fraction(1)
        for r, piv_col in enumerate(pivots):
            vec[piv_col] = -rref[r][free_col]
        denom_lcm = 1
        for x in vec:
            denom_lcm = _lcm(denom_lcm, x.denominator)
        ints = [int(x * denom_lcm) for x in vec]
        g = 0
        for v in ints:
            g = math.gcd(g, abs(v))
        if g > 1:
            ints = [v // g for v in ints]
        for v in ints:
            if v != 0:
                if v < 0:
                    ints = [-u for u in ints]
                break
        # Verify exact kernel membership M @ c == 0 in rational arithmetic against converted matrix.
        for row in exact:
            if sum(row[j] * ints[j] for j in range(n)) != 0:
                raise AssertionError("Nullspace vector failed exact rational S @ c == 0 check")
        basis.append(tuple(ints))
    return tuple(basis)


def _values_match(quantity: str, a, b, temperature_tolerance_K: float) -> bool:
    if quantity == "frame":
        return a == b
    if quantity == "temperature_K":
        return abs(float(a) - float(b)) <= max(temperature_tolerance_K, 1e-12)
    if quantity == "standard_concentration_mM":
        scale = max(abs(float(a)), abs(float(b)), 1.0)
        return abs(float(a) - float(b)) <= 1e-12 * scale
    tol = CONDITION_TOLERANCES.get(quantity, 1e-9)
    return abs(float(a) - float(b)) <= tol


class _ConditionGraph:
    """Undirected equivalence graph over declared ConditionTransform records."""

    def __init__(self, transforms: tuple, temperature_tolerance_K: float):
        self.transforms = {t.id: t for t in transforms}
        self.by_quantity: dict[str, list] = {}
        for t in transforms:
            self.by_quantity.setdefault(t.quantity, []).append(t)
        self.temperature_tolerance_K = temperature_tolerance_K

    def bridged(self, quantity: str, a, b) -> bool:
        if _values_match(quantity, a, b, self.temperature_tolerance_K):
            return True
        edges = self.by_quantity.get(quantity, ())
        if not edges:
            return False
        queue = deque([a])
        visited = [a]
        while queue:
            cur = queue.popleft()
            for t in edges:
                nxt = None
                if _values_match(quantity, cur, t.from_value, self.temperature_tolerance_K):
                    nxt = t.to_value
                elif _values_match(quantity, cur, t.to_value, self.temperature_tolerance_K):
                    nxt = t.from_value
                if nxt is None:
                    continue
                if _values_match(quantity, nxt, b, self.temperature_tolerance_K):
                    return True
                if not any(
                    _values_match(quantity, nxt, v, self.temperature_tolerance_K) for v in visited
                ):
                    visited.append(nxt)
                    queue.append(nxt)
        return False

    def partition(
        self, quantity: str, items: list[tuple[str, object]]
    ) -> list[list[tuple[str, object]]]:
        """Partition (scope, value) items into exact order-independent connected components under
        equality within tolerance plus declared transforms (F10)."""
        if not items:
            return []
        # Deduplicate exact values first so BFS runs over distinct values only.
        distinct_vals: list[object] = []
        val_to_items: list[list[tuple[str, object]]] = []
        exact_index: dict[object, int] = {}
        for scope, value in items:
            idx = exact_index.get(value)
            if idx is None:
                idx = len(distinct_vals)
                exact_index[value] = idx
                distinct_vals.append(value)
                val_to_items.append([])
            val_to_items[idx].append((scope, value))

        n_vals = len(distinct_vals)
        visited = [False] * n_vals
        groups: list[list[tuple[str, object]]] = []
        for start in range(n_vals):
            if visited[start]:
                continue
            comp: list[tuple[str, object]] = []
            queue = deque([start])
            visited[start] = True
            while queue:
                u = queue.popleft()
                comp.extend(val_to_items[u])
                for v in range(n_vals):
                    if not visited[v] and self.bridged(quantity, distinct_vals[u], distinct_vals[v]):
                        visited[v] = True
                        queue.append(v)
            groups.append(comp)
        return groups


def _finding(code: str, scope: str, message: str, details: dict | None = None) -> dict:
    return {
        "code": code,
        "severity": "error",
        "scope": scope,
        "message": message,
        "details": details or {},
    }


def _find_proton_row(m, reg) -> str | None:
    """Locate the model's proton row for two-form protonated_standard_mu_RT species."""
    for kind_id, decl in getattr(m, "kinds", ()):
        if kind_id == PROTON_BUFFER_KIND and hasattr(decl, "proton"):
            return decl.proton
    species_ids = tuple(getattr(m, "species_ids", ()))
    valences = tuple(getattr(m, "valence", ()))
    if "H" in species_ids:
        idx = species_ids.index("H")
        if idx < len(valences) and valences[idx] == 1:
            entry = None if reg is None else reg.entry("H")
            if (
                entry is not None
                and entry.standard_mu_RT is not None
                and entry.protonated_standard_mu_RT is None
                and not entry.forms
            ):
                return "H"
    return None


def _validate_cited_reaction(r: species_registry.CitedReaction) -> species_registry.CitedReaction:
    """Fail-closed validation of a direct Python CitedReaction dataclass instance (F8)."""
    where = "cited_reactions"
    rid = species_registry._nonempty_str(r.id, f"{where}: id")
    source = species_registry._nonempty_str(r.source, f"{where} {rid}: source")
    if not isinstance(r.stoichiometry, (tuple, list)) or not r.stoichiometry:
        raise ConfigError(f"{where} {rid}: stoichiometry must be a non-empty sequence of (name, nu)")
    stoich = []
    seen_sp: set[str] = set()
    for pair in r.stoichiometry:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ConfigError(f"{where} {rid}: stoichiometry entries must be (species, nu) pairs")
        sp, nu = pair
        sp = species_registry._nonempty_str(sp, f"{where} {rid}: stoichiometry species")
        if sp in seen_sp:
            raise ConfigError(f"{where} {rid}: duplicate species {sp!r} in stoichiometry")
        seen_sp.add(sp)
        if isinstance(nu, bool) or not isinstance(nu, (int, float)) or not math.isfinite(nu):
            raise ConfigError(f"{where} {rid}: coefficient of {sp} must be a finite number")
        if nu == 0:
            raise ConfigError(f"{where} {rid}: coefficient of {sp} must be nonzero")
        stoich.append((sp, int(nu) if isinstance(nu, int) else float(nu)))

    given = [k for k in species_registry.CITED_VALUE_KEYS if getattr(r, k) is not None]
    if len(given) != 1:
        raise ConfigError(
            f"{where} {rid}: must declare exactly one of "
            f"{', '.join(species_registry.CITED_VALUE_KEYS)}"
        )
    dg_rt = (
        None
        if r.dG_RT is None
        else species_registry._potential(r.dG_RT, f"{where} {rid}: dG_RT")
    )
    dg_kj = (
        None
        if r.dG_kJ_mol is None
        else species_registry._potential(r.dG_kJ_mol, f"{where} {rid}: dG_kJ_mol")
    )
    offset = species_registry._potential(r.dG_RT_offset, f"{where} {rid}: dG_RT_offset")
    if offset != 0.0 and dg_kj is None:
        raise ConfigError(f"{where} {rid}: dG_RT_offset is only valid beside dG_kJ_mol")
    k_eq = (
        None if r.K_eq is None else species_registry._positive(r.K_eq, f"{where} {rid}: K_eq")
    )
    ln_k = (
        None
        if r.ln_K_eq is None
        else species_registry._potential(r.ln_K_eq, f"{where} {rid}: ln_K_eq")
    )
    c0 = (
        None
        if r.standard_concentration_mM is None
        else species_registry._positive(
            r.standard_concentration_mM, f"{where} {rid}: standard_concentration_mM"
        )
    )
    tol = (
        None
        if r.tolerance_RT is None
        else species_registry._nonnegative(r.tolerance_RT, f"{where} {rid}: tolerance_RT")
    )
    temp = (
        None
        if r.temperature_K is None
        else species_registry._positive(r.temperature_K, f"{where} {rid}: temperature_K")
    )
    ph = None if r.pH is None else species_registry._potential(r.pH, f"{where} {rid}: pH")
    ionic = (
        None
        if r.ionic_strength_M is None
        else species_registry._nonnegative(r.ionic_strength_M, f"{where} {rid}: ionic_strength_M")
    )
    mg = (
        None
        if r.free_mg_mM is None
        else species_registry._nonnegative(r.free_mg_mM, f"{where} {rid}: free_mg_mM")
    )
    frame = (
        None
        if r.frame is None
        else species_registry._nonempty_str(r.frame, f"{where} {rid}: frame")
    )
    transform = (
        None
        if r.transform is None
        else species_registry._nonempty_str(r.transform, f"{where} {rid}: transform")
    )
    if type(r.independent) is not bool:
        raise ConfigError(f"{where} {rid}: independent must be true or false")
    notes = (
        None
        if r.notes is None
        else species_registry._nonempty_str(r.notes, f"{where} {rid}: notes")
    )
    return species_registry.CitedReaction(
        id=rid,
        stoichiometry=tuple(stoich),
        source=source,
        dG_RT=dg_rt,
        dG_kJ_mol=dg_kj,
        dG_RT_offset=offset,
        K_eq=k_eq,
        ln_K_eq=ln_k,
        standard_concentration_mM=c0,
        tolerance_RT=tol,
        temperature_K=temp,
        pH=ph,
        ionic_strength_M=ionic,
        free_mg_mM=mg,
        frame=frame,
        transform=transform,
        independent=r.independent,
        notes=notes,
    )


def _validate_transform(t: species_registry.ConditionTransform) -> species_registry.ConditionTransform:
    """Fail-closed validation of a direct Python ConditionTransform dataclass instance (F8)."""
    where = "transforms"
    tid = species_registry._nonempty_str(t.id, f"{where}: id")
    if t.quantity not in species_registry.TRANSFORM_QUANTITIES:
        raise ConfigError(
            f"{where} {tid}: quantity must be one of "
            f"{', '.join(species_registry.TRANSFORM_QUANTITIES)}, not {t.quantity!r}"
        )
    from_val = species_registry._parse_transform_value(
        t.quantity, t.from_value, f"{where} {tid}: from_value"
    )
    to_val = species_registry._parse_transform_value(
        t.quantity, t.to_value, f"{where} {tid}: to_value"
    )
    if from_val == to_val:
        raise ConfigError(f"{where} {tid}: from_value and to_value must differ")
    source = species_registry._nonempty_str(t.source, f"{where} {tid}: source")
    notes = (
        None
        if t.notes is None
        else species_registry._nonempty_str(t.notes, f"{where} {tid}: notes")
    )
    return species_registry.ConditionTransform(tid, t.quantity, from_val, to_val, source, notes)


def _coerce_cited_reaction(item, valid_names):
    if isinstance(item, species_registry.CitedReaction):
        return _validate_cited_reaction(item)
    if isinstance(item, dict):
        return species_registry._parse_cited_reactions([item], valid_names)[0]
    raise ConfigError(
        "cited_reactions items must be species_registry.CitedReaction instances or dicts"
    )


def _coerce_transform(item):
    if isinstance(item, species_registry.ConditionTransform):
        return _validate_transform(item)
    if isinstance(item, dict):
        return species_registry._parse_transforms([item])[0]
    raise ConfigError(
        "transforms items must be species_registry.ConditionTransform instances or dicts"
    )


def _decimal_cited_dG_RT(
    reaction: species_registry.CitedReaction,
    c0_common_mM: float,
    model_temperature_K: float | None,
) -> tuple[Decimal, Decimal, Decimal, float]:
    """Return (converted_dG_RT, raw_dG_RT, shift_RT, c0_entry) in 50-digit Decimal."""
    c0_entry = (
        reaction.standard_concentration_mM
        if reaction.standard_concentration_mM is not None
        else c0_common_mM
    )
    with localcontext() as ctx:
        ctx.prec = FREE_ENERGY_DIGITS
        if reaction.dG_RT is not None:
            raw_dg = Decimal(reaction.dG_RT)
        elif reaction.ln_K_eq is not None:
            raw_dg = -Decimal(reaction.ln_K_eq)
        elif reaction.K_eq is not None:
            raw_dg = -Decimal(reaction.K_eq).ln()
        else:
            temp = (
                reaction.temperature_K
                if reaction.temperature_K is not None
                else model_temperature_K
            )
            if temp is None:
                raise ConfigError(
                    f"cited reaction {reaction.id}: dG_kJ_mol requires temperature_K on the "
                    "reaction or the model"
                )
            raw_dg = (
                Decimal(reaction.dG_kJ_mol)
                * Decimal(1000)
                / (Decimal(GAS_CONSTANT_J_MOL_K) * Decimal(temp))
                + Decimal(reaction.dG_RT_offset)
            )
        net_nu = sum(Decimal(str(nu)) for _, nu in reaction.stoichiometry)
        shift = net_nu * (Decimal(c0_common_mM).ln() - Decimal(c0_entry).ln())
        return +(raw_dg + shift), +raw_dg, +shift, c0_entry


def audit_reaction_network(
    edges: list[NetworkEdge] | tuple[NetworkEdge, ...],
    *,
    loop_tolerance_RT: float | None = None,
) -> dict:
    """Run exact rational nullspace Hess-law / Wegscheider loop-closure checks on a set of edges.

    Columns are ordered tightest-band first so tight loops remain isolated in pivot columns.
    Refuses duplicate edge IDs and invalid ``loop_tolerance_RT`` with ``ConfigError``.
    Zero-stoichiometry edges always form unit nullspace loops and are checked uniformly.
    Returns ``{"ok": bool, "loops": [...], "findings": [...]}``.
    """
    if loop_tolerance_RT is not None:
        loop_tolerance_RT = species_registry._nonnegative(loop_tolerance_RT, "loop_tolerance_RT")

    seen_ids: set[str] = set()
    for edge in edges:
        if edge.id in seen_ids:
            raise ConfigError(f"Duplicate network edge id {edge.id!r}")
        seen_ids.add(edge.id)

    ordered = sorted(
        edges,
        key=lambda e: (e.band_RT, KIND_RANK.get(e.kind, 99), e.id),
    )
    if not ordered:
        return {"ok": True, "loops": [], "findings": []}

    active_species = sorted({sp for edge in ordered for sp, nu in edge.stoichiometry if nu != 0})
    if not active_species:
        # Every zero-stoichiometry edge is a 1-edge closed loop (ker(S) = Q^n; F4).
        basis = tuple(
            tuple(1 if j == i else 0 for j in range(len(ordered)))
            for i in range(len(ordered))
        )
    else:
        row_index = {sp: i for i, sp in enumerate(active_species)}
        matrix: list[list[Fraction]] = [
            [Fraction(0)] * len(ordered) for _ in range(len(active_species))
        ]
        for col, edge in enumerate(ordered):
            for sp, nu in edge.stoichiometry:
                q = _to_fraction(nu)
                if q != 0:
                    matrix[row_index[sp]][col] += q
        basis = rational_nullspace(matrix)
    loops_report: list[dict] = []
    findings: list[dict] = []

    with localcontext() as ctx:
        ctx.prec = FREE_ENERGY_DIGITS
        eps_dec = Decimal(EPS)
        ulps_dec = Decimal(POTENTIAL_ULPS)
        for idx, coeffs in enumerate(basis):
            terms = [
                (ordered[j], c) for j, c in enumerate(coeffs) if c != 0
            ]
            residual = sum(Decimal(c) * edge.dG_RT for edge, c in terms)
            ln_k_sum = -residual
            if loop_tolerance_RT is not None:
                band = Decimal(loop_tolerance_RT)
            else:
                band = sum(Decimal(abs(c)) * edge.band_RT for edge, c in terms)
                mag = sum(Decimal(abs(c)) * abs(edge.dG_RT) for edge, c in terms)
                band += ulps_dec * eps_dec * mag
            loop_ok = abs(residual) <= band
            cycle_map = {edge.id: c for edge, c in terms}
            entry = {
                "index": idx,
                "coefficients": cycle_map,
                "residual_RT": float(residual),
                "ln_K_sum": float(ln_k_sum),
                "band_RT": float(band),
                "ok": loop_ok,
            }
            loops_report.append(entry)
            if not loop_ok:
                cycle_str = " + ".join(
                    f"({c:+d})*{edge.id}" for edge, c in terms
                )
                findings.append(
                    _finding(
                        "loop_closure_violation",
                        f"loop:{idx}",
                        f"Thermodynamic loop {idx} [{cycle_str}] violates Hess's law / "
                        f"Wegscheider's condition: sum(c * dG°/RT) = {float(residual):+.6e} RT "
                        f"(sum(c * ln K) = {float(ln_k_sum):+.6e}), exceeding band "
                        f"{float(band):.3e} RT",
                        {
                            "index": idx,
                            "coefficients": cycle_map,
                            "residual_RT": float(residual),
                            "ln_K_sum": float(ln_k_sum),
                            "band_RT": float(band),
                        },
                    )
                )

    return {
        "ok": not findings,
        "loops": loops_report,
        "findings": findings,
    }


def audit_spec(
    spec,
    *,
    strict_sources: bool | None = None,
    cited_reactions=(),
    transforms=(),
    temperature_tolerance_K: float | None = None,
    loop_tolerance_RT: float | None = None,
) -> dict:
    """Audit standard-potential provenance, reference conditions, cited reactions, and loop closure.

    Accepts any parsed Cells spec (plain ``@3``, composite with operators, or minimal test spec).
    When ``strict_sources``, ``temperature_tolerance_K``, or ``loop_tolerance_RT`` is ``None``,
    inherits the model's declared ``thermodynamic_references`` setting before falling back to
    global defaults (``False``, ``1e-9``, ``None``). Returns a JSON-serializable report dict with
    ``ok: bool`` and structured ``findings``.
    """
    m = species_registry._inner_model(spec)
    reg = species_registry.declared(spec)
    refs = None if reg is None else reg.thermodynamic_references

    if strict_sources is None:
        strict_sources = False if refs is None else refs.strict_sources
    elif type(strict_sources) is not bool:
        raise ConfigError("strict_sources must be true, false, or None")

    if temperature_tolerance_K is None:
        temperature_tolerance_K = 1e-9 if refs is None else refs.temperature_tolerance_K
    temperature_tolerance_K = species_registry._nonnegative(
        temperature_tolerance_K, "temperature_tolerance_K"
    )

    if loop_tolerance_RT is None and refs is not None:
        loop_tolerance_RT = refs.loop_tolerance_RT
    if loop_tolerance_RT is not None:
        loop_tolerance_RT = species_registry._nonnegative(loop_tolerance_RT, "loop_tolerance_RT")

    model_temp = getattr(m, "temperature_K", None)
    if model_temp is not None:
        model_temp = float(model_temp)
    species_ids = tuple(getattr(m, "species_ids", ()))
    valences = tuple(getattr(m, "valence", ()))
    valence_table: dict[str, int] = dict(zip(species_ids, valences))

    # Determine common standard concentration c0 (mM).
    c0_common_mM = None
    if reg is not None and reg.standard_concentration_mM is not None:
        c0_common_mM = float(reg.standard_concentration_mM)
    if c0_common_mM is None:
        for op, decl in species_registry._entries(spec):
            if hasattr(decl, "standard_concentration_mM"):
                c0_common_mM = float(decl.standard_concentration_mM)
                break
    if c0_common_mM is None:
        c0_common_mM = DEFAULT_C0_MM

    # Gather declared and caller-supplied transforms & cited reactions.
    all_transforms: list[species_registry.ConditionTransform] = []
    seen_transform_ids: set[str] = set()
    for t in (() if refs is None else refs.transforms):
        all_transforms.append(t)
        seen_transform_ids.add(t.id)
    for raw_t in transforms:
        t = _coerce_transform(raw_t)
        if t.id in seen_transform_ids:
            raise ConfigError(f"Duplicate condition transform id {t.id!r}")
        all_transforms.append(t)
        seen_transform_ids.add(t.id)

    valid_names = set(species_ids)
    if reg is not None:
        valid_names |= {e.id for e in reg.entries}
        valid_names |= {f.id for e in reg.entries for f in e.forms}
        valid_names |= {
            f"{e.id}[+H]" for e in reg.entries if e.protonated_standard_mu_RT is not None
        }

    all_cited: list[species_registry.CitedReaction] = []
    seen_cited_ids: set[str] = set()
    for r in (() if refs is None else refs.reactions):
        all_cited.append(r)
        seen_cited_ids.add(r.id)
    for raw_r in cited_reactions:
        r = _coerce_cited_reaction(raw_r, valid_names)
        if r.id in seen_cited_ids:
            raise ConfigError(f"Duplicate cited reaction id {r.id!r}")
        all_cited.append(r)
        seen_cited_ids.add(r.id)

    graph = _ConditionGraph(tuple(all_transforms), temperature_tolerance_K)

    findings: list[dict] = []
    potentials_report: list[dict] = []
    bindings_report: list[dict] = []
    reactions_report: list[dict] = []
    cycles_report: list[dict] = []
    cited_report: list[dict] = []
    edges: list[NetworkEdge] = []

    # Track condition entries for provenance/condition cross-checks.
    # Each entry: (scope, {temperature_K, pH, ionic_strength_M, free_mg_mM, frame, transform, c0_ref})
    condition_records: list[tuple[str, dict]] = []

    mu_table: dict[str, Decimal] = {}
    species_provenance_present: set[str] = set()

    # ------------------------------------------------------------------ Stage A: Registry & forms
    if reg is not None:
        pset = (
            species_registry.POTENTIAL_SETS[reg.potential_set]
            if reg.potential_set is not None
            else None
        )
        pset_rows = {r for r, _ in pset.rows} if pset is not None else set()
        pset_buffers = {r for r, _ in reg.proton_buffers}
        proton_row = _find_proton_row(m, reg)

        # First pass: collect base species potentials & provenance.
        base_prov: dict[str, species_registry.PotentialProvenance | None] = {}
        for entry in reg.entries:
            if entry.standard_mu_RT is None:
                base_prov[entry.id] = None
                continue
            mu_table[entry.id] = Decimal(entry.standard_mu_RT)
            prov = entry.potential_provenance
            origin = "explicit" if prov is not None else None
            if prov is None and pset is not None and (
                entry.id in pset_rows or entry.id in pset_buffers
            ):
                origin = "potential_set"
                prov = species_registry.PotentialProvenance(
                    source="; ".join(pset.sources),
                    temperature_K=model_temp if model_temp is not None else 298.15,
                    standard_concentration_mM=c0_common_mM,
                )
            base_prov[entry.id] = prov
            scope = f"species:{entry.id}"
            if prov is not None:
                species_provenance_present.add(entry.id)
                condition_records.append(
                    (
                        scope,
                        {
                            "source": prov.source,
                            "temperature_K": prov.temperature_K,
                            "standard_concentration_mM": prov.standard_concentration_mM,
                            "pH": prov.pH,
                            "ionic_strength_M": prov.ionic_strength_M,
                            "free_mg_mM": prov.free_mg_mM,
                            "frame": prov.frame,
                            "transform": prov.transform,
                            "check_c0_against_registry": True,
                        },
                    )
                )
            elif strict_sources:
                findings.append(
                    _finding(
                        "missing_provenance",
                        scope,
                        f"Species {entry.id!r} declares standard_mu_RT = {entry.standard_mu_RT!r} "
                        "without potential_provenance or a named potential_set",
                        {"species": entry.id, "standard_mu_RT": entry.standard_mu_RT},
                    )
                )
            potentials_report.append(
                {
                    "scope": scope,
                    "species": entry.id,
                    "form": None,
                    "standard_mu_RT": entry.standard_mu_RT,
                    "standard_concentration_mM": c0_common_mM,
                    "provenance_origin": origin,
                    "source": None if prov is None else prov.source,
                    "temperature_K": None if prov is None else prov.temperature_K,
                    "pH": None if prov is None else prov.pH,
                    "ionic_strength_M": None if prov is None else prov.ionic_strength_M,
                    "free_mg_mM": None if prov is None else prov.free_mg_mM,
                    "frame": None if prov is None else prov.frame,
                    "transform": None if prov is None else prov.transform,
                }
            )

        # Second pass: multi-form and two-form binding equilibria.
        with localcontext() as ctx:
            ctx.prec = FREE_ENERGY_DIGITS
            eps_dec = Decimal(EPS)
            ulps_dec = Decimal(POTENTIAL_ULPS)
            for entry in reg.entries:
                for form in entry.forms:
                    mu_table[form.id] = Decimal(form.standard_mu_RT)
                    if entry.id in valence_table and all(
                        lig in valence_table for lig, _ in form.counts
                    ):
                        derived_z = valence_table[entry.id] + sum(
                            n * valence_table[lig] for lig, n in form.counts
                        )
                        valence_table[form.id] = derived_z
                        if form.valence is not None and form.valence != derived_z:
                            findings.append(
                                _finding(
                                    "charge_imbalance",
                                    f"form:{entry.id}:{form.id}",
                                    f"Form {form.id!r} of {entry.id!r} declares valence "
                                    f"{form.valence}, expected {derived_z}",
                                    {
                                        "species": entry.id,
                                        "form": form.id,
                                        "declared_valence": form.valence,
                                        "derived_valence": derived_z,
                                    },
                                )
                            )
                    f_prov = form.potential_provenance or base_prov.get(entry.id)
                    f_origin = (
                        "explicit"
                        if form.potential_provenance is not None
                        else ("inherited" if f_prov is not None else None)
                    )
                    f_scope = f"form:{entry.id}:{form.id}"
                    if form.potential_provenance is not None:
                        condition_records.append(
                            (
                                f_scope,
                                {
                                    "source": form.potential_provenance.source,
                                    "temperature_K": form.potential_provenance.temperature_K,
                                    "standard_concentration_mM": (
                                        form.potential_provenance.standard_concentration_mM
                                    ),
                                    "pH": form.potential_provenance.pH,
                                    "ionic_strength_M": form.potential_provenance.ionic_strength_M,
                                    "free_mg_mM": form.potential_provenance.free_mg_mM,
                                    "frame": form.potential_provenance.frame,
                                    "transform": form.potential_provenance.transform,
                                    "check_c0_against_registry": True,
                                },
                            )
                        )
                    elif f_prov is None and strict_sources:
                        findings.append(
                            _finding(
                                "missing_provenance",
                                f_scope,
                                f"Form {form.id!r} of species {entry.id!r} declares standard_mu_RT "
                                "without potential_provenance",
                                {"species": entry.id, "form": form.id},
                            )
                        )
                    potentials_report.append(
                        {
                            "scope": f_scope,
                            "species": entry.id,
                            "form": form.id,
                            "standard_mu_RT": form.standard_mu_RT,
                            "standard_concentration_mM": c0_common_mM,
                            "provenance_origin": f_origin,
                            "source": None if f_prov is None else f_prov.source,
                            "temperature_K": None if f_prov is None else f_prov.temperature_K,
                            "pH": None if f_prov is None else f_prov.pH,
                            "ionic_strength_M": (
                                None if f_prov is None else f_prov.ionic_strength_M
                            ),
                            "free_mg_mM": None if f_prov is None else f_prov.free_mg_mM,
                            "frame": None if f_prov is None else f_prov.frame,
                            "transform": None if f_prov is None else f_prov.transform,
                        }
                    )
                    if entry.id in mu_table and all(lig in mu_table for lig, _ in form.counts):
                        mu_base = mu_table[entry.id]
                        mu_form = mu_table[form.id]
                        lig_sum = sum(Decimal(n) * mu_table[lig] for lig, n in form.counts)
                        dg_rt = mu_form - mu_base - lig_sum
                        ln_beta = -dg_rt
                        mag = (
                            abs(mu_form)
                            + abs(mu_base)
                            + sum(abs(Decimal(n) * mu_table[lig]) for lig, n in form.counts)
                        )
                        band = ulps_dec * eps_dec * mag
                        stoich = (
                            (entry.id, Fraction(-1)),
                            *((lig, Fraction(-n)) for lig, n in form.counts),
                            (form.id, Fraction(1)),
                        )
                        edge_id = f"binding:{entry.id}:{form.id}"
                        edges.append(
                            NetworkEdge(
                                id=edge_id,
                                kind="binding",
                                stoichiometry=stoich,
                                dG_RT=+dg_rt,
                                band_RT=+band,
                                source="species_registry.forms",
                            )
                        )
                        bindings_report.append(
                            {
                                "id": edge_id,
                                "species": entry.id,
                                "form": form.id,
                                "counts": dict(form.counts),
                                "dG_RT": float(dg_rt),
                                "ln_beta": float(ln_beta),
                                "standard_concentration_mM": c0_common_mM,
                            }
                        )

                if entry.protonated_standard_mu_RT is not None:
                    pseudo_id = f"{entry.id}[+H]"
                    mu_hb = Decimal(entry.protonated_standard_mu_RT)
                    mu_table[pseudo_id] = mu_hb
                    if entry.id in valence_table:
                        valence_table[pseudo_id] = valence_table[entry.id] + 1
                    if proton_row is not None and proton_row in mu_table and entry.id in mu_table:
                        mu_b = mu_table[entry.id]
                        mu_h = mu_table[proton_row]
                        # Association: B + H -> B[+H]; dissociation K_d = c0 * exp(mu_HB - mu_B - mu_H)
                        dg_assoc = mu_hb - mu_b - mu_h
                        k_d_mM = Decimal(c0_common_mM) * dg_assoc.exp()
                        pk_val = -(k_d_mM / Decimal(1000)).log10()
                        band = ulps_dec * eps_dec * (abs(mu_hb) + abs(mu_b) + abs(mu_h))
                        edge_id = f"binding:{entry.id}:protonated"
                        edges.append(
                            NetworkEdge(
                                id=edge_id,
                                kind="binding",
                                stoichiometry=(
                                    (entry.id, Fraction(-1)),
                                    (proton_row, Fraction(-1)),
                                    (pseudo_id, Fraction(1)),
                                ),
                                dG_RT=+dg_assoc,
                                band_RT=+band,
                                source="species_registry.protonated_standard_mu_RT",
                            )
                        )
                        bindings_report.append(
                            {
                                "id": edge_id,
                                "species": entry.id,
                                "form": pseudo_id,
                                "counts": {proton_row: 1},
                                "dG_RT": float(dg_assoc),
                                "ln_beta": float(-dg_assoc),
                                "K_d_mM": float(k_d_mM),
                                "pK": float(pk_val),
                                "standard_concentration_mM": c0_common_mM,
                            }
                        )

    # ------------------------------------------------------------------ Stage B: Operators / reactions
    with localcontext() as ctx:
        ctx.prec = FREE_ENERGY_DIGITS
        eps_dec = Decimal(EPS)
        ulps_dec = Decimal(POTENTIAL_ULPS)
        ln_c0_common = Decimal(c0_common_mM).ln()

        for op, decl in species_registry._entries(spec):
            # Cross-check operator-declared species potentials against species_registry.
            for sp, mu_op, c0_op in species_registry.operator_potentials(op, decl):
                shift = ln_c0_common - Decimal(c0_op).ln()
                converted = Decimal(mu_op) + shift
                if sp in mu_table:
                    reg_mu = mu_table[sp]
                    bound = ulps_dec * eps_dec * (abs(reg_mu) + abs(Decimal(mu_op)) + abs(shift))
                    if abs(converted - reg_mu) > bound:
                        findings.append(
                            _finding(
                                "operator_potential_mismatch",
                                f"operator:{op.LAW_ID}:{sp}",
                                f"{op.LAW_ID} gives species {sp!r} mu°/RT={mu_op!r} at "
                                f"{c0_op!r} mM ({float(converted)!r} at {c0_common_mM!r} mM), "
                                f"disagreeing with species_registry {float(reg_mu)!r} by "
                                f"{float(converted - reg_mu):+.3e} RT",
                                {
                                    "operator": op.LAW_ID,
                                    "species": sp,
                                    "operator_mu_RT_at_c0": float(converted),
                                    "registry_mu_RT": float(reg_mu),
                                    "residual_RT": float(converted - reg_mu),
                                    "band_RT": float(bound),
                                },
                            )
                        )
                elif strict_sources and sp not in species_provenance_present:
                    findings.append(
                        _finding(
                            "missing_provenance",
                            f"operator:{op.LAW_ID}:{sp}",
                            f"{op.LAW_ID} declares standard_mu_RT for species {sp!r} without "
                            "registry potential_provenance",
                            {"operator": op.LAW_ID, "species": sp},
                        )
                    )

            if op.LAW_ID != LOCAL_REACTIONS_LAW:
                continue

            c0_op = float(decl.standard_concentration_mM)
            shift_op = ln_c0_common - Decimal(c0_op).ln()
            op_mu_common = {
                s.identity.id: Decimal(s.standard_mu_RT) + shift_op for s in decl.species
            }
            for rxn in decl.reactions:
                net: dict[str, int] = {}
                for sp, count in rxn.reactants:
                    net[sp] = net.get(sp, 0) - int(count)
                for sp, count in rxn.products:
                    net[sp] = net.get(sp, 0) + int(count)
                stoich_items = tuple((sp, nu) for sp, nu in net.items() if nu != 0)
                charge_delta = None
                if all(sp in valence_table for sp, _ in stoich_items):
                    charge_delta = sum(nu * valence_table[sp] for sp, nu in stoich_items)
                    if charge_delta != 0:
                        findings.append(
                            _finding(
                                "charge_imbalance",
                                f"reaction:{rxn.id}",
                                f"Reaction {rxn.id!r} changes net charge by {charge_delta:+d}",
                                {"reaction": rxn.id, "charge_delta": charge_delta},
                            )
                        )
                if rxn.law != PASSIVE_REACTION_LAW:
                    reactions_report.append(
                        {
                            "id": f"reaction:{rxn.id}",
                            "reaction_id": rxn.id,
                            "law": rxn.law,
                            "class": "driven",
                            "stoichiometry": dict(stoich_items),
                            "charge_delta": charge_delta,
                            "included_in_loop_closure": False,
                        }
                    )
                    continue

                # Passive detailed-balance reaction.
                dg_op = sum(Decimal(nu) * op_mu_common[sp] for sp, nu in stoich_items)
                mag_op = sum(
                    abs(Decimal(nu)) * (abs(op_mu_common[sp]) + abs(shift_op))
                    for sp, nu in stoich_items
                )
                band_op = ulps_dec * eps_dec * mag_op
                reg_dg = None
                reg_residual = None
                if all(sp in mu_table for sp, _ in stoich_items):
                    reg_dg = sum(Decimal(nu) * mu_table[sp] for sp, nu in stoich_items)
                    reg_residual = dg_op - reg_dg
                    reg_mag = (
                        sum(abs(Decimal(nu) * mu_table[sp]) for sp, nu in stoich_items)
                        + abs(dg_op)
                        + abs(sum(Decimal(nu) for _, nu in stoich_items) * shift_op)
                    )
                    reg_band = ulps_dec * eps_dec * reg_mag
                    if abs(reg_residual) > reg_band:
                        findings.append(
                            _finding(
                                "reaction_potential_mismatch",
                                f"reaction:{rxn.id}",
                                f"Passive reaction {rxn.id!r} has dG°/RT={float(dg_op)!r} from "
                                f"operator potentials vs {float(reg_dg)!r} from species_registry "
                                f"(residual {float(reg_residual):+.3e} RT > {float(reg_band):.3e})",
                                {
                                    "reaction": rxn.id,
                                    "operator_dG_RT": float(dg_op),
                                    "registry_dG_RT": float(reg_dg),
                                    "residual_RT": float(reg_residual),
                                    "band_RT": float(reg_band),
                                },
                            )
                        )
                edge_id = f"reaction:{rxn.id}"
                edges.append(
                    NetworkEdge(
                        id=edge_id,
                        kind="reaction",
                        stoichiometry=tuple((sp, Fraction(nu)) for sp, nu in stoich_items),
                        dG_RT=+dg_op,
                        band_RT=+band_op,
                        source=LOCAL_REACTIONS_LAW,
                    )
                )
                reactions_report.append(
                    {
                        "id": edge_id,
                        "reaction_id": rxn.id,
                        "law": rxn.law,
                        "class": "passive",
                        "stoichiometry": dict(stoich_items),
                        "charge_delta": charge_delta,
                        "dG_RT": float(dg_op),
                        "ln_K_eq": float(-dg_op),
                        "registry_dG_RT": None if reg_dg is None else float(reg_dg),
                        "residual_RT": None if reg_residual is None else float(reg_residual),
                        "standard_concentration_mM": c0_common_mM,
                        "included_in_loop_closure": True,
                    }
                )

    # ------------------------------------------------------------------ Stage C: Kind / op cycles
    with localcontext() as ctx:
        ctx.prec = FREE_ENERGY_DIGITS
        eps_dec = Decimal(EPS)
        ulps_dec = Decimal(POTENTIAL_ULPS)
        ln_c0_common = Decimal(c0_common_mM).ln()

        declared_fe = species_registry.declared_free_energies(spec)
        # Pre-count (law_id, mode, index) across all sources to prevent Stage C edge_id collisions (F5).
        fe_key_counts: dict[tuple, int] = {}
        for where, entries in declared_fe:
            for index, entry in enumerate(entries):
                key = (entry.law_id, entry.mode, index) if entry.law_id is not None else (where, index)
                fe_key_counts[key] = fe_key_counts.get(key, 0) + 1
        used_cycle_ids: set[str] = set()

        for source_idx, (where, entries) in enumerate(declared_fe):
            for index, entry in enumerate(entries):
                at = f"{where}, entry {index}"
                law_label = (
                    "" if entry.law_id is None else f" ({entry.law_id}'s cycle, mode {entry.mode})"
                )
                key = (entry.law_id, entry.mode, index) if entry.law_id is not None else (where, index)
                if entry.law_id is not None:
                    base_id = (
                        f"cycle:{entry.law_id}:{entry.mode}#{index}"
                        if fe_key_counts[key] == 1
                        else f"cycle:{where}:{entry.law_id}:{entry.mode}#{index}"
                    )
                else:
                    base_id = f"cycle:{where}#{index}"
                edge_id = base_id if base_id not in used_cycle_ids else f"{base_id}@{source_idx}"
                used_cycle_ids.add(edge_id)
                stray = [sp for sp, _ in entry.stoichiometry if species_ids and sp not in valid_names]
                if stray:
                    findings.append(
                        _finding(
                            "unknown_species",
                            edge_id,
                            f"{at}{law_label}: names unknown species {stray[0]!r}",
                            {"species": stray[0], "where": at},
                        )
                    )
                    continue

                if all(sp in valence_table for sp, _ in entry.stoichiometry):
                    q_delta = sum(
                        _to_fraction(nu) * valence_table[sp] for sp, nu in entry.stoichiometry
                    )
                    if q_delta != 0:
                        findings.append(
                            _finding(
                                "charge_imbalance",
                                edge_id,
                                f"{at}{law_label}: net charge change is {float(q_delta):+g}",
                                {"charge_delta": float(q_delta), "where": at},
                            )
                        )

                if entry.dG_kJ_mol is None:
                    dg_raw = Decimal(entry.dG_RT)
                else:
                    from cells.registry.kind_registry import TEMPERATURE_INDEPENDENT

                    if entry.dG_basis != TEMPERATURE_INDEPENDENT:
                        raise ConfigError(
                            f"{at}{law_label}: unsupported dG_basis {entry.dG_basis!r}"
                        )
                    temp_conv = model_temp if model_temp is not None else 298.15
                    dg_raw = (
                        Decimal(entry.dG_kJ_mol)
                        * Decimal(1000)
                        / (Decimal(GAS_CONSTANT_J_MOL_K) * Decimal(temp_conv))
                        + Decimal(entry.dG_RT_offset or 0.0)
                    )
                net = sum(Decimal(str(nu)) for _, nu in entry.stoichiometry)
                shift = net * (ln_c0_common - Decimal(entry.c0).ln())
                converted = dg_raw + shift

                has_all_mu = all(sp in mu_table for sp, _ in entry.stoichiometry)
                band = None
                band_source = "rounding"
                reg_sum = None
                residual = None
                if has_all_mu:
                    terms = tuple(
                        (nu, float(mu_table[sp])) for sp, nu in entry.stoichiometry
                    )
                    band = species_registry._law_band(entry, terms, c0_common_mM, at)
                    if band is not None:
                        band_source = "law_form_band"
                    else:
                        mag = (
                            sum(
                                abs(Decimal(str(nu)) * mu_table[sp])
                                for sp, nu in entry.stoichiometry
                            )
                            + abs(dg_raw)
                            + abs(shift)
                        )
                        band = ulps_dec * eps_dec * mag
                    if entry.dG_kJ_mol is not None:
                        band += Decimal(math.ulp(float(dg_raw)))
                    reg_sum = sum(
                        Decimal(str(nu)) * mu_table[sp] for sp, nu in entry.stoichiometry
                    )
                    residual = converted - reg_sum
                    if abs(residual) > band:
                        findings.append(
                            _finding(
                                "free_energy_mismatch",
                                edge_id,
                                f"{at}{law_label}: dG°/RT = {float(converted)!r} at "
                                f"{c0_common_mM!r} mM vs species_registry sum {float(reg_sum)!r} "
                                f"(residual {float(residual):+.3e} RT > {band_source} "
                                f"{float(band):.3e} RT)",
                                {
                                    "where": at,
                                    "law_id": entry.law_id,
                                    "mode": entry.mode,
                                    "dG_RT": float(converted),
                                    "registry_dG_RT": float(reg_sum),
                                    "residual_RT": float(residual),
                                    "band_RT": float(band),
                                    "band_source": band_source,
                                },
                            )
                        )
                else:
                    mag = abs(dg_raw) + abs(shift) + Decimal(1)
                    band = ulps_dec * eps_dec * mag
                    if entry.dG_kJ_mol is not None:
                        band += Decimal(math.ulp(float(dg_raw)))

                edges.append(
                    NetworkEdge(
                        id=edge_id,
                        kind="cycle",
                        stoichiometry=tuple(
                            (sp, _to_fraction(nu)) for sp, nu in entry.stoichiometry
                        ),
                        dG_RT=+converted,
                        band_RT=+band,
                        source=entry.law_id or where,
                    )
                )
                cycles_report.append(
                    {
                        "id": edge_id,
                        "where": where,
                        "law_id": entry.law_id,
                        "mode": entry.mode,
                        "stoichiometry": {sp: nu for sp, nu in entry.stoichiometry},
                        "dG_RT": float(converted),
                        "ln_K_eq": float(-converted),
                        "registry_dG_RT": None if reg_sum is None else float(reg_sum),
                        "residual_RT": None if residual is None else float(residual),
                        "band_RT": float(band),
                        "band_source": band_source,
                        "standard_concentration_mM": c0_common_mM,
                    }
                )

    # ------------------------------------------------------------------ Stage D: Cited reactions
    with localcontext() as ctx:
        ctx.prec = FREE_ENERGY_DIGITS
        eps_dec = Decimal(EPS)
        ulps_dec = Decimal(POTENTIAL_ULPS)
        for reaction in all_cited:
            scope = f"cited:{reaction.id}"
            stray = [
                sp for sp, _ in reaction.stoichiometry if valid_names and sp not in valid_names
            ]
            if stray:
                findings.append(
                    _finding(
                        "unknown_species",
                        scope,
                        f"Cited reaction {reaction.id!r} ({reaction.source}) names unknown "
                        f"species/form {stray[0]!r}",
                        {"reaction": reaction.id, "species": stray[0]},
                    )
                )
                continue
            if any(
                getattr(reaction, k) is not None
                for k in (
                    "temperature_K",
                    "pH",
                    "ionic_strength_M",
                    "free_mg_mM",
                    "frame",
                    "transform",
                )
            ):
                condition_records.append(
                    (
                        scope,
                        {
                            "source": reaction.source,
                            "temperature_K": reaction.temperature_K,
                            "standard_concentration_mM": reaction.standard_concentration_mM,
                            "pH": reaction.pH,
                            "ionic_strength_M": reaction.ionic_strength_M,
                            "free_mg_mM": reaction.free_mg_mM,
                            "frame": reaction.frame,
                            "transform": reaction.transform,
                            "check_c0_against_registry": False,
                        },
                    )
                )

            if all(sp in valence_table for sp, _ in reaction.stoichiometry):
                q_delta = sum(
                    _to_fraction(nu) * valence_table[sp] for sp, nu in reaction.stoichiometry
                )
                if q_delta != 0:
                    findings.append(
                        _finding(
                            "charge_imbalance",
                            scope,
                            f"Cited reaction {reaction.id!r} ({reaction.source}) changes net "
                            f"charge by {float(q_delta):+g}",
                            {"reaction": reaction.id, "charge_delta": float(q_delta)},
                        )
                    )

            converted, raw_dg, shift, c0_entry = _decimal_cited_dG_RT(
                reaction, c0_common_mM, model_temp
            )
            has_all_mu = all(sp in mu_table for sp, _ in reaction.stoichiometry)
            reg_sum = None
            residual = None
            if has_all_mu:
                reg_sum = sum(
                    Decimal(str(nu)) * mu_table[sp] for sp, nu in reaction.stoichiometry
                )
                residual = converted - reg_sum
                mag = (
                    sum(abs(Decimal(str(nu)) * mu_table[sp]) for sp, nu in reaction.stoichiometry)
                    + abs(raw_dg)
                    + abs(shift)
                )
            else:
                mag = abs(raw_dg) + abs(shift) + Decimal(1)

            if reaction.tolerance_RT is not None:
                band = Decimal(reaction.tolerance_RT)
            else:
                band = ulps_dec * eps_dec * (mag if mag > 0 else Decimal(1))

            if has_all_mu and not reaction.independent and abs(residual) > band:
                findings.append(
                    _finding(
                        "cited_reaction_mismatch",
                        scope,
                        f"Cited reaction {reaction.id!r} ({reaction.source}) gives dG°/RT = "
                        f"{float(converted)!r} at {c0_common_mM!r} mM (from {c0_entry!r} mM), "
                        f"whereas species_registry sum(nu * mu°/RT) gives {float(reg_sum)!r}: "
                        f"residual {float(residual):+.6e} RT exceeds tolerance "
                        f"{float(band):.3e} RT",
                        {
                            "reaction": reaction.id,
                            "source": reaction.source,
                            "cited_dG_RT": float(converted),
                            "registry_dG_RT": float(reg_sum),
                            "residual_RT": float(residual),
                            "tolerance_RT": float(band),
                        },
                    )
                )

            edges.append(
                NetworkEdge(
                    id=scope,
                    kind="cited_reaction",
                    stoichiometry=tuple(
                        (sp, _to_fraction(nu)) for sp, nu in reaction.stoichiometry
                    ),
                    dG_RT=+converted,
                    band_RT=+band,
                    source=reaction.source,
                )
            )
            cited_report.append(
                {
                    "id": scope,
                    "reaction_id": reaction.id,
                    "source": reaction.source,
                    "stoichiometry": {sp: nu for sp, nu in reaction.stoichiometry},
                    "independent": reaction.independent,
                    "dG_RT": float(converted),
                    "ln_K_eq": float(-converted),
                    "registry_dG_RT": None if reg_sum is None else float(reg_sum),
                    "residual_RT": None if residual is None else float(residual),
                    "tolerance_RT": float(band),
                    "standard_concentration_mM": c0_common_mM,
                }
            )

    # ------------------------------------------------------------------ Stage E: Conditions
    for scope, rec in condition_records:
        tid = rec["transform"]
        if tid is not None:
            if tid not in graph.transforms:
                findings.append(
                    _finding(
                        "unknown_transform",
                        scope,
                        f"{scope} references undeclared condition transform {tid!r}",
                        {"transform": tid},
                    )
                )
            else:
                # F9: verify the named transform's quantity & endpoints apply to this entry.
                t_obj = graph.transforms[tid]
                entry_val = rec.get(t_obj.quantity)
                if (
                    entry_val is None
                    and t_obj.quantity == "standard_concentration_mM"
                    and reg is not None
                ):
                    entry_val = reg.standard_concentration_mM
                if entry_val is None and t_obj.quantity == "temperature_K":
                    entry_val = model_temp
                if entry_val is None or not (
                    _values_match(t_obj.quantity, entry_val, t_obj.from_value, temperature_tolerance_K)
                    or _values_match(t_obj.quantity, entry_val, t_obj.to_value, temperature_tolerance_K)
                ):
                    findings.append(
                        _finding(
                            "inapplicable_transform",
                            scope,
                            f"{scope} cites transform {tid!r} ({t_obj.quantity}: "
                            f"{t_obj.from_value!r} <-> {t_obj.to_value!r}), which does not match "
                            f"the entry's {t_obj.quantity} = {entry_val!r}",
                            {
                                "transform": tid,
                                "quantity": t_obj.quantity,
                                "entry_value": entry_val,
                                "from_value": t_obj.from_value,
                                "to_value": t_obj.to_value,
                            },
                        )
                    )
        t_ref = rec["temperature_K"]
        if t_ref is not None and model_temp is not None:
            if not graph.bridged("temperature_K", t_ref, model_temp):
                findings.append(
                    _finding(
                        "temperature_mismatch",
                        scope,
                        f"{scope} ({rec['source']}) holds at T_ref = {t_ref!r} K, differing from "
                        f"model temperature_K = {model_temp!r} K by {t_ref - model_temp:+.4g} K "
                        "without a declared temperature_K transform",
                        {
                            "entry_temperature_K": t_ref,
                            "model_temperature_K": model_temp,
                            "delta_K": t_ref - model_temp,
                            "source": rec["source"],
                        },
                    )
                )
        if rec["check_c0_against_registry"]:
            c0_ref = rec["standard_concentration_mM"]
            if (
                c0_ref is not None
                and reg is not None
                and reg.standard_concentration_mM is not None
                and not graph.bridged(
                    "standard_concentration_mM", c0_ref, reg.standard_concentration_mM
                )
            ):
                findings.append(
                    _finding(
                        "standard_state_mismatch",
                        scope,
                        f"{scope} ({rec['source']}) cites standard_concentration_mM = {c0_ref!r} "
                        f"mM, conflicting with model standard_concentration_mM = "
                        f"{reg.standard_concentration_mM!r} mM without a declared transform",
                        {
                            "entry_c0_mM": c0_ref,
                            "model_c0_mM": reg.standard_concentration_mM,
                            "source": rec["source"],
                        },
                    )
                )

    for quantity in ("pH", "ionic_strength_M", "free_mg_mM", "frame", "temperature_K"):
        declared_items = [
            (scope, rec[quantity])
            for scope, rec in condition_records
            if rec[quantity] is not None
        ]
        if len(declared_items) < 2:
            continue
        groups = graph.partition(quantity, declared_items)
        if len(groups) > 1:
            code = "frame_mismatch" if quantity == "frame" else "condition_mismatch"
            group_summaries = [
                {
                    "value": g[0][1],
                    "scopes": [s for s, _ in g],
                }
                for g in groups
            ]
            desc = ", ".join(
                f"{g['value']!r} ({', '.join(g['scopes'])})" for g in group_summaries
            )
            findings.append(
                _finding(
                    code,
                    f"condition:{quantity}",
                    f"Conflicting {quantity} conditions without a declared transform: {desc}",
                    {"quantity": quantity, "groups": group_summaries},
                )
            )

    # ------------------------------------------------------------------ Stage F: Loop closure
    loop_result = audit_reaction_network(edges, loop_tolerance_RT=loop_tolerance_RT)
    findings.extend(loop_result["findings"])

    return {
        "format": FORMAT,
        "ok": not findings,
        "model_temperature_K": model_temp,
        "standard_concentration_mM": c0_common_mM,
        "strict_sources": strict_sources,
        "summary": {
            "species_potentials": len(potentials_report),
            "bindings": len(bindings_report),
            "reactions": len(reactions_report),
            "cycles": len(cycles_report),
            "cited_reactions": len(cited_report),
            "transforms": len(all_transforms),
            "network_edges": len(edges),
            "independent_loops": len(loop_result["loops"]),
            "findings": len(findings),
        },
        "potentials": potentials_report,
        "bindings": bindings_report,
        "reactions": reactions_report,
        "cycles": cycles_report,
        "cited_reactions": cited_report,
        "loops": loop_result["loops"],
        "findings": findings,
    }


def check_thermodynamic_consistency(
    spec,
    *,
    strict_sources: bool | None = None,
    cited_reactions=(),
    transforms=(),
    temperature_tolerance_K: float | None = None,
    loop_tolerance_RT: float | None = None,
) -> dict:
    """Alias of ``audit_spec`` returning the structured thermodynamic consistency audit report."""
    return audit_spec(
        spec,
        strict_sources=strict_sources,
        cited_reactions=cited_reactions,
        transforms=transforms,
        temperature_tolerance_K=temperature_tolerance_K,
        loop_tolerance_RT=loop_tolerance_RT,
    )


def require_thermodynamic_consistency(
    spec,
    *,
    strict_sources: bool | None = None,
    cited_reactions=(),
    transforms=(),
    temperature_tolerance_K: float | None = None,
    loop_tolerance_RT: float | None = None,
) -> dict:
    """Run ``audit_spec`` and raise ``ConfigError`` naming all findings if inconsistent."""
    report = audit_spec(
        spec,
        strict_sources=strict_sources,
        cited_reactions=cited_reactions,
        transforms=transforms,
        temperature_tolerance_K=temperature_tolerance_K,
        loop_tolerance_RT=loop_tolerance_RT,
    )
    if not report["ok"]:
        lines = [f"[{f['code']}] ({f['scope']}) {f['message']}" for f in report["findings"]]
        raise ConfigError(
            f"Thermodynamic consistency check failed with {len(lines)} finding(s):\n"
            + "\n".join(lines)
        )
    return report
