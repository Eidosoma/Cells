"""Thermodynamic consistency, provenance, and loop-closure auditor (FR-68).

docs/THERMODYNAMIC_CONSISTENCY_DESIGN.md: host-side verification of standard chemical potentials,
reference-condition alignment, cited reaction free energies / equilibrium constants, and exact
Hess-law / Wegscheider loop closure across species-registry bindings, passive local reactions,
transporter cycle populations, and independent or cited reactions.

Pure host-side arithmetic (exact ``fractions.Fraction`` RREF nullspace, exact rational Farkas /
simplex joint-feasibility certification, and 50-digit ``decimal.Decimal`` energy conversions):
nothing here reaches any traced JAX program (D148).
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
PASSIVE_SATURABLE_REACTION_LAW = (
    "cells.species_reaction.reversible_saturable_detailed_balance@1"
)
PASSIVE_REACTION_LAWS = frozenset((PASSIVE_REACTION_LAW, PASSIVE_SATURABLE_REACTION_LAW))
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


def _exact_energy_fraction(value, label: str) -> Fraction:
    """Exact rational representation of a finite energy/band value."""
    if isinstance(value, bool):
        raise ConfigError(f"{label} must be a finite number, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, (Decimal, float)):
        if not math.isfinite(value):
            raise ConfigError(f"{label} must be finite, got {value!r}")
        return Fraction(value)
    raise ConfigError(f"{label} must be a finite number, got {type(value).__name__}")


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else 0


def _rref_exact(
    exact: list[list[Fraction]],
) -> tuple[list[list[Fraction]], list[int], list[int]]:
    """Exact Gauss-Jordan RREF over Q returning ``(a_rref, indep_rows, pivot_cols)``.

    ``indep_rows`` indexes ``rank`` linearly independent original rows of ``exact`` and
    ``pivot_cols`` indexes the ``rank`` pivot columns so that the ``rank x rank`` submatrix
    ``M = exact[indep_rows, pivot_cols]`` is invertible and ``a_rref = M^{-1} exact[indep_rows]``.
    """
    m = len(exact)
    if m == 0:
        return [], [], []
    n = len(exact[0])
    if n == 0:
        return [], [], []

    rref = [row[:] for row in exact]
    row_perm = list(range(m))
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
            row_perm[row_idx], row_perm[pivot_row] = row_perm[pivot_row], row_perm[row_idx]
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
    return rref[:row_idx], row_perm[:row_idx], pivots


def _nullspace_from_rref(
    exact: list[list[Fraction]],
    a_rref: list[list[Fraction]],
    pivots: list[int],
    n_cols: int,
) -> tuple[tuple[int, ...], ...]:
    """Construct primitive integer kernel basis from RREF and self-verify ``exact @ c == 0``."""
    pivot_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    basis: list[tuple[int, ...]] = []
    for free_col in free_cols:
        vec = [Fraction(0)] * n_cols
        vec[free_col] = Fraction(1)
        for r, piv_col in enumerate(pivots):
            vec[piv_col] = -a_rref[r][free_col]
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
            if sum(row[j] * ints[j] for j in range(n_cols)) != 0:
                raise AssertionError("Nullspace vector failed exact rational S @ c == 0 check")
        basis.append(tuple(ints))
    return tuple(basis)


def _solve_linear_exact(
    matrix_a: list[list[Fraction]],
    rhs_b: list[Fraction],
) -> list[Fraction]:
    """Solve a square nonsingular linear system ``matrix_a @ x = rhs_b`` in exact Q arithmetic."""
    r = len(matrix_a)
    aug = [list(matrix_a[i]) + [rhs_b[i]] for i in range(r)]
    for col in range(r):
        pivot_row = None
        for i in range(col, r):
            if aug[i][col] != 0:
                pivot_row = i
                break
        if pivot_row is None:
            raise AssertionError("Singular pivot submatrix in exact rational linear solve")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        if piv != 1:
            aug[col] = [x / piv for x in aug[col]]
        for i in range(r):
            if i != col and aug[i][col] != 0:
                factor = aug[i][col]
                aug[i] = [aug[i][j] - factor * aug[col][j] for j in range(r + 1)]
    return [aug[i][r] for i in range(r)]


def _scale_to_primitive_int_cycle(
    c_raw: list[Fraction],
    g_fracs: list[Fraction],
) -> tuple[int, ...]:
    """Scale a nonzero rational cycle to primitive integers oriented with ``c^T g > 0``."""
    denom_lcm = 1
    for x in c_raw:
        denom_lcm = _lcm(denom_lcm, x.denominator)
    ints = [int(x * denom_lcm) for x in c_raw]
    g = 0
    for v in ints:
        g = math.gcd(g, abs(v))
    if g == 0:
        raise AssertionError("Dual Farkas certificate produced zero cycle")
    if g > 1:
        ints = [v // g for v in ints]
    res = sum(ints[e] * g_fracs[e] for e in range(len(ints)))
    if res < 0:
        ints = [-v for v in ints]
    elif res == 0:
        for v in ints:
            if v != 0:
                if v < 0:
                    ints = [-u for u in ints]
                break
    return tuple(ints)


def _check_joint_feasibility(
    matrix: list[list[Fraction]],
    active_species: list[str],
    g_fracs: list[Fraction],
    b_fracs: list[Fraction],
    *,
    rref_data: tuple[list[list[Fraction]], list[int], list[int]] | None = None,
) -> tuple[bool, dict[str, Fraction] | None, tuple[int, ...] | None]:
    """Exact rational Farkas / simplex test for ``exists mu in Q^k: |s_e^T mu - g_e| <= b_e``.

    By Farkas's lemma over Q, either:
      - ``(True, mu_map, None)`` where ``mu_map`` is an exact rational witness potential vector
        self-verified against ``|(S^T mu)_e - g_e| <= b_e`` for every edge ``e``; or
      - ``(False, None, c_int)`` where ``c_int`` is a primitive integer cycle self-verified
        against ``S @ c_int == 0`` and ``|c_int^T g| > sum_e |c_int[e]| * b_e``.

    Uses an exact pure-stdlib ``Fraction`` simplex solver with Bland's anti-cycling rule on the
    bounded dual Farkas LP:
        max  sum_e u_e (-g_e - b_e) + sum_e v_e (g_e - b_e)
        s.t. A_rref (u - v) = 0,  sum_e (u_e + v_e) + s = 1,  u, v, s >= 0
    where ``A_rref = M^{-1} S[indep_rows, :]`` has small rational entries so high-precision
    energy values remain confined to the objective row.
    """
    m = len(g_fracs)
    k = len(active_species)
    if m == 0:
        return True, {}, None

    if rref_data is None:
        a_rref, indep_rows, pivot_cols = _rref_exact(matrix) if matrix else ([], [], [])
    else:
        a_rref, indep_rows, pivot_cols = rref_data
    r = len(pivot_cols)

    # Degenerate case r == 0: S is identically zero (no active species or cancelling rows).
    if r == 0:
        worst_e = None
        worst_excess = Fraction(0)
        for e in range(m):
            excess = abs(g_fracs[e]) - b_fracs[e]
            if excess > worst_excess:
                worst_excess = excess
                worst_e = e
        if worst_e is None:
            return True, {sp: Fraction(0) for sp in active_species}, None
        sign = 1 if g_fracs[worst_e] >= 0 else -1
        c_int = tuple(sign if j == worst_e else 0 for j in range(m))
        for row in matrix:
            if sum(row[j] * c_int[j] for j in range(m)) != 0:
                raise AssertionError("Zero-rank certificate failed S @ c == 0")
        if abs(sum(c_int[e] * g_fracs[e] for e in range(m))) <= sum(
            abs(c_int[e]) * b_fracs[e] for e in range(m)
        ):
            raise AssertionError("Zero-rank certificate failed strict violation check")
        return False, None, c_int

    # Full column rank case d == m - r == 0: no stoichiometric cycles; S^T mu = g is always exact.
    if r == m:
        m_transpose = [
            [matrix[indep_rows[j]][pivot_cols[i]] for j in range(r)] for i in range(r)
        ]
        rhs = [g_fracs[pivot_cols[i]] for i in range(r)]
        mu_indep = _solve_linear_exact(m_transpose, rhs)
        mu_vec = [Fraction(0)] * k
        for j, sp_idx in enumerate(indep_rows):
            mu_vec[sp_idx] = mu_indep[j]
        for e in range(m):
            pred = sum(matrix[i][e] * mu_vec[i] for i in range(k))
            if abs(pred - g_fracs[e]) > b_fracs[e]:
                raise AssertionError("Full-rank primal witness failed exact edge bound check")
        return True, {active_species[i]: mu_vec[i] for i in range(k)}, None

    # General case (r > 0, d = m - r > 0): bounded dual Farkas LP with Bland's anti-cycling rule.
    # Variables: 0..m-1 = u_0..u_{m-1}, m..2m-1 = v_0..v_{m-1}, 2m = s.
    n_vars = 2 * m + 1
    n_rows = r + 1
    zero = Fraction(0)
    one = Fraction(1)

    tab: list[list[Fraction]] = []
    for i in range(r):
        row_a = a_rref[i]
        tab.append(list(row_a) + [-x for x in row_a] + [zero, zero])
    # Normalization row: sum_e (u_e + v_e) + s = 1, eliminating initial basic u_p (p in pivot_cols).
    norm_row = [one] * (n_vars + 1)
    for i in range(r):
        row_i = tab[i]
        for j in range(n_vars + 1):
            if row_i[j] != 0:
                norm_row[j] -= row_i[j]
    tab.append(norm_row)

    basis = list(pivot_cols) + [2 * m]
    c_obj = (
        [-g_fracs[e] - b_fracs[e] for e in range(m)]
        + [g_fracs[e] - b_fracs[e] for e in range(m)]
        + [zero]
    )
    rc = list(c_obj)
    obj = zero
    for i in range(n_rows):
        coef = rc[basis[i]]
        if coef != 0:
            row_i = tab[i]
            for j in range(n_vars):
                if row_i[j] != 0:
                    rc[j] -= coef * row_i[j]
            obj += coef * row_i[n_vars]

    max_pivots = max(50_000, 50 * n_vars * n_rows)
    for _ in range(max_pivots):
        # Bland's entering rule: smallest variable index with strictly positive reduced cost.
        enter = None
        for j in range(n_vars):
            if rc[j] > 0:
                enter = j
                break
        if enter is None:
            break

        # Bland's leaving rule: minimum ratio tab[i][rhs] / tab[i][enter], tie-break by basis[i].
        leave_row = None
        best_key: tuple[Fraction, int] | None = None
        for i in range(n_rows):
            a_ie = tab[i][enter]
            if a_ie > 0:
                key = (tab[i][n_vars] / a_ie, basis[i])
                if best_key is None or key < best_key:
                    best_key = key
                    leave_row = i
        if leave_row is None:
            raise AssertionError("Bounded dual Farkas LP appeared unbounded")

        piv = tab[leave_row][enter]
        lrow = tab[leave_row]
        if piv != 1:
            lrow = [x / piv for x in lrow]
            tab[leave_row] = lrow
        for i in range(n_rows):
            if i != leave_row:
                fac = tab[i][enter]
                if fac != 0:
                    row_i = tab[i]
                    for j in range(n_vars + 1):
                        if lrow[j] != 0:
                            row_i[j] -= fac * lrow[j]
        rc_enter = rc[enter]
        obj += rc_enter * lrow[n_vars]
        for j in range(n_vars):
            if lrow[j] != 0:
                rc[j] -= rc_enter * lrow[j]
        basis[leave_row] = enter
    else:
        raise RuntimeError(
            f"Exact Farkas simplex exceeded safety cap ({max_pivots} pivots) on "
            f"{k}-species, {m}-edge network"
        )

    if obj < 0:
        raise AssertionError(f"Dual Farkas LP optimal objective {obj!r} < 0")

    if obj > 0:
        vals = [zero] * n_vars
        for i in range(n_rows):
            vals[basis[i]] = tab[i][n_vars]
        c_raw = [vals[m + e] - vals[e] for e in range(m)]
        c_int = _scale_to_primitive_int_cycle(c_raw, g_fracs)
        for row in matrix:
            if sum(row[e] * c_int[e] for e in range(m)) != 0:
                raise AssertionError("Farkas infeasibility certificate failed S @ c == 0")
        lhs = abs(sum(c_int[e] * g_fracs[e] for e in range(m)))
        rhs = sum(abs(c_int[e]) * b_fracs[e] for e in range(m))
        if lhs <= rhs:
            raise AssertionError(
                f"Farkas infeasibility certificate failed strict violation check ({lhs} <= {rhs})"
            )
        return False, None, c_int

    # obj == 0: jointly feasible. Extract simplex multipliers directly from final reduced costs:
    # column s = e_r => rc[2m] = -theta (= -obj = 0), and
    # column u_{p_i} = e_i + e_r => rc[p_i] = c[p_i] - (pi_i + theta).
    theta = -rc[2 * m]
    if theta != 0:
        raise AssertionError(f"Expected theta == 0 at obj == 0 optimality, got {theta!r}")
    pi_rref = [c_obj[pivot_cols[i]] - rc[pivot_cols[i]] - theta for i in range(r)]
    m_transpose = [
        [matrix[indep_rows[j]][pivot_cols[i]] for j in range(r)] for i in range(r)
    ]
    mu_indep = _solve_linear_exact(m_transpose, [-x for x in pi_rref])
    mu_vec = [zero] * k
    for j, sp_idx in enumerate(indep_rows):
        mu_vec[sp_idx] = mu_indep[j]
    for e in range(m):
        pred = sum(matrix[i][e] * mu_vec[i] for i in range(k))
        if abs(pred - g_fracs[e]) > b_fracs[e]:
            raise AssertionError(
                f"Primal witness potential failed exact edge bound on edge {e}: "
                f"|{pred} - {g_fracs[e]}| > {b_fracs[e]}"
            )
    return True, {active_species[i]: mu_vec[i] for i in range(k)}, None


def rational_nullspace(matrix: list[list[Fraction]]) -> tuple[tuple[int, ...], ...]:
    """Exact canonical basis of ker(M) over Q as primitive integer tuples.

    Uses Gauss-Jordan RREF over ``fractions.Fraction`` so rank and nullspace vectors suffer zero
    floating-point conditioning error. Each basis vector is scaled to primitive integers with its
    first nonzero entry positive and verified against ``M @ c == 0`` identically in exact
    rational arithmetic. Raises ``ValueError`` on ragged row lengths or non-finite entries.
    """
    if not matrix:
        return ()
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
    a_rref, _indep_rows, pivots = _rref_exact(exact)
    return _nullspace_from_rref(exact, a_rref, pivots, n)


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
    """Run exact rational Hess-law / Wegscheider loop-closure and joint-feasibility certification.

    In default per-edge-band mode (``loop_tolerance_RT is None``) and exact zero-tolerance mode
    (``loop_tolerance_RT == 0.0``), certifies **joint feasibility** (``certification ==
    "joint_feasibility"``) via Farkas's lemma over Q: either there exists an exact species
    potential vector ``mu`` satisfying ``|s_e^T mu - dG_e/RT| <= b_e`` for every edge (returned in
    ``witness_potentials_RT``), or an exact primitive integer violating cycle ``c in ker(S)`` is
    emitted (independent of edge ID ordering). In explicit positive scalar override mode
    (``loop_tolerance_RT > 0.0``), checks the RREF basis cycles against that scalar cap and labels
    ``certification == "basis_cycles_only"``, ``joint_feasible == None``.

    Columns are ordered tightest-band first so tight basis loops remain isolated in pivot columns.
    Refuses duplicate edge IDs, non-finite/negative bands, and invalid ``loop_tolerance_RT`` with
    ``ConfigError``. Zero-stoichiometry edges always form unit nullspace loops and are checked
    uniformly.
    """
    if loop_tolerance_RT is not None:
        loop_tolerance_RT = species_registry._nonnegative(loop_tolerance_RT, "loop_tolerance_RT")

    certify_joint = loop_tolerance_RT is None or loop_tolerance_RT == 0.0
    certification = "joint_feasibility" if certify_joint else "basis_cycles_only"

    seen_ids: set[str] = set()
    validated_edges: list[tuple[NetworkEdge, Fraction, Fraction]] = []
    for edge in edges:
        if edge.id in seen_ids:
            raise ConfigError(f"Duplicate network edge id {edge.id!r}")
        seen_ids.add(edge.id)
        g_q = _exact_energy_fraction(edge.dG_RT, f"Network edge {edge.id!r}: dG_RT")
        b_raw_q = _exact_energy_fraction(edge.band_RT, f"Network edge {edge.id!r}: band_RT")
        if b_raw_q < 0:
            raise ConfigError(
                f"Network edge {edge.id!r}: band_RT must be non-negative, got {edge.band_RT!r}"
            )
        validated_edges.append((edge, g_q, b_raw_q))

    if not validated_edges:
        return {
            "ok": True,
            "certification": certification,
            "joint_feasible": True if certify_joint else None,
            "witness_potentials_RT": {} if certify_joint else None,
            "infeasibility_certificate": None,
            "loops": [],
            "findings": [],
        }

    ordered_triples = sorted(
        validated_edges,
        key=lambda item: (item[2], KIND_RANK.get(item[0].kind, 99), item[0].id),
    )
    ordered = [item[0] for item in ordered_triples]
    g_fracs = [item[1] for item in ordered_triples]
    eps_q = Fraction(EPS)
    ulps_q = Fraction(POTENTIAL_ULPS)
    if loop_tolerance_RT == 0.0:
        b_fracs = [Fraction(0)] * len(ordered)
    else:
        b_fracs = [
            b_raw_q + ulps_q * eps_q * abs(g_q)
            for _, g_q, b_raw_q in ordered_triples
        ]

    active_species = sorted({sp for edge in ordered for sp, nu in edge.stoichiometry if nu != 0})
    if not active_species:
        # Every zero-stoichiometry edge is a 1-edge closed loop (ker(S) = Q^n; F4).
        matrix: list[list[Fraction]] = []
        rref_data: tuple[list[list[Fraction]], list[int], list[int]] = ([], [], [])
        basis = tuple(
            tuple(1 if j == i else 0 for j in range(len(ordered)))
            for i in range(len(ordered))
        )
    else:
        row_index = {sp: i for i, sp in enumerate(active_species)}
        matrix = [[Fraction(0)] * len(ordered) for _ in range(len(active_species))]
        for col, edge in enumerate(ordered):
            for sp, nu in edge.stoichiometry:
                q = _to_fraction(nu)
                if q != 0:
                    matrix[row_index[sp]][col] += q
        a_rref, indep_rows, pivot_cols = _rref_exact(matrix)
        rref_data = (a_rref, indep_rows, pivot_cols)
        basis = _nullspace_from_rref(matrix, a_rref, pivot_cols, len(ordered))

    loops_report: list[dict] = []
    findings: list[dict] = []
    scalar_tol_q = None if loop_tolerance_RT is None else Fraction(loop_tolerance_RT)

    for idx, coeffs in enumerate(basis):
        terms = [(ordered[j], c) for j, c in enumerate(coeffs) if c != 0]
        res_q = sum((c * g_fracs[j] for j, c in enumerate(coeffs) if c != 0), Fraction(0))
        ln_k_q = -res_q
        if scalar_tol_q is not None:
            band_q = scalar_tol_q
        else:
            band_q = sum((abs(c) * b_fracs[j] for j, c in enumerate(coeffs) if c != 0), Fraction(0))
        loop_ok = abs(res_q) <= band_q
        cycle_map = {edge.id: c for edge, c in terms}
        entry = {
            "index": idx,
            "source": "rref_basis",
            "coefficients": cycle_map,
            "residual_RT": float(res_q),
            "ln_K_sum": float(ln_k_q),
            "band_RT": float(band_q),
            "ok": loop_ok,
        }
        loops_report.append(entry)
        if not loop_ok:
            cycle_str = " + ".join(f"({c:+d})*{edge.id}" for edge, c in terms)
            findings.append(
                _finding(
                    "loop_closure_violation",
                    f"loop:{idx}",
                    f"Thermodynamic loop {idx} [{cycle_str}] violates Hess's law / "
                    f"Wegscheider's condition: sum(c * dG°/RT) = {float(res_q):+.6e} RT "
                    f"(sum(c * ln K) = {float(ln_k_q):+.6e}), exceeding band "
                    f"{float(band_q):.3e} RT",
                    {
                        "index": idx,
                        "source": "rref_basis",
                        "coefficients": cycle_map,
                        "residual_RT": float(res_q),
                        "ln_K_sum": float(ln_k_q),
                        "band_RT": float(band_q),
                    },
                )
            )

    joint_feasible: bool | None = None
    witness_potentials_RT: dict[str, float] | None = None
    infeasibility_certificate: dict | None = None

    if certify_joint:
        joint_feasible, witness_mu_q, cert_int = _check_joint_feasibility(
            matrix, active_species, g_fracs, b_fracs, rref_data=rref_data
        )
        if joint_feasible:
            if findings:
                raise AssertionError(
                    "Farkas inconsistency: basis loop failed despite verified primal witness"
                )
            assert witness_mu_q is not None
            witness_potentials_RT = {sp: float(val) for sp, val in witness_mu_q.items()}
        else:
            assert cert_int is not None
            cert_terms = [(ordered[j], c) for j, c in enumerate(cert_int) if c != 0]
            cert_res_q = sum(
                (c * g_fracs[j] for j, c in enumerate(cert_int) if c != 0), Fraction(0)
            )
            cert_ln_k_q = -cert_res_q
            cert_band_q = sum(
                (abs(c) * b_fracs[j] for j, c in enumerate(cert_int) if c != 0), Fraction(0)
            )
            if abs(cert_res_q) <= cert_band_q:
                raise AssertionError("Farkas certificate did not strictly exceed its loop band")
            cert_cycle_map = {edge.id: c for edge, c in cert_terms}
            infeasibility_certificate = {
                "coefficients": cert_cycle_map,
                "residual_RT": float(cert_res_q),
                "ln_K_sum": float(cert_ln_k_q),
                "band_RT": float(cert_band_q),
            }
            neg_cert = tuple(-v for v in cert_int)
            matched_failing_basis = any(
                not loops_report[i]["ok"] and (basis[i] == cert_int or basis[i] == neg_cert)
                for i in range(len(basis))
            )
            if not matched_failing_basis:
                cert_idx = len(loops_report)
                loops_report.append(
                    {
                        "index": cert_idx,
                        "source": "joint_feasibility_certificate",
                        "coefficients": cert_cycle_map,
                        "residual_RT": float(cert_res_q),
                        "ln_K_sum": float(cert_ln_k_q),
                        "band_RT": float(cert_band_q),
                        "ok": False,
                    }
                )
                cert_cycle_str = " + ".join(f"({c:+d})*{edge.id}" for edge, c in cert_terms)
                findings.append(
                    _finding(
                        "loop_closure_violation",
                        "loop:joint_feasibility",
                        f"Thermodynamic network is jointly infeasible; Farkas cycle "
                        f"[{cert_cycle_str}] violates Hess's law / Wegscheider's condition: "
                        f"sum(c * dG°/RT) = {float(cert_res_q):+.6e} RT "
                        f"(sum(c * ln K) = {float(cert_ln_k_q):+.6e}), exceeding band "
                        f"{float(cert_band_q):.3e} RT",
                        {
                            "index": cert_idx,
                            "source": "joint_feasibility_certificate",
                            "coefficients": cert_cycle_map,
                            "residual_RT": float(cert_res_q),
                            "ln_K_sum": float(cert_ln_k_q),
                            "band_RT": float(cert_band_q),
                        },
                    )
                )
            if not findings:
                raise AssertionError("Joint infeasibility must emit at least one finding")

    return {
        "ok": not findings,
        "certification": certification,
        "joint_feasible": joint_feasible,
        "witness_potentials_RT": witness_potentials_RT,
        "infeasibility_certificate": infeasibility_certificate,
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
                if rxn.law not in PASSIVE_REACTION_LAWS:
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
    independent_loop_count = sum(
        1 for loop in loop_result["loops"] if loop.get("source") != "joint_feasibility_certificate"
    )

    return {
        "format": FORMAT,
        "ok": not findings,
        "model_temperature_K": model_temp,
        "standard_concentration_mM": c0_common_mM,
        "strict_sources": strict_sources,
        "certification": loop_result["certification"],
        "joint_feasible": loop_result["joint_feasible"],
        "witness_potentials_RT": loop_result["witness_potentials_RT"],
        "infeasibility_certificate": loop_result["infeasibility_certificate"],
        "summary": {
            "species_potentials": len(potentials_report),
            "bindings": len(bindings_report),
            "reactions": len(reactions_report),
            "cycles": len(cycles_report),
            "cited_reactions": len(cited_report),
            "transforms": len(all_transforms),
            "network_edges": len(edges),
            "independent_loops": independent_loop_count,
            "certification": loop_result["certification"],
            "joint_feasible": loop_result["joint_feasible"],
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
