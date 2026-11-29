"""cells.assembly_geometry.bilayer_geometry@1: a closed bilayer vesicle's geometry from the counts (OL2).

The rulings are the design note's §0.2c rules 4, 5 and 8 and §0.2d items 1 and 2
(docs/ORIGIN_OF_LIFE_OL2_OL3_CHECK.md §1.2, §1.5).

**The footprint and the area.** Each membrane species declares its area per molecule per leaflet as
an integer k_i of a declared quantum q (m²), with its sourced area and source. The rounding is
declared as the nearest quantum: k_i must be an integer nearest to the sourced area over q (at a tie
either), and the parser refuses any other. The membrane's footprint is the exact
integer W(n) = Σ_i n_i k_i quanta, and the bilayer's area is A = q·W/2 (m²). From it:
R = (A/4π)^(1/2) (m), the area-equivalent radius, and V_sph(A) = A^(3/2)/(6√π) (m³). None is stored:
each is a function of the counts (R4).

**The encounter extents on m** (§0.2d item 2), for the geometric reaction laws (exchange.py,
permeation.py): `insertion_area` and `permeation_area` take E(m) = A(m) in m², `diffusion_radius`
takes E(m) = 4πR(m) in m, each times ρ0 = N_A·c0 in molecules per m³ (c0 in mol/L, times 10³ L/m³).
W(m) = W(n) − Σ_e k_e (n_e − m_e) is an exact integer, so both directions of a pair compute the same
extent, bit for bit. E(m) = 0 where W(m) = 0.

**The floor** (§0.2c rule 5): `vesicle_floor`, given in quanta, W_floor ≥ 1 (unsourced, and
marked so). A pair
whose step changes W and one of whose end states has W < W_floor has rate 0, tested on the end
states (kernel.py). A step that keeps W fires at its own rate. It requires `last_molecule: kept`,
and the founder is at or above it.

**Its part of F** is the closure cost C_close = 8πκ + 4πκ̄ (k_BT, declared, unsourced), once per
living vesicle (§0.2c rule 8): a constant here, so it enters no rate. It enters F's value (the
ledger), and later a division's and a lysis's ΔF.

Data, per world (`geometry`): {"law": "cells.assembly_geometry.bilayer_geometry@1", "area_quantum_m2": q,
"area_per_leaflet": {species: {"quanta": k, "sourced_m2": a, "source": "..."}},
"vesicle_floor": {"quanta": W_floor, "provenance": "unsourced"},
"closure_cost_kT": {"value": C, "provenance": "unsourced"}}. σ_max, `sigma_max_N_per_m`, enters
with a lumen that can lyse: the osmotic lumen (lumen_volume: osmotic) or the permeating one
(lumen_volume: permeating, FR-39 Phase B), and only with them.

**Scope (D340).** A footprint is declared for one temperature: each membrane species' area per
molecule is a declaration. Two independent methods find fluid POPC expanding on warming
(scattering +4.7% over 30 to 50 °C, solid-state NMR +16.7% over 28 to 48 °C), and they disagree on
the expansion's size. So a world compared across temperatures declares the footprint measured at
each temperature, or declares a preparation's rows.

**A footprint that follows the temperature** (FR-56; docs/LIPID_TEMPERATURE_FOOTPRINT_DESIGN.md
§4, §7 and §12; D430). An entry with `sourced_m2` and `source` may add `thermal_rows`, that one
preparation's measured rows [[T (K), area per molecule per leaflet (m²)], ...]: at least two,
rising in T, each T within 200 to 400 K, all from `source`. The first row is the reference: its
area is `sourced_m2`, and `quanta` its integer, checked as above. At the world's one temperature T
the parse resolves the rows into the integer the engine already uses:
- a(T) is a row's own area at that row's temperature, and elsewhere linear between the first pair
  of rows that holds T, in 50-digit decimal arithmetic on the declared doubles;
- k(T) is the declared `quanta` where a(T) is the first row's area, and otherwise the integer
  nearest a(T)/q, ties to even.
k(T) takes the declared integer's place in the parsed data, so `place_quanta`, and through it every
reader (the extents, the floor, the lumen's V_sph, the divisions, the records),
sees it. W stays an exact integer, and a warmed world's arrays are, leaf by leaf, those of a world
declared at k(T). The writer returns the declaration. Refused by name: a world temperature outside
the rows; a quantum whose half exceeds 2% of the change between the rows that bracket T (decided
exactly, in rational arithmetic on the declared doubles, so equality is admitted); k(T)
outside 1 to 2²⁰; a step that keeps W with the declared quanta and not at k(T); and rows beside
the pore law or a tension hold, until a qualification covers them (the lead's ruling, D430). The
temperature is one constant per run: no key changes it, and a resumed world keeps it. A world
that declares no rows parses, writes and runs exactly as before (D148).
"""

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction

import numpy as np

from cells.definitions.specs import ConfigError, bounded_integer, finite_number, require_fields
from cells.models.assembly_lineages_v2 import BILAYER_GEOMETRY, MODEL_ID, PORE_NUCLEATION
from cells.models.assembly_lineages_v2.interfaces import GeometryLaw
from cells.modules import Citation

# The registration call is the registry's own (the surface exports it in module stage 1).
from cells.registry import laws as law_registry

TEST = (
    "tests/unit/test_assembly_lineages_v2_geometry.py::"
    "test_insertion_area_at_equal_quanta_is_count_on_m_at_c_1"
)
KEYS = {"law", "area_quantum_m2", "area_per_leaflet", "vesicle_floor"}
CLOSURE_FORMS = ({"closure_cost_kT"}, {"kappa_kT", "kappa_bar_kT"})  # §0.2e rule 6: one of them.
CLOSURE_LAW = "8 pi kappa + 4 pi kappa_bar (k_BT): Helfrich's closed sphere"
AVOGADRO = 6.02214076e23  # mol⁻¹, exact (SI 2019).
MAX_QUANTA = 2**20
# FR-56 (module docstring): a preparation's rows, and the rules that resolve them at the parse.
THERMAL_ROWS = "thermal_rows"
TEMPERATURE_DOMAIN_K = (200.0, 400.0)  # the calcium law's bound; it catches °C typed as kelvin
COARSE = Fraction(1, 50)  # half a quantum is at most 2% of the bracketing rows' change, exactly
DIGITS = 50  # decimal digits for a(T) and k(T), as lumen.delta_constants
ROWS_LAW = (
    "a(T) is a row's own area at that row's temperature, and elsewhere linear between the first "
    "pair of rows that holds T (50-digit decimal); k(T) is the declared quanta where a(T) is the "
    "first row's area, and otherwise the integer nearest a(T)/q, ties to even"
)


@dataclass(frozen=True)
class ThermalRows:
    """One preparation's measured area per molecule per leaflet against temperature (FR-56): rows
    (T in K, a in m²), at least two, rising in T. A table in temperature: the area is linear
    between the rows that bracket T, and a temperature outside them has no area, since nothing is
    measured there."""

    rows: tuple  # ((temperature_K, area_m2), ...), rising in temperature

    @classmethod
    def parse(cls, raw, where):
        low, high = TEMPERATURE_DOMAIN_K
        if type(raw) is not list or len(raw) < 2:
            raise ConfigError(
                f"{where}: thermal_rows is a list of at least two rows, each [temperature_K, "
                "area_m2], from one preparation (FR-56)"
            )
        rows = []
        for i, row in enumerate(raw):
            if type(row) is not list or len(row) != 2:
                raise ConfigError(f"{where}: thermal_rows[{i}] is [temperature_K, area_m2]")
            t = finite_number(row[0], f"{where}: thermal_rows[{i}]'s temperature_K", positive=True)
            a = finite_number(row[1], f"{where}: thermal_rows[{i}]'s area_m2", positive=True)
            if not low <= t <= high:
                raise ConfigError(
                    f"{where}: thermal_rows[{i}]'s temperature, {t:g} K, is outside {low:g} to "
                    f"{high:g} K: the rows are in kelvin, not degrees Celsius (FR-56)"
                )
            rows.append((t, a))
        if any(b[0] <= a[0] for a, b in zip(rows, rows[1:], strict=False)):
            raise ConfigError(f"{where}: thermal_rows rise strictly in temperature (FR-56)")
        return cls(tuple(rows))

    def to_list(self):
        return [[t, a] for t, a in self.rows]

    def bracket(self, t):
        """The index i of the first pair of rows with T_i ≤ t ≤ T_i+1, or None outside the rows."""
        for i, ((t0, _), (t1, _)) in enumerate(zip(self.rows, self.rows[1:], strict=False)):
            if t0 <= t <= t1:
                return i
        return None

    def area(self, t):
        """a(t) in m², a Decimal: a row's own area at its temperature (or along a flat pair), and
        elsewhere linear between the bracketing rows, in DIGITS-digit arithmetic."""
        i = self.bracket(t)
        (t0, a0), (t1, a1) = self.rows[i], self.rows[i + 1]
        if t == t0 or a0 == a1:
            return Decimal(a0)
        if t == t1:
            return Decimal(a1)
        with localcontext() as context:
            context.prec = DIGITS
            return Decimal(a0) + (Decimal(a1) - Decimal(a0)) * (Decimal(t) - Decimal(t0)) / (
                Decimal(t1) - Decimal(t0)
            )

    def change(self, i):
        """|a_i+1 − a_i| in m², exactly (a Fraction of the declared doubles): the change between
        the pair of rows i."""
        return abs(Fraction(self.rows[i + 1][1]) - Fraction(self.rows[i][1]))

    def coefficient(self, i):
        """α = (a_i+1/a_i − 1)/(T_i+1 − T_i) per K between the pair of rows i (FR-56's formula on
        that pair, the lower row its reference)."""
        (t0, a0), (t1, a1) = self.rows[i], self.rows[i + 1]
        with localcontext() as context:
            context.prec = DIGITS
            return float((Decimal(a1) / Decimal(a0) - 1) / (Decimal(t1) - Decimal(t0)))

    def quanta(self, t, declared, q):
        """k(t): the declared integer where a(t) is the first row's area, and otherwise the integer
        nearest a(t)/q, ties to even."""
        area = self.area(t)
        if area == Decimal(self.rows[0][1]):
            return declared
        with localcontext() as context:
            context.prec = DIGITS
            return int((area / Decimal(q)).to_integral_value(rounding=ROUND_HALF_EVEN))


def _at_temperature(areas, tables, q, world):
    """FR-56: (the areas with k(T) in place of each declared integer that has rows, {species:
    (declared quanta, ThermalRows)}), at the world's temperature, with the refusals of the module
    docstring."""
    t = world.units.temperature_K
    low, high = TEMPERATURE_DOMAIN_K
    if not low <= t <= high:
        raise ConfigError(
            f"world: units: temperature_K, {t:g} K, is outside {low:g} to {high:g} K, and the "
            "geometry declares thermal_rows: the temperature is in kelvin, not degrees Celsius "
            "(FR-56)"
        )
    resolved, thermal = [], {}
    for name, k, provenance, sourced, source in areas:
        table = tables.get(name)
        if table is None:
            resolved.append((name, k, provenance, sourced, source))
            continue
        where = f"world: geometry: {name}'s thermal_rows"
        i = table.bracket(t)
        if i is None:
            raise ConfigError(
                f"{where}: the world's temperature, {t:g} K, is outside the rows, "
                f"{table.rows[0][0]:g} to {table.rows[-1][0]:g} K: nothing is measured there "
                "(FR-56)"
            )
        change = table.change(i)  # exact: q/2 > change/50 is decided in rational arithmetic
        if change != 0 and Fraction(q) / 2 > COARSE * change:
            raise ConfigError(
                f"{where}: half a quantum, {q / 2:g} m², is above 2% of the change between the "
                f"rows that bracket {t:g} K, {float(change):g} m², so the rounding would misstate "
                "the expansion: declare a finer area_quantum_m2 (FR-56)"
            )
        k_t = table.quanta(t, k, q)
        if not 1 <= k_t <= MAX_QUANTA:
            raise ConfigError(
                f"{where}: k({t:g} K) is {k_t} quanta, outside 1 to {MAX_QUANTA} (FR-56)"
            )
        resolved.append((name, k_t, provenance, sourced, source))
        thermal[name] = (k, table)
    _kept_footprints(world, areas, resolved, t)
    return tuple(resolved), thermal


def _kept_footprints(world, declared, resolved, t):
    """FR-56: a step that keeps W with the declared integers keeps it at k(T), each of which is
    rounded on its own (a sum can lose one quantum); refused by name otherwise."""
    before = {name: k for name, k, *_ in declared}
    after = {name: k for name, k, *_ in resolved}
    by_name = {p.name: p for p in world.places}
    for step in world.steps:
        d_before = d_after = 0
        for side, sign in ((step.reactants, -1), (step.products, 1)):
            for place, count in side:
                if by_name[place].phase == "membrane":
                    d_before += sign * count * before[by_name[place].species]
                    d_after += sign * count * after[by_name[place].species]
        if d_before == 0 and d_after != 0:
            raise ConfigError(
                f"world: geometry: step {step.id} keeps the footprint W with the declared quanta "
                f"and changes it by {d_after} quanta at {t:g} K, where each k(T) is rounded on its "
                "own: declare the integers at that temperature (FR-56)"
            )


def rows_refusals(world):
    """FR-56, the lead's ruling (D430): rows beside the pore law are refused by name in version 1,
    until a qualification covers them. Its registered qualification (FR-31's Phase A) ran with no
    temperature-dependent area. A tension hold is read by the pore law alone, so it goes with it."""
    if world.geometry is None or world.geometry[0] != BILAYER_GEOMETRY:
        return
    if (
        world.geometry[1].get("thermal")
        and world.hazard is not None
        and (world.hazard[0] == PORE_NUCLEATION)
    ):
        raise ConfigError(
            f"world: geometry: thermal_rows beside {PORE_NUCLEATION} (and so beside a tension "
            "hold, which only it reads) are refused in version 1, until a qualification covers "
            "them: its registered qualification ran with no temperature-dependent area (FR-56, "
            "D430)"
        )


def _provenanced(raw, name, *, integer, key="value"):
    if not isinstance(raw, dict) or set(raw) != {key, "provenance"}:
        raise ConfigError(f"world: geometry: {name} is {{{key}, provenance}}")
    if not isinstance(raw["provenance"], str) or not raw["provenance"]:
        raise ConfigError(f"world: geometry: {name}'s provenance is stated ('unsourced' if so)")
    if integer:
        value = bounded_integer(raw[key], f"world: geometry: {name}", minimum=1, maximum=2**40)
    else:
        value = finite_number(raw[key], f"world: geometry: {name}")
        if value < 0:
            raise ConfigError(f"world: geometry: {name} is not negative")
    return value, raw["provenance"]


def _signed_provenanced(raw, name):
    """{value, provenance} with a finite value of any sign (κ̄, the Gaussian modulus)."""
    if not isinstance(raw, dict) or set(raw) != {"value", "provenance"}:
        raise ConfigError(f"world: geometry: {name} is {{value, provenance}}")
    if not isinstance(raw["provenance"], str) or not raw["provenance"]:
        raise ConfigError(f"world: geometry: {name}'s provenance is stated ('unsourced' if so)")
    value = raw["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"world: geometry: {name}'s value is a finite number")
    return float(value), raw["provenance"]


def parse_data(raw, world):
    if not isinstance(raw, dict):
        raise ConfigError("world: geometry is an object")
    osmotic = world.conventions.lumen_volume == "osmotic"
    permeating = world.conventions.lumen_volume == "permeating"  # FR-39 Phase B
    if osmotic and "sigma_max_N_per_m" not in raw:
        raise ConfigError(
            "world: geometry: under lumen_volume osmotic the geometry declares sigma_max_N_per_m, "
            "{value, provenance}, the membrane's lysis tension (§0.2c rule 8)"
        )
    if permeating and "sigma_max_N_per_m" not in raw:
        raise ConfigError(
            "world: geometry: under lumen_volume permeating the geometry declares "
            "sigma_max_N_per_m, {value, provenance}, the membrane's lysis tension (OL5's rule, "
            "D287; FR-39 Phase B)"
        )
    if not (osmotic or permeating) and "sigma_max_N_per_m" in raw:
        raise ConfigError(
            "world: geometry: sigma_max_N_per_m is declared only under lumen_volume osmotic or "
            "permeating (§0.2c rule 8)"
        )
    lyses = osmotic or permeating  # σ_max's parse below, the same under both
    closure_keys = {k for form in CLOSURE_FORMS for k in form} & set(raw)
    if closure_keys not in CLOSURE_FORMS:
        raise ConfigError(
            "world: geometry: the closure cost is declared as closure_cost_kT {value, provenance} "
            "or as the bending moduli kappa_kT and kappa_bar_kT, each {value, provenance}, from "
            "which the engine computes 8 pi kappa + 4 pi kappa_bar (§0.2e rule 6); not "
            f"{sorted(closure_keys) or 'neither'}"
        )
    require_fields(
        raw, KEYS | closure_keys | ({"sigma_max_N_per_m"} if lyses else set()), "world: geometry"
    )
    q = finite_number(raw["area_quantum_m2"], "world: geometry: area_quantum_m2", positive=True)
    membrane = [p.species for p in world.places if p.phase == "membrane"]
    per = raw["area_per_leaflet"]
    if not isinstance(per, dict) or set(per) != set(membrane):
        raise ConfigError(
            "world: geometry: area_per_leaflet gives every membrane species exactly "
            f"({', '.join(membrane)}); a membrane species without its area is refused "
            "(§0.2b rule 1)"
        )
    areas = []
    tables = {}  # FR-56: {species: ThermalRows} of the entries that declare rows
    for name in membrane:
        entry = per[name]
        if not isinstance(entry, dict) or not {"quanta", "provenance"} <= set(entry):
            raise ConfigError(
                f"world: geometry: {name}'s area is {{quanta, provenance}}, with sourced_m2 and "
                "source optional and given together (§0.2e rule 5)"
            )
        extra = set(entry) - {"quanta", "provenance"}
        if THERMAL_ROWS in extra:  # FR-56: one preparation's rows, beside its sourced area
            if extra != {"sourced_m2", "source", THERMAL_ROWS}:
                raise ConfigError(
                    f"world: geometry: {name}'s thermal_rows come with its sourced_m2 and source: "
                    "the first row's area and the one source of every row (FR-56); not "
                    f"{sorted(extra)}"
                )
            extra = extra - {THERMAL_ROWS}
        if extra not in (set(), {"sourced_m2", "source"}):
            raise ConfigError(
                f"world: geometry: {name}'s area gives sourced_m2 and source together, or neither "
                f"(§0.2e rule 5); not {sorted(extra)}"
            )
        k = bounded_integer(entry["quanta"], f"geometry: {name}'s quanta", minimum=1,
                            maximum=MAX_QUANTA)  # fmt: skip
        if not isinstance(entry["provenance"], str) or not entry["provenance"]:
            raise ConfigError(f"world: geometry: {name}'s area states its provenance")
        sourced = source = None
        if extra:
            sourced = finite_number(entry["sourced_m2"], f"geometry: {name}'s sourced_m2",
                                    positive=True)  # fmt: skip
            source = entry["source"]
            if not isinstance(source, str) or not source:
                raise ConfigError(f"world: geometry: {name}'s sourced area states its source")
            ratio = sourced / q
            if abs(k - ratio) > 0.5 * (1.0 + 1e-12):
                raise ConfigError(
                    f"world: geometry: {name}'s area rounds to a nearest quantum: {sourced:g} m² "
                    f"is {ratio:.6g} quanta of {q:g} m², so not {k} (§0.2c rule 4)"
                )
        if THERMAL_ROWS in entry:
            table = ThermalRows.parse(entry[THERMAL_ROWS], f"world: geometry: {name}")
            if table.rows[0][1] != sourced:
                raise ConfigError(
                    f"world: geometry: {name}'s first thermal row is its reference, so its area, "
                    f"{table.rows[0][1]:g} m², is the sourced_m2, {sourced:g} m²: one source, "
                    "one area (FR-56)"
                )
            tables[name] = table
        areas.append((name, k, entry["provenance"], sourced, source))
    thermal = None
    if tables:  # FR-56: only a world that declares rows reaches this (D148)
        areas, thermal = _at_temperature(tuple(areas), tables, q, world)
    floor = _provenanced(raw["vesicle_floor"], "vesicle_floor", integer=True, key="quanta")
    if "closure_cost_kT" in raw:
        value, provenance = _provenanced(raw["closure_cost_kT"], "closure_cost_kT", integer=False)
        closure = {"value": value, "form": "declared", "closure_cost_kT": (value, provenance)}
    else:
        kappa = _provenanced(raw["kappa_kT"], "kappa_kT", integer=False)
        kappa_bar = _signed_provenanced(raw["kappa_bar_kT"], "kappa_bar_kT")
        value = 8.0 * math.pi * kappa[0] + 4.0 * math.pi * kappa_bar[0]
        if not value >= 0:
            raise ConfigError(
                f"world: geometry: the closure cost 8 pi kappa + 4 pi kappa_bar is {value:g} "
                "k_BT; a closed vesicle's is not negative"
            )
        closure = {"value": value, "form": "moduli", "kappa_kT": kappa, "kappa_bar_kT": kappa_bar}
    out = {
        "area_quantum_m2": q,
        "area_per_leaflet": tuple(areas),
        "vesicle_floor": floor,
        "closure": closure,
    }
    if thermal:  # FR-56: {species: (declared quanta, ThermalRows)}, for the writer and the record
        out["thermal"] = thermal
    if lyses:
        sigma = _provenanced(raw["sigma_max_N_per_m"], "sigma_max_N_per_m", integer=False)
        if not sigma[0] > 0:
            raise ConfigError("world: geometry: sigma_max_N_per_m's value is positive")
        out["sigma_max_N_per_m"] = sigma
    return out


def data_to_dict(data):
    thermal = data.get("thermal", {})
    areas = {}
    for name, k, provenance, sourced, source in data["area_per_leaflet"]:
        # FR-56: an entry with rows writes its declared quanta and its rows back, not k(T).
        areas[name] = {"quanta": thermal[name][0] if name in thermal else k,
                       "provenance": provenance}  # fmt: skip
        if sourced is not None:
            areas[name].update(sourced_m2=sourced, source=source)
        if name in thermal:
            areas[name][THERMAL_ROWS] = thermal[name][1].to_list()
    closure = data["closure"]
    if closure["form"] == "declared":
        written = {"closure_cost_kT": dict(zip(("value", "provenance"), closure["closure_cost_kT"],
                                               strict=True))}  # fmt: skip
    else:
        written = {
            key: dict(zip(("value", "provenance"), closure[key], strict=True))
            for key in ("kappa_kT", "kappa_bar_kT")
        }
    out = {
        "area_quantum_m2": data["area_quantum_m2"],
        "area_per_leaflet": areas,
        "vesicle_floor": dict(zip(("quanta", "provenance"), data["vesicle_floor"], strict=True)),
        **written,
    }
    if "sigma_max_N_per_m" in data:
        out["sigma_max_N_per_m"] = dict(
            zip(("value", "provenance"), data["sigma_max_N_per_m"], strict=True)
        )
    return out


# ------------------------------------------------------------------ derived, on the host


def place_quanta(world, capacity):
    """k_i at each finite membrane place, 0 elsewhere ([P] int64); all 0 without a bilayer (FR-21's
    shell has no quanta)."""
    out = np.zeros(capacity, dtype=np.int64)
    if world.geometry is None or world.geometry[0] != BILAYER_GEOMETRY:
        return out
    k = {name: q for name, q, *_ in world.geometry[1]["area_per_leaflet"]}
    for i, place in enumerate(world.places):
        if place.phase == "membrane":
            out[i] = k[place.species]
    return out


def rho0(world):
    """N_A·c0 in molecules per m³ (c0 in mol/L, times 10³ L/m³)."""
    return AVOGADRO * world.units.standard_concentration_mM * 1e-3 * 1e3


def log_constants(world):
    """(c_area, c_radius): ln(A ρ0) = c_area + ln W and ln(4πR ρ0) = c_radius + ½ ln W."""
    q, r0 = world.geometry[1]["area_quantum_m2"], rho0(world)
    c_area = math.log(q * r0 / 2.0)
    c_radius = math.log(4.0 * math.pi * r0) + 0.5 * math.log(q / (8.0 * math.pi))
    return c_area, c_radius


def floor_quanta(world):
    return world.geometry[1]["vesicle_floor"][0]


def closure_kT(world):
    """C_close, once for the one living vesicle of a single-assembly world (0 with no geometry, and
    0 for FR-21's shell, which has no closure cost of its own)."""
    if world.geometry is None or world.geometry[0] != BILAYER_GEOMETRY:
        return 0.0
    return world.geometry[1]["closure"]["value"]


def area_m2(world, footprint):
    return world.geometry[1]["area_quantum_m2"] * np.asarray(footprint, dtype=np.float64) / 2.0


def footprints(world):
    """world.json's derived.geometry.footprints (FR-56), only where a species declares rows, else
    None: the world's temperature, the rule, and each membrane species' footprint there. A species
    with rows gives k(T), its declared quanta, a(T) in m², α between the bracketing rows (per K)
    and their temperatures. A species without them gives its fixed quanta, listed as fixed, so a
    footprint the temperature leaves unchanged is visible."""
    if world.geometry is None or world.geometry[0] != BILAYER_GEOMETRY:
        return None
    thermal = world.geometry[1].get("thermal")
    if not thermal:
        return None
    t = world.units.temperature_K
    species = {}
    for name, k, *_ in world.geometry[1]["area_per_leaflet"]:
        if name not in thermal:
            species[name] = {"footprint": "fixed", "quanta": k}
            continue
        declared, table = thermal[name]
        i = table.bracket(t)
        species[name] = {
            "footprint": "rows",
            "quanta": k,
            "declared_quanta": declared,
            "area_m2": float(table.area(t)),
            "alpha_per_K": table.coefficient(i),
            "bracket_K": [table.rows[i][0], table.rows[i + 1][0]],
        }
    return {"law": ROWS_LAW, "temperature_K": t, "species": species}


FORMULAS = {
    "footprint": "W(n) = sum_i n_i k_i quanta (an exact integer), k_i the quanta of species i's "
    "area per molecule per leaflet",
    "area": "A = q W / 2 (m^2)",
    "radius": "R = (A / 4 pi)^(1/2) (m), the area-equivalent radius",
    "sphere": "V_sph = A^(3/2) / (6 sqrt(pi)) (m^3)",
    "extent": "insertion_area and permeation_area: E(m) = A(m); diffusion_radius: "
    "E(m) = 4 pi R(m); each times rho0 = N_A c0 (molecules per m^3); "
    "W(m) = W(n) - sum_e k_e (n_e - m_e)",
    "floor": "a pair whose step changes W, with an end state below W_floor, has rate 0",
    "free_energy": "C_close per living vesicle (a constant: no rate)",
}

LAW = law_registry.BUILTIN.register(
    GeometryLaw(
        "cells.assembly_geometry.bilayer_geometry@1",
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "docs/ORIGIN_OF_LIFE_ENGINE_DESIGN.md §2.2, §4.1, §0.2c rules 4, 5 and 8, §0.2d items "
            "1 and 2 (Helfrich's closure cost and the sphere's geometry, cited from memory there)",
            "the bilayer's area from its molecules' footprints; the closure cost per vesicle",
            "no numbers taken",
            (
                "areas in integer quanta of a declared quantum, each rounded to the nearest one",
                "the area-equivalent radius for a floppy vesicle is a declared approximation",
            ),
        ),
        test=TEST,
        data=tuple(sorted(KEYS - {"law"})),
        parse_data=parse_data,
        data_to_dict=data_to_dict,
        formulas=FORMULAS,
    )
)
assert LAW.law_id == BILAYER_GEOMETRY
