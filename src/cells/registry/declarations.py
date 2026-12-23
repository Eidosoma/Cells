"""The declarations manifest: every registered law, kind and operator, and every active model, from
the build's registries and the static model table.

D185 decided it. FR-12 asks for it, and docs/CORE_SEAMS_DESIGN.md §8.7 calls it one generator
over the registries.

    python -m cells declarations --out FILE

**The contract is the file's format, `cells.declarations@3`.** Its specification is its format
page, docs/library/DECLARATIONS_FORMAT.md, whose key tables tests/unit/test_library_pages.py holds
to this module's key sets; not this or any other Python module (cells.modules is provisional,
D195). The viewer reads the file and never imports the engine. The same tree gives the same
bytes: the file holds no time stamp, its keys are sorted, its pieces are in (piece, id) order and
its models in the static model table's order, and the registries load every home of that table
before they are read (registry/model_table.py), whatever was imported first.

**In short** (the page has the rest):
- top level: `kind`, `revision`, `dirty`, `origin`, `pieces`, `models` and `not_extracted`;
- each piece: its identity (`id`, `namespace.family.name@major`, and `declared_id`, as
  definitions write it: one spelling, so the two are equal; `name` is its last part); where it
  runs (`host` and `declared_host`, `family`, `models`); where it is declared (`module`,
  `module_path`, `line`, `kernels`); its page (`doc`); what it rests on (`provenance`, with
  structured `works`, and `test`); what it touches by role (`reads`, each with its mode,
  `changes`, `owns`, `writes`, `provides`, `controls`, `ledgers`, `energy`); `units`, resolved as
  the run view resolves them; `signs`; `requires`; `laws`; `fields`; `status` and its source;
- each active model: `type`, `module`, `module_path`, `doc`, `rows` (the pieces it declares or
  requires, by slot) and, for the inner model, `next_code`;
- a null means one of three things: the key does not apply to the piece; the pair (interface,
  key) is listed in `not_extracted`, because the interface's contract has no such field yet; or
  else it is not stated.

Values are written as JSON: tuples as lists, mappings and named tuples as objects, functions as
`module.qualname`.
"""

import argparse
import ast
import dataclasses
import functools
import importlib.util
import inspect
import json
import os
import re
import sys
import tempfile
import weakref
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import cells
from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions import surface_pump_v3_spec as inner_spec
from cells.records import run_view
from cells.registry import ids, kind_registry, model_table
from cells.registry import laws as law_registry
from cells.registry import machines as machine_registry
from cells.registry import operators as operator_registry
from cells.registry.kind_registry import qualified

FORMAT = "cells.declarations@3"
STANDING_FORMAT = "cells.standing@1"
STANDING_MANIFEST_FORMAT = "cells.standing_manifest@1"
MACHINES_MANIFEST_FORMAT = "cells.machines_manifest@1"
KIND_INTERFACE = "cells.kind@1"
OPERATOR_INTERFACE = operator_registry.COMPOSITE_INTERFACE
# Runs @3's own laws and its kinds (registry/kind_registry.py).
INNER = qualified(inner_spec.MODEL_ID)
COMPOSITE = qualified(composite_spec.MODEL_ID)  # Runs the composite's operators.
# The library of pages (docs/LAW_DOCUMENTATION_DESIGN.md §1.2): one page per piece and per model
# with declared structure, at LIBRARY/<namespace>/<section>/<family>.<name>@<major>.md.
LIBRARY = "docs/library"
STANDING_FILE = f"{LIBRARY}/standing.json"
SECTIONS = MappingProxyType(
    {
        "law": "laws",
        "kind": "kinds",
        "operator": "operators",
        "model": "models",
        "machine": "machines",
    }
)
# The one switch (§3.4): `doc` stays null until every page is written, so a `doc` that is not null
# always names a file. The commit that writes the last page sets it, with the library's check.
PAGES_COMPLETE = False

TOP_KEYS = ("dirty", "kind", "models", "not_extracted", "origin", "pieces", "revision")
STANDING_TOP_KEYS = ("format", "legacy_unstated_pieces", "models", "pieces", "status_vocabulary")
STANDING_OPTIONAL_TOP_KEYS = ("machines",)
STANDING_ENTRY_KEYS = ("scope", "status", "status_source")
STANDING_ENTRY_OPTIONAL_KEYS = ("records",)
STANDING_MANIFEST_TOP_KEYS = (
    "dirty",
    "format",
    "models",
    "origin",
    "pieces",
    "revision",
    "status_vocabulary",
)
MACHINES_MANIFEST_TOP_KEYS = (
    "dirty",
    "format",
    "machines",
    "origin",
    "revision",
    "status_vocabulary",
)
MACHINE_ENTRY_KEYS = (
    "bound_pieces",
    "declared_id",
    "doc",
    "host",
    "id",
    "identity",
    "kernels",
    "line",
    "models",
    "models_explicitly",
    "module",
    "module_path",
    "name",
    "namespace",
    "omits",
    "provenance",
    "representation",
    "runnable",
    "standing",
    "test",
    "version",
)
MACHINE_HOST_KEYS = ("ends", "kind", "location")
MACHINE_BOUND_PIECE_KEYS = ("id", "piece", "required", "role", "summary")
MACHINE_IDENTITY_KEYS = (
    "canonical_name",
    "complex_class",
    "ec_number",
    "go_complex_id",
    "preparations",
    "subunit_architecture",
)
MACHINE_PREPARATION_KEYS = (
    "c_ring_subunits",
    "citation",
    "compartment",
    "doi",
    "notes",
    "organism",
    "parameter_status",
    "preparation_id",
    "stoichiometry",
    "taxon_id",
)
STANDING_STATUSES = (
    "development",
    "established",
    "judged_negative",
    "landed",
    "paused",
    "qualified",
)
PIECE_KEYS = (
    "changes",
    "controls",
    "declared_host",
    "declared_id",
    "doc",
    "energy",
    "family",
    "fields",
    "host",
    "id",
    "interface",
    "kernels",
    "laws",
    "ledgers",
    "line",
    "models",
    "module",
    "module_path",
    "name",
    "namespace",
    "owns",
    "piece",
    "provenance",
    "provides",
    "reads",
    "requires",
    "signs",
    "status",
    "status_source",
    "test",
    "units",
    "version",
    "writes",
)
MODEL_KEYS = ("declared_id", "doc", "id", "module", "module_path", "next_code", "rows", "type")
ROW_KEYS = ("declared_id", "id", "piece", "role", "slot")
READ_KEYS = ("mode", "name", "scoped", "stage")
KERNEL_KEYS = ("function", "line", "module_path")
PROVENANCE_KEYS = ("citation", "source", "tag")
CITATION_KEYS = law_registry.Citation._fields
WORK_KEYS = law_registry.CitedWork._fields
NOT_EXTRACTED_KEYS = ("interface", "key")
# The keys a contract has no field for yet (CORE_SEAMS §8.1, §15): written as null and listed in
# `not_extracted`, never read as "not stated". Every law interface lacks the template's energy role,
# and every family operator interface its operator's.
UNEXTRACTED = MappingProxyType(
    {
        KIND_INTERFACE: ("energy", "ledgers", "provenance", "test"),
        OPERATOR_INTERFACE: ("provenance", "test"),
    }
)
UNEXTRACTED_LAWS = ("energy",)
UNEXTRACTED_FAMILY_OPERATORS = ("energy",)
# A law's stage reads (registry/laws.py; B4) are taken at every stage of the inner step, at the
# stage's read state: in the operator contract's words, a current read at the inner stage.
LAW_READ = MappingProxyType({"mode": "current", "stage": "inner", "scoped": False})
# The rows of the inner model, by its laws' interfaces, in this order.
INNER_ROLES = (
    (law_registry.CHANNEL_LAW, "channel law"),
    (law_registry.JUNCTION_LAW, "junction law"),
    (law_registry.CYCLE_LAW, "cycle law"),
    (law_registry.ROUTE_LAW, "route law"),
    (law_registry.BINDING_LAW, "binding law"),
)
TEMPLATE_FIELDS = frozenset(f.name for f in dataclasses.fields(law_registry.Law))
FAMILY_OPERATOR_FIELDS = frozenset(
    f.name for f in dataclasses.fields(operator_registry.FamilyOperator)
)
_SOURCE_ROOT = Path(cells.__file__).resolve().parent.parent  # Holds the cells package: src/.
_UNREAD = object()
_CALL_NODES = weakref.WeakKeyDictionary()


def _json(value):
    """A declared value as JSON data: functions as module.qualname, named tuples as objects,
    other tuples as lists."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple) and hasattr(value, "_asdict"):
        return {k: _json(v) for k, v in value._asdict().items()}
    if isinstance(value, (tuple, list)):
        return [_json(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_json(v) for v in value)
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    raise TypeError(f"No JSON form for a declared {type(value).__name__}: {value!r}")


# ------------------------------------------------------------------ where a piece is declared


def in_tree(module):
    """Whether a module is in the cells package, and so in this repository's src/cells."""
    return isinstance(module, str) and (module == "cells" or module.startswith("cells."))


def module_path(module):
    """The repository path of an in-tree module (`src/cells/...`, the same from a checkout, a
    snapshot or an installed engine), or None outside the cells package."""
    if not in_tree(module):
        return None
    loaded = sys.modules.get(module)
    origin = getattr(loaded, "__file__", None)
    if origin is None:
        found = importlib.util.find_spec(module)
        origin = found.origin if found is not None else None
    if origin is None:
        return None
    return "src/" + Path(origin).resolve().relative_to(_SOURCE_ROOT).as_posix()


@functools.cache
def _syntax(module):
    """An imported in-tree module's syntax tree and namespace."""
    loaded = importlib.import_module(module)
    return ast.parse(inspect.getsource(loaded)), vars(loaded)


def _evaluate(node, namespace):
    """A literal, a name or an attribute chain, read in a module's namespace; _UNREAD otherwise."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return namespace.get(node.id, _UNREAD)
    if isinstance(node, ast.Attribute):
        base = _evaluate(node.value, namespace)
        return _UNREAD if base is _UNREAD else getattr(base, node.attr, _UNREAD)
    return _UNREAD


def declaration_line(module, declared_type, identifier, field):
    """The first line of a declaration in its in-tree module: the one call of `declared_type`
    whose ID (its first argument, or the keyword `field`) is `identifier`, as a literal or a name.
    None outside the cells package. A declaration the read cannot find once is refused, so a
    line never points at another piece."""
    if not in_tree(module):
        return None
    tree, namespace = _syntax(module)
    calls = _CALL_NODES.get(tree)
    if calls is None:
        calls = tuple(node for node in ast.walk(tree) if isinstance(node, ast.Call))
        _CALL_NODES[tree] = calls
    found = []
    for node in calls:
        if _evaluate(node.func, namespace) is not declared_type:
            continue
        given = [k.value for k in node.keywords if k.arg == field] or node.args[:1]
        if given and _evaluate(given[0], namespace) == identifier:
            found.append(node.lineno)
    if len(found) != 1:
        raise ValueError(
            f"{module}: {len(found)} declarations of {identifier} found; a manifest needs one call "
            f"of {declared_type.__name__} with its ID as a literal or a module-level name"
        )
    return found[0]


def kernel(function):
    """A kernel's record: its `module.qualname`, and the file and first line of its code (null for
    a callable without code of its own, or outside the cells package)."""
    code = getattr(function, "__code__", None)
    module = getattr(function, "__module__", None)
    path = module_path(module) if code is not None else None
    return dict(
        function=_json(function),
        line=code.co_firstlineno if path is not None else None,
        module_path=path,
    )


# ------------------------------------------------------------------ pages and units


def page_path(piece, identifier):
    """A piece's or a model's page (docs/LAW_DOCUMENTATION_DESIGN.md §1.2):
    `docs/library/<namespace>/<section>/<family>.<name>@<major>.md`, from its ID alone."""
    namespace, rest = qualified(identifier).split(".", 1)
    return f"{LIBRARY}/{namespace}/{SECTIONS[piece]}/{rest}.md"


def _doc(piece, identifier, module):
    return page_path(piece, identifier) if PAGES_COMPLETE and in_tree(module) else None


def unit(name, declared):
    """A field's unit as the run view resolves it (docs/RUN_VIEW_DESIGN.md §3): its owner's
    declared unit; else, for a view field of the inner model or an optional kind view field,
    the run view's table (run_view.ALL_VIEW_FIELD_AXES); else the run view's suffix rule
    (run_view.SUFFIX_UNITS); else None, not stated."""
    if name in declared:
        return declared[name]
    view = run_view.ALL_VIEW_FIELD_AXES.get(name)
    if view is not None:
        return view[1]
    for suffix, found in run_view.SUFFIX_UNITS:
        if name.endswith(suffix):
            return found
    return None


def _units(role_fields, declared, own=()):
    """{field: unit or None} for every field of a role, and every own field with a unit."""
    out = {name: unit(name, declared) for name in role_fields}
    out.update({name: declared[name] for name in declared})
    out.update({n: unit(n, declared) for n in own if unit(n, declared) is not None})
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ pieces


class _Context:
    """The registries a manifest reads, and the declared spelling of every ID that can host."""

    def __init__(self, laws, kinds, operators):
        self.laws, self.kinds, self.operators = laws, kinds, operators
        spellings = {qualified(key): key for key in model_table.MODELS}
        spellings.update({qualified(k.kind_id): k.kind_id for k in kinds.model_keys().values()})
        spellings.update({qualified(o.LAW_ID): o.LAW_ID for o in operators.operators()})
        spellings.update(
            {qualified(d.operator_id): d.operator_id for d in operators.family_operators()}
        )
        for law in laws._laws.values():  # A host that none of them names: as its laws spell it.
            spellings.setdefault(qualified(law.host), law.host)
        self.spellings = spellings

    def identity(self, declared_id, piece, interface, host, module, line):
        key = qualified(declared_id)
        parts = ids.parts(key)
        family = INNER if host in self.kinds else host
        return dict(
            id=key,
            declared_id=declared_id,
            namespace=parts.namespace,
            name=parts.name,
            version=parts.major,
            piece=piece,
            interface=interface,
            host=host,
            declared_host=self.spellings.get(host),
            family=family,
            models=_models(family),
            module=module,
            module_path=module_path(module),
            line=line,
            doc=_doc(piece, key, module),
        )


def _models(family):
    """The models whose definitions can declare a piece of `family`: the model itself, and each
    composite whose inner model it is; none where `family` is no active model (a host that has no
    row in the static model table)."""
    if family not in {qualified(key) for key in model_table.MODELS}:
        return []
    out = [family]
    if family == INNER and inner_spec.MODEL_ID in composite_spec.INNER_MODEL_IDS:
        out.append(COMPOSITE)
    return sorted(out)


def _entry(**values):
    out = dict.fromkeys(PIECE_KEYS)
    out.update(values)
    return out


def _provenance(declaration):
    """A law's or a family operator's provenance: its tag, its Citation or other source record."""
    source = declaration.source
    return dict(
        tag=declaration.provenance,
        citation=_json(source) if isinstance(source, law_registry.Citation) else None,
        source=None
        if source is None or isinstance(source, law_registry.Citation)
        else _json(source),
    )


def _cycle_changes(law):
    """A cycle law's change rows, from their one source (registry/laws.cycle_changes): its general
    form's ({role, per_cycle, mode}, ...) where the form is set, else its moves."""
    return [dict(row) for row in law_registry.cycle_changes(law)]


def law_entry(law, context):
    """A law's entry: its template fields, then its interface's own (registry/laws.py). The role
    keys are read from the cells interfaces' own fields; a family's interface keeps all of its own
    fields under `fields`."""
    own = [f.name for f in dataclasses.fields(law) if f.name not in TEMPLATE_FIELDS]
    if type(law).LEVEL_OF_DETAIL:
        own = ["represents", "preserves", "supports", "qualified", *own]
    values = {name: getattr(law, name) for name in own}
    cells_interface = isinstance(law, tuple(law_registry.INTERFACES.values()))
    reads = changes = None
    if cells_interface:
        reads = [dict(name=r, **LAW_READ) for r in getattr(law, "reads", ())]
        changes = []
        if isinstance(law, law_registry.ChannelLaw):
            changes = [
                dict(species=s, valence=z, relative_permeability=w) for s, z, w in law.permeant
            ]
        elif isinstance(law, law_registry.CycleLaw):
            changes = _cycle_changes(law)
    module = context.laws.module(law.law_id)
    fields = {
        n: _json(v)
        for n, v in values.items()
        if not callable(v) and not (cells_interface and n == "reads")
    }
    return _entry(
        **context.identity(
            law.law_id,
            "law",
            type(law).interface,
            qualified(law.host),
            module,
            declaration_line(module, type(law), law.law_id, "law_id"),
        ),
        kernels={name: kernel(v) for name, v in values.items() if callable(v)},
        provenance=_provenance(law),
        reads=_json(reads),
        changes=_json(changes),
        units=_units((), type(law).UNITS, own=fields),
        signs=_json(type(law).SIGNS),
        fields=fields,
        test=law.test,
    )


def kind_entry(kind, context):
    """A kind's entry: its fields by role, its hooks, its view's units and signs, and the laws it
    hosts."""
    hooks = [
        f.name
        for f in dataclasses.fields(kind)
        if f.name != "view" and callable(getattr(kind, f.name))
    ]
    module = next((getattr(kind, h).__module__ for h in hooks), None)
    view = kind.view or kind_registry.KindView()
    owns, provides, controls = (
        dict(kind.state_axes),
        [*kind.readout_columns],
        [*kind.control_fields],
    )
    return _entry(
        **context.identity(
            kind.kind_id,
            "kind",
            KIND_INTERFACE,
            INNER,
            module,
            declaration_line(module, type(kind), kind.kind_id, "kind_id"),
        ),
        owns=_json(owns),
        provides=_json(provides),
        controls=_json(controls),
        units=_units([*owns, *provides, *controls], view.units),
        signs=_json(view.orientation),
        laws=sorted(
            qualified(law.law_id)
            for law in context.laws._laws.values()
            if qualified(law.host) == qualified(kind.kind_id)
        ),
        fields=dict(
            model_key=kind.model_key,
            layout_fields=_json(kind.layout_fields),
            experiment_keys=_json(kind.experiment_keys),
            hooks=sorted(hooks),
            record_kinds=_json(view.record_kinds),
            record_layers=_json(view.record_layers),
        ),
    )


def _operator_variants(cls):
    """Static subclass variants declared on `cls` for manifest aggregation only (never alters
    runtime operator declarations or jaxprs)."""
    raw = cls.__dict__.get("MANIFEST_VARIANTS", ())
    if isinstance(raw, staticmethod):
        raw = raw.__func__
    if callable(raw):
        raw = raw()
    out = []
    for item in raw:
        vcls = item if isinstance(item, type) else type(item)
        if not issubclass(vcls, cls) or vcls.LAW_ID != cls.LAW_ID:
            raise ValueError(
                f"{cls.LAW_ID}: manifest variant {vcls!r} must subclass {cls.__qualname__} "
                "with the same LAW_ID"
            )
        if vcls is not cls and vcls not in out:
            out.append(vcls)
    return tuple(out)


def _merge_mapping(law_id, name, classes, attr):
    """Merge a declared mapping across a base operator class and its MANIFEST_VARIANTS, refusing
    conflicting definitions for the same key."""
    merged = {}
    for c in classes:
        for key, value in getattr(c, attr).items():
            encoded = _json(value)
            if key in merged and merged[key] != encoded:
                raise ValueError(f"{law_id}: variant {c.__qualname__} redefines {name}[{key!r}]")
            merged[key] = encoded
    return merged


def operator_entry(operator, context):
    """A composite operator's entry: its contract declarations (operators/contract.py) by
    role, each read with its mode (door S's Read: current, fixed or reference). Where a class
    declares static subclass variants under MANIFEST_VARIANTS, their declared fields, reads,
    writes, views, readouts, controls, units, signs and record kinds are unioned into the entry
    without altering runtime class attributes."""
    cls = type(operator)
    classes = (cls, *_operator_variants(cls))
    parts = (("event", "EVENT"), ("split", "SPLIT"), ("process", "PROCESS"))
    # Every Read of each field, one per stage (door S's reads_of; composition's M2 reads one field
    # at two stages).
    from cells.operators.contract import reads_of

    read_fields, read_pairs, seen_reads = [], [], set()
    for c in classes:
        for f in dict.fromkeys((*c.VIEW_READS, *c.CONFLICTS_VIEW, *c.SCOPED_READS)):
            if f not in read_fields:
                read_fields.append(f)
            for read in reads_of(c, f):
                pair = (f, read)
                if pair not in seen_reads:
                    seen_reads.add(pair)
                    read_pairs.append(pair)
    reads = [dict(name=f, **_json(read)) for f, read in read_pairs]
    owns = _merge_mapping(cls.LAW_ID, "STATE_AXES", classes, "STATE_AXES")
    writes_map = {}
    for c in classes:
        for target, booked in c.ENTITY_WRITES.items():
            merged = writes_map.setdefault(target, [])
            for acc in booked:
                if acc not in merged:
                    merged.append(acc)
    writes = _json(writes_map)
    accumulators = [a for booked in writes.values() for a in booked]
    provides = [
        *dict.fromkeys(f for c in classes for f in c.VIEW_FIELDS),
        *dict.fromkeys(f for c in classes for f in c.READOUT_COLUMNS),
    ]
    controls = [
        *dict.fromkeys(f for c in classes for f in c.CONTROL_FIELDS),
        *dict.fromkeys(f for c in classes for f in c.CONTROL_FACTORS),
    ]
    ledgers = [*dict.fromkeys(x for c in classes for x in c.LEDGERS)]
    heat = [*dict.fromkeys(x for c in classes for x in c.HEAT_FIELDS)]
    work = [*dict.fromkeys(x for c in classes for x in c.WORK_FIELDS)]
    declared_units = _merge_mapping(cls.LAW_ID, "UNITS", classes, "UNITS")
    signs = _merge_mapping(cls.LAW_ID, "ORIENTATION", classes, "ORIENTATION")
    record_kinds = _merge_mapping(cls.LAW_ID, "RECORD_KINDS", classes, "RECORD_KINDS")
    record_layers = _merge_mapping(cls.LAW_ID, "RECORD_LAYERS", classes, "RECORD_LAYERS")
    role_fields = [*read_fields, *owns, *writes, *accumulators, *provides, *controls]
    return _entry(
        **context.identity(
            cls.LAW_ID,
            "operator",
            OPERATOR_INTERFACE,
            COMPOSITE,
            cls.__module__,
            cls.__firstlineno__ if in_tree(cls.__module__) else None,
        ),
        reads=reads,
        owns=owns,
        writes=writes,
        provides=_json(provides),
        controls=_json(controls),
        ledgers=_json(ledgers),
        energy=dict(heat=_json(heat), work=_json(work)),
        units=_units(role_fields, declared_units),
        signs=signs,
        requires=dict(
            laws=_json([*dict.fromkeys(x for c in classes for x in c.REQUIRES)]),
            kinds=_json([*dict.fromkeys(x for c in classes for x in c.REQUIRES_KINDS)]),
        ),
        fields=dict(
            parts=[word for word, flag in parts if any(getattr(c, flag) for c in classes)],
            declaration_only=cls.DECLARATION_ONLY and all(c.DECLARATION_ONLY for c in classes),
            step_method=cls.STEP_ID,
            closes=_json([*dict.fromkeys(x for c in classes for x in c.CLOSES)]),
            retires=any(c.RETIRES for c in classes),
            experiment_keys=_json([*dict.fromkeys(x for c in classes for x in c.EXPERIMENT_KEYS)]),
            record_kinds=record_kinds,
            record_layers=record_layers,
            class_name=cls.__qualname__,
        ),
    )


def family_operator_entry(declaration, context):
    """A family's operator's entry: its template fields, then its interface's own, all under
    `fields` (registry/operators.py, FamilyOperator)."""
    own = [f.name for f in dataclasses.fields(declaration) if f.name not in FAMILY_OPERATOR_FIELDS]
    values = {name: getattr(declaration, name) for name in own}
    module = context.operators.module(declaration.operator_id)
    fields = {n: _json(v) for n, v in values.items() if not callable(v)}
    return _entry(
        **context.identity(
            declaration.operator_id,
            "operator",
            type(declaration).interface,
            qualified(declaration.host),
            module,
            declaration_line(module, type(declaration), declaration.operator_id, "operator_id"),
        ),
        kernels={name: kernel(v) for name, v in values.items() if callable(v)},
        provenance=_provenance(declaration),
        units=_units((), type(declaration).UNITS, own=fields),
        signs=_json(type(declaration).SIGNS),
        fields=fields,
        test=declaration.test,
    )


def not_extracted(pieces):
    """The (interface, key) pairs whose contract has no field for the key yet, for the interfaces
    the pieces use, sorted."""
    pairs = set()
    for entry in pieces:
        interface = entry["interface"]
        if entry["piece"] == "law":
            keys = UNEXTRACTED_LAWS
        elif entry["piece"] == "operator" and interface != OPERATOR_INTERFACE:
            keys = UNEXTRACTED_FAMILY_OPERATORS
        else:
            keys = UNEXTRACTED.get(interface, ())
        pairs |= {(interface, key) for key in keys}
    return [dict(interface=i, key=k) for i, k in sorted(pairs)]


# ------------------------------------------------------------------ models


def _row(role, declared_id, piece, slot=None):
    return dict(
        role=role, id=qualified(declared_id), declared_id=declared_id, piece=piece, slot=slot
    )


def _rows(model_id, model, context):
    """A model's rows (module docstring): the pieces it declares or requires, by slot where it has
    slots; and its next free channel code (the inner model's), or None."""
    laws = context.laws._laws.values()
    hosted = sorted(
        (law for law in laws if qualified(law.host) == model_id),
        key=lambda law: qualified(law.law_id),
    )
    if model.type == "inner":
        out = []
        channels = sorted(
            (law for law in hosted if type(law).interface == law_registry.CHANNEL_LAW),
            key=lambda law: law.code,
        )
        out += [_row("channel law", law.law_id, "law", dict(code=law.code)) for law in channels]
        for interface, role in INNER_ROLES[1:]:
            out += [
                _row(role, law.law_id, "law") for law in hosted if type(law).interface == interface
            ]
        roles = {interface for interface, _ in INNER_ROLES}
        out += [
            _row("law", law.law_id, "law") for law in hosted if type(law).interface not in roles
        ]
        fuels = sorted(
            {f for law in hosted if isinstance(law, law_registry.CycleLaw) for f in law.fuel_kinds}
        )
        out += [_row("fuel kind", fuel, None) for fuel in fuels]
        kinds = sorted(context.kinds.model_keys().values(), key=lambda k: qualified(k.kind_id))
        out += [_row("kind", k.kind_id, "kind", dict(key=k.model_key)) for k in kinds]
        return out, max((law.code for law in channels), default=-1) + 1
    if model.type == "composite":
        operators = sorted(context.operators.operators(), key=lambda op: qualified(op.LAW_ID))
        rows = [_row("operator", op.LAW_ID, "operator") for op in operators]
        rows += [_row("law", law.law_id, "law") for law in hosted]
        return rows, None
    if model.type == "composition":
        inner, operators = model.composition
        rows = [_row("inner model", inner, "model")]
        rows += [
            _row("operator", law_id, "operator", dict(position=position))
            for position, law_id in enumerate(operators)
        ]
        return rows, None
    rows = [_row("law", law.law_id, "law") for law in hosted]
    rows += [
        _row("operator", d.operator_id, "operator")
        for d in context.operators.family_operators(host=model_id)
    ]
    return rows, None


def model_entries(context):
    """Every active model of the static model table, in its order (registry/model_table.py)."""
    out = []
    for key, model in model_table.MODELS.items():
        model_id = qualified(key)
        rows, next_code = _rows(model_id, model, context)
        paged = model.type != "family" or bool(rows)  # A family with no rows gets no page.
        out.append(
            dict(
                id=model_id,
                declared_id=key,
                type=model.type,
                module=model.module,
                module_path=module_path(model.module),
                doc=_doc("model", model_id, model.module) if paged else None,
                rows=rows,
                next_code=next_code,
            )
        )
    return out


# ------------------------------------------------------------------ standing record


def _repo_root(repo_root=None):
    """Repository checkout root containing `src/`, or None if not in a standard checkout."""
    if repo_root is not None:
        return Path(repo_root).resolve()
    if _SOURCE_ROOT.name == "src":
        return _SOURCE_ROOT.parent
    return None


def standing_path(repo_root=None):
    """Path to `docs/library/standing.json` in the checkout, or None when unavailable."""
    root = _repo_root(repo_root)
    return None if root is None else root / STANDING_FILE


def load_standing(path=None):
    """Load the standing JSON record (`cells.standing@1`).

    When `path` is None, reads `standing_path()` if it exists and returns None when absent (e.g.
    minimal guard snapshots or installations outside a checkout). When `path` is passed explicitly,
    a missing file raises `FileNotFoundError`. Non-object JSON raises `ValueError`.
    """
    if path is None:
        target = standing_path()
        if target is None or not target.is_file():
            return None
    else:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"{target}: standing record not found")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{target}: standing record must be a JSON object ({STANDING_FORMAT})")
    return data


def _markdown_slug(heading):
    """A heading's anchor as GitHub writes it (matching scripts/library_pages.py::slug)."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip())
    text = text.replace("`", "").lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _markdown_anchors(text):
    """The set of GitHub heading anchors of a Markdown file, outside fenced code blocks."""
    out, seen, fenced = set(), {}, False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
            continue
        match = re.match(r"^#{1,6} (.+)$", line)
        if fenced or not match:
            continue
        base = _markdown_slug(match.group(1))
        count = seen.get(base, 0)
        out.add(base if count == 0 else f"{base}-{count}")
        seen[base] = count + 1
    return out


@functools.lru_cache(maxsize=64)
def _cached_markdown_anchors(path_str, dev, ino, mtime_ns, ctime_ns, size):
    return frozenset(_markdown_anchors(Path(path_str).read_text(encoding="utf-8")))


def _file_markdown_anchors(target):
    st = target.stat()
    return _cached_markdown_anchors(
        str(target), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size
    )


def _validate_standing_source(label, source, root, anchor_cache, out):
    if not isinstance(source, str) or not source or source != source.strip():
        out.append(f"{label}: status_source must be a non-empty repo-relative path")
        return
    if source.startswith("/") or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", source):
        out.append(f"{label}: status_source must be repo-relative, not {source!r}")
        return
    rel_path, sep, anchor = source.partition("#")
    parts = rel_path.split("/") if rel_path else []
    if (
        not rel_path
        or "\\" in rel_path
        or any(part in ("", ".", "..") for part in parts)
    ):
        out.append(f"{label}: status_source has invalid path {source!r}")
        return
    if sep:
        if not anchor or anchor != anchor.strip():
            out.append(f"{label}: status_source has empty or padded anchor in {source!r}")
            return
        if not rel_path.endswith(".md"):
            out.append(f"{label}: status_source anchor requires a Markdown file: {source!r}")
            return
    if root is None:
        return
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        out.append(f"{label}: status_source file not found: {rel_path}")
        return
    if anchor:
        anchors = anchor_cache.get(rel_path)
        if anchors is None:
            anchors = _file_markdown_anchors(target)
            anchor_cache[rel_path] = anchors
        if anchor not in anchors:
            out.append(f"{label}: status_source anchor not found: {source}")


def _validate_standing_record(
    label, record, allowed_statuses, root, anchor_cache, out, *, allow_records
):
    if not isinstance(record, dict):
        out.append(f"{label}: entry must be a JSON object")
        return
    required = set(STANDING_ENTRY_KEYS)
    allowed_keys = required | (set(STANDING_ENTRY_OPTIONAL_KEYS) if allow_records else set())
    keys = set(record)
    if not (required <= keys <= allowed_keys):
        out.append(
            f"{label}: keys must be {', '.join(STANDING_ENTRY_KEYS)}"
            + (" (plus optional records)" if allow_records else "")
        )
        return
    status = record["status"]
    if not isinstance(status, str) or status not in allowed_statuses:
        out.append(f"{label}: status {status!r} is not in status_vocabulary")
    scope = record["scope"]
    if not isinstance(scope, str) or not scope.strip() or "\n" in scope or "\r" in scope:
        out.append(f"{label}: scope must be a non-empty single-line plain-language string")
    _validate_standing_source(label, record["status_source"], root, anchor_cache, out)
    if allow_records and "records" in record:
        records = record["records"]
        if not isinstance(records, list) or not records:
            out.append(f"{label}: records must be a non-empty list")
        else:
            for index, sub in enumerate(records):
                _validate_standing_record(
                    f"{label}.records[{index}]",
                    sub,
                    allowed_statuses,
                    root,
                    anchor_cache,
                    out,
                    allow_records=False,
                )


def standing_errors(standing, doc, repo_root=None, *, machines=None):
    """Why `standing` is not a valid `cells.standing@1` record for `doc` (empty: valid)."""
    if not isinstance(standing, dict):
        return [f"standing record must be a JSON object ({STANDING_FORMAT})"]
    out = []
    required_top = set(STANDING_TOP_KEYS)
    allowed_top = required_top | set(STANDING_OPTIONAL_TOP_KEYS)
    if not (required_top <= set(standing) <= allowed_top):
        out.append(
            f"top-level keys must be {', '.join(STANDING_TOP_KEYS)}"
            f" (plus optional {', '.join(STANDING_OPTIONAL_TOP_KEYS)})"
        )
    if standing.get("format") != STANDING_FORMAT:
        out.append(f"format must be {STANDING_FORMAT}")
    vocab = standing.get("status_vocabulary")
    if (
        not isinstance(vocab, dict)
        or set(vocab) != set(STANDING_STATUSES)
        or any(not isinstance(v, str) or not v.strip() for v in vocab.values())
    ):
        out.append(
            f"status_vocabulary must map {', '.join(STANDING_STATUSES)} to non-empty descriptions"
        )
        allowed_statuses = set(STANDING_STATUSES)
    else:
        allowed_statuses = set(vocab)
    legacy = standing.get("legacy_unstated_pieces")
    if (
        not isinstance(legacy, list)
        or any(not isinstance(item, str) for item in legacy)
        or legacy != sorted(set(legacy))
    ):
        out.append("legacy_unstated_pieces must be a sorted list of unique piece IDs")
        legacy_set = set()
    else:
        legacy_set = set(legacy)
    pieces = standing.get("pieces")
    if not isinstance(pieces, dict):
        out.append("pieces must be a JSON object keyed by piece ID")
        pieces = {}
    models = standing.get("models")
    if not isinstance(models, dict):
        out.append("models must be a JSON object keyed by model ID")
        models = {}
    if "machines" in standing:
        standing_machines = standing.get("machines")
        if not isinstance(standing_machines, dict):
            out.append("machines must be a JSON object keyed by machine ID")
            standing_machines = {}
    else:
        standing_machines = {}
    registered_pieces = {e["id"] for e in doc["pieces"]}
    registered_models = {m["id"] for m in doc["models"]}
    registered_machines = (
        {m["id"] for m in machines}
        if machines is not None
        else {qualified(m.machine_id) for m in machine_registry.active().machines()}
    )
    for unknown in sorted(set(pieces) - registered_pieces):
        out.append(f"unknown piece ID in pieces: {unknown}")
    for unknown in sorted(legacy_set - registered_pieces):
        out.append(f"unknown piece ID in legacy_unstated_pieces: {unknown}")
    for both in sorted(set(pieces) & legacy_set):
        out.append(f"piece listed in both pieces and legacy_unstated_pieces: {both}")
    for unrecorded in sorted(registered_pieces - (set(pieces) | legacy_set)):
        out.append(
            f"unrecorded piece ID {unrecorded}: add its standing row to {STANDING_FILE}"
        )
    for unknown in sorted(set(models) - registered_models):
        out.append(f"unknown model ID in models: {unknown}")
    for unknown in sorted(set(standing_machines) - registered_machines):
        out.append(f"unknown machine ID in machines: {unknown}")
    for unrecorded in sorted(registered_machines - set(standing_machines)):
        out.append(
            f"unrecorded machine ID {unrecorded}: add its standing row to {STANDING_FILE}"
        )
    root = _repo_root(repo_root)
    anchor_cache = {}
    for piece_id, entry in sorted(pieces.items()):
        _validate_standing_record(
            f"pieces[{piece_id}]",
            entry,
            allowed_statuses,
            root,
            anchor_cache,
            out,
            allow_records=True,
        )
    for model_id, entry in sorted(models.items()):
        _validate_standing_record(
            f"models[{model_id}]",
            entry,
            allowed_statuses,
            root,
            anchor_cache,
            out,
            allow_records=True,
        )
    for machine_id, entry in sorted(standing_machines.items()):
        _validate_standing_record(
            f"machines[{machine_id}]",
            entry,
            allowed_statuses,
            root,
            anchor_cache,
            out,
            allow_records=True,
        )
    return out


def validate_standing(standing, doc, repo_root=None, *, machines=None):
    """Validate `standing` against `doc` and checkout citations; raise `ValueError` on any error."""
    errors = standing_errors(standing, doc, repo_root=repo_root, machines=machines)
    if errors:
        raise ValueError(f"invalid {STANDING_FORMAT} standing record: " + "; ".join(errors))
    return standing


def _copy_standing_entry(entry):
    out = dict(
        status=entry["status"],
        status_source=entry["status_source"],
        scope=entry["scope"],
    )
    if "records" in entry:
        out["records"] = [
            dict(status=r["status"], status_source=r["status_source"], scope=r["scope"])
            for r in entry["records"]
        ]
    return out


def _standing_piece_fields(standing):
    """Validate minimal piece-entry structure and return `{piece_id: (status, status_source)}`."""
    if not isinstance(standing, Mapping) or standing.get("format") != STANDING_FORMAT:
        raise ValueError(f"standing record must be a JSON object with format {STANDING_FORMAT}")
    stated = standing.get("pieces")
    if not isinstance(stated, Mapping):
        raise ValueError(f"{STANDING_FORMAT}: 'pieces' must be a JSON object")
    out = {}
    for pid, record in stated.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"{STANDING_FORMAT}: pieces[{pid}] must be a JSON object")
        status = record.get("status")
        status_source = record.get("status_source")
        if not isinstance(status, str) or not status.strip():
            raise ValueError(f"{STANDING_FORMAT}: pieces[{pid}].status must be a non-empty string")
        if not isinstance(status_source, str) or not status_source.strip():
            raise ValueError(
                f"{STANDING_FORMAT}: pieces[{pid}].status_source must be a non-empty string"
            )
        out[pid] = (status, status_source)
    return out


def _build_standing_manifest(standing, doc):
    if standing is None:
        return dict(
            format=STANDING_MANIFEST_FORMAT,
            revision=doc["revision"],
            dirty=doc["dirty"],
            origin=doc["origin"],
            status_vocabulary={},
            pieces={},
            models={},
        )
    return dict(
        format=STANDING_MANIFEST_FORMAT,
        revision=doc["revision"],
        dirty=doc["dirty"],
        origin=doc["origin"],
        status_vocabulary=dict(sorted(standing["status_vocabulary"].items())),
        pieces={k: _copy_standing_entry(v) for k, v in sorted(standing["pieces"].items())},
        models={k: _copy_standing_entry(v) for k, v in sorted(standing["models"].items())},
    )


def standing_manifest(standing_file=None, *, doc=None, repo_root=None):
    """Deterministic companion standing manifest (`cells.standing_manifest@1`) carrying full
    piece standing (`status`, `status_source`, `scope`, optional `records`), model standing,
    controlled status vocabulary, and the checkout's `revision`/`dirty`/`origin`."""
    standing = load_standing(standing_file)
    if doc is None:
        doc = _manifest_with_standing(standing)
    if standing is not None:
        validate_standing(standing, doc, repo_root=repo_root)
    return _build_standing_manifest(standing, doc)


# ------------------------------------------------------------------ machines manifest


def _machine_entry(machine, *, module, piece_kinds, standing_entry):
    key = qualified(machine.machine_id)
    parts = ids.parts(key)
    bound_pieces = []
    for bp in machine.bound_pieces:
        bp_key = qualified(bp.id)
        bound_pieces.append(
            dict(
                id=bp_key,
                piece=piece_kinds.get(bp_key),
                role=bp.role,
                required=bp.required,
                summary=bp.summary,
            )
        )
    identity = dict(
        canonical_name=machine.identity.canonical_name,
        complex_class=machine.identity.complex_class,
        ec_number=machine.identity.ec_number,
        go_complex_id=machine.identity.go_complex_id,
        subunit_architecture=dict(sorted(machine.identity.subunit_architecture.items())),
        preparations=[
            dict(
                preparation_id=prep.preparation_id,
                organism=prep.organism,
                taxon_id=prep.taxon_id,
                compartment=prep.compartment,
                c_ring_subunits=prep.c_ring_subunits,
                stoichiometry=dict(sorted(prep.stoichiometry.items())),
                parameter_status=prep.parameter_status,
                citation=prep.citation,
                doi=prep.doi,
                notes=prep.notes,
            )
            for prep in machine.identity.preparations
        ],
    )
    return dict(
        id=key,
        declared_id=machine.machine_id,
        namespace=parts.namespace,
        name=parts.name,
        version=parts.major,
        module=module,
        module_path=module_path(module),
        line=declaration_line(
            module, machine_registry.MachineDeclaration, machine.machine_id, "machine_id"
        ),
        doc=_doc("machine", key, module),
        representation=machine.representation,
        runnable=True,
        models=list(machine.models),
        host=dict(
            kind=qualified(machine.host_kind),
            location=machine.host_location,
            ends=dict(sorted(machine.host_ends.items())),
        ),
        bound_pieces=bound_pieces,
        models_explicitly=list(machine.models_explicitly),
        omits=list(machine.omits),
        identity=identity,
        kernels=dict(
            build_transporter=kernel(machine.build_transporter),
            build_world_definition=kernel(machine.build_world_definition),
        ),
        provenance=_provenance(machine),
        test=machine.test,
        standing=_copy_standing_entry(standing_entry) if standing_entry is not None else None,
    )


def _build_machines_manifest(standing, doc):
    reg = machine_registry.active()
    piece_kinds = {e["id"]: e["piece"] for e in doc["pieces"]}
    standing_machines = (
        standing.get("machines", {})
        if isinstance(standing, dict) and isinstance(standing.get("machines"), dict)
        else {}
    )
    entries = []
    for machine in reg.machines():
        key = qualified(machine.machine_id)
        entries.append(
            _machine_entry(
                machine,
                module=reg.module(machine.machine_id),
                piece_kinds=piece_kinds,
                standing_entry=standing_machines.get(key),
            )
        )
    vocab = (
        dict(sorted(standing["status_vocabulary"].items()))
        if isinstance(standing, dict) and isinstance(standing.get("status_vocabulary"), dict)
        else {}
    )
    return dict(
        format=MACHINES_MANIFEST_FORMAT,
        revision=doc["revision"],
        dirty=doc["dirty"],
        origin=doc["origin"],
        status_vocabulary=vocab,
        machines=entries,
    )


def machines_manifest(standing_file=None, *, doc=None, repo_root=None):
    """Deterministic companion machines manifest (`cells.machines_manifest@1`) listing every
    registered runnable molecular machine, its bound pieces, explicit inclusions/omissions,
    biological identity and preparations, runnable builders, and standing record."""
    standing = load_standing(standing_file)
    if doc is None:
        doc = _manifest_with_standing(standing)
    if standing is not None:
        validate_standing(standing, doc, repo_root=repo_root)
    mdoc = _build_machines_manifest(standing, doc)
    validate_machines_manifest(mdoc, declarations=doc)
    return mdoc


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _exact_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _valid_work_json(work):
    return (
        _keys(work, WORK_KEYS)
        and isinstance(work["authors"], list)
        and bool(work["authors"])
        and all(_nonempty_str(a) for a in work["authors"])
        and isinstance(work["year"], int)
        and not isinstance(work["year"], bool)
        and _nonempty_str(work["title"])
        and (_nonempty_str(work["doi"]) or _nonempty_str(work["url"]))
        and all(v is None or _nonempty_str(v) for v in (work["doi"], work["url"]))
    )


def _valid_citation_json(cit):
    return (
        _keys(cit, CITATION_KEYS)
        and all(_nonempty_str(cit[k]) for k in ("source", "place", "licence"))
        and isinstance(cit["departures"], list)
        and all(_nonempty_str(d) for d in cit["departures"])
        and isinstance(cit["works"], list)
        and all(_valid_work_json(w) for w in cit["works"])
    )


def _validate_machine_standing(label, obj, allowed_statuses, out, *, allow_records):
    required = set(STANDING_ENTRY_KEYS)
    allowed_keys = required | (set(STANDING_ENTRY_OPTIONAL_KEYS) if allow_records else set())
    if not isinstance(obj, dict) or not (required <= set(obj) <= allowed_keys):
        out.append(
            f"{label}: standing must carry non-empty status, status_source, "
            "single-line scope, and well-formed records when present"
        )
        return
    status = obj["status"]
    if not _nonempty_str(status) or status not in allowed_statuses:
        suffix = " (well-formed records required)" if not allow_records else ""
        out.append(f"{label}: status {status!r} is not in status_vocabulary{suffix}")
    scope = obj["scope"]
    if not _nonempty_str(scope) or "\n" in scope or "\r" in scope:
        suffix = " (well-formed records required)" if not allow_records else ""
        out.append(
            f"{label}: scope must be a non-empty single-line plain-language string{suffix}"
        )
    src_errors = []
    _validate_standing_source(label, obj["status_source"], None, {}, src_errors)
    if src_errors:
        if allow_records:
            out.extend(src_errors)
        else:
            out.extend(f"{msg} (well-formed records required)" for msg in src_errors)
    if allow_records and "records" in obj:
        recs = obj["records"]
        if not isinstance(recs, list) or not recs:
            out.append(
                f"{label}: standing must carry well-formed records (non-empty list when present)"
            )
        else:
            for idx, sub in enumerate(recs):
                _validate_machine_standing(
                    f"{label}.records[{idx}]",
                    sub,
                    allowed_statuses,
                    out,
                    allow_records=False,
                )


def machines_format_errors(mdoc):
    """Why `mdoc` is not a valid `cells.machines_manifest@1` manifest (empty: valid)."""
    if not isinstance(mdoc, dict) or mdoc.get("format") != MACHINES_MANIFEST_FORMAT:
        return [f"its format is {MACHINES_MANIFEST_FORMAT}"]
    out = []
    if set(mdoc) != set(MACHINES_MANIFEST_TOP_KEYS):
        out.append(f"its top-level keys are {', '.join(MACHINES_MANIFEST_TOP_KEYS)}")
    if mdoc.get("revision") is not None and not _nonempty_str(mdoc.get("revision")):
        out.append("revision must be null or a non-empty string")
    if mdoc.get("dirty") is not None and not isinstance(mdoc.get("dirty"), bool):
        out.append("dirty must be null or a bool")
    if mdoc.get("origin") is not None and not _nonempty_str(mdoc.get("origin")):
        out.append("origin must be null or a non-empty string")
    vocab = mdoc.get("status_vocabulary")
    if not isinstance(vocab, dict):
        out.append("status_vocabulary must be a JSON object")
        allowed_statuses = set()
    elif vocab and (
        set(vocab) != set(STANDING_STATUSES)
        or any(not _nonempty_str(v) for v in vocab.values())
    ):
        out.append(
            f"status_vocabulary must be empty or map {', '.join(STANDING_STATUSES)} "
            "to non-empty descriptions"
        )
        allowed_statuses = set(vocab) & set(STANDING_STATUSES)
    else:
        allowed_statuses = set(vocab)
    machines = mdoc.get("machines")
    if not isinstance(machines, list):
        return [*out, "its machines are a list"]
    seen = set()
    ordered_ids = []
    for entry in machines:
        if not _keys(entry, MACHINE_ENTRY_KEYS):
            out.append(
                f"a machine has exactly the keys {', '.join(MACHINE_ENTRY_KEYS)}: {entry!r:.120}"
            )
            continue
        mid = entry["id"]
        valid_mid = isinstance(mid, str) and ids.piece(mid, family="machine")
        if not valid_mid or (isinstance(mid, str) and mid in seen):
            out.append(f"{mid}: a machine ID (namespace.machine.name@major), listed once")
        if isinstance(mid, str):
            seen.add(mid)
        ordered_ids.append(mid)
        declared_id = entry["declared_id"]
        if (
            not isinstance(declared_id, str)
            or not ids.piece(declared_id, family="machine")
            or (valid_mid and qualified(declared_id) != mid)
        ):
            out.append(f"{mid}: declared_id {declared_id!r} must match canonical machine id")
        if valid_mid:
            parts = ids.parts(mid)
            if (
                entry["namespace"] != parts.namespace
                or entry["name"] != parts.name
                or isinstance(entry["version"], bool)
                or entry["version"] != parts.major
            ):
                out.append(
                    f"{mid}: namespace/name/version must match id parts "
                    f"({parts.namespace}, {parts.name}, {parts.major})"
                )
        if entry["module"] is not None and not _nonempty_str(entry["module"]):
            out.append(f"{mid}: module must be null or a non-empty string")
        if entry["module_path"] is not None and not _nonempty_str(entry["module_path"]):
            out.append(f"{mid}: module_path must be null or a non-empty string")
        if entry["line"] is not None and not _exact_positive_int(entry["line"]):
            out.append(f"{mid}: line must be null or a positive exact int")
        if not machine_registry._plain_identifier(entry["representation"]):
            out.append(f"{mid}: representation must be a lowercase plain identifier")
        if entry["runnable"] is not True:
            out.append(f"{mid}: runnable must be true (illustration-only machines are refused)")
        page = page_path("machine", mid) if valid_mid else None
        if entry["doc"] is not None and entry["doc"] != page:
            out.append(f"{mid}: its doc is its page's path, {page}")
        models_list = entry["models"]
        if (
            not isinstance(models_list, list)
            or not models_list
            or any(
                not isinstance(m, str) or not ids.piece(m, family="model") or qualified(m) != m
                for m in models_list
            )
            or len(set(models_list)) != len(models_list)
        ):
            out.append(f"{mid}: models must be a non-empty list of distinct canonical model IDs")
        host = entry["host"]
        if not _keys(host, MACHINE_HOST_KEYS):
            out.append(f"{mid}: host has exactly the keys {', '.join(MACHINE_HOST_KEYS)}")
        else:
            if (
                not isinstance(host["kind"], str)
                or not ids.piece(host["kind"], family="kind")
                or qualified(host["kind"]) != host["kind"]
            ):
                out.append(f"{mid}: host.kind must be a canonical kind ID")
            if not machine_registry._plain_identifier(host["location"]):
                out.append(f"{mid}: host.location must be a lowercase plain identifier")
            ends = host["ends"]
            if (
                not isinstance(ends, dict)
                or not ends
                or any(not _nonempty_str(k) or not _nonempty_str(v) for k, v in ends.items())
            ):
                out.append(f"{mid}: host.ends must be a non-empty mapping of non-empty str -> str")
        bound = entry["bound_pieces"]
        if not isinstance(bound, list) or not bound:
            out.append(f"{mid}: bound_pieces must be a non-empty list")
        else:
            seen_bp_ids = set()
            bound_pairs = set()
            has_required_bp = False
            for bp in bound:
                if not _keys(bp, MACHINE_BOUND_PIECE_KEYS):
                    out.append(
                        f"{mid}: each bound piece has exactly the keys "
                        f"{', '.join(MACHINE_BOUND_PIECE_KEYS)}"
                    )
                    continue
                bp_id = bp["id"]
                bp_piece = bp["piece"]
                valid_bp_id = (
                    isinstance(bp_id, str)
                    and ids.piece(bp_id)
                    and qualified(bp_id) == bp_id
                )
                if not valid_bp_id:
                    out.append(f"{mid}: bound piece id {bp_id!r} must be a canonical piece ID")
                if bp_piece not in ("law", "kind", "operator"):
                    out.append(
                        f"{mid}: bound piece {bp_id!r} piece must be 'law', 'kind', or 'operator'"
                    )
                if not isinstance(bp["required"], bool):
                    out.append(f"{mid}: bound piece {bp_id!r} required must be a bool")
                elif bp["required"]:
                    has_required_bp = True
                if not _nonempty_str(bp["role"]):
                    out.append(f"{mid}: bound piece {bp_id!r} role must be a non-empty string")
                if not _nonempty_str(bp["summary"]):
                    out.append(f"{mid}: bound piece {bp_id!r} summary must be a non-empty string")
                if isinstance(bp_id, str):
                    if bp_id in seen_bp_ids:
                        out.append(f"{mid}: duplicate bound piece id {bp_id!r}")
                    seen_bp_ids.add(bp_id)
                    if bp_piece in ("law", "kind", "operator"):
                        bound_pairs.add((bp_piece, bp_id))
            if not has_required_bp:
                out.append(f"{mid}: bound_pieces must include at least one required piece")
            if (
                _keys(host, MACHINE_HOST_KEYS)
                and isinstance(host["kind"], str)
                and ("kind", host["kind"]) not in bound_pairs
            ):
                out.append(f"{mid}: host.kind {host['kind']} must appear in bound_pieces as a kind")
        explicitly = entry["models_explicitly"]
        if (
            not isinstance(explicitly, list)
            or not explicitly
            or any(not _nonempty_str(item) for item in explicitly)
            or len(set(explicitly)) != len(explicitly)
        ):
            out.append(
                f"{mid}: models_explicitly must be a non-empty list of distinct non-empty strings"
            )
        omits = entry["omits"]
        if (
            not isinstance(omits, list)
            or not omits
            or any(not _nonempty_str(item) for item in omits)
            or len(set(omits)) != len(omits)
        ):
            out.append(f"{mid}: omits must be a non-empty list of distinct non-empty strings")
        ident = entry["identity"]
        if not _keys(ident, MACHINE_IDENTITY_KEYS):
            out.append(
                f"{mid}: identity has exactly the keys {', '.join(MACHINE_IDENTITY_KEYS)} "
                "with non-empty preparations"
            )
        else:
            if not _nonempty_str(ident["canonical_name"]):
                out.append(f"{mid}: identity.canonical_name must be a non-empty string")
            if not machine_registry._plain_identifier(ident["complex_class"]):
                out.append(f"{mid}: identity.complex_class must be a lowercase plain identifier")
            if not _nonempty_str(ident["ec_number"]):
                out.append(f"{mid}: identity.ec_number must be a non-empty string")
            if not _nonempty_str(ident["go_complex_id"]):
                out.append(f"{mid}: identity.go_complex_id must be a non-empty string")
            arch = ident["subunit_architecture"]
            if (
                not isinstance(arch, dict)
                or not arch
                or any(not _nonempty_str(k) or not _nonempty_str(v) for k, v in arch.items())
            ):
                out.append(
                    f"{mid}: identity.subunit_architecture must be a non-empty mapping of "
                    "non-empty str -> str"
                )
            preps = ident["preparations"]
            if not isinstance(preps, list) or not preps:
                out.append(f"{mid}: identity must have non-empty preparations")
            else:
                seen_prep_ids = set()
                for prep in preps:
                    if not _keys(prep, MACHINE_PREPARATION_KEYS):
                        out.append(
                            f"{mid}: each preparation has exactly the keys "
                            f"{', '.join(MACHINE_PREPARATION_KEYS)}"
                        )
                        continue
                    prep_id = prep["preparation_id"]
                    if not machine_registry._plain_identifier(prep_id):
                        out.append(
                            f"{mid}: preparation_id {prep_id!r} must be a lowercase plain "
                            "identifier"
                        )
                    if isinstance(prep_id, str):
                        if prep_id in seen_prep_ids:
                            out.append(
                                f"{mid}: identity.preparations has duplicate preparation_id "
                                f"{prep_id!r}"
                            )
                        seen_prep_ids.add(prep_id)
                    label = f"{mid}: preparation {prep_id!r}"
                    if not _nonempty_str(prep["organism"]):
                        out.append(f"{label}: organism must be a non-empty string")
                    if not _exact_positive_int(prep["taxon_id"]):
                        out.append(f"{label}: taxon_id must be a positive exact int")
                    if not _nonempty_str(prep["compartment"]):
                        out.append(f"{label}: compartment must be a non-empty string")
                    c_ring = prep["c_ring_subunits"]
                    if c_ring is not None and not _exact_positive_int(c_ring):
                        out.append(f"{label}: c_ring_subunits must be null or a positive exact int")
                    stoich = prep["stoichiometry"]
                    if (
                        not isinstance(stoich, dict)
                        or not stoich
                        or any(
                            not _nonempty_str(k) or not _exact_positive_int(v)
                            for k, v in stoich.items()
                        )
                    ):
                        out.append(
                            f"{label}: stoichiometry must be a non-empty mapping of non-empty "
                            "str -> positive exact int"
                        )
                    if prep["parameter_status"] not in machine_registry.PARAMETER_STATUSES:
                        out.append(
                            f"{label}: parameter_status must be one of "
                            f"{', '.join(machine_registry.PARAMETER_STATUSES)}"
                        )
                    if not _nonempty_str(prep["citation"]):
                        out.append(f"{label}: citation must be a non-empty string")
                    if not _nonempty_str(prep["doi"]):
                        out.append(f"{label}: doi must be a non-empty string")
                    if not _nonempty_str(prep["notes"]):
                        out.append(f"{label}: notes must be a non-empty string")
        kernels = entry["kernels"]
        if (
            not isinstance(kernels, dict)
            or not {"build_transporter", "build_world_definition"} <= set(kernels)
            or any(
                not _keys(k, KERNEL_KEYS)
                or not _nonempty_str(k["function"])
                or (k["module_path"] is not None and not _nonempty_str(k["module_path"]))
                or (k["line"] is not None and not _exact_positive_int(k["line"]))
                for k in kernels.values()
            )
        ):
            out.append(
                f"{mid}: kernels must hold build_transporter and build_world_definition, "
                f"each with keys {', '.join(KERNEL_KEYS)}"
            )
        prov = entry["provenance"]
        if (
            not _keys(prov, PROVENANCE_KEYS)
            or not isinstance(prov["tag"], str)
            or prov["tag"] not in machine_registry.PROVENANCES
            or (prov["citation"] is not None and not _valid_citation_json(prov["citation"]))
        ):
            out.append(f"{mid}: provenance has exactly the keys {', '.join(PROVENANCE_KEYS)}")
        elif prov["tag"] == "cited" and prov["citation"] is None:
            out.append(f"{mid}: cited provenance requires a non-null citation object")
        elif prov["tag"] == "calibrated" and prov["source"] is None:
            out.append(f"{mid}: calibrated provenance requires a non-null source")
        if entry["test"] is not None and not _nonempty_str(entry["test"]):
            out.append(f"{mid}: test must be null or a non-empty string")
        st = entry["standing"]
        if st is not None:
            _validate_machine_standing(
                f"{mid}.standing", st, allowed_statuses, out, allow_records=True
            )
    if all(isinstance(i, str) for i in ordered_ids) and ordered_ids != sorted(ordered_ids):
        out.append("machines must be sorted by id")
    return out


def machines_coverage_errors(mdoc, doc=None, *, registry=None):
    """Where `mdoc` disagrees with active (or provided) machine, piece, and model registries,
    including missing required bound pieces or host/model drift against registered machines."""
    if not isinstance(mdoc, dict) or not isinstance(mdoc.get("machines"), list):
        return [
            f"machines manifest must be a JSON object with a machines list "
            f"({MACHINES_MANIFEST_FORMAT})"
        ]
    reg = machine_registry.active() if registry is None else registry
    registered_map = {qualified(m.machine_id): m for m in reg.machines()}
    registered = set(registered_map)
    listed = {
        m["id"]
        for m in mdoc["machines"]
        if isinstance(m, dict) and isinstance(m.get("id"), str)
    }
    out = [f"registered machine {i} has no entry" for i in sorted(registered - listed)] + [
        f"listed machine {i} is not registered" for i in sorted(listed - registered)
    ]
    if doc is None:
        laws = law_registry.active()
        kinds = kind_registry.active()
        operators = operator_registry.active()
        known_pieces = {("law", key) for key in laws._laws}
        known_pieces |= {("kind", qualified(k.kind_id)) for k in kinds.model_keys().values()}
        known_pieces |= {("operator", qualified(op.LAW_ID)) for op in operators.operators()}
        known_pieces |= {
            ("operator", qualified(d.operator_id)) for d in operators.family_operators()
        }
        known_models = {qualified(key) for key in model_table.MODELS}
    else:
        known_pieces = {(e["piece"], e["id"]) for e in doc["pieces"]}
        known_models = {m["id"] for m in doc["models"]}
    piece_kind_by_id = {pid: pkind for pkind, pid in known_pieces}
    for entry in mdoc["machines"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            continue
        mid = entry["id"]
        entry_models = entry.get("models")
        if isinstance(entry_models, list):
            for model_id in entry_models:
                if not isinstance(model_id, str):
                    out.append(f"{mid}: model {model_id!r} must be a string model ID")
                elif model_id not in known_models:
                    out.append(f"{mid}: model {model_id} is not in declarations models")
        host = entry.get("host")
        host_kind = host.get("kind") if isinstance(host, dict) else None
        if isinstance(host_kind, str) and ("kind", host_kind) not in known_pieces:
            out.append(f"{mid}: host kind {host_kind} is not registered")
        bound = entry.get("bound_pieces")
        listed_bp = {}
        if isinstance(bound, list):
            for bp in bound:
                if not isinstance(bp, dict):
                    continue
                bp_piece, bp_id = bp.get("piece"), bp.get("id")
                if isinstance(bp_piece, str) and isinstance(bp_id, str):
                    if (bp_piece, bp_id) not in known_pieces:
                        out.append(
                            f"{mid}: bound piece ({bp_piece}, {bp_id}) is not registered"
                        )
                    listed_bp.setdefault(bp_id, bp)
        reg_machine = registered_map.get(mid)
        if reg_machine is not None:
            expected_host = qualified(reg_machine.host_kind)
            if host_kind != expected_host:
                out.append(
                    f"{mid}: host kind {host_kind!r} disagrees with registered host_kind "
                    f"{expected_host!r}"
                )
            expected_models = {qualified(m) for m in reg_machine.models}
            listed_models = (
                {m for m in entry_models if isinstance(m, str)}
                if isinstance(entry_models, list)
                else set()
            )
            for expected_model in sorted(expected_models - listed_models):
                out.append(
                    f"{mid}: missing declared model {expected_model} from registered machine"
                )
            for extra_model in sorted(listed_models - expected_models):
                out.append(
                    f"{mid}: model {extra_model} is not declared on registered machine"
                )
            expected_bps = {qualified(bp.id): bp for bp in reg_machine.bound_pieces}
            for reg_bp in reg_machine.bound_pieces:
                reg_bp_id = qualified(reg_bp.id)
                kind_label = "required" if reg_bp.required else "optional"
                found_bp = listed_bp.get(reg_bp_id)
                if found_bp is None:
                    out.append(
                        f"{mid}: missing {kind_label} bound piece {reg_bp_id} "
                        f"(role {reg_bp.role!r})"
                    )
                    continue
                if found_bp.get("required") is not reg_bp.required:
                    expected_req = "true" if reg_bp.required else "false"
                    out.append(
                        f"{mid}: {kind_label} bound piece {reg_bp_id} must have "
                        f"required={expected_req}"
                    )
                if found_bp.get("role") != reg_bp.role:
                    out.append(
                        f"{mid}: {kind_label} bound piece {reg_bp_id} has role "
                        f"{found_bp.get('role')!r}, expected {reg_bp.role!r}"
                    )
                expected_piece = piece_kind_by_id.get(reg_bp_id)
                if expected_piece is not None and found_bp.get("piece") != expected_piece:
                    out.append(
                        f"{mid}: {kind_label} bound piece {reg_bp_id} has piece "
                        f"{found_bp.get('piece')!r}, expected {expected_piece!r}"
                    )
            for extra_bp_id in sorted(set(listed_bp) - set(expected_bps)):
                out.append(
                    f"{mid}: bound piece {extra_bp_id} is not declared on registered machine"
                )
    return out


def validate_machines_manifest(manifest, *, registry=None, declarations=None):
    """Validate a `cells.machines_manifest@1` manifest against structural/content rules and active
    (or provided) machine and piece/model registries; raise `ValueError` on any error and return
    `manifest` when valid."""
    errors = machines_format_errors(manifest)
    if not errors or (isinstance(manifest, dict) and isinstance(manifest.get("machines"), list)):
        errors.extend(machines_coverage_errors(manifest, doc=declarations, registry=registry))
    if errors:
        raise ValueError(f"invalid {MACHINES_MANIFEST_FORMAT} manifest: " + "; ".join(errors))
    return manifest


def read_machines(path, *, registry=None, declarations=None, check_coverage=False):
    """A machines manifest file (`cells.machines_manifest@1`), refused unless well formed.

    When `check_coverage=True` or either `registry` or `declarations` is provided, also enforces
    registry/declarations coverage (including required bound pieces) via
    `validate_machines_manifest`."""
    mdoc = json.loads(Path(path).read_text(encoding="utf-8"))
    if check_coverage or registry is not None or declarations is not None:
        try:
            return validate_machines_manifest(
                mdoc, registry=registry, declarations=declarations
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    errors = machines_format_errors(mdoc)
    if errors:
        raise ValueError(
            f"{path}: not a {MACHINES_MANIFEST_FORMAT} manifest: " + "; ".join(errors)
        )
    return mdoc


# ------------------------------------------------------------------ the manifest


def _manifest_with_standing(standing):
    from cells.ensemble.cli import source_revision

    piece_fields = _standing_piece_fields(standing) if standing is not None else None
    context = _Context(law_registry.active(), kind_registry.active(), operator_registry.active())
    pieces = [law_entry(law, context) for law in context.laws._laws.values()]
    pieces += [kind_entry(kind, context) for kind in context.kinds.model_keys().values()]
    pieces += [operator_entry(op, context) for op in context.operators.operators()]
    pieces += [family_operator_entry(d, context) for d in context.operators.family_operators()]
    pieces.sort(key=lambda entry: (entry["piece"], entry["id"]))
    if piece_fields is not None:
        for entry in pieces:
            fields = piece_fields.get(entry["id"])
            if fields is not None:
                entry["status"], entry["status_source"] = fields
    revision = source_revision() or {}
    return dict(
        kind=FORMAT,
        revision=revision.get("revision"),
        dirty=revision.get("dirty"),
        origin=revision.get("origin"),
        pieces=pieces,
        models=model_entries(context),
        not_extracted=not_extracted(pieces),
    )


def manifest(standing_file=None):
    """The manifest of the active registries and the static model table, as JSON data (module
    docstring). Populates each piece's `status` and `status_source` from
    `docs/library/standing.json` (or `standing_file`) when present, degrading cleanly to
    None/None when absent."""
    return _manifest_with_standing(load_standing(standing_file))


def dumps(doc):
    """The manifest's bytes: sorted keys, one space of indent, a final newline."""
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _keys(item, keys):
    return isinstance(item, dict) and set(item) == set(keys)


def format_errors(doc):
    """Why `doc` is not a `cells.declarations@3` manifest (empty: it is one)."""
    if not isinstance(doc, dict) or doc.get("kind") != FORMAT:
        return [f"its kind is {FORMAT}"]
    out = []
    if set(doc) != set(TOP_KEYS):
        out.append(f"its top-level keys are {', '.join(TOP_KEYS)}")
    pieces = doc.get("pieces")
    if not isinstance(pieces, list):
        return [*out, "its pieces are a list"]
    seen = set()
    for entry in pieces:
        if not _keys(entry, PIECE_KEYS):
            out.append(f"a piece has exactly the keys {', '.join(PIECE_KEYS)}: {entry!r:.120}")
            continue
        if (
            entry["piece"] not in ("law", "kind", "operator")
            or (entry["piece"], entry["id"]) in seen
        ):
            out.append(f"{entry['id']}: a law, kind or operator, listed once")
        seen.add((entry["piece"], entry["id"]))
        if entry["status"] is not None and not entry["status_source"]:
            out.append(f"{entry['id']}: a status is copied from a record, which it names")
        page = page_path(entry["piece"], entry["id"]) if entry["piece"] in SECTIONS else None
        if entry["doc"] is not None and entry["doc"] != page:
            out.append(f"{entry['id']}: its doc is its page's path, {page}")
        if any(not _keys(read, READ_KEYS) for read in entry["reads"] or ()):
            out.append(f"{entry['id']}: each read has exactly the keys {', '.join(READ_KEYS)}")
        if any(not _keys(k, KERNEL_KEYS) for k in (entry["kernels"] or {}).values()):
            out.append(f"{entry['id']}: each kernel has exactly the keys {', '.join(KERNEL_KEYS)}")
    unextracted = doc.get("not_extracted")
    if not isinstance(unextracted, list) or any(
        not _keys(p, NOT_EXTRACTED_KEYS) or p["key"] not in PIECE_KEYS for p in unextracted
    ):
        out.append("not_extracted lists (interface, piece key) pairs")
    else:
        for pair in unextracted:
            if any(
                e.get("interface") == pair["interface"] and e.get(pair["key"]) is not None
                for e in pieces
                if isinstance(e, dict)
            ):
                out.append(f"{pair['interface']}'s {pair['key']}: not extracted, so null")
    models = doc.get("models")
    if not isinstance(models, list):
        out.append("its models are a list")
    else:
        ids = [m.get("id") for m in models if isinstance(m, dict)]
        if len(ids) != len(set(ids)):
            out.append("each model is listed once")
        for model in models:
            if not _keys(model, MODEL_KEYS) or model["type"] not in model_table.TYPES:
                out.append(f"a model has exactly the keys {', '.join(MODEL_KEYS)} and a type")
            elif any(not _keys(row, ROW_KEYS) for row in model["rows"]):
                out.append(f"{model['id']}: each row has exactly the keys {', '.join(ROW_KEYS)}")
    return out


def coverage_errors(doc):
    """Where `doc` and the active registries and model table disagree: a registered piece or an
    active model with no entry, or an entry with nothing registered."""
    laws = law_registry.active()
    registered = {("law", key) for key in laws._laws}
    registered |= {
        ("kind", qualified(k.kind_id)) for k in kind_registry.active().model_keys().values()
    }
    operators = operator_registry.active()
    registered |= {("operator", qualified(op.LAW_ID)) for op in operators.operators()}
    registered |= {("operator", qualified(d.operator_id)) for d in operators.family_operators()}
    registered |= {("model", qualified(key)) for key in model_table.MODELS}
    listed = {(e["piece"], e["id"]) for e in doc["pieces"]}
    listed |= {("model", m["id"]) for m in doc["models"]}
    return [f"registered {p} {i} has no entry" for p, i in sorted(registered - listed)] + [
        f"listed {p} {i} is not registered" for p, i in sorted(listed - registered)
    ]


def read(path):
    """A manifest file, refused unless it keeps the format."""
    doc = json.loads(Path(path).read_text())
    errors = format_errors(doc)
    if errors:
        raise ValueError(f"{path}: not a {FORMAT} manifest: " + "; ".join(errors))
    return doc


def _default_file_mode():
    """Default regular-file mode (`0o666 & ~umask`), read thread-safely from `/proc/self/status`
    on Linux with a fallback to `0o644`."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Umask:"):
                umask = int(line.split(":", 1)[1].strip(), 8)
                return 0o666 & ~umask
    except (OSError, ValueError):
        pass
    return 0o644


def _write_files_atomically(payloads):
    """Stage every `(flag, target_path, text)` into a sibling temp file, then publish all via
    `os.replace`, cleaning up every temporary file (and any newly published files on a late
    failure) so a failed multi-file publication never leaves partial output on disk."""
    staged = []
    published = []
    file_mode = _default_file_mode()
    try:
        for flag, target, _ in payloads:
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"{target} exists; choose a new file")
            parent = target.parent
            if not parent.exists():
                raise FileNotFoundError(f"{flag}: parent directory does not exist: {parent}")
            if not parent.is_dir():
                raise NotADirectoryError(f"{flag}: parent path is not a directory: {parent}")

        for _, target, text in payloads:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                staged.append((tmp_path, target))
                handle.write(text)
                handle.flush()
                os.fchmod(handle.fileno(), file_mode)

        for tmp_path, target in staged:
            os.replace(tmp_path, target)
            published.append(target)
    except BaseException:
        for tmp_path, _ in staged:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        for target in published:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def write(path, standing_file=None, standing_out=None, machines_out=None):
    """Write the active registries' manifest to `path` (refused if it exists), checked first.
    When `standing_out` or `machines_out` is given, stages and publishes the companion
    `cells.standing_manifest@1` and/or `cells.machines_manifest@1` files atomically in the same
    publication step (sharing identical `revision`, `dirty`, and `origin`), leaving zero files
    on disk if any check, staging write, or publish fails."""
    path = Path(path)
    standing_out_path = Path(standing_out) if standing_out is not None else None
    machines_out_path = Path(machines_out) if machines_out is not None else None
    named_outputs = [("--out", path)]
    if standing_out_path is not None:
        named_outputs.append(("--standing-out", standing_out_path))
    if machines_out_path is not None:
        named_outputs.append(("--machines-out", machines_out_path))
    seen_resolved = {}
    for flag, out_path in named_outputs:
        resolved = out_path.resolve()
        if resolved in seen_resolved:
            raise ValueError(
                f"{seen_resolved[resolved]} and {flag} must be distinct files: {out_path}"
            )
        seen_resolved[resolved] = flag
    for flag, out_path in named_outputs:
        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError(f"{out_path} exists; choose a new file")
        parent = out_path.parent
        if not parent.exists():
            raise FileNotFoundError(f"{flag}: parent directory does not exist: {parent}")
        if not parent.is_dir():
            raise NotADirectoryError(f"{flag}: parent path is not a directory: {parent}")
    standing = load_standing(standing_file)
    doc = _manifest_with_standing(standing)
    errors = format_errors(doc) + coverage_errors(doc)
    if errors:
        raise ValueError("The manifest does not cover the registries: " + "; ".join(errors))
    if standing is not None:
        validate_standing(standing, doc)
    payloads = [("--out", path, dumps(doc))]
    if standing_out_path is not None:
        sdoc = _build_standing_manifest(standing, doc)
        payloads.append(("--standing-out", standing_out_path, dumps(sdoc)))
    if machines_out_path is not None:
        mdoc = _build_machines_manifest(standing, doc)
        validate_machines_manifest(mdoc, declarations=doc)
        payloads.append(("--machines-out", machines_out_path, dumps(mdoc)))
    _write_files_atomically(payloads)
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cells declarations",
        description=f"Write the declarations manifest ({FORMAT}) of the registered pieces.",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--standing",
        type=Path,
        default=None,
        help=f"standing record JSON ({STANDING_FORMAT}); defaults to {STANDING_FILE} when present",
    )
    parser.add_argument(
        "--standing-out",
        type=Path,
        default=None,
        help=f"optional path to write the companion standing manifest ({STANDING_MANIFEST_FORMAT})",
    )
    parser.add_argument(
        "--machines-out",
        type=Path,
        default=None,
        help=f"optional path to write the companion machines manifest ({MACHINES_MANIFEST_FORMAT})",
    )
    args = parser.parse_args(argv)
    try:
        doc = write(
            args.out,
            standing_file=args.standing,
            standing_out=args.standing_out,
            machines_out=args.machines_out,
        )
    except (OSError, ValueError) as exc:
        print(f"cells declarations: {exc}", file=sys.stderr)
        return 2
    summary = dict(
        out=str(args.out),
        kind=FORMAT,
        pieces=len(doc["pieces"]),
        models=len(doc["models"]),
        revision=doc["revision"],
        dirty=doc["dirty"],
    )
    if args.standing_out is not None:
        summary["standing_out"] = str(args.standing_out)
        summary["standing_format"] = STANDING_MANIFEST_FORMAT
    if args.machines_out is not None:
        summary["machines_out"] = str(args.machines_out)
        summary["machines_format"] = MACHINES_MANIFEST_FORMAT
        summary["machines"] = len(machine_registry.active().machines())
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
