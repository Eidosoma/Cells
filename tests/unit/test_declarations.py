"""The declarations manifest (D185; FR-12; seam F): every registered law, kind and operator, and
every active model, written from the registries and the static model table in the versioned
format cells.declarations@3 (docs/library/DECLARATIONS_FORMAT.md).

Each claim with a planted error it must catch (D187):
- every registered piece has its entry and every entry is registered, a family's own operators
  among them (planted: a law, a kind, a composite operator and a family operator registered after
  a manifest was written, which the coverage check must name and the counts must include; and the
  reverse, entries whose pieces are no longer registered);
- the format round-trips through the command line, the same registries give the same bytes, and
  the reader refuses a malformed manifest (planted: each of nine breaks, @2's kind and its `legacy`
  key among them);
- its IDs join a real definition byte for byte: every ID it names is a declared spelling of the
  manifest (a piece's, a host's, a model's or a model row's), except the solvers and the closure
  law, which no registry declares; each piece names its file and declaration line, each read its
  mode, each field its unit as the run view resolves it (planted: a definition naming a law in its
  namespaced spelling, and a line read from a module with two declarations of one ID);
- an operator's reads are every Read of each field, one per stage (door S's reads_of; M2's
  hand-off), today's one each; a cycle law's changes are its general form's rows where the form
  gives them (planted: a field read at two stages, and a form whose rows the manifest must list).
"""

import ast
import copy
import dataclasses
import json
from pathlib import Path
from typing import NamedTuple

import pytest

import cells
from cells.__main__ import main
from cells.definitions import pump_composite_spec as composite_spec
from cells.operators import OPERATORS, contract
from cells.registry import declarations, ids, kind_registry
from cells.registry import laws as law_registry
from cells.registry import operators as operator_registry
from validation import id_table

PLANTED_LAW = law_registry.RouteLaw(
    "tests.route.planted_route@1",
    ("membrane",),
    "a planted route",
    host="cells.kind.passive_routes@1",
)
PLANTED_KIND = kind_registry.Kind(kind_id="tests.kind.planted_kind@1", model_key="planted_block")


class PlantedOperator(contract.Operator):
    LAW_ID = "tests.operator.planted_operator@1"
    EVENT = True


class PlantedLineageOperator(operator_registry.FamilyOperator):
    """A family's own operator (not the composite's), under an interface a family declares."""

    interface = "cells.lineage_operator@1"


PLANTED_FAMILY_OPERATOR = PlantedLineageOperator(
    "tests.operator.planted_lineage_operator@1", host="cells.model.assembly_lineages@1"
)


def planted_scopes():
    """The built-in registries plus one planted piece of each section, as three nested scopes."""
    kinds = kind_registry.KindRegistry()
    for kind in (*kind_registry.active().model_keys().values(), PLANTED_KIND):
        kinds.register(kind)
    return (
        law_registry.scope(law_registry.BUILTIN.extended(PLANTED_LAW)),
        kind_registry.scope(kinds),
        operator_registry.scope(
            operator_registry.BUILTIN.extended(PlantedOperator, PLANTED_FAMILY_OPERATOR)
        ),
    )


PLANTED_PIECES = ("law", "kind", "operator")
PLANTED = {
    ("law", "tests.route.planted_route@1"),
    ("kind", "tests.kind.planted_kind@1"),
    ("operator", "tests.operator.planted_operator@1"),
    ("operator", "tests.operator.planted_lineage_operator@1"),
}


def counts(doc):
    """{piece: its entries' count} of a manifest, and of the active registries: an operator count
    is the composite's operators and the families' together."""
    listed = {piece: sum(e["piece"] == piece for e in doc["pieces"]) for piece in PLANTED_PIECES}
    operators = operator_registry.active()
    registered = {
        "law": len(law_registry.active()._laws),
        "kind": len(kind_registry.active().model_keys()),
        "operator": len(operators.operators()) + len(operators.family_operators()),
    }
    return listed, registered


def test_every_registered_piece_has_its_entry_and_every_entry_is_registered():
    doc = declarations.manifest()
    assert declarations.format_errors(doc) == [] and declarations.coverage_errors(doc) == []
    listed, registered = counts(doc)
    assert listed == registered
    # A piece lists active models alone: none where its host is no active model's (the pool's).
    active = {m["id"] for m in doc["models"]}
    assert all(set(e["models"]) <= active for e in doc["pieces"])
    (readout,) = (e for e in doc["pieces"] if e["interface"] == "cells.assembly_observable@1")
    assert readout["models"] == [] and readout["family"] == readout["host"] not in active
    laws_scope, kinds_scope, operators_scope = planted_scopes()
    with laws_scope, kinds_scope, operators_scope:
        missing = declarations.coverage_errors(doc)  # The earlier manifest misses each one.
        assert missing == [f"registered {p} {i} has no entry" for p, i in sorted(PLANTED)]
        planted = declarations.manifest()
        assert declarations.coverage_errors(planted) == []
        listed, registered = counts(planted)
        assert listed == registered and registered["operator"] == len(OPERATORS) + len(
            operator_registry.active().family_operators()
        )
        entry = next(e for e in planted["pieces"] if e["id"] == "tests.route.planted_route@1")
        assert entry["module"] == __name__ and entry["family"] == declarations.INNER
        family = next(
            e for e in planted["pieces"] if e["id"] == PLANTED_FAMILY_OPERATOR.operator_id
        )
        assert family["interface"] == "cells.lineage_operator@1"
        assert family["host"] == family["family"] == "cells.model.assembly_lineages@1"
    stale = declarations.coverage_errors(planted)  # Unregistered again: entries without pieces.
    assert stale == [f"listed {p} {i} is not registered" for p, i in sorted(PLANTED)]


def test_the_format_round_trips_and_the_reader_refuses_a_malformed_manifest(tmp_path, capsys):
    out = tmp_path / "declarations.json"
    assert main(["declarations", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == declarations.FORMAT
    written = out.read_bytes()
    doc = declarations.read(out)
    assert declarations.dumps(doc).encode() == written  # Read back, written again: the same bytes.
    assert declarations.dumps(declarations.manifest()).encode() == written  # No time stamp.
    with pytest.raises(FileExistsError):
        declarations.write(out)
    entry = doc["pieces"][0]
    kind = next(e for e in doc["pieces"] if e["piece"] == "kind")
    operator = next(e for e in doc["pieces"] if e["reads"] and e["piece"] == "operator")
    breaks = {
        "its kind is": dict(doc, kind="cells.declarations@2"),  # The format before @3,
        "its top-level keys are": dict(doc, legacy=[]),  # and the key it had besides.
        "a piece has exactly the keys": dict(
            doc, pieces=[{k: v for k, v in entry.items() if k != "status"}]
        ),
        "listed once": dict(doc, pieces=[entry, entry]),
        "copied from a record": dict(doc, pieces=[dict(entry, status="judged")]),
        "not extracted, so null": dict(doc, pieces=[dict(kind, ledgers=["material"])]),
        "each read has exactly the keys": dict(
            doc, pieces=[dict(operator, reads=[{"name": operator["reads"][0]["name"]}])]
        ),
        "a model has exactly the keys": dict(
            doc, models=[{k: v for k, v in doc["models"][0].items() if k != "next_code"}]
        ),
        "its doc is its page's path": dict(doc, pieces=[dict(entry, doc="docs/elsewhere.md")]),
    }
    for reason, broken in breaks.items():
        path = tmp_path / f"broken-{len(reason)}.json"
        path.write_text(declarations.dumps(broken))
        with pytest.raises(ValueError, match=reason):
            declarations.read(path)


# A real definition in the repository: the frozen water composition of the KCC predictions.
DEFINITION = (
    Path(__file__).resolve().parents[2] / "validation/tissue/pump_water_kcc_predictions.json"
)
# Its IDs that no registry declares: the field solve's closure law and the two solvers.
UNDECLARED = {"/model/closure/law", "/execution/solver", "/execution/field_solver"}


def _ids(value, path=""):
    """(path, ID) of every string in a definition that is an ID (name@major)."""
    if isinstance(value, dict):
        return [found for key, item in value.items() for found in _ids(item, f"{path}/{key}")]
    if isinstance(value, list):
        return [found for item in value for found in _ids(item, f"{path}[*]")]
    if ids.piece(value):
        return [(path, value)]
    return []


def joins(doc, definition):
    """{(path, ID): what it joins} for every ID of `definition`, by its declared spelling, byte
    for byte; None where it joins nothing."""
    spellings = {}
    for e in doc["pieces"]:
        spellings.setdefault(e["declared_id"], f"{e['piece']} {e['id']}")
        if e["declared_host"]:
            spellings.setdefault(e["declared_host"], f"host {e['host']}")
    for m in doc["models"]:
        spellings.setdefault(m["declared_id"], f"model {m['id']}")
        for row in m["rows"]:
            spellings.setdefault(row["declared_id"], f"{row['role']} {row['id']} of {m['id']}")
    return {(path, i): spellings.get(i) for path, i in sorted(set(_ids(definition)))}


def test_an_id_s_three_parts_are_its_identity_and_its_page():
    """D345: a piece's namespace, name and version are its ID's parts, the name its last one, with
    one spelling; its page is named by what follows the namespace. Planted: a bare ID and an ID of
    two parts, which are refused."""
    for entry in declarations.manifest()["pieces"]:
        parts = ids.parts(entry["id"])
        stated = (entry["namespace"], entry["name"], entry["version"])
        assert stated == (parts.namespace, parts.name, parts.major), entry["id"]
        assert entry["declared_id"] == entry["id"] and entry["declared_host"] == entry["host"]
        page = f"docs/library/{parts.namespace}/{declarations.SECTIONS[entry['piece']]}/"
        page += f"{parts.family}.{parts.name}@{parts.major}.md"
        assert declarations.page_path(entry["piece"], entry["id"]) == page
    for planted in ("planted_law@1", "cells.planted_law@1"):
        with pytest.raises(ValueError, match="is not namespace.family.name@major"):
            declarations.page_path("law", planted)


def test_it_joins_a_real_definition_and_states_lines_reads_and_units(tmp_path, monkeypatch):
    doc = declarations.manifest()
    definition = id_table.load(DEFINITION)["definition"]
    found = joins(doc, definition)
    assert {path for (path, _), joined in found.items() if joined is None} == UNDECLARED
    assert (
        found[("/model/id", "cells.model.resolved_pump_water@1")]
        == "model cells.model.resolved_pump_water@1"
    )
    law = found[("/model/water/law", "cells.operator.ideal_osmosis_linear_compliance_water@1")]
    assert law == "operator cells.operator.ideal_osmosis_linear_compliance_water@1"
    # The host, as definitions write it: the composite's inner model, which frozen_definition gives
    # this definition, is the declared host of the inner model's laws.
    inner = composite_spec.frozen_definition(definition)["model"]["inner_model"]
    pieces = {e["id"]: e for e in doc["pieces"]}
    kv1p5 = pieces["cells.channel.kv1p5_mh@1"]
    assert kv1p5["declared_host"] == inner and kv1p5["host"] == declarations.qualified(inner)
    # Its file and its declaration's first line, and its kernels' lines.
    path = Path(cells.__file__).resolve().parents[1].parent / kv1p5["module_path"]
    assert kv1p5["module_path"] == "src/" + kv1p5["module"].replace(".", "/") + ".py"
    lines = path.read_text().splitlines()
    snippet = "\n".join(lines[kv1p5["line"] - 1 : kv1p5["line"] + 2])
    # The law's own module (CORE_SEAMS §8.2): its declaration names the module's LAW_ID.
    assert kv1p5["module"] == "cells.laws.channels.kv1p5_mh"
    assert "LAW = ChannelLaw(" in snippet and "LAW_ID" in snippet
    for record in kv1p5["kernels"].values():
        name = record["function"].rsplit(".", 1)[1]
        kernel_file = Path(cells.__file__).resolve().parents[1].parent / record["module_path"]
        assert f"def {name}(" in kernel_file.read_text().splitlines()[record["line"] - 1]
    water = pieces["cells.operator.ideal_osmosis_linear_compliance_water@1"]
    assert water["reads"] == [
        dict(name="membrane_area", mode="current", stage="split", scoped=False)
    ]  # Dynamic patch area read at split (FR-65/FR-73 Phase A2, lifting R14).
    assert water["units"]["membrane_area"] == "m2" and water["units"]["water_flow_pL_s"] == "pL/s"
    assert water["units"]["water"] is None  # Not stated: no declaration and no suffix.
    assert {(p["interface"], p["key"]) for p in doc["not_extracted"]} >= {
        ("cells.kind@1", "ledgers"),
        ("cells.operator@1", "test"),
    }
    assert all(e["doc"] is None for e in doc["pieces"])  # Until the pages are complete.
    # Planted: a definition naming its channels' laws in another family joins nothing byte for byte.
    renamed = copy.deepcopy(definition)
    for channel in renamed["model"]["channels"]:
        parts = ids.parts(channel["kinetic_law"])
        channel["kinetic_law"] = f"{parts.namespace}.cycle.{parts.name}@{parts.major}"
    joined = [j for (p, _), j in joins(doc, renamed).items() if p.endswith("/kinetic_law")]
    assert joined and not any(joined)
    # Planted: a module with two declarations of one ID, whose line the read refuses to guess.
    source = (
        "from cells.registry.laws import RouteLaw\n"
        "A = RouteLaw('tests.route.twice@1', ('membrane',), 'a', "
        "host='cells.kind.passive_routes@1')\n"
        "B = RouteLaw('tests.route.twice@1', ('membrane',), 'b', "
        "host='cells.kind.passive_routes@1')\n"
    )
    planted = (ast.parse(source), {"RouteLaw": law_registry.RouteLaw})
    monkeypatch.setattr(declarations, "_syntax", lambda module: planted)
    with pytest.raises(ValueError, match="2 declarations of tests.route.twice@1 found"):
        declarations.declaration_line(
            "cells.planted", law_registry.RouteLaw, "tests.route.twice@1", "law_id"
        )


def test_reads_are_one_per_stage_and_a_cycle_form_gives_its_change_rows(monkeypatch):
    water = "cells.operator.ideal_osmosis_linear_compliance_water@1"
    before = {e["id"]: e for e in declarations.manifest()["pieces"]}[water]["reads"]
    assert before == [dict(name="membrane_area", mode="current", stage="split", scoped=False)]
    # Planted: the field read at two stages, which the manifest must list as two reads.
    cls = type(operator_registry.active().lookup(water))
    two = (contract.Read("fixed", "split"), contract.Read("current", "inner"))
    monkeypatch.setattr(cls, "SCOPED_READS", {"membrane_area": two})
    after = {e["id"]: e for e in declarations.manifest()["pieces"]}[water]["reads"]
    assert after == [
        dict(name="membrane_area", mode="fixed", stage="split", scoped=False),
        dict(name="membrane_area", mode="current", stage="inner", scoped=False),
    ]
    monkeypatch.undo()

    class Form(NamedTuple):  # A general form is a NamedTuple, as seam A's CycleForm is.
        form: str = "planted"

        def errors(self):
            return []

        def changes(self):
            return ({"role": "role", "per_cycle": -2, "mode": "coupled"},)

    def kernel(*args, **kwargs):
        raise AssertionError("never called")

    plain = law_registry.CycleLaw(
        "tests.cycle.planted_formed_cycle@1",
        (("role", -1),),
        (),
        kernel,
        kernel,
        host="cells.kind.transporter@1",
    )
    formed = dataclasses.replace(plain, law_id="tests.cycle.planted_formed_cycle@2", cycle=Form())
    with law_registry.scope(law_registry.BUILTIN.extended(plain, formed)):
        pieces = {e["id"]: e for e in declarations.manifest()["pieces"]}
    assert pieces["tests.cycle.planted_formed_cycle@1"]["changes"] == [
        dict(role="role", per_cycle=-1)
    ]
    assert pieces["tests.cycle.planted_formed_cycle@2"]["changes"] == [
        dict(role="role", per_cycle=-2, mode="coupled")
    ]
    assert pieces["tests.cycle.planted_formed_cycle@2"]["fields"]["cycle"] == {"form": "planted"}


def test_operator_representation_is_registered_and_listed_in_manifest():
    """D175 / D301 / D454 B3 item 2: cells.operator_representation@1 registers its built-in law,
    exposes its D175 fields and lowering kernel in the manifest, and refuses broken declarations."""
    from cells.laws.representations import site_uptake_saturable_sink as site_sink
    from cells.registry import representations

    law = representations.lookup(site_sink.LAW_ID)
    assert law is site_sink.LAW and type(law).LEVEL_OF_DETAIL is True
    assert law.errors() == []
    assert law in representations.registered()
    doc = declarations.manifest()
    assert declarations.format_errors(doc) == [] and declarations.coverage_errors(doc) == []
    pieces = {e["id"]: e for e in doc["pieces"]}
    entry = pieces[site_sink.LAW_ID]
    assert entry["interface"] == representations.OPERATOR_REPRESENTATION
    assert entry["host"] == representations.COMPOSITE_MODEL_ID
    assert entry["models"] == [representations.COMPOSITE_MODEL_ID]
    assert entry["module"] == "cells.laws.representations.site_uptake_saturable_sink"
    assert entry["module_path"] == "src/cells/laws/representations/site_uptake_saturable_sink.py"
    assert entry["line"] > 0
    assert "lower" in entry["kernels"]
    for key in representations.LOD_FIELDS:
        assert entry["fields"][key] is not None
    composite_model = next(
        m for m in doc["models"] if m["id"] == representations.COMPOSITE_MODEL_ID
    )
    assert any(
        r["piece"] == "law" and r["id"] == site_sink.LAW_ID for r in composite_model["rows"]
    )
    # Planted errors: missing D175 field, wrong host, and non-callable lower hook are refused.
    for broken, match in (
        (dataclasses.replace(law, represents=None), "declares `represents`"),
        (
            dataclasses.replace(law, host="cells.model.resolved_pump_tissue@3"),
            f"is hosted by {representations.COMPOSITE_MODEL_ID}",
        ),
        (dataclasses.replace(law, lower=None), "lower hook is callable"),
    ):
        assert any(match in e for e in broken.errors()), (match, broken.errors())


def test_operator_manifest_variants_surface_union_without_altering_runtime():
    """Static subclass variants (MANIFEST_VARIANTS) merge into cells.declarations@3 while keeping
    runtime operator declarations minimal (D148), and planted invalid/conflicting variants fail."""
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import species_reactions as sr

    doc = declarations.manifest()
    assert declarations.format_errors(doc) == [] and declarations.coverage_errors(doc) == []
    entry = next(e for e in doc["pieces"] if e["id"] == cfe.LAW_ID)
    # Phase 2a, 2b, and 2c fields, views, writes, signs, units, and record kinds appear in manifest.
    expected_variant_fields = {
        "field_stage_volume_scale": ("1", "level"),
        "field_volume_gauge_energy_pJ": ("pJ", "cumulative"),
        "field_last_interval_slot_debit_fmol": ("fmol", "level"),
        "field_counter_ion_restage_delta_fmol": ("fmol", "cumulative"),
        "field_max_lj_potential_V": ("V", "level"),
        "field_last_interval_plane_transfer_x_fmol": ("fmol", "level"),
        "field_last_interval_plane_transfer_y_fmol": ("fmol", "level"),
        "field_last_interval_plane_transfer_z_fmol": ("fmol", "level"),
        "field_last_interval_face_transfer_x_fmol": ("fmol", "level"),
        "field_last_interval_face_transfer_y_fmol": ("fmol", "level"),
        "field_last_interval_face_transfer_z_fmol": ("fmol", "level"),
        "field_reservoir_amount_fmol": ("fmol", "amount"),
        "field_reservoir_amount_increment_fmol": ("fmol", "amount"),
        "field_amount_increment_fmol": ("fmol", "amount"),
        "field_stage_in_increment_fmol": ("fmol", "level"),
    }
    for field, (unit, kind) in expected_variant_fields.items():
        assert field in entry["owns"], field
        assert entry["units"][field] == unit, field
        assert entry["fields"]["record_kinds"][field] == kind, field
    assert entry["provides"] == ["extracellular_volume"]
    assert entry["writes"]["extracellular_amount_increment"] == [
        "field_restage_delta_fmol",
        "field_counter_ion_restage_delta_fmol",
    ]
    assert {
        "field_last_interval_slot_debit_fmol",
        "field_last_interval_plane_transfer_x_fmol",
        "field_last_interval_plane_transfer_y_fmol",
        "field_last_interval_plane_transfer_z_fmol",
    } <= set(entry["signs"])
    # Runtime operator classes remain minimal (D148 static-absence untouched).
    base_op = OPERATORS[cfe.LAW_ID]
    assert set(base_op.STATE_AXES) == set(cfe.STATE_AXES)
    assert base_op.VIEW_FIELDS == ()
    assert base_op.ENTITY_WRITES == {
        "extracellular_amount_increment": ("field_restage_delta_fmol",)
    }
    assert set(cfe.OVERLAP_OPERATOR.STATE_AXES) == set(cfe.OVERLAP_STATE_AXES)
    assert set(cfe.BUFFERED_OPERATOR.STATE_AXES) == set(cfe.BUFFERED_STATE_AXES)

    # FR-89 ExtendedLocalSpeciesReactions variant merges cleanly without mutating runtime classes.
    sr_entry = next(e for e in doc["pieces"] if e["id"] == sr.LAW_ID)
    assert set(sr_entry["owns"]) == set(sr.EXTENDED_STATE_AXES)
    assert sr_entry["owns"]["reaction_route_heat_pJ"] == ["reaction_route"]
    assert sr_entry["provides"] == list(sr.EXTENDED_READOUT_COLUMNS)
    for field in (*sr.EXTENDED_STATE_AXES, *sr.EXTENDED_READOUT_COLUMNS):
        assert sr_entry["units"][field] is not None, field
    for field, unit in sr.ExtendedLocalSpeciesReactions.UNITS.items():
        assert sr_entry["units"][field] == unit, field
    assert sr_entry["fields"]["record_kinds"] == dict(sr.ExtendedLocalSpeciesReactions.RECORD_KINDS)
    assert sr_entry["energy"]["heat"] == list(sr.LocalSpeciesReactions.HEAT_FIELDS)
    assert "reaction_route_heat_pJ" not in sr_entry["energy"]["heat"]
    assert sr_entry["signs"] == json.loads(json.dumps(sr.LocalSpeciesReactions.ORIENTATION))
    sr_base = OPERATORS[sr.LAW_ID]
    assert set(sr_base.STATE_AXES) == set(sr.STATE_AXES)
    assert "reaction_route_heat_pJ" not in sr_base.STATE_AXES
    assert sr_base.READOUT_COLUMNS == sr.READOUT_COLUMNS
    assert "reaction_dissipation_rate_pJ_per_s" not in sr_base.READOUT_COLUMNS
    assert dict(sr_base.RECORD_KINDS) == dict(sr.LocalSpeciesReactions.RECORD_KINDS)
    assert "reaction_route_heat_pJ" not in sr_base.RECORD_KINDS
    assert set(sr.EXTENDED_OPERATOR.STATE_AXES) == set(sr.EXTENDED_STATE_AXES)
    assert sr.EXTENDED_OPERATOR.READOUT_COLUMNS == sr.EXTENDED_READOUT_COLUMNS
    assert dict(sr.EXTENDED_OPERATOR.RECORD_KINDS) == dict(
        sr.ExtendedLocalSpeciesReactions.RECORD_KINDS
    )
    assert dict(sr.EXTENDED_OPERATOR.UNITS) == dict(sr.ExtendedLocalSpeciesReactions.UNITS)

    # Planted: valid variant merges owns/provides/controls/writes/units/signs/record_kinds,
    # while non-subclass and conflicting variants are refused.
    class BasePlanted(contract.Operator):
        LAW_ID = "tests.operator.planted_variant_base@1"
        EVENT = True
        STATE_AXES = {"base_amount_fmol": ["cell_slot"]}
        ENTITY_WRITES = {"amount_increment": ("base_amount_fmol",)}
        RECORD_KINDS = {"base_amount_fmol": "cumulative"}

    class ExtendedPlanted(BasePlanted):
        STATE_AXES = {**BasePlanted.STATE_AXES, "extra_level": ["cell_slot"]}
        VIEW_FIELDS = ("extracellular_volume",)
        READOUT_COLUMNS = ("extra_rate_pJ_per_s",)
        OBSERVATION_AXES = {"extra_rate_pJ_per_s": ("cell_slot",)}
        CONTROL_FIELDS = ("extra_scale",)
        ENTITY_WRITES = {"amount_increment": ("base_amount_fmol", "extra_level")}
        UNITS = {"extra_level": "1", "extra_rate_pJ_per_s": "pJ/s"}
        RECORD_KINDS = {
            **BasePlanted.RECORD_KINDS,
            "extra_level": "level",
            "extra_rate_pJ_per_s": "rate",
        }

    BasePlanted.MANIFEST_VARIANTS = (ExtendedPlanted,)
    with operator_registry.scope(operator_registry.BUILTIN.extended(BasePlanted)):
        planted = next(
            e for e in declarations.manifest()["pieces"] if e["id"] == BasePlanted.LAW_ID
        )
    assert set(planted["owns"]) == {"base_amount_fmol", "extra_level"}
    assert planted["provides"] == ["extracellular_volume", "extra_rate_pJ_per_s"]
    assert planted["controls"] == ["extra_scale"]
    assert planted["writes"]["amount_increment"] == ["base_amount_fmol", "extra_level"]
    assert planted["units"]["extra_level"] == "1"
    assert planted["units"]["extra_rate_pJ_per_s"] == "pJ/s"
    assert planted["fields"]["record_kinds"]["extra_rate_pJ_per_s"] == "rate"
    assert "extra_level" not in BasePlanted.STATE_AXES

    class WrongLawPlanted(BasePlanted):
        LAW_ID = "tests.operator.other@1"

    BasePlanted.MANIFEST_VARIANTS = (WrongLawPlanted,)
    with operator_registry.scope(operator_registry.BUILTIN.extended(BasePlanted)):
        with pytest.raises(ValueError, match="must subclass .*BasePlanted with the same LAW_ID"):
            declarations.manifest()

    class ConflictingPlanted(BasePlanted):
        STATE_AXES = {"base_amount_fmol": ["extracellular_slot"]}

    BasePlanted.MANIFEST_VARIANTS = (ConflictingPlanted,)
    with operator_registry.scope(operator_registry.BUILTIN.extended(BasePlanted)):
        with pytest.raises(ValueError, match="redefines STATE_AXES"):
            declarations.manifest()
