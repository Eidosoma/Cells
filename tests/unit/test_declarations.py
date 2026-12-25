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


@pytest.fixture(scope="module")
def _live_doc():
    """One live declarations manifest shared across read-only contract checks (avoids repeated
    `git status` subprocess spawns inside a single test run)."""
    return declarations.manifest()


def test_the_format_round_trips_and_the_reader_refuses_a_malformed_manifest(tmp_path, capsys):
    out = tmp_path / "declarations.json"
    stand_out = tmp_path / "standing_manifest.json"
    assert main(["declarations", "--out", str(out), "--standing-out", str(stand_out)]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["kind"] == declarations.FORMAT
    assert cli_out["standing_format"] == declarations.STANDING_MANIFEST_FORMAT
    written = out.read_bytes()
    doc = declarations.read(out)
    assert declarations.dumps(doc).encode() == written  # Read back, written again: the same bytes.
    assert declarations.dumps(declarations.manifest()).encode() == written  # No time stamp.
    assert stand_out.read_text(encoding="utf-8") == declarations.dumps(
        declarations.standing_manifest(doc=doc)
    )
    with pytest.raises(FileExistsError):
        declarations.write(out)
    decl_collision = tmp_path / "declarations_collision.json"
    with pytest.raises(FileExistsError):
        declarations.write(decl_collision, standing_out=stand_out)
    assert not decl_collision.exists()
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
        "copied from a record": dict(
            doc, pieces=[dict(entry, status="judged", status_source=None)]
        ),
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


def test_an_id_s_three_parts_are_its_identity_and_its_page(_live_doc):
    """D345: a piece's namespace, name and version are its ID's parts, the name its last one, with
    one spelling; its page is named by what follows the namespace. Planted: a bare ID and an ID of
    two parts, which are refused."""
    for entry in _live_doc["pieces"]:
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


def test_it_joins_a_real_definition_and_states_lines_reads_and_units(
    tmp_path, monkeypatch, _live_doc
):
    doc = _live_doc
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


def test_operator_representation_is_registered_and_listed_in_manifest(_live_doc):
    """D175 / D301 / D454 B3 item 2: cells.operator_representation@1 registers its built-in law,
    exposes its D175 fields and lowering kernel in the manifest, and refuses broken declarations."""
    from cells.laws.representations import site_uptake_saturable_sink as site_sink
    from cells.registry import representations

    law = representations.lookup(site_sink.LAW_ID)
    assert law is site_sink.LAW and type(law).LEVEL_OF_DETAIL is True
    assert law.errors() == []
    assert law in representations.registered()
    doc = _live_doc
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
        "field_restage_delta_comp_fmol": ("fmol", "cumulative"),
        "field_counter_ion_restage_delta_fmol": ("fmol", "cumulative"),
        "field_counter_ion_restage_delta_comp_fmol": ("fmol", "cumulative"),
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
        "field_restage_delta_comp_fmol",
        "field_counter_ion_restage_delta_fmol",
        "field_counter_ion_restage_delta_comp_fmol",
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
        "extracellular_amount_increment": (
            "field_restage_delta_fmol",
            "field_restage_delta_comp_fmol",
        )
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


def test_standing_record_contract_and_roundtrip(tmp_path, monkeypatch, _live_doc):
    """O1 single standing record (`docs/library/standing.json`, `cells.standing@1`): one O(N)
    pure-host contract test (O(1) test IDs as entries grow) checking schema, live IDs, partition
    coverage, resolvable file/anchor citations, companion standing manifest parity, in-memory
    negative failure cases, toggle round-trip across manifest/standing/pages/index, and graceful
    degradation when `standing.json` is absent."""
    from cells.ensemble import cli as ensemble_cli
    from scripts import library_pages as library

    doc = _live_doc
    standing = declarations.load_standing()
    assert standing is not None and standing["format"] == declarations.STANDING_FORMAT
    assert declarations.format_errors(doc) == [] and declarations.coverage_errors(doc) == []
    declarations.validate_standing(standing, doc)

    pieces_by_id = {e["id"]: e for e in doc["pieces"]}
    models_by_id = {m["id"]: m for m in doc["models"]}
    stated_ids = set(standing["pieces"])
    legacy_ids = set(standing["legacy_unstated_pieces"])
    assert stated_ids & legacy_ids == set()
    assert stated_ids | legacy_ids == set(pieces_by_id)
    assert set(standing["models"]) <= set(models_by_id)
    for pid, entry in standing["pieces"].items():
        assert pieces_by_id[pid]["status"] == entry["status"]
        assert pieces_by_id[pid]["status_source"] == entry["status_source"]
    for pid in legacy_ids:
        assert pieces_by_id[pid]["status"] is None and pieces_by_id[pid]["status_source"] is None

    # Companion standing manifest shares pinned revision/dirty/origin and carries scope + models.
    sdoc = declarations.standing_manifest(doc=doc)
    assert sdoc["format"] == declarations.STANDING_MANIFEST_FORMAT
    assert sdoc["revision"] == doc["revision"] and sdoc["dirty"] == doc["dirty"]
    assert sdoc["origin"] == doc["origin"]
    assert sdoc["pieces"] == standing["pieces"] and sdoc["models"] == standing["models"]

    # Negative failure cases (all strictly in-memory; must raise ValueError).
    valid_source = (
        "docs/DECISIONS.md#d509-fr-65fr-73-phase-b1-cellsoperatormoving_slot_division1-"
        "91414880c-and-continuumreplaylean-order-review-fixes-434ed804d-landed"
    )
    neg_cases = []

    bad_unknown_piece = copy.deepcopy(standing)
    bad_unknown_piece["pieces"]["cells.operator.no_such_piece@1"] = {
        "status": "landed",
        "status_source": valid_source,
        "scope": "Unknown piece ID.",
    }
    neg_cases.append(("unknown piece ID", bad_unknown_piece))

    bad_unknown_model = copy.deepcopy(standing)
    bad_unknown_model["models"]["cells.model.no_such_model@1"] = {
        "status": "qualified",
        "status_source": valid_source,
        "scope": "Unknown model ID.",
    }
    neg_cases.append(("unknown model ID", bad_unknown_model))

    bad_missing_file = copy.deepcopy(standing)
    bad_missing_file["pieces"]["cells.operator.moving_slot_division@1"]["status_source"] = (
        "docs/NO_SUCH_RECORD.md"
    )
    neg_cases.append(("status_source file not found", bad_missing_file))

    bad_anchor = copy.deepcopy(standing)
    bad_anchor["pieces"]["cells.operator.moving_slot_division@1"]["status_source"] = (
        "docs/DECISIONS.md#no-such-heading-anchor"
    )
    neg_cases.append(("status_source anchor not found", bad_anchor))

    bad_empty_scope = copy.deepcopy(standing)
    bad_empty_scope["pieces"]["cells.operator.moving_slot_division@1"]["scope"] = "   "
    neg_cases.append(("scope must be a non-empty", bad_empty_scope))

    bad_multiline_scope = copy.deepcopy(standing)
    bad_multiline_scope["pieces"]["cells.operator.moving_slot_division@1"]["scope"] = (
        "Line one\nLine two."
    )
    neg_cases.append(("scope must be a non-empty single-line", bad_multiline_scope))

    bad_status = copy.deepcopy(standing)
    bad_status["pieces"]["cells.operator.moving_slot_division@1"]["status"] = "certified"
    neg_cases.append(("not in status_vocabulary", bad_status))

    bad_overlap = copy.deepcopy(standing)
    bad_overlap["legacy_unstated_pieces"] = sorted(
        [*bad_overlap["legacy_unstated_pieces"], "cells.operator.moving_slot_division@1"]
    )
    neg_cases.append(("both pieces and legacy_unstated_pieces", bad_overlap))

    bad_unrecorded = copy.deepcopy(standing)
    dropped_id = bad_unrecorded["legacy_unstated_pieces"].pop(0)
    neg_cases.append((f"unrecorded piece ID {dropped_id}", bad_unrecorded))

    bad_subrecord = copy.deepcopy(standing)
    bad_subrecord["pieces"]["cells.operator.moving_slot_division@1"]["records"][0][
        "status_source"
    ] = "docs/DECISIONS.md#missing-subrecord-anchor"
    neg_cases.append(("status_source anchor not found", bad_subrecord))

    for match, broken in neg_cases:
        with pytest.raises(ValueError, match=match):
            declarations.validate_standing(broken, doc)

    # Newly registered piece absent from `standing.json` must fail validation immediately.
    planted_doc = dict(doc, pieces=[*doc["pieces"], {"piece": "law", "id": PLANTED_LAW.law_id}])
    with pytest.raises(ValueError, match=f"unrecorded piece ID {PLANTED_LAW.law_id}"):
        declarations.validate_standing(standing, planted_doc)

    # Pin revision so repeated in-process manifest/write calls never re-spawn `git status`.
    pinned_rev = {"revision": doc["revision"], "dirty": doc["dirty"], "origin": doc["origin"]}
    monkeypatch.setattr(ensemble_cli, "source_revision", lambda: pinned_rev)

    div_id = "cells.operator.moving_slot_division@1"
    div_page = "docs/library/cells/operators/operator.moving_slot_division@1.md"
    model_id = "cells.model.resolved_pump_tissue@3"
    model_page = "docs/library/cells/models/model.resolved_pump_tissue@3.md"

    # Malformed standing files fail closed across manifest(), standing_manifest(), and write().
    for idx, payload in enumerate(
        (
            "null",
            "[]",
            declarations.dumps(dict(standing, format="cells.standing@99")),
            declarations.dumps(dict(standing, pieces={**standing["pieces"], div_id: "landed"})),
            declarations.dumps(
                dict(
                    standing,
                    pieces={
                        **standing["pieces"],
                        div_id: {"status": "landed", "status_source": "   ", "scope": "Blank src."},
                    },
                )
            ),
        )
    ):
        bad_file = tmp_path / f"bad_standing_{idx}.json"
        bad_file.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            declarations.manifest(standing_file=bad_file)
        with pytest.raises(ValueError):
            declarations.standing_manifest(standing_file=bad_file, doc=doc)
        bad_out = tmp_path / f"bad_out_{idx}.json"
        with pytest.raises(ValueError):
            declarations.write(bad_out, standing_file=bad_file)
        assert not bad_out.exists()

    # Refusing --out == --standing-out prevents silently overwriting cells.declarations@3.
    same_out = tmp_path / "same_out.json"
    with pytest.raises(ValueError, match="distinct files"):
        declarations.write(same_out, standing_out=same_out)
    assert not same_out.exists()

    # Library renderer refuses bare status, blank/whitespace scopes, and bad sub-records uniformly.
    for bad_standing, piece_kind, page, entry in (
        ({"pieces": {}, "models": {}}, "operator", div_page, pieces_by_id[div_id]),
        (
            {
                "pieces": {
                    div_id: {"status": "landed", "status_source": valid_source, "scope": "   "}
                },
                "models": {},
            },
            "operator",
            div_page,
            pieces_by_id[div_id],
        ),
        (
            {
                "pieces": {},
                "models": {
                    model_id: {"status": "qualified", "status_source": valid_source, "scope": ""}
                },
            },
            "model",
            model_page,
            models_by_id[model_id],
        ),
        (
            {
                "pieces": {
                    div_id: {
                        "status": "landed",
                        "status_source": valid_source,
                        "scope": "Valid parent scope.",
                        "records": [
                            {"status": "landed", "status_source": valid_source, "scope": " "}
                        ],
                    }
                },
                "models": {},
            },
            "operator",
            div_page,
            pieces_by_id[div_id],
        ),
    ):
        with pytest.raises(ValueError, match="never render a bare status badge"):
            library.Render(doc, standing=bad_standing).status(page, entry, piece=piece_kind)

    # Section 10.4 toggle round-trip in tmp_path.
    files = library.load()
    kv_id = "cells.channel.kv1p5_mh@1"
    kv_page = "docs/library/cells/laws/channel.kv1p5_mh@1.md"
    base_div_block = library.Render(doc, standing=sdoc).blocks(div_page, "operator", div_id)[
        "status"
    ]
    base_kv_block = library.Render(doc, standing=sdoc).blocks(kv_page, "law", kv_id)["status"]
    base_index = library.render_index(doc, files, standing=sdoc)

    toggle_file = tmp_path / "standing_toggle.json"
    toggled = copy.deepcopy(standing)
    toggled_scope = "Temporary fixture toggle: paused in O1 round-trip verification."
    toggled_source = (
        "docs/history/DECISIONS_D001_D400.md#d268-lanes-paused-again-for-fr-work-"
        "four-fr-choices-decided-with-the-advisor"
    )
    toggled["pieces"][div_id] = {
        "status": "paused",
        "status_source": toggled_source,
        "scope": toggled_scope,
    }
    toggled["legacy_unstated_pieces"].remove(kv_id)
    kv_scope = "Temporary fixture toggle: Kv1.5 parity channel marked development in O1 test."
    toggled["pieces"][kv_id] = {
        "status": "development",
        "status_source": toggled_source,
        "scope": kv_scope,
    }
    toggle_file.write_text(declarations.dumps(toggled), encoding="utf-8")

    mut_doc = declarations.manifest(standing_file=toggle_file)
    mut_sdoc = declarations.standing_manifest(standing_file=toggle_file, doc=mut_doc)
    mut_pieces = {e["id"]: e for e in mut_doc["pieces"]}
    assert mut_pieces[div_id]["status"] == "paused"
    assert mut_pieces[div_id]["status_source"] == toggled_source
    assert mut_pieces[kv_id]["status"] == "development"
    assert mut_sdoc["pieces"][div_id]["scope"] == toggled_scope
    assert mut_sdoc["pieces"][kv_id]["scope"] == kv_scope

    mut_render = library.Render(mut_doc, standing=mut_sdoc)
    mut_div_block = mut_render.blocks(div_page, "operator", div_id)["status"]
    mut_kv_block = mut_render.blocks(kv_page, "law", kv_id)["status"]
    mut_index = library.render_index(mut_doc, files, standing=mut_sdoc)
    for rendered in (mut_div_block, mut_index):
        assert "`paused`" in rendered and toggled_scope in rendered and "D268" in rendered
    for rendered in (mut_kv_block, mut_index):
        assert "`development`" in rendered and kv_scope in rendered and "D268" in rendered

    # Restore original standing and verify all four outputs revert byte-for-byte.
    toggle_file.write_text(declarations.dumps(standing), encoding="utf-8")
    rest_doc = declarations.manifest(standing_file=toggle_file)
    rest_sdoc = declarations.standing_manifest(standing_file=toggle_file, doc=rest_doc)
    rest_render = library.Render(rest_doc, standing=rest_sdoc)
    assert declarations.dumps(rest_doc) == declarations.dumps(doc)
    assert declarations.dumps(rest_sdoc) == declarations.dumps(sdoc)
    assert rest_render.blocks(div_page, "operator", div_id)["status"] == base_div_block
    assert rest_render.blocks(kv_page, "law", kv_id)["status"] == base_kv_block
    assert library.render_index(rest_doc, files, standing=rest_sdoc) == base_index

    # Graceful degradation when `docs/library/standing.json` is absent (minimal snapshot safety).
    monkeypatch.setattr(
        declarations, "standing_path", lambda repo_root=None: tmp_path / "missing_standing.json"
    )
    assert declarations.load_standing() is None
    absent_doc = declarations.manifest()
    assert declarations.format_errors(absent_doc) == []
    assert all(
        e["status"] is None and e["status_source"] is None for e in absent_doc["pieces"]
    )
    absent_sdoc = declarations.standing_manifest(doc=absent_doc)
    assert absent_sdoc["format"] == declarations.STANDING_MANIFEST_FORMAT
    assert absent_sdoc["pieces"] == {} and absent_sdoc["models"] == {}


def test_machines_manifest_contract_refusals_and_single_source_propagation(
    tmp_path, monkeypatch, capsys, _live_doc
):
    """O2 companion machines manifest (`cells.machines_manifest@1`): CLI round-trip, determinism,
    collision refusals, zero breakage to `cells.declarations@3` and `cells.standing_manifest@1`
    (plus read-only visualizer compatibility check), planted declaration/manifest/standing errors,
    and single-source scope mutation propagation across `machines_manifest`, machine page, and
    library index with clean restoration."""
    import importlib.util

    from cells.ensemble import cli as ensemble_cli
    from cells.machines import atp_synthase
    from cells.registry import machines as machine_registry
    from scripts import library_pages as library

    doc = _live_doc
    pinned_rev = {"revision": doc["revision"], "dirty": doc["dirty"], "origin": doc["origin"]}
    monkeypatch.setattr(ensemble_cli, "source_revision", lambda: pinned_rev)

    # 1. Exact schema invariance of existing cells.declarations@3 and cells.standing_manifest@1.
    assert set(doc) == set(declarations.TOP_KEYS)
    assert {e["piece"] for e in doc["pieces"]} <= {"law", "kind", "operator"}
    sdoc = declarations.standing_manifest(doc=doc)
    assert set(sdoc) == set(declarations.STANDING_MANIFEST_TOP_KEYS)
    assert "machines" not in sdoc

    # 2. CLI --machines-out round-trip, determinism, shared revision/dirty/origin, and collisions.
    out = tmp_path / "declarations.json"
    stand_out = tmp_path / "standing.json"
    mach_out = tmp_path / "machines.json"
    assert (
        main(
            [
                "declarations",
                "--out",
                str(out),
                "--standing-out",
                str(stand_out),
                "--machines-out",
                str(mach_out),
            ]
        )
        == 0
    )
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["machines_format"] == declarations.MACHINES_MANIFEST_FORMAT
    assert cli_summary["machines"] == len(machine_registry.active().machines())
    mdoc = declarations.read_machines(mach_out)
    assert declarations.machines_format_errors(mdoc) == []
    assert declarations.machines_coverage_errors(mdoc, doc) == []
    assert declarations.validate_machines_manifest(mdoc) is mdoc
    assert declarations.validate_machines_manifest(mdoc, declarations=doc) is mdoc
    assert declarations.read_machines(mach_out, declarations=doc) == mdoc
    expected_machine_ids = [m.machine_id for m in machine_registry.active().machines()]
    assert [m["id"] for m in mdoc["machines"]] == expected_machine_ids
    assert {
        "cells.machine.atp_synthase@1",
        "cells.machine.bacterial_flagellar_motor@1",
        "cells.machine.quinol_oxidase@1",
    } <= set(expected_machine_ids)
    assert mdoc["revision"] == doc["revision"] and mdoc["dirty"] == doc["dirty"]
    assert mdoc["origin"] == doc["origin"]
    assert mach_out.read_text(encoding="utf-8") == declarations.dumps(
        declarations.machines_manifest(doc=doc)
    )
    # Collision & existing-file refusals leave no partial writes.
    fresh = tmp_path / "fresh_decl.json"
    with pytest.raises(FileExistsError):
        declarations.write(fresh, machines_out=mach_out)
    assert not fresh.exists()
    with pytest.raises(ValueError, match="distinct files"):
        declarations.write(fresh, machines_out=fresh)
    with pytest.raises(ValueError, match="distinct files"):
        declarations.write(
            fresh, standing_out=tmp_path / "same.json", machines_out=tmp_path / "same.json"
        )
    assert not fresh.exists()

    # Atomic multi-file publication: missing parent directory for --machines-out leaves zero files
    # (no partial --out, --standing-out, or .tmp files), and retry after creating it succeeds.
    atomic_dir = tmp_path / "atomic_publish"
    atomic_dir.mkdir()
    atomic_out = atomic_dir / "declarations.json"
    atomic_stand = atomic_dir / "standing.json"
    missing_parent = atomic_dir / "missing_subdir"
    atomic_mach = missing_parent / "machines.json"
    rc_fail = main(
        [
            "declarations",
            "--out",
            str(atomic_out),
            "--standing-out",
            str(atomic_stand),
            "--machines-out",
            str(atomic_mach),
        ]
    )
    err_out = capsys.readouterr().err
    assert rc_fail != 0 and "parent directory does not exist" in err_out
    assert not atomic_out.exists() and not atomic_stand.exists() and not missing_parent.exists()
    assert list(atomic_dir.iterdir()) == []
    with pytest.raises(FileNotFoundError, match="parent directory does not exist"):
        declarations.write(atomic_out, standing_out=atomic_stand, machines_out=atomic_mach)
    assert list(atomic_dir.iterdir()) == []

    # Rollback on mid-publish failure also leaves zero target or .tmp files.
    missing_parent.mkdir()
    real_replace = declarations.os.replace
    replace_calls = {"count": 0}

    def _failing_replace(src, dst):
        replace_calls["count"] += 1
        if replace_calls["count"] == 3:
            raise OSError("simulated publish failure on third manifest")
        return real_replace(src, dst)

    monkeypatch.setattr(declarations.os, "replace", _failing_replace)
    with pytest.raises(OSError, match="simulated publish failure"):
        declarations.write(atomic_out, standing_out=atomic_stand, machines_out=atomic_mach)
    monkeypatch.setattr(declarations.os, "replace", real_replace)
    assert not atomic_out.exists() and not atomic_stand.exists() and not atomic_mach.exists()
    assert list(atomic_dir.iterdir()) == [missing_parent]
    assert list(missing_parent.iterdir()) == []

    # Retry once parent exists: clean exit 0 and all three manifests present and valid.
    assert (
        main(
            [
                "declarations",
                "--out",
                str(atomic_out),
                "--standing-out",
                str(atomic_stand),
                "--machines-out",
                str(atomic_mach),
            ]
        )
        == 0
    )
    retry_summary = json.loads(capsys.readouterr().out)
    assert retry_summary["machines"] == len(expected_machine_ids) >= 3
    retry_doc = declarations.read(atomic_out)
    retry_mdoc = declarations.read_machines(atomic_mach, declarations=retry_doc)
    assert atomic_stand.is_file()
    assert retry_mdoc["revision"] == retry_doc["revision"]
    assert [m["id"] for m in retry_mdoc["machines"]] == expected_machine_ids
    # Published manifest permissions match normal umask-derived file mode (not 0o600).
    ref_perm_file = atomic_dir / "ref_mode.txt"
    ref_perm_file.write_text("x", encoding="utf-8")
    expected_mode = ref_perm_file.stat().st_mode & 0o777
    for published_path in (atomic_out, atomic_stand, atomic_mach):
        assert (published_path.stat().st_mode & 0o777) == expected_mode

    # 3. Read-only visualizer compatibility check (guarded when visualizer/ is absent).
    repo_root = Path(__file__).resolve().parents[2]
    extract_path = repo_root / "visualizer" / "tools" / "extract_laws.py"
    if extract_path.is_file():
        spec_mod = importlib.util.spec_from_file_location("_o2_extract_laws", extract_path)
        extract_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(extract_mod)
        clean_rev = "0" * 40
        clean_doc = dict(doc, revision=clean_rev, dirty=False)
        clean_sdoc = dict(sdoc, revision=clean_rev, dirty=False)
        extract_mod.check_manifest(clean_doc)
        capsys.readouterr()
        extract_mod.check_standing(clean_sdoc, clean_doc)
        assert capsys.readouterr().err == ""

    # 4. Planted declaration & manifest errors refused fail-closed.
    base_machine = atp_synthase.MACHINE
    planted_decl_cases = (
        (
            dataclasses.replace(base_machine, build_transporter=None),
            "illustration-only",
        ),
        (
            dataclasses.replace(base_machine, build_world_definition=None),
            "illustration-only",
        ),
        (
            dataclasses.replace(
                base_machine,
                bound_pieces=(
                    *base_machine.bound_pieces,
                    machine_registry.BoundPiece("tests.cycle.dangling_law@1", role="dangling"),
                ),
            ),
            "is not registered",
        ),
        (
            dataclasses.replace(base_machine, models=("cells.model.no_such_model@1",)),
            "not in model_table.MODELS",
        ),
        (
            dataclasses.replace(base_machine, omits=()),
            "omits must be a non-empty tuple",
        ),
        (
            dataclasses.replace(
                base_machine,
                bound_pieces=tuple(
                    bp for bp in base_machine.bound_pieces if bp.id != base_machine.host_kind
                ),
            ),
            "must appear in bound_pieces",
        ),
        (
            dataclasses.replace(
                base_machine,
                identity=dataclasses.replace(
                    base_machine.identity,
                    preparations=(
                        dataclasses.replace(
                            atp_synthase.PREPARATIONS[0], parameter_status="fitted_magic"
                        ),
                    ),
                ),
            ),
            "parameter_status must be one of",
        ),
        (
            dataclasses.replace(
                base_machine,
                identity=dataclasses.replace(
                    base_machine.identity,
                    preparations=(
                        dataclasses.replace(
                            atp_synthase.PREPARATIONS[0], stoichiometry={"n_H": 0, "n_ATP": 3}
                        ),
                    ),
                ),
            ),
            "positive exact int",
        ),
        (
            dataclasses.replace(
                base_machine,
                identity=dataclasses.replace(
                    base_machine.identity,
                    preparations=(
                        dataclasses.replace(
                            atp_synthase.PREPARATIONS[0], stoichiometry={"n_H": -1, "n_ATP": 3}
                        ),
                    ),
                ),
            ),
            "positive exact int",
        ),
        (
            dataclasses.replace(
                base_machine,
                identity=dataclasses.replace(
                    base_machine.identity,
                    preparations=(
                        dataclasses.replace(atp_synthase.PREPARATIONS[0], c_ring_subunits=0),
                    ),
                ),
            ),
            "c_ring_subunits must be None or a positive exact int",
        ),
        (
            dataclasses.replace(
                base_machine,
                identity=dataclasses.replace(
                    base_machine.identity,
                    preparations=(
                        dataclasses.replace(atp_synthase.PREPARATIONS[0], c_ring_subunits=True),
                    ),
                ),
            ),
            "c_ring_subunits must be None or a positive exact int",
        ),
    )
    for broken_decl, match in planted_decl_cases:
        with pytest.raises(ValueError, match=match):
            machine_registry.MachineRegistry().register(broken_decl)

    # Non-rotary machine preparation (`c_ring_subunits=None`) is accepted and renders cleanly as
    # `—` on machine pages, keeping registry/manifest/page infrastructure neutral for 2nd machines.
    non_rotary_prep = machine_registry.BiologicalPreparation(
        preparation_id="non_rotary_ref",
        organism="Bos taurus",
        taxon_id=9913,
        compartment="mitochondrial_inner_membrane",
        stoichiometry={"n_H": 4, "n_e": 2},
        parameter_status="stoichiometry_only",
        citation="Reference non-rotary complex (test fixture)",
        doi="10.0000/non-rotary-fixture",
    )
    assert non_rotary_prep.c_ring_subunits is None and non_rotary_prep.errors() == []
    non_rotary_decl = dataclasses.replace(
        base_machine,
        identity=dataclasses.replace(base_machine.identity, preparations=(non_rotary_prep,)),
    )
    assert non_rotary_decl.errors() == []
    non_rotary_mdoc = copy.deepcopy(mdoc)
    non_rotary_mdoc["machines"][0]["identity"]["preparations"][0]["c_ring_subunits"] = None
    assert declarations.machines_format_errors(non_rotary_mdoc) == []
    non_rotary_prov = library.Render(
        doc, standing=declarations.load_standing(), mdoc=non_rotary_mdoc
    ).blocks(
        declarations.page_path("machine", atp_synthase.DECLARED_ID),
        "machine",
        atp_synthase.DECLARED_ID,
    )["provenance"]
    assert "| — |" in non_rotary_prov

    # Planted manifest format & coverage errors.
    unregistered_mdoc = copy.deepcopy(mdoc)
    unregistered_mdoc["machines"].append(
        dict(unregistered_mdoc["machines"][0], id="tests.machine.ghost@1")
    )
    assert any(
        "not registered" in e for e in declarations.machines_coverage_errors(unregistered_mdoc, doc)
    )
    empty_mdoc = dict(mdoc, machines=[])
    assert any("has no entry" in e for e in declarations.machines_coverage_errors(empty_mdoc, doc))
    bad_runnable = copy.deepcopy(mdoc)
    bad_runnable["machines"][0]["runnable"] = False
    assert any("illustration-only" in e for e in declarations.machines_format_errors(bad_runnable))
    empty_preps = copy.deepcopy(mdoc)
    empty_preps["machines"][0]["identity"]["preparations"] = []
    assert any(
        "non-empty preparations" in e for e in declarations.machines_format_errors(empty_preps)
    )
    for bad_prep_mut in (
        {"c_ring_subunits": 0},
        {"c_ring_subunits": True},
        {"stoichiometry": {"n_H": 0, "n_ATP": 3}},
        {"stoichiometry": {"n_H": -2, "n_ATP": 3}},
        {"taxon_id": 0},
        {"parameter_status": "fitted_magic"},
        {"doi": ""},
        {"citation": "   "},
        {"notes": ""},
        {"organism": ""},
        {"compartment": "  "},
    ):
        bad_prep_mdoc = copy.deepcopy(mdoc)
        bad_prep_mdoc["machines"][0]["identity"]["preparations"][0].update(bad_prep_mut)
        assert declarations.machines_format_errors(bad_prep_mdoc)
        with pytest.raises(ValueError):
            declarations.validate_machines_manifest(bad_prep_mdoc, declarations=doc)

    # Planted single-field corruptions on copies of valid machines.json (Finding 7):
    # 1. Duplicate preparation_id
    dup_prep_mdoc = copy.deepcopy(mdoc)
    dup_prep_mdoc["machines"][0]["identity"]["preparations"][1]["preparation_id"] = (
        dup_prep_mdoc["machines"][0]["identity"]["preparations"][0]["preparation_id"]
    )
    assert any(
        "duplicate preparation_id" in e for e in declarations.machines_format_errors(dup_prep_mdoc)
    )
    dup_prep_path = tmp_path / "corrupt_dup_prep.json"
    dup_prep_path.write_text(declarations.dumps(dup_prep_mdoc), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate preparation_id"):
        declarations.read_machines(dup_prep_path)
    with pytest.raises(ValueError, match="duplicate preparation_id"):
        declarations.validate_machines_manifest(dup_prep_mdoc, declarations=doc)

    # 2. Empty doi & citation
    empty_cite_mdoc = copy.deepcopy(mdoc)
    empty_cite_mdoc["machines"][0]["identity"]["preparations"][0]["doi"] = ""
    empty_cite_mdoc["machines"][0]["identity"]["preparations"][0]["citation"] = ""
    empty_cite_errs = declarations.machines_format_errors(empty_cite_mdoc)
    assert any("doi must be a non-empty string" in e for e in empty_cite_errs)
    assert any("citation must be a non-empty string" in e for e in empty_cite_errs)
    empty_cite_path = tmp_path / "corrupt_empty_cite.json"
    empty_cite_path.write_text(declarations.dumps(empty_cite_mdoc), encoding="utf-8")
    with pytest.raises(ValueError, match="citation must be a non-empty string"):
        declarations.read_machines(empty_cite_path)
    with pytest.raises(ValueError, match="doi must be a non-empty string"):
        declarations.validate_machines_manifest(empty_cite_mdoc, declarations=doc)

    # 3. Unknown standing.status (not in status_vocabulary)
    bad_status_mdoc = copy.deepcopy(mdoc)
    bad_status_mdoc["machines"][0]["standing"]["status"] = "bogus_status"
    assert any(
        "not in status_vocabulary" in e
        for e in declarations.machines_format_errors(bad_status_mdoc)
    )
    bad_status_path = tmp_path / "corrupt_bad_status.json"
    bad_status_path.write_text(declarations.dumps(bad_status_mdoc), encoding="utf-8")
    with pytest.raises(ValueError, match="not in status_vocabulary"):
        declarations.read_machines(bad_status_path)
    with pytest.raises(ValueError, match="not in status_vocabulary"):
        declarations.validate_machines_manifest(bad_status_mdoc, declarations=doc)

    # 4. Deleted required bound_pieces entry (primary_catalytic_cycle and host.kind)
    dropped_cycle_mdoc = copy.deepcopy(mdoc)
    dropped_cycle_mdoc["machines"][0]["bound_pieces"] = [
        bp
        for bp in dropped_cycle_mdoc["machines"][0]["bound_pieces"]
        if bp["id"] != atp_synthase.MULTI_ATP_LAW_ID
    ]
    missing_cycle_msg = f"missing required bound piece {atp_synthase.MULTI_ATP_LAW_ID}"
    assert any(
        missing_cycle_msg in e
        for e in declarations.machines_coverage_errors(dropped_cycle_mdoc, doc)
    )
    dropped_cycle_path = tmp_path / "corrupt_dropped_cycle.json"
    dropped_cycle_path.write_text(declarations.dumps(dropped_cycle_mdoc), encoding="utf-8")
    with pytest.raises(ValueError, match=missing_cycle_msg):
        declarations.read_machines(dropped_cycle_path, declarations=doc)
    with pytest.raises(ValueError, match=missing_cycle_msg):
        declarations.validate_machines_manifest(dropped_cycle_mdoc)

    downgraded_cycle_mdoc = copy.deepcopy(mdoc)
    for bp in downgraded_cycle_mdoc["machines"][0]["bound_pieces"]:
        if bp["id"] == atp_synthase.MULTI_ATP_LAW_ID:
            bp["required"] = False
    with pytest.raises(ValueError, match="must have required=true"):
        declarations.validate_machines_manifest(downgraded_cycle_mdoc, declarations=doc)

    dropped_host_mdoc = copy.deepcopy(mdoc)
    dropped_host_mdoc["machines"][0]["bound_pieces"] = [
        bp
        for bp in dropped_host_mdoc["machines"][0]["bound_pieces"]
        if bp["id"] != atp_synthase.HOST_KIND_ID
    ]
    assert any(
        "must appear in bound_pieces" in e
        for e in declarations.machines_format_errors(dropped_host_mdoc)
    )
    with pytest.raises(ValueError, match="must appear in bound_pieces"):
        declarations.validate_machines_manifest(dropped_host_mdoc, declarations=doc)

    # Additional bound_pieces, registry drift, provenance, and unhashable-JSON hardening checks.
    dup_bp_mdoc = copy.deepcopy(mdoc)
    dup_bp_mdoc["machines"][0]["bound_pieces"].append(
        copy.deepcopy(dup_bp_mdoc["machines"][0]["bound_pieces"][0])
    )
    assert any(
        "duplicate bound piece id" in e
        for e in declarations.machines_format_errors(dup_bp_mdoc)
    )

    # B1: unhashable JSON values (lists/dicts) return clean errors rather than crashing TypeError.
    unhashable_id_mdoc = copy.deepcopy(mdoc)
    unhashable_id_mdoc["machines"][0]["id"] = ["unhashable_list"]
    assert declarations.machines_format_errors(unhashable_id_mdoc)
    with pytest.raises(ValueError):
        declarations.validate_machines_manifest(unhashable_id_mdoc, declarations=doc)

    unhashable_models_mdoc = copy.deepcopy(mdoc)
    unhashable_models_mdoc["machines"][0]["models"] = [["unhashable_model"]]
    assert declarations.machines_format_errors(unhashable_models_mdoc)
    assert any(
        "must be a string model ID" in e
        for e in declarations.machines_coverage_errors(unhashable_models_mdoc, doc)
    )
    with pytest.raises(ValueError):
        declarations.validate_machines_manifest(unhashable_models_mdoc, declarations=doc)

    # B2: bidirectional registry drift checks on optional bound pieces, extra pieces, extra models.
    tampered_opt_role = copy.deepcopy(mdoc)
    for bp in tampered_opt_role["machines"][1]["bound_pieces"]:
        if bp["id"] == "cells.cycle.ion_rotary_serial@1":
            bp["role"] = "tampered_optional_role"
    with pytest.raises(ValueError, match="optional bound piece .* has role"):
        declarations.validate_machines_manifest(tampered_opt_role, declarations=doc)

    tampered_opt_req = copy.deepcopy(mdoc)
    for bp in tampered_opt_req["machines"][1]["bound_pieces"]:
        if bp["id"] == "cells.cycle.ion_rotary_serial@1":
            bp["required"] = True
    with pytest.raises(ValueError, match="optional bound piece .* must have required=false"):
        declarations.validate_machines_manifest(tampered_opt_req, declarations=doc)

    dropped_opt_bp = copy.deepcopy(mdoc)
    dropped_opt_bp["machines"][1]["bound_pieces"] = [
        bp
        for bp in dropped_opt_bp["machines"][1]["bound_pieces"]
        if bp["id"] != "cells.cycle.ion_rotary_serial@1"
    ]
    with pytest.raises(
        ValueError, match="missing optional bound piece cells.cycle.ion_rotary_serial@1"
    ):
        declarations.validate_machines_manifest(dropped_opt_bp, declarations=doc)

    extra_bp_mdoc = copy.deepcopy(mdoc)
    extra_bp_mdoc["machines"][0]["bound_pieces"].append(
        {
            "id": "cells.cycle.ion_rotary_step@1",
            "piece": "law",
            "role": "sneaky_extra",
            "required": False,
            "summary": "Registered elsewhere, not bound by ATP synthase.",
        }
    )
    with pytest.raises(
        ValueError,
        match="bound piece cells.cycle.ion_rotary_step@1 is not declared on registered machine",
    ):
        declarations.validate_machines_manifest(extra_bp_mdoc, declarations=doc)

    extra_model_mdoc = copy.deepcopy(mdoc)
    extra_model_mdoc["machines"][0]["models"].append("cells.model.resolved_pump_tissue@1")
    with pytest.raises(
        ValueError,
        match="model cells.model.resolved_pump_tissue@1 is not declared on registered machine",
    ):
        declarations.validate_machines_manifest(extra_model_mdoc, declarations=doc)

    # N1: cited provenance without a citation object is refused.
    null_cited_mdoc = copy.deepcopy(mdoc)
    null_cited_mdoc["machines"][0]["provenance"] = {
        "tag": "cited",
        "source": None,
        "citation": None,
    }
    assert any(
        "cited provenance requires a non-null citation object" in e
        for e in declarations.machines_format_errors(null_cited_mdoc)
    )
    with pytest.raises(ValueError, match="cited provenance requires a non-null citation object"):
        declarations.validate_machines_manifest(null_cited_mdoc, declarations=doc)

    for bad_recs in (
        [],
        [{"status": "landed", "status_source": "docs/DECISIONS.md", "scope": "  "}],
        [{"status": "bogus_status", "status_source": "docs/DECISIONS.md", "scope": "Valid scope."}],
        [
            {
                "status": "landed",
                "status_source": "docs/DECISIONS.md",
                "scope": "Nested records refused.",
                "records": [],
            }
        ],
    ):
        bad_recs_mdoc = copy.deepcopy(mdoc)
        bad_recs_mdoc["machines"][0]["standing"]["records"] = bad_recs
        assert any(
            "well-formed records" in e for e in declarations.machines_format_errors(bad_recs_mdoc)
        )

    # Planted standing errors for machines: missing entry and broken status_source anchor.
    standing = declarations.load_standing()
    assert standing is not None
    missing_m_standing = copy.deepcopy(standing)
    del missing_m_standing["machines"][atp_synthase.DECLARED_ID]
    with pytest.raises(ValueError, match=f"unrecorded machine ID {atp_synthase.DECLARED_ID}"):
        declarations.validate_standing(missing_m_standing, doc)
    broken_anchor_standing = copy.deepcopy(standing)
    broken_anchor_standing["machines"][atp_synthase.DECLARED_ID]["status_source"] = (
        "docs/O2_DECLARED_MACHINES_DESIGN.md#no-such-anchor"
    )
    with pytest.raises(ValueError, match="status_source anchor not found"):
        declarations.validate_standing(broken_anchor_standing, doc)

    # 5. External Advisor O2 Single-Source Propagation Acceptance Test:
    #    mutate ONE scope condition in standing.json copy -> propagates verbatim to BOTH
    #    machines_manifest AND machine library page AND library index with zero hand edits,
    #    then disappears identically upon restoration.
    machine_id = atp_synthase.DECLARED_ID
    machine_page = declarations.page_path("machine", machine_id)
    files = library.load()
    base_page_status = library.Render(doc, standing=standing, mdoc=mdoc).blocks(
        machine_page, "machine", machine_id
    )["status"]
    base_index = library.render_index(doc, files, standing=standing, mdoc=mdoc)

    toggle_file = tmp_path / "standing_o2_toggle.json"
    mutated_scope = (
        "Temporary O2 propagation sentinel: proton-coupled ATP synthase scoped to CPU vesicle "
        "runs only during single-source verification."
    )
    mutated_standing = copy.deepcopy(standing)
    mutated_standing["machines"][machine_id]["scope"] = mutated_scope
    toggle_file.write_text(declarations.dumps(mutated_standing), encoding="utf-8")

    mut_mdoc = declarations.machines_manifest(standing_file=toggle_file, doc=doc)
    mut_entry = next(m for m in mut_mdoc["machines"] if m["id"] == machine_id)
    assert mut_entry["standing"]["scope"] == mutated_scope

    mut_render = library.Render(doc, standing=mutated_standing, mdoc=mut_mdoc)
    mut_page_status = mut_render.blocks(machine_page, "machine", machine_id)["status"]
    mut_index = library.render_index(doc, files, standing=mutated_standing, mdoc=mut_mdoc)
    assert mutated_scope in mut_page_status
    assert mutated_scope in mut_index

    # Restore original standing and verify exact byte-for-byte reversion everywhere.
    toggle_file.write_text(declarations.dumps(standing), encoding="utf-8")
    rest_mdoc = declarations.machines_manifest(standing_file=toggle_file, doc=doc)
    rest_render = library.Render(doc, standing=standing, mdoc=rest_mdoc)
    assert declarations.dumps(rest_mdoc) == declarations.dumps(mdoc)
    assert rest_render.blocks(machine_page, "machine", machine_id)["status"] == base_page_status
    assert library.render_index(doc, files, standing=standing, mdoc=rest_mdoc) == base_index
    assert mutated_scope not in base_page_status and mutated_scope not in base_index
