# Spatial replay v2: the next revision, its scope on one page

From the visualizer lane, 7 December 2026. **A list of proposals, not part of the frozen contract.** The contract is
frozen at revision 1.6, and the next revision's number is the lead's to give. The owner said on 7 December 2026
that it is to make replays rich in what they show, and that no backward compatibility is owed at this stage.

## Everything proposed

**Built** means built on the lane's local branch `spatial-surfaces`, ahead of the contract: both validators, the
reader, the packager, the lane's recorder, the view, fixtures and tests. **Designed** means a document with fields,
rules, codes and sizes, and nothing built. **Only proposed** means said in a document and not designed.

| What | Document | State | What it changes or removes in revision 1.6 | What it needs from the lead |
| --- | --- | --- | --- | --- |
| Surfaces: a sheet of cells, one body's skin (`sheet_geometry@1`) | `SURFACES.md` | Built; questions 1 to 11 answered | The reserved name is defined. A domain, a track and a shape of kind `surface`; three codes, `surface.faces`, `surface.vertices`, `surface.entities` | The dated decision that promotes it |
| Quantities on faces and vertices (`surface_quantity@1`) | `SURFACES.md` | Built; answered | The associations `face` and `vertex` | Promotion |
| A quantity's members (`quantity_members@1`) | `SURFACES.md` | Built; answered | `members` on a quantity, and one more axis, `member` | Promotion |
| Junctions (`junctions@1`) | `SURFACES.md` | Built; answered | Two kinds of relationship are held, where 1.6 holds a relationship's kind to no list; `directed`; a shape of kind `segment`; the code `junction.ends` | Promotion |
| A flat sheet, drawn as a slab | `SURFACES.md`; `DECISIONS.md`, decision 12 | Built; answered | `flat` on a surface | Promotion |
| Six more forms, and a see-through shape (`shape_forms@1`) | `SHAPES.md` | Built; all five questions agreed as built | Six kinds of shape; `see_through` | Promotion, with the tolerances answers 4 and 5 ask the text to state |
| Camera presets (`camera_presets@1`) | `SHAPES.md`, and `PRESENTATION.md` | Built; agreed as built; proposed to move | A section of the view, and the code `camera.preset` | `PRESENTATION.md`, question 2, before it is promoted |
| The lane's recorder, `0.2.0+lane.1` | `FOR_THE_LEAD.md`, "The recorder's follow-up" | Built: main's 0.2.0 with the rows above | Main's recorder refuses each of the rows above by name; a refusal goes when its row is promoted | Review and landing, as 0.2.0 was landed |
| A large sheet in compact tables (answer 11) | `POPULATIONS.md` | Designed, here for the first time | With populations, below | `POPULATIONS.md`, question 4 |
| A field given by a rule (`field_rule@1`) | `FIELDS.md` | Designed | A section of the view, `fields`; `sampled_from` on a quantity | `FIELDS.md`, questions 1 to 3 |
| A field sampled on a grid (`field_grid@1`, `array_bricks@1`) | `FIELDS.md` | Designed | A track of kind `field`; a third shape of mask (rule 6); chunks as bricks (rule 14); each chunk's least and most; "regular grids" leaves the reserved kinds of domain | `FIELDS.md`, questions 1, 4 and 6 |
| A vector field (`field_vector@1`) | `FIELDS.md` | Only proposed | A last axis on a field's arrays | Nothing yet |
| An exchange between bodies and a field (`field_exchange@1`) | `FIELDS.md` | Designed | A track of kind `exchange` | `FIELDS.md`, question 5 |
| Populations (`populations@1`) | `POPULATIONS.md` | Designed | A domain of kind `population`; `population_id` on a track and on a shape; an exception to rule 18; `index_maps.entity` removed | `POPULATIONS.md`, questions 1 to 3 and 6 |
| Summaries recorded over a population | `POPULATIONS.md` | Designed | `summary` on a quantity | `POPULATIONS.md`, question 5 |
| Comparisons | `COMPARISONS.md` | Designed | The manifest's `parameters` and `comparisons`; a run's `parameters` read, and its `replicate`; a `case_id` gains its meaning | `COMPARISONS.md`, questions 1 to 6 |
| Hints on how a package is first shown | `PRESENTATION.md` | Designed | A fifth format and its file; the folder `views/` removed | `PRESENTATION.md`, questions 1 to 4 |
| Body models: a viewer's model named for an entity, with its tracks bound to it | `BODY_MODELS.md` | Being written by another builder; not on its branch when this page was written | Its own document says | Its own questions |

**Beside the contract.** The viewer's charts and the addresses that state them are being built by another builder.
They are the viewer's and change nothing in a package. `PRESENTATION.md` meets them in one place (its question 4).

**What changes something that is not in revision 1.6.** Three of the rows touch the lane's branch or an answer the
lead already gave, and each says so in its document:

- **Camera presets** would move out of the run's view (`SHAPES.md`, answer 4, agreed as built).
- **"A static array is one chunk"** (`SURFACES.md`, answer 6) would gain an exception for a grid's mask.
- **A large sheet** would name populations in place of `face_entity_ids` and of a junction's two relationships, which
  stay for a small one (`SURFACES.md`, answer 11).

## An order in which they could land

1. **What is built and answered:** the forms and the see-through shape; surfaces with their quantities; a
   quantity's members; junctions. Nothing below is needed for them. Camera presets wait for the answer on where they
   live, so that they are not promoted and then moved.
2. **Comparisons.** The manifest alone, and nothing else is needed.
3. **A field given by a rule.** JSON alone: storage does not change.
4. **Storage, once.** Bricks, each chunk's least and most, and the end of `index_maps.entity` all change section 11
   and both validators' reading of arrays. One change is cheaper than three.
5. **Populations,** which need step 4's index. Then **a large sheet,** which needs populations and surfaces, and
   **summaries,** which need a quantity's members for a distribution.
6. **A field on a grid,** which needs step 4's bricks. Then **an exchange,** which needs the grid, and populations
   where the bodies are many. Then a vector field.
7. **Hints,** last of the contract's parts: they name runs, comparisons, tracks, fields and members, so those come
   first, and the charts' form with them. Camera presets move here.
8. **Body models** land as their own document says. Where a model draws a population's members, that is after
   step 5.

## A producer's call, before and after

One worked case in invented numbers: 2,000 like bodies in a medium whose level rises along x, and a control in a
level medium.

**Before,** with recorder 0.2.0 and revision 1.6:

```python
names = [f"body-{n:04d}" for n in range(2000)]
entities = [entity(name, f"Body {n}", "example.body") for n, name in enumerate(names)]
shapes = [{"representation_id": f"{name}-arrow", "entity_id": name, "frame_id": "world",
           "kind": "heading_glyph", "length": 3.0, "radius": 0.5, "origin": DRAWN,
           "position_track_id": "places", "direction_track_id": "headings"} for name in names]
of = {"entity_ids": names, "stream_id": "steps", "origin": INVENTED}
# The medium's level has no place in the package. Only what each body met can be recorded.
met_there = {"track_id": "level-met", "kind": "quantity", "label": "Level at the body's place",
             "quantity": {"meaning": "Level at the body's place", "unit": "uM", "role": "state"}, **of}
tracks = (
    rec.Track({"track_id": "places", "kind": "position", "frame_id": "world", **of}, {"value": where}, MOVES),
    rec.Track({"track_id": "headings", "kind": "direction", "frame_id": "world", **of}, {"value": heading}, TURNS),
    rec.Track(met_there, {"value": met}, MOVES),
)
no_field = {"what": "The medium's level away from the bodies", "reason": "The contract has no field."}
view = view_of(entities, shapes=shapes, unavailable=[no_field])
run = rec.Run("rising", "rising", "A rising level", view, streams, tracks, evidence=evidence,
              parameters={"rise": 0.001953125})   # written, and read by nothing
package(directory, "bodies-in-a-medium", "Bodies in a medium", QUESTION, [control, run])
```

It writes a view of about 0.8 MB, of which the 2,000 entities and 2,000 shapes are 0.76 MB, and each array's entry
in the index lists the 2,000 ids again, 28 kB a time. Which run is the control is in the labels alone.

**After,** as a sketch that no recorder writes yet:

```python
bodies = rec.Domain(
    {"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies",
     "of": {"type": "example.body", "label": "Body"},
     "epochs": [{"epoch_id": "p0", "start_s": 0.0, "end_s": None, "member_count": 2000}]},
    {"p0": {"numbers": np.arange(2000, dtype=np.uint32)}},
)
arrows = {"representation_id": "body-arrows", "population_id": "bodies", "frame_id": "world",
          "kind": "heading_glyph", "length": 3.0, "radius": 0.5, "origin": DRAWN,
          "position_track_id": "places", "direction_track_id": "headings"}
level = rec.Field(
    {"field_id": "level", "label": "Level of the medium", "entity_id": "medium", "frame_id": "world",
     "quantity": {"meaning": "Level of the medium", "unit": "uM", "role": "state"}},
    rule={"r0": {"form": "gradient", "value": 2.0, "at": [0.0, 0.0, 0.0],
                 "gradient": [0.001953125, 0.0, 0.0], "region": {"kind": "everywhere"}, "origin": SET}},
    epochs=[("r0", 0.0, None)],
)
of = {"population_id": "bodies", "stream_id": "steps", "origin": INVENTED}
met_there = {"track_id": "level-met", "kind": "quantity", "label": "Level at the body's place",
             "quantity": {"meaning": "Level at the body's place", "unit": "uM", "role": "state",
                          "sampled_from": {"field_id": "level"}}, **of}
in_world = {"frame_id": "world", **of}
tracks = (  # one array for each epoch of the population, by the epoch's id
    rec.Track({"track_id": "places", "kind": "position", **in_world}, {"value": {"p0": where}}, MOVES),
    rec.Track({"track_id": "headings", "kind": "direction", **in_world}, {"value": {"p0": heading}}, TURNS),
    rec.Track(met_there, {"value": {"p0": met}}, MOVES),
)
view = view_of([all_bodies, medium], shapes=[arrows])
run = rec.Run("rising", "rising", "A rising level", view, streams, tracks, evidence=evidence,
              domains=(bodies,), fields=(level,), parameters={"rise": 0.001953125})
rec.write(
    directory, ..., runs=[control, run],
    parameters=[{"parameter_id": "rise", "label": "Rise of the level along x", "unit": "uM/nm"}],
    comparisons=[{"comparison_id": "rising-against-level", "kind": "control",
                  "label": "A rising level, and a level one",
                  "says": "The same bodies and the same start. In one case the level rises along x.",
                  "cases": ["level", "rising"], "control": "level", "same_world": True,
                  "changes": [{"case_id": "rising", "says": "The level rises along x.", "parameter_id": "rise"}]}],
    presentation={"opening": {"comparison_id": "rising-against-level", "fields": ["level"],
                              "colour_by": {"track_id": "level-met"}}},
)
```

The view is then a few kilobytes, whatever the number of bodies, and the members' table is 8,000 bytes. The level is
known at every place and not only where a body was. The control is named, with what was changed, and the package
opens on the pair with the field shown.

## The questions for the lead, gathered

Each is put with its proposal, where "as proposed" is an answer.

**Fields** (`FIELDS.md`)

1. A field as a section of its own, given in each epoch by a rule or on a grid, in place of section 8.3's grid as a
   kind of domain with an association on a quantity?
2. Two capabilities under the one declaration, with a vector field and an exchange under names of their own?
3. A rule's forms kept to those two readers compute to the same 64-bit number: `uniform`, `gradient`, `step`?
4. Bricks, levels and each chunk's least and most; and the least and most on every array of numbers?
5. An exchange as a cell and an amount for each body and slot, counted since the row before?
6. A limit of 4 GiB for a run's fields until storage past plain binary resources is designed?

**Populations** (`POPULATIONS.md`)

7. A member as an entity whose declaration is a row, with its id derived as `<population>:<number>`?
8. Membership by epochs, with one epoch for the run as the simple case?
9. A pose track and a shape of a population with no frame for each member?
10. A large sheet as two populations: the compact form answer 11 meant?
11. A recorded summary as a quantity that says `summary`, and the viewer's own always labelled?
12. `index_maps.entity` removed for every track, and a limit of 2<sup>19</sup> members?

**Comparisons** (`COMPARISONS.md`)

13. A comparison names cases, and a case's runs and refused picks are its repeats?
14. A run's `parameters` read, declared once in the manifest?
15. The three kinds, and a change as words with a parameter, events and tracks where it can be?
16. An overlay in one space only where a comparison says `same_world`?
17. No capability: fields of the manifest in the next revision?
18. Across two packages, words only for now?

**Presentation** (`PRESENTATION.md`)

19. Hints in one document of their own, never required, their breaches a note and the document dropped whole?
20. Camera presets moved there, which changes answer 4 on `SHAPES.md`?
21. The name `cells.presentation@2`, the file in place of `views/`, and the cap of 256 KiB?
22. One form for "what is charted", shared by a hint and an address?

**The whole**

23. The order above: is it the lead's order too, and are the built rows promoted before the new ones are built?

`BODY_MODELS.md` puts its own questions.
