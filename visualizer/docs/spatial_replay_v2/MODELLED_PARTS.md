# Spatial replay v2: what models a part, a proposal

Proposed by the lane on 9 December 2026, at the owner's request, and answered by the lead the same day: it enters
revision 2.0 with step 8 (body models), before the formats `@3` land on main ("Questions for the lead, with the
answers"). The view's side that needs no change to the contract is built ("Built", below, and `VIEWER_AND_PACKAGER.md`, section 15); the fields it adds are built as data with step 8, on the lane's branch and not promoted ("Built", its second part). It adds optional fields to a view's physical approximations and one sentence
to body models. A second part, "A component with nothing to press", was added after the answers; the lead approved
its three questions the same day, for revision 2.0 with step 8 too. The numbers and names in its examples are
invented.

## Why

A visitor pauses a run and presses a part of it. The question is: how is this part modelled? What computes it,
with which numbers, and where do the numbers come from?

A package answers that today, in words. Words can be read and cannot be followed:

- **The model is named inside a sentence.** A physical approximation gives `model` as words, and an origin gives
  `provider_ref` as words that no reader reads. The viewer holds a library of the engine's laws, kinds, operators
  and models, and a map of the engine. It cannot open the piece a sentence means, because it would have to guess
  which words are a name.
- **A part's numbers as it ran have no place.** Section 10.2 of the specification says that a parameter's
  provenance "is recorded separately", and no field records it. Revision 2.0's `parameters` are a run's, flat, for
  comparing cases; they are not a part's, and they say nothing of where a number comes from.
- **A press on a part that the viewer draws by a model of its own has no stated answer** (`BODY_MODELS.md`).

All three are general. Any producer whose run is computed by named pieces of code, with stated numbers, can say so
for any part; no kind of body, experiment or producer is assumed.

## What a package holds already

| What | Where | Held by the validators | Shown by the view today |
| --- | --- | --- | --- |
| How a part is modelled, in words | `detail.physical_approximation[]`: `says`, `model`, `equations`, `validity`, `evidence`, and the lists `resolved`, `eliminated`, `assumptions`, with `applies_to` naming entities, tracks and shapes | Their form (`detail.field`) | All eight, each under its own name, on the part's card under "How it is modelled" |
| Where each thing drawn comes from | `origin.kind` on every track, frame, shape and event | The kind (`origin.kind`). `provider_ref` and `says` are not read | The kind, with `provider_ref` and `says` as words |
| What a part is | An entity's `type`, in a namespace; a type in `cells` is one the engine registered (rule 12) | Yes | Its label |
| A run's settings | The manifest's `parameters` and each run's values (`COMPARISONS.md`) | Yes | On the card and in a comparison |
| What made the package | The manifest's `provenance`, where the recorder writes `source` in one of three forms: a frozen snapshot by its identity, a checkout with no snapshot, or a producer that ran no Cells engine by its code's name and revision | Not read | On the run's card, in words, where it has one of the three forms |
| The part's state at a time | Its tracks | Yes | Its values at the saved time, and charts |

So the page says how a part is modelled from what a package carries, and shows all of it. Showing the rest needs
no change to the contract ("How the view would draw it", below).

## The main choice: names, and neither links nor copies

A package **names** the pieces that compute a part, by their ids. It carries no address to fetch and no copy of a
piece's text.

- **No link.** A package is input a viewer does not trust. A viewer fetches nothing a package names.
- **No copy.** A law's text, its equations and its declarations are the engine's library's. A copy in each package
  would go stale and would be a second place for one thing.
- **Ids are made to last.** The engine's ids carry a major version (`cells.<family>.<name>@<major>`), so an id
  written by a run still names the same piece later.

A viewer resolves an id it knows in its own library, and says whose words it then shows and at which revision its
library was built. An id it does not know is shown as it was written.

## What a package would hold

### The pieces, on a physical approximation

An entry of `detail.physical_approximation` may give `pieces`:

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `pieces` | list of objects | optional; where given, not empty | The named pieces of code that compute what the entry applies to. |
| `pieces[].id` | namespaced id with a version | required | Words joined by dots, then `@` and a whole number from 0 written with no leading zero. Each word but the last is `[a-z][a-z0-9_]*`; the last, the piece's own name, is `[a-z][A-Za-z0-9_]*` and may hold capitals, as the engine's ids do (answer 1). There are at least two words: a namespace and a name. Once within its entry. |
| `pieces[].role` | `model`, `kind`, `law` or `operator` | required | What the piece is among the code that computes the part: the whole composed model, a kind of thing with state, a law a kind or model applies, an operator that acts on a schedule. |

- **The entry still says it in words.** `says` stays required, and `model` stays allowed: a reader that knows no
  piece still reads the sentence.
- **The engine's own names** (rule 12) extend to pieces: a package that carries `example` names no piece in the
  namespace `cells`, as it names no entity type or event kind there (`name.reserved`).
- **Whether a named piece exists is not a validator's to hold.** Three rules the contract has already decide it:
  both validators give one verdict, and one of them runs in a browser; the contract's module imports the standard
  library only; and the published registry equals the engine's name table, which is fixed for a revision, while
  the engine's pieces change at every landing. So both validators hold an id's form, and nothing more. The
  recorder holds the same and no more (answer 2): it imports no registry of the engine, and may package a run made
  at an older revision or name a piece the engine's manifest does not list.
- **`provider_ref` stays words that are not read.** A producer that wrote a piece's id there writes it in `pieces`
  as well.

### A part's numbers as it ran

An entry of `detail.physical_approximation` may give `parameters`:

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `parameters` | list of objects | optional; where given, not empty | The numbers the pieces ran with, for what the entry applies to. |
| `parameters[].parameter_id` | id | required | A parameter the manifest declares (`parameters[]`: its `label` and `unit`). Once within its entry. |
| `parameters[].value` | a number, words, or `true` or `false` | required | As a run's parameter is: a number is finite (`value.finite`). |
| `parameters[].source` | words, not empty | required | Where the number comes from: a measurement and its reference, a fit and what it was fitted to, a setting of the experiment, an assumption. Free words, held to no list (answer 4). |

- **One declaration, two places a value may stand.** The manifest declares a parameter once. A run gives a value
  where the cases of a comparison differ by it; an entry gives a value where it belongs to a part. Where a run and
  an entry of that run give the same parameter, the two values are equal. Two entries may give one parameter
  different values, each for its own parts.
- **Equal is of one kind.** `true` is not the number 1 and `false` is not 0: a value that is `true` or `false`
  equals only the same word, a number only a number, words only the same words. The lead asks that both validators
  judge the kind before the value, so that no language's own notion of equality lets the two differ (answer 4).
- **`source` is words, and no list.** The engine's own registry of species states where a standard potential
  comes from as a source in words, with its reference conditions. A list of kinds here would be the lane's
  invention, and the lead keeps it free words (answer 4).
- **What changes in time is not a parameter.** A setting that is switched during a run is a track of origin
  `prescribed`, with its events, as today.

### The revision a run was made at

Nothing new. The recorder already writes `provenance.source` in one of its three forms. The reader would read it
where it has one of those forms and pass over anything else, so that the page can say "made from a frozen snapshot
of revision …", "made from a checkout: the engine's source is not named" or "made by … at revision …". The
validators stay as they are and read no field of `provenance` (answer 5).

### A press on a part of a body model

`BODY_MODELS.md` binds a body's entity, and each of its turning parts' entities, to the ports of a viewer's model.
One sentence is missing, and this proposal adds it to step 8: **a part the viewer draws answers a press with the
entity its port binds, and what the model draws that no port binds is the picture's own and says so.** It needs no
new field (answer 7).

### An example, with invented numbers

A shaft that a drive turns, in a package that carries `example`, so its pieces stand in an invented namespace:

```json
{
 "parameters": [
  {"parameter_id": "drag", "label": "Drag on the shaft", "unit": "pN nm s"},
  {"parameter_id": "steps_per_turn", "label": "Steps in one turn", "unit": "1"}
 ]
}
```

```json
{"detail": {"physical_approximation": [
  {"id": "shaft-model",
   "applies_to": {"entities": ["shaft-0"], "tracks": ["shaft-phase", "shaft-speed"]},
   "says": "The shaft turns with no inertia: its speed is the torque on it over its drag.",
   "equations": "drag x speed = drive's torque; d angle / dt = speed",
   "assumptions": ["A constant drag"],
   "pieces": [
    {"id": "example.model.driven_shaft@1", "role": "model"},
    {"id": "example.law.stepping_drive@2", "role": "law"}
   ],
   "parameters": [
    {"parameter_id": "drag", "value": 0.25, "source": "Invented: set by the example"},
    {"parameter_id": "steps_per_turn", "value": 12, "source": "Invented: as a measurement's reference would be given"}
   ]}
 ], "recording_reduction": [], "rendering_representation": []}}
```

## What the validators would hold

Both validators, with one verdict and the same codes. No new code is needed.

- `pieces` and `parameters` are lists that are not empty; each entry has its fields and no other (`detail.field`).
- A piece's `id` has the form above, and stands once in its entry; its `role` is one of the four (`detail.field`).
- A package that carries `example` names no piece in the namespace `cells` (`name.reserved`).
- A parameter's `parameter_id` is declared by the manifest and stands once in its entry; its `value` is of a kind a
  run's parameter may have, under the codes a run's parameter gives, and a number is finite (`value.finite`);
  `source` is words (`detail.field`).
- Where a run's `parameters` and an entry of its view give one parameter, the values are equal (`detail.field`).
- `pieces` and `parameters` stand on a physical approximation only; on an entry of the other two lists they are
  refused (`detail.field`), by name, as `stage` is on a list not its own. (Written at first "as any field of another
  list is", which was not so: a named field of another list is passed over, `stage` alone being refused. Corrected
  with step 8, "Built".)

Neither needs a capability. A reader that passes both over shows the entry's words as it does today and misreads
nothing.

## What a producer would write

A physical approximation as today, with two more arguments, each optional: the pieces as pairs of an id and a role,
and the parameters as triples of a declared id, a value and a source. The recorder refuses, with `RecordingRefused`
and the reason in words, what a validator would refuse.

## What the reader keeps

For an entity: the entries that apply to it, to one of its tracks or to one of its shapes, each with its pieces and
its parameters as written, and the manifest's declaration of each parameter. For the package: `provenance.source`
where it has one of the recorder's three forms. The reader resolves nothing; the view does.

## How the view would draw it

With a run paused or playing:

- **A part that can be pressed shows that it can.** With the pointer over an entity's shape, the shape is outlined.
- **A press opens the part's card, "How it is modelled":**
  - every field of each entry that applies, in the run's own words: what it says, the model, the equations, what
    is resolved and what is eliminated, the assumptions, what it holds for, the evidence;
  - **the pieces,** each with its role. A piece the viewer's library holds is shown by its label there, with what
    it declares (what it reads, owns and writes, its units and signs), a press away from its card in the Laws
    library and its place on the Engine map. A piece the library does not hold is shown as its id, and the card
    says that this viewer's library does not hold it;
  - **whose words are whose.** Beside anything taken from the viewer's library the card says that it is the
    library's, and the revision the library was built at; beside the run it says what the run names as its source;
  - **the part's numbers as it ran:** each parameter's label, value and unit, and where the number comes from;
  - the part's state at the time shown, saved or interpolated, as today;
  - what of the part is drawn for context, as today.
- **The way back is kept.** The address holds the run, the time and the part, so that a visit to the library
  returns to the same paused moment.

**Without any change to the contract,** the card can already show every field a package carries today, and outline
what can be pressed. That part is the view's alone.

## What the view must never draw

- **No link made from words.** `model`, `provider_ref`, `says` and `equations` are never searched for a name.
  Only an id in `pieces` is resolved.
- **The library's words never pass for the run's.** A piece's text and declarations are the viewer's library's, at
  the library's revision, and are labelled so. The page never says that the run was computed by the text it shows.
- **No number from the library as the run's.** A parameter is shown only where the package gives it, with its
  source. A default the library states is never shown as the value a part ran with.
- **No model for what the package does not say is modelled.** An entity that no entry applies to says that the
  package states nothing of how it is modelled. A shape, a frame or a model of the viewer's own that is declared an
  illustration says so before anything else.
- **Nothing fetched that a package names.**

## What it changes or removes in revision 2.0

- Five optional fields on an entry of `detail.physical_approximation`: `pieces`, `parameters`, `label`, `reads`
  and `sets`.
- In the name table: the roles of a piece, and the form of a piece's id.
- Rule 12 gains pieces.
- `BODY_MODELS.md` gains the sentence on a press (step 8).
- Nothing is removed. No capability and no code is added.

## Names proposed

`pieces`, with `id` and `role`; the roles `model`, `kind`, `law`, `operator`; `parameters` on an entry, with
`parameter_id`, `value` and `source`.

## Questions for the lead, with the answers

The lead reviewed the proposal as it stood at `c5a1c3899` and answered on 9 December 2026: "reviewed and approved
for revision 2.0, with one ID-grammar fix and one validator detail".

| | The question | The lead's answer |
| --- | --- | --- |
| 1 | May this enter revision 2.0, built with step 8 (body models), before `@3` lands? | Yes. "Carrying IDs only (no links, no copied text), no new capability, and no new failure code is the right design." **One fix to the id's form:** the last word before `@` may hold capitals (`[a-z][A-Za-z0-9_]*`, as the engine's own ids are formed), since a live law of the engine has capitals in its name; the words before it stay `[a-z][a-z0-9_]*`, and the version is a whole number from 0 with no leading zero. |
| 2 | Should the recorder refuse a piece in `cells` that the engine has not registered at recording time? | No. The recorder holds the id's form and rule 12 only, as both validators do. Loading the engine's manifest of declarations imports every law and operator, which the recorder's module deliberately does not; and a recorder "may package saved outputs from an older revision or name a piece outside" that manifest. A driver or a test of the engine may hold its own ids against the registry. |
| 3 | Are `model`, `kind`, `law` and `operator` the right four roles? | Yes: they are the four classes of the engine's manifest of declarations, and match the Laws library and the Engine map one to one. "Keep it to those four." |
| 4 | A parameter's `source` as words with no list of kinds? | Yes: free words, not empty. **A detail for the validators:** where a run and an entry give one parameter, `true` must not pass as equal to 1 nor `false` to 0; judge the kind apart from the value, so that the two validators do not differ. |
| 5 | The reader reads `provenance.source` in the recorder's three forms, and the validators stay as they are? | Yes: the validators read no field of `provenance`; the reader reads it where it has one of the three forms and passes over anything else. |
| 6 | Milestone 0's driver names its rotor's pieces and gives its drag with its source? | Yes: the lane drafts the change on `spatial-replay-20`, and the lead reviews it with the rest of revision 2.0 before promotion. |
| 7 | A drawn part of a body model answers a press with the entity its port binds? | Agreed: and a part of the picture that no port binds says that it is the picture's own. No new field. |

## A component with nothing to press

Added on 9 December 2026, after the answers above, from the owner's question: some of what a run models has no
shape. A rule that turns what a body met into what it does next may be two numbers held for each body. Nothing of
it can be pressed in the scene, and two runs may model the same thing at different detail, one with such a rule
and one with the chemistry the rule stands for. The proposal answers with three things. The first is the view's
alone; the other two are optional fields, which the lead agreed to (answers 8 to 10, below).

### Three ways to reach it, and a list (the view's alone)

- **From what it belongs to.** A press on a body opens its card, and the card lists every entry that applies to
  the body, with or without a shape of its own.
- **From what it gives.** Where a track or an event that an entry applies to is shown (a colour's legend, a
  chart's series, an event's mark on the timeline), a press there opens that entry.
- **From a list of what the run models.** The run's card lists every physical approximation of the run. Choosing
  one opens it and marks in the scene what it applies to.

### A short name for an entry

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `label` | words, not empty | optional, on an entry of `detail.physical_approximation` | A short name for the list of what a run models. Absent, the view shows the entry's `id`. Empty, or not words, it is refused (`detail.field`; answer 8). |

### What a component reads and what it sets

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `reads` | object | optional | What the component takes in: one or both of `tracks` and `fields`, each a list, not empty, of ids the view declares, each once. |
| `sets` | object | optional | What the component determines: one or both of `tracks`, a list of ids the view declares, and `event_kinds`, a list of kinds of event in an event's form (`<namespace>.<word>`; rule 12 holds for a kind in `cells`), each list not empty and each entry once. |

- **They say which way.** `applies_to` says what an entry speaks of, and no direction. `reads` and `sets` say what
  goes in and what comes out, so that a card can draw the component between the two, and can join one entry to the
  next where a track one sets is a track the other reads.
- **Every value on such a picture is a recorded one.** What is read and what is set are tracks, fields and events
  of the run, so the picture at the time shown carries their saved values, or values between saved times by each
  track's own policy.
- **Nothing else is held.** A component may read what it sets (a state it carries from step to step), and two
  entries may set one track (two contributions to one sum). The validators hold that each id is declared and
  stands once in its list, and no more (`detail.field`).
- **Its form is held** (answer 9): `reads` or `sets`, where present, has at least one of its keys; an empty object
  and a key it does not have are refused (`detail.field`).
- **A field that is given by a rule has no track,** so `reads.fields` names it by the field's id. A field on a
  grid, and an exchange, are set through their tracks, in `sets.tracks`.

A rule of two numbers, in invented numbers, in a package that carries `example`:

```json
{"id": "response", "label": "Response to the level met",
 "applies_to": {"entities": ["body-0"], "tracks": ["level-met", "quick", "slow", "drive-setting"]},
 "says": "The body compares the level it met just now with the level it met over the last seconds, and sets its drive by the difference.",
 "resolved": ["A quick average of the level met", "A slow average of it", "The drive's setting"],
 "eliminated": ["The chain of reactions the two averages stand for", "What that chain would cost the body"],
 "reads": {"tracks": ["level-met"]},
 "sets": {"tracks": ["quick", "slow", "drive-setting"], "event_kinds": ["example.setting_changed"]},
 "pieces": [{"id": "example.law.two_average_response@1", "role": "law"}],
 "parameters": [{"parameter_id": "quick_time", "value": 0.25, "source": "Invented: set by the example"},
                {"parameter_id": "slow_time", "value": 8.0, "source": "Invented: set by the example"}]}
```

### Two runs that model one thing at different detail

The contract keeps three kinds of detail apart (section 10.3): how a thing is modelled, how it was recorded and how
it is drawn. Only the last may change with the zoom. So how finely a thing is modelled is stated by each run, in
its entry's `resolved` and `eliminated`, and is never switched by the view.

Two such runs are a comparison of the kind `models` (`COMPARISONS.md`). **Entries of the two runs that have the
same `id` correspond,** as tracks and entities of equal ids do, and the view sets the two beside each other: what
each resolves, what each eliminates, the pieces of each, the parameters of each. An entry that only one run has is
shown as that run's alone.

### How the view would draw it, and what it must never draw

- The list of what the run models, by each entry's label, with what it applies to and its pieces.
- For an entry with `reads` or `sets`: the component between what it reads and what it sets, each with its value
  at the time shown, saved or interpolated; and the next component where a track this one sets is one that reads.
- **No arrow that the package does not state.** An arrow stands only for a `reads` or a `sets`, or for a track
  that one entry sets and another reads. None is inferred from `equations`, from words or from names.
- **A picture of what is read and set is no account of cause.** The card says that the package states what the
  component reads and sets, and nothing of how much one moved the other.
- **Two runs side by side are two statements.** The view never says which model is the better, and never fills
  what one run eliminates with the other run's values.

### Questions 8 to 10, with the answers

The lead answered on 9 December 2026: "All three additions look clean and fit the contract well — approved for
revision 2.0 alongside step 8."

| | The question | The lead's answer |
| --- | --- | --- |
| 8 | `label` on an entry of `detail.physical_approximation`, optional? | Agreed: an optional string that is not empty, the view falling back to the `id` where it is absent; `detail.field` where it is empty or of another type. |
| 9 | `reads` and `sets`, optional, held only to declared ids; are `tracks`, `fields` and `event_kinds` the right three things to name? | Agreed: "those are the right three". `reads.fields` serves a field given by a rule, which has no track; `sets.tracks` already covers a field's and an exchange's tracks beside the kinds of event. Where `reads` or `sets` is present it has at least one key; an empty object and an unknown key are refused (`detail.field`); rule 12 holds for a kind of event in `cells`. |
| 10 | Entries of equal `id` correspond across the cases of a comparison of the kind `models`, with no entry in `pairs`? | Agreed: it "mirrors entities and tracks cleanly", and respects section 10.3's rule that how a thing is modelled never changes with the zoom. |

## Built

**Built, 9 December 2026, on the branch `spatial-replay-20-part-card` made from the lane's integration branch at `ab7c99d46`, and not promoted: the view's side that needs no change to the contract.** `VIEWER_AND_PACKAGER.md`, section 15, has what is built, the address's words and what is owed. A part's card leads with how it is modelled, as the run says it: an illustration said before anything, then each entry of `detail.physical_approximation` that applies to the part (to the whole run, to the entity, to one of its tracks or to one of its shapes), by its id and why it applies, with every field it gives under its own name as the run wrote it, or that the package states nothing of how the part is modelled; then how it was recorded and how it is drawn, its state at the time shown and what is drawn for context. An entry has a card of its own, which marks in the scene what it applies to and, in two runs, sets each run's entry of that id side by side under its run's name, an entry one run alone states said to be that run's. The run's card lists what the runs model and says what made the package where `provenance.source` has one of the recorder's three forms. What can be pressed is outlined under the pointer, and so is what is chosen. A body's card charts its quantities, adds it to a chart of another body's, and steps to the next and the one before of its type. The legend's scale and a chart's series open the entry of their quantity. No field this proposal adds was read then: the card kept a place for the pieces, the numbers as it ran and what a component reads and sets, each empty; they are filled with step 8's data (the third "Built"). Each "never draw" is held by a check with a fault planted. Not built: a press on an event's mark on the timeline, the outline of a face of a sheet and of a point of a curve, and a model of the viewer's on each of many posed bodies (the binding convention binds one).

**Built as data, 9 December 2026, on the branch `spatial-replay-20-body-models` made from `spatial-replay-20` at
`090400216`, with step 8, and not promoted: the fields this proposal adds, as the lead answered them.** The
contract's text has every field and rule (`visualizer/schema/SPATIAL_REPLAY.md`, "Detail", "What models a part"), the
specification sections 10.2 and 10.3.

- **The fields.** `label`, `pieces` (answers 1 to 3), `parameters` (answer 4), `reads` and `sets` (answer 9), on an
  entry of `physical_approximation` only. A piece's id is held to the name table's `piece_pattern`, ASCII alone, with
  the lead's fix of answer 1; its role to the four; each once in its entry; in a package that carries `example`, none
  in `cells` (`name.reserved`). No piece is looked up anywhere (answer 2). A parameter is one the manifest declares
  (`run.parameters`), its value of a kind a run's parameter may have (`run.parameters`, and `value.finite` for a
  number that is not finite), its source words; where the run gives the same parameter, the two are of one kind and
  one value, the kind judged first (answer 4). `reads` and `sets` hold ids the view declares and kinds of event in an
  event's form, rule 12 holding for one in `cells`; an empty object and an unknown key are refused (answer 9). No new
  code: `detail.field` for every other breach. Both validators give one verdict and the same codes on every row and
  every value of the step's sweeps.
- **The five fields are refused on the other two lists** (`detail.field`). "What the validators would hold" said they
  would be refused "as any field of another list is"; that was not so: of the named fields, only `stage` was refused
  on a list not its own, and every other named field of another list was passed over. The five are refused by name,
  as `stage` is (approved by the lead on 9 December 2026); the sentence is corrected where it stands.
- **The recorder** takes them as keywords of `physical_approximation(entry_id, applies_to, says, *, pieces=(),
  parameters=(), label=None, reads=None, sets=None, **words)`, pieces as (id, role) pairs and parameters as (id, value,
  source) triples, and refuses with `RecordingRefused` and the validators' words what they would refuse ("the detail of
  ... is not sound: ..."). It imports no registry of the engine (answer 2).
- **The reader** keeps them, in the spelling the view's card asks for (`VIEWER_AND_PACKAGER.md`, section 15;
  `src/spatial/modelled.js`): `pkg.source()` the recorder's three forms of `provenance.source` or null (answer 5);
  `run.modelledBy(entityId)` the entries that apply to an entity, its tracks or its shapes, each with which;
  `run.modelledEntry(id)` one entry (the card's `run.entry`, a name a run's manifest entry holds already);
  `run.entitiesOfType(type)`; `run.physical()` every entry in the run's order with its pieces, its numbers (each with
  the manifest's declaration), what it reads and what it sets; `run.parameterOf(id)`; and `pkg.modelPairs(id, cases)`,
  two of a comparison's cases (its first two where none are named), their entries of one id paired and those only one
  run has (answer 10).
- **Milestone 0's driver** names its rotor's pieces, the model and the kind its sentence names
  (`cells.model.resolved_pump_tissue@3`, `cells.kind.transporter@1`), and no law, since its sources name no law of the
  rotor's own; and gives the drag as it ran, the run's own, with its source (answer 6). Drafted by the lane in a commit
  of the engine's files alone, for the lead's review, and approved as drafted by the lead on 9 December 2026, with the
  mend of the tools' validator's crash on a body model; recorded again as
  `visualizer/tests/engine-packages/m0-free-rotor-lane-5`.
- **The fixtures.** `driven-shaft`'s rule names two pieces (a model and a law, in the invented namespace) and its two
  numbers as it ran, reads the torque and sets the speed and the heat; its run-wide entry is a component with no shape,
  the drive, with a label, which reads the angle, sets the torque and the work, and says the kind of event
  `example.torque_set`. `comparisons` gives an entry of one id, `shaft-model`, in every run, and one, `inertia`, in
  the run with inertia alone, so that two models pair. `bodies-in-medium` gives four that apply to all its bodies,
  among them a component with no shape that reads the level each body met and sets its drive. Each sentence has a
  breach row in the suite, both ways where the kind is judged before the value.

**Built, 9 December 2026, on the branch `spatial-replay-20-many-bodies-2` made from `spatial-replay-20` with step 8 as data merged, and not promoted: the view's side of the fields step 8 adds.** `VIEWER_AND_PACKAGER.md`, section 17.3. A part's card and an entry's own card show each entry's pieces with their roles, resolved only from `pieces`, by their ids as written, in the viewer's own Laws library (a declared piece or a model; never through the library's table of moves): one it holds by the library's label and kind, with what it declares, beside the words that they are the library's at the revision of the declarations it was read from, a press from its card in the Laws library and its places on the Engine map; one it does not hold as its id, said not to be held. The part's numbers as it ran, each by the manifest's label and unit with the entry's value and source. What a component reads and sets, drawn as the entry states it, each value the reader's at the time shown by its track's own policy and following the playhead, the next component where another entry reads a track it sets, and the words that it is no account of cause. Beside the run's words, what the run names as its source (`pkg.source()`). The list of what the runs model by each entry's `label`; two runs of a comparison of the kind `models` side by side as the reader pairs them (`pkg.modelPairs`). The way back: a visit from a piece to the Laws library or the Engine map keeps the page's address as an entry of the browser's history, so that the browser's back returns to the same run, time and part. The view's workarounds for the reader's calls are gone. Each "never draw" has a check with a fault planted. Brought level on 10 December 2026 (`spatial-replay-20-many-bodies-3`): a row of a model with no piece of its own (a fuel kind) is said as the library says it, a row of its model in its role, its card in the Laws library a press away; every fact of the card that is a value at the time shown follows the playhead, written again in place where it changed. Not built: a press on an event's mark.

**Built, 10 December 2026, on the branch `spatial-replay-20-motor` made from `spatial-replay-20` at `fb25a452f`, and not promoted: the owner's sentence whole, on the card's side.** `VIEWER_AND_PACKAGER.md`, section 17.7, has what is built. With the run paused, a press on a motor opens the card of the turning part whose foot it is (the press is the models' hand's, 17.6): how it is modelled in the run's own words, with its pieces resolved in the viewer's Laws library and Engine map, its numbers as it ran and what it reads and sets, as for any part; then its state at the time shown, each the reader's value with how it was got (its angle, its state of categories, and each quantity its body's entry places at `motor`), following the playhead; then what the picture draws at its foot, said to be the viewer's own illustration of the organism's machine, from its own file, every size the file's and none the run's, with the parts that turn by the part's recorded phase and those that stand, each by its file's label, or why no motor is drawn there. Where the run names the organism and the page's own Machines catalogue has its machine, the card offers it in the Machines tab, labelled as the viewer's own illustration and not the run's; the press is a visit, and the browser's back returns to the same package, comparison, run, time and part, its card open, and to the species the page showed. Each "never draw" of the card's side (the body's card for a press on its motor, a card of the Machines side as the run's, a size of the machine's file as the run's, a state left at the time the card was drawn) is held by a check with a fault planted.

## Not in this proposal

- **What a part is coupled to, as kinds of relationship between entities** held to a list. A relationship's kind
  is free words today, but for a junction's two. What a component reads and sets ("A component with nothing to
  press") covers what goes in and what comes out without it.
- **Which declared variable of a piece a track records,** so that a value could stand beside the piece's own sign
  and meaning.
- **A drawn stand-in to press** for a component with no shape: a patch on a body that opens the component's card.
  It would draw a structure the run does not have, and is left out.
- **Equations in a typeset form.** They stay words; the library's page of a piece holds its mathematics.
- **A status of evidence for each part** (section 10.4's three). `evidence` stays words.
