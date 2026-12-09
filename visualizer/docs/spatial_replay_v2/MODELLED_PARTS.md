# Spatial replay v2: what models a part, a proposal

Proposed by the lane on 9 December 2026, at the owner's request. Nothing of it is built. It would add two optional
fields to a view's physical approximations and one sentence to body models, in revision 2.0, before the formats
`@3` land on main. Whether it enters revision 2.0, and where in the approved order, is the lead's to say (question
1). The numbers and names in its examples are invented.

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
| How a part is modelled, in words | `detail.physical_approximation[]`: `says`, `model`, `equations`, `validity`, `evidence`, and the lists `resolved`, `eliminated`, `assumptions`, with `applies_to` naming entities, tracks and shapes | Their form (`detail.field`) | `says`, `model` and `validity`, under "How it is modelled". The other five are carried and not shown |
| Where each thing drawn comes from | `origin.kind` on every track, frame, shape and event | The kind (`origin.kind`). `provider_ref` and `says` are not read | The kind, with `provider_ref` and `says` as words |
| What a part is | An entity's `type`, in a namespace; a type in `cells` is one the engine registered (rule 12) | Yes | Its label |
| A run's settings | The manifest's `parameters` and each run's values (`COMPARISONS.md`) | Yes | On the card and in a comparison |
| What made the package | The manifest's `provenance`, where the recorder writes `source` in one of three forms: a frozen snapshot by its identity, a checkout with no snapshot, or a producer that ran no Cells engine by its code's name and revision | Not read | Not shown |
| The part's state at a time | Its tracks | Yes | Its values at the saved time, and charts |

So the page can already say much of how a part is modelled, and shows less than it carries. Showing the rest needs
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
| `pieces[].id` | namespaced id with a version | required | `<namespace>.<name>@<major>`: lower-case words joined by dots, then `@` and a whole number from 0. Once within its entry. |
| `pieces[].role` | `model`, `kind`, `law` or `operator` | required | What the piece is among the code that computes the part: the whole composed model, a kind of thing with state, a law a kind or model applies, an operator that acts on a schedule. |

- **The entry still says it in words.** `says` stays required, and `model` stays allowed: a reader that knows no
  piece still reads the sentence.
- **The engine's own names** (rule 12) extend to pieces: a package that carries `example` names no piece in the
  namespace `cells`, as it names no entity type or event kind there (`name.reserved`).
- **Whether a named piece exists is not a validator's to hold.** Three rules the contract has already decide it:
  both validators give one verdict, and one of them runs in a browser; the contract's module imports the standard
  library only; and the published registry equals the engine's name table, which is fixed for a revision, while
  the engine's pieces change at every landing. So both validators hold an id's form, and nothing more. *Question
  2* asks whether the recorder, which runs beside the engine, should refuse a piece the engine has not registered.
- **`provider_ref` stays words that are not read.** A producer that wrote a piece's id there writes it in `pieces`
  as well.

### A part's numbers as it ran

An entry of `detail.physical_approximation` may give `parameters`:

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `parameters` | list of objects | optional; where given, not empty | The numbers the pieces ran with, for what the entry applies to. |
| `parameters[].parameter_id` | id | required | A parameter the manifest declares (`parameters[]`: its `label` and `unit`). Once within its entry. |
| `parameters[].value` | a number, words, or `true` or `false` | required | As a run's parameter is: a number is finite (`value.finite`). |
| `parameters[].source` | words | required | Where the number comes from: a measurement and its reference, a fit and what it was fitted to, a setting of the experiment, an assumption. |

- **One declaration, two places a value may stand.** The manifest declares a parameter once. A run gives a value
  where the cases of a comparison differ by it; an entry gives a value where it belongs to a part. Where a run and
  an entry of that run give the same parameter, the two values are equal. Two entries may give one parameter
  different values, each for its own parts.
- **`source` is words, and no list.** The engine's own registry of species states where a standard potential
  comes from as a source in words, with its reference conditions. A list of kinds here would be the lane's
  invention. *Question 4* asks whether the lead wants one.
- **What changes in time is not a parameter.** A setting that is switched during a run is a track of origin
  `prescribed`, with its events, as today.

### The revision a run was made at

Nothing new. The recorder already writes `provenance.source` in one of its three forms. The reader would read it
where it has one of those forms and pass over anything else, so that the page can say "made from a frozen snapshot
of revision …", "made from a checkout: the engine's source is not named" or "made by … at revision …". The
validators stay as they are and read no field of `provenance` (question 5).

### A press on a part of a body model

`BODY_MODELS.md` binds a body's entity, and each of its turning parts' entities, to the ports of a viewer's model.
One sentence is missing, and this proposal adds it to step 8: **a part the viewer draws answers a press with the
entity its port binds, and what the model draws that no port binds is the picture's own and says so.** It needs no
new field.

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
  refused, as any field of another list is (`detail.field`).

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

- Two optional fields on an entry of `detail.physical_approximation`: `pieces` and `parameters`.
- In the name table: the roles of a piece, and the form of a piece's id.
- Rule 12 gains pieces.
- `BODY_MODELS.md` gains the sentence on a press (step 8).
- Nothing is removed. No capability and no code is added.

## Names proposed

`pieces`, with `id` and `role`; the roles `model`, `kind`, `law`, `operator`; `parameters` on an entry, with
`parameter_id`, `value` and `source`.

## Questions for the lead

1. **Its place.** May this enter revision 2.0, built with step 8 (body models), before `@3` lands? It changes what
   a package may hold, so it is cheaper before the formats land than after.
2. **Whether a piece exists.** The proposal has both validators hold an id's form only, for the three reasons
   above. Should the recorder, which runs beside the engine's registry, refuse a piece in `cells` that the engine
   has not registered at the time of recording?
3. **The roles.** Are `model`, `kind`, `law` and `operator` the right four, as the engine's own classes of
   declared pieces?
4. **Where a number comes from.** `source` as words, with no list of kinds: or does the lead want a list?
5. **The source's revision.** The reader reads `provenance.source` where it has one of the recorder's three forms,
   and the validators stay as they are: or should the validators hold its form?
6. **Milestone 0's package.** Its driver would name the pieces of its rotor and give its drag with its source, in
   place of the model's id in words. That file is the lead's; the lane would draft the change.
7. **A press on a part of a body model:** the sentence above, in step 8.

## Not in this proposal

- **What a part is coupled to,** as kinds of relationship held to a list, so that a card could draw what goes in
  and what comes out. A relationship's kind is free words today, but for a junction's two.
- **Which declared variable of a piece a track records,** so that a value could stand beside the piece's own sign
  and meaning.
- **Equations in a typeset form.** They stay words; the library's page of a piece holds its mathematics.
- **A status of evidence for each part** (section 10.4's three). `evidence` stays words.
