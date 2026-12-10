# Spatial replay v2: many bodies in compact form, a proposal

From the visualizer lane, 7 December 2026. **A proposal then; part of the contract at revision 2.0.**

**Where it stands.** The engine's lead answered its six questions on 7 December 2026, each as proposed, and four of
the answers add to it. Each answer stands under its question ("Questions for the lead, with the answers"), what they
add is listed ("What the answers add"), and each addition is written into the text where it belongs, so that this
document reads as what is agreed. The lead also gave the number: this proposal is for revision 2.0 of the contract,
which takes its breaking changes in one cut. A package of revision 2.0 writes its formats as `@3` and its
`schema_version` as `3.0.0` (the lead's ruling on versions, 7 December 2026; `NEXT_REVISION.md` has it in full).
Nothing of it was built then; it is built ("Built", below) and is part of revision 2.0. The owner said on 7 December
2026 that no backward compatibility is owed at this stage, so this proposal changes revision 1.6 where that is
cleaner, and says where. It also designs what the lead's answer 11 on surfaces left for later: the cells and
junctions of a large sheet as typed arrays (`SURFACES.md`, "The lead's answers"). The lead answered that this is the
compact form that answer meant (answer 10). `NEXT_REVISION.md` places it among the others.

**Built, 9 December 2026, on the lane's branch of revision 2.0: the end of `index_maps.entity`**
(answer 12, with step 4 of `NEXT_REVISION.md`, on the branch `spatial-replay-20-storage`, for `spatial-replay-20`). No
array of any track maps its entity axis: a place along it is the track's own `entity_ids`, in order. Both validators
refuse an index that still gives the map (`array.descriptor`), and the recorder, the packager and the fixtures' tool
write none. The rest of this proposal, populations themselves, is step 5's and is not built. (Its first half is built
since, below: "Built, 9 December 2026 ... populations as data".)

**Built, 9 December 2026, on the lane's branch of revision 2.0: the first half of step 5, populations
as data, drawing nothing.** Built as this document holds it, with answers 7 to 9 and 12 and what they add, on the
branch `spatial-replay-20-populations`, made from the lane's local integration branch `spatial-replay-20` at
`5711f4a2d` and merged into it. This document stays the proposal's record: its text below is as it was agreed,
and "Where it stands" above speaks of the day it was written. A large sheet as populations ("A large sheet", answer
10), summaries ("Summaries", answer 11) and all of "How the view would draw it" are the next rounds'. What is built:

- **The contract's data and both validators** (`src/cells/records/spatial_replay_validate.py`, `src/spatial/check.js`
  with `src/spatial/package.js`): a domain of the kind `population` and its epochs' tables; a member's id taken
  wherever an entity's is; a track and a shape of a population; rule 18's one exception; `populations@1` by presence,
  and `lifetimes@1` where a member is born or retired within the run; the limit of 524,288 members an epoch. The three
  codes "What the validators would hold" names for these are built: `population.table`, `population.track` and
  `population.shape`; and `entity.id`, `lifetime.sample`, `domain.field`, `frame.track` and `capability.undeclared` say
  more than they said. The names of a large sheet and of a summary are refused by name, as a later round's (below;
  superseded by the second round, "Built, 9 December 2026 ... a large sheet and summaries").
  The reader's validator reads a table's values in its whole check, as it reads every array's: a document alone holds
  their form. A population all of whose tables are read and sound is held; only a held population gives its members'
  lives and numbers to the checks of a member's id and of a member's samples, so that nothing is said twice of one
  fault. The two give one verdict and the same codes on every package: 55 rows of the table of breaches that both
  read, one at least for each code and for each addition the answers made, and one more at the source level, which
  the tools' validator alone reads; 21 rows of the schemas' breaches; 18 plants of a member's id where the fixture puts
  none, or puts a sound one (below); and the sweeps (`schema/SPATIAL_REPLAY.md`, "Where the two validators differ"),
  among them every value of the fixture's tables made wrong in turn, which the sweeps of documents never reach.
- **The recorder** (version kept, as steps 2 to 4 kept it; promoted as 0.4.0) takes a population as "What a
  producer would write" shows: a `Domain` of the kind `population` with each epoch's table by its id, and a `Track`
  that names `population_id`, its arrays one for each epoch by its id. It masks each member outside its life, from
  the table; works out `populations@1` and `lifetimes@1`; and refuses with words (`RecordingRefused`), before
  anything is written, a mask of the producer's that gives a member a value outside its life (its rows as the
  stream's cuts give them: a row at a cut that `at_boundary` gives to the segment on the other side is masked in
  this one, so a member born or retired at the cut is written; B5 of the lead's review, 10 December 2026), a table the
  validator's own rules refuse (`table_wrong`, `tables_wrong`: numbers out of order or used twice, a flag other than
  0 and 1, a birth not before its death, a member its own parent, a member alive at no time of its epoch, two lives
  for one member), a pair of columns given half, a track of a population that the validator would refuse, a member
  named on a track that no table lists, and each name of a later round. Two thousand bodies are one declaration and
  one shape: the producer's guide's sixth example records them so, and its test runs it as printed, holds that the
  view the recorder wrote gives one entity, one domain and one shape, and reads the bodies back by hand. That view is
  5.3 KB. A view does not grow with the members: the fixture's is 9.7 KB at 2,000 and 9.8 KB at 524,288.
- **The packager** carries a population's tables as static arrays and cuts its tracks' arrays at the rows of any
  track's. Nothing it writes for a source without a population changes, so its version stays 0.3.0 and its code is
  not changed.
- **The reader** keeps each held population's tables as the typed columns of the resource they lie in, with no copy,
  and no object for a member: `run.population(id, time)` gives the table in force (`numbers`, and each other column
  given), `run.member(id, time)` one member by its id (its epoch, its row, whether it is alive, its birth, death and
  parent), `run.entitiesAt(track, time)` on a population's track every member's state at once as one typed array, its
  `numbers` the table's own column and `valid` 1 where a member is alive and given, and `run.sample(track, time,
  side, { entity })` one member's value by its id, on the population's track or on a track of its own. A direction
  between two samples, on any track of entities that `entitiesAt` reads and not only a population's, is blended into
  the track's buffer in place (`arcInto`, beside `arc` and `slerp` in `src/spatial/math.js`, the same operations in the
  same order and so the same bits), where before each entity's arc made a few small arrays: 26 ms and not 559 ms for
  524,288 headings on the lane's machine. The bits were compared outside the suite, on 40,004 pairs of directions and
  of quaternions (near, near opposite, the same, opposite, with signed zeros); the suite's own reads of directions
  between samples hold it as they held `arc`.
- **The fixture `populations`:** eight bodies over two epochs, in invented numbers and neutral names, with a birth, a
  retirement, a division into two new members with their parent, a member born late with none, three tracks of the
  population (places, headings, sizes), one heading glyph for all, and two members followed at a finer step on a pose
  track of their own that drives a frame for each, each with a capsule. Its maker's option `--members` writes it at
  another size, 2,000 or 2<sup>19</sup> (524,288), for measuring; those are never committed. No other fixture changes,
  and Milestone 0's package is not recorded again: nothing it writes is new or required.
- **The documents:** the contract's text (`schema/SPATIAL_REPLAY.md`, "Populations"), the schema files and the
  registry, the specification (sections 6.1, 6.2, 7.2, 8.3 and 12.6), `AMENDMENTS.md`, `NEXT_REVISION.md`'s rows, and a
  sixth example of the producer's guide, two thousand bodies, one of which divides, run as printed by its test.
- **The view was not changed by this round.** It drew no population then, and refused a package that requires
  `populations@1` in words ("This viewer does not play populations@1 yet, which the package requires."). It draws
  populations since the view's side of step 5 ("Built, 9 December 2026 ... a population drawn", below).

**A member's id, where it is taken** (answer 7). Each place of a package where an entity's id is taken, whether it
takes a member's id now, whether anything reads it there beyond the check, and what refuses a wrong one. A member's
id is taken by its form, `<population>:`, the id of a population the view declares and a colon; whether its number is
written the one way, and, once the population is held, stands in one of its tables, is held once, as `entity.id`,
whatever the place. The view reads a member's id where it draws a population, a shape's among them (below). "Held" is
by the fixture `populations` (sound) or by a plant of a member in a table, one in none and one written `bodies:04`,
each with one verdict and the same codes from both validators.

| Where | Takes a member's id | Read beyond the check | Held by | A wrong one is refused by |
| --- | --- | --- | --- | --- |
| A track's `entity_ids` (a member's own track) | Yes | Yes, by the reader: `run.sample` and its kin by the member's id, its samples held to its life (`liveAt`) | The fixture; rows of the table of breaches | `entity.id`; an id of no entity and of no member's form, `track.entity` as before |
| A shape's `entity_id` | Yes | Yes, by the view: a followed member's own shape, drawn from its own tracks and not again by its population's | The fixture; plants | `entity.id`; otherwise `representation.field` as before |
| A curve's `entity_id` (a member's own curve) | Yes | Only as an entity's: the curve's life is its entity's | Plants | `entity.id`; otherwise `domain.field` |
| A surface's `entity_id` (a member's own skin) | Yes, by the same line of code as a curve's | As a curve's | Not planted on its own | `entity.id`; otherwise `domain.field` |
| A field's `entity_id` (its medium) | Yes | No | Plants | `entity.id`; otherwise `field.field` |
| A relationship's `from` and `to` (a daughter's `descends_from`) | Yes | No | The fixture; plants | `entity.id`; otherwise `relationship.field` |
| An event's `entity_ids`, in the view or its events file | Yes | No: carried as words | The fixture; plants | `entity.id`; otherwise `event.field` |
| What a declaration of detail applies to (`applies_to.entities`) | Yes | No: carried as words | The fixture; plants | `entity.id`; otherwise `detail.applies` as before |
| The entities a comparison pairs (`pairs`, in the manifest) | Yes, by its form alone: its number is not held there | No | Not exercised: no fixture compares runs with a population | `comparison.pair` for an id of no entity and of no member's form |
| A population's own `entity_id` | No: the bodies as a whole are a declared entity | | A row for a declared entity of another instance kind; a member there is not exercised | `domain.field` |
| A surface's `face_entity_ids` | No: a face's entity is declared | | Not exercised with a member | `surface.entities` |
| A population of junctions' `from_entity_id` and `to_entity_id` (the second round) | No: a constant end is one declared entity | | Rows of the table of breaches, a member there and an entity not declared | `population.table` |
| A large sheet's faces (`face_population`, the second round) | Its members, each by its row, not by an id | Yes: `faceNumbers` | The fixture `junctions-compact`; rows | `surface.entities` |
| An entity's own `id` | No: no declared entity has a member's form | | A row of the table of breaches | `entity.id` |
| The reader's own calls: `run.member`, `run.sample` with `{ entity }` | Yes | Yes | The reader's test, by hand | Unavailable, with words: no such member |

**The mark between the two parts, settled: the colon stands** (answer 7). Checked against the viewer's own code,
with the view not changed: the address grammar of the charts (`series = track [ "@" entity ] [ "/" member ] [ "~"
worked ]`, `src/charts/request.js`) keeps eight marks for itself, `;`, `(`, `)`, `,`, `@`, `/`, `~` and `!`, and no
colon; its check of an entity's id already takes `bodies:17` and refuses `bodies:017`. A pick's id
(`spatial:<run>:<entity>`) takes the entity as all that follows the run's id, and gives `bodies:17` back whole; a
point's (`spatial-point:<run>:<track>:<point>`) likewise. A path (`path=<mode>@<entity>`) takes all that follows its
first `@`. A field's address uses a colon only inside the value of `ends`, never beside an entity. Of the ids of the
view's picks (`src/lenses/spatial_ids.js`), an entity's and a point's take the id as their tail, and a face's and a
place of a field's carry no entity's id. Elsewhere in the view's code (`src/lenses`, `src/charts`, `src/ui`), a colon
is split on only in a field's `ends` and in the charts' check of a member's form; the other splits on a colon are of
other tabs' own ids. Each of the grammars and ids above was run on member ids, and each read the id back as written,
through an address encoded and read again. No change to the view, and no new mark, is needed.

**What it measured** (the lane's machine, its processors 12 to 15 and 28 to 31, shared with other work; local disk;
measured once; the fixture written with `--members`, packed with a target of 4 MiB). Each member has a place and a
heading at 64 bits and a size at 64 bits, each with a mask of a byte: 59 bytes at a saved time. The table is 27 bytes
a member, as "The sizes, for three cases" says. The three cases' numbers of members are measured, and the limit; their
numbers of saved times are not: the fixture has nine, in two segments, and not 500, 1,000 or 2,000. What a frame
fetches and holds is a resource or two of rows about the playhead and the table in force, which a longer run does not
change where a resource holds one row (from 35,546 members with these three tracks; past 71,089 a row is itself more
than 4 MiB). Below that a resource holds as many rows as fit in 4 MiB: at 2,000 members, 35 rows of a long run, so that
a frame would fetch about 4 MiB and not the 589 KB measured here. Against "The sizes, for three cases": an epoch's
table is as predicted, 27 bytes a member (53,946, 539,946 and 5,399,946 bytes for 1,998, 19,998 and 199,998 members);
a saved time is 59 bytes a member here where that table counts 57 (a size at 64 bits, in place of a number at 32 bits
and a category in a byte), 11.8 MB at 200,000 against its 10.9 MiB.

| Members (an epoch's most) | 2,000 | 20,000 | 200,000 | 524,288 |
| --- | --- | --- | --- | --- |
| Written, packed (s) | 0.16, 0.19 | 0.70, 1.24 | 6.0, 11.8 | 15.8, 31.2 |
| The play package | 1.33 MB | 12.9 MB | 128.9 MB | 337.7 MB |
| A resource of the population's tracks | 589 KB, five rows | 3.54 MB, three rows | 11.8 MB, one row | 30.9 MB, one row |
| The run's static resource (both epochs' tables) | 108 KB | 1.08 MB | 10.8 MB | 28.3 MB |
| Checked whole: the tools' validator, the reader's (s) | 0.10, 0.13 | 0.56, 0.59 | 4.9, 3.9 | 12.9, 10.5 |
| The reader, the first frame: fetched, then made ready, then the three tracks read | 701 KB; 6 ms; 7 ms | 4.6 MB; 21 ms; 22 ms | 22.6 MB; 61 ms; 97 ms | 59.2 MB; 160 ms; 209 ms |
| Between two samples, each track blended again (places, headings, sizes) | 0.3, 0.3, 0.1 ms | 0.9, 1.0, 0.6 ms | 6.7, 10.0, 5.3 ms | 15.8, 25.8, 13.0 ms |
| The reader's heap after four frames; its typed arrays | 6.1 MB; 1.6 MB | 6.2 MB; 12.9 MB | 6.2 MB; 69.8 MB | 6.2 MB; 152 MB |
| Held after four frames, two epochs (the store) | 1.29 MB | 10.5 MB | 46.2 MB | 90.2 MB |

- **No object for a member.** The reader's heap is 6.1 to 6.2 MB at every size: what grows is the typed arrays over
  the resources fetched.
- **A resource past 4 MiB.** The packager cuts a stream's segment into resources of whole rows of every array of the
  segment, and cannot cut a row. With three tracks of 59 bytes a member, a row passes 4 MiB above 71,089 members (and a
  row of places alone above 174,762, as "The limit proposed" says): at 2<sup>19</sup> each resource is one row, 30.9
  MB, 7.4 times the target. The run's static arrays, every epoch's table among them, are one resource, carried whole:
  28.3 MB at the limit, all of it fetched for the first frame though one epoch's table is 14.2 MB. So a frame at the
  limit fetches 59.2 MB and the store held 90.2 MB, past the 64 MiB that "The limit proposed" counts on. Rows cut along
  the entity axis, and a static resource for each epoch, are the remedies; neither is proposed here, and the lead may
  want both measured before the limit is kept ("For the lead", below).
- **Not measured here:** the draw on a graphics card and a pick, measured since by the view's side ("Built, 9 December
  2026 ... a population drawn", below); and a fetch over a network.

**The choices the building made, each the lane's, confirmed as built by the lead on 10 December 2026 (O16).** Where
this document marked a choice "open to the lead", it is built as the document makes it, and the mark is turned to the
lead's answer. These are new:

- **The completeness of a table** ("Who is in an epoch's table": every member alive at some time in it): a member
  that one epoch's table gives a life that reaches into another epoch is refused where that epoch's table does not
  list it, under `population.table`.
- **The limit** of 524,288 members an epoch is held under `domain.field`, as an epoch's other counts are.
- **A finite birth or death** (answer 8, which names `population.table`): no array of the contract holds a value that
  is not finite, flag or not, and every validator says so as `value.finite` when it reads the array. So a table's
  birth or death that is not finite is `value.finite`, and `population.table` is never reached to say it.
- **A track with neither `entity_ids` nor `population_id`** keeps today's code, `track.entity`, and a shape with
  neither `entity_id` nor `population_id` `representation.field`; one with both is `population.track` or
  `population.shape`.
- **The whole of `<population>:` is a member's form.** An id that begins with a declared population's id and a colon
  is a member's id wherever it stands, and one whose rest is not a number written the one way is `entity.id`.
- **A surface's `face_entity_ids` take declared entities only**: a member there is `surface.entities`. The faces of a
  large sheet are the next round's `face_population`.
- **The codes of a later round's names:** `summary` on a quantity is `quantity.field`; `face_population` on a
  surface's epoch is `surface.entities`; `joins`, `from_entity_id`, `to_entity_id` and the columns `from`, `to`,
  `seam` and `has_seam` are `population.table`. Each is refused as not read yet, by its name. (Superseded by the
  second round: each is read since, and a summary's problems are `quantity.summary`.)
- **What a population's `of.type` may be:** a type of the namespaced form, held as an entity's type is (`name.reserved`
  for a name in the engine's namespace that the engine has not registered, or in a package of invented numbers).
- **A population's shape:** never a static `position`; placed by exactly one of `position_track_id` and
  `pose_track_id`; a heading glyph follows a `direction_track_id` of the population, as an entity's always does.
- **A frame driven by a population's pose** is `frame.track`, said of the frame; the pose that gives `frame_ids` is
  `population.track`, said of the track.
- **A member in a comparison's pair** is taken by its form alone: a manifest is held before any table is read.
- **The last epoch, ending at `null`,** holds the run's end, so that a member born at the run's last time is alive in
  it.
- **The recorder's version was kept** (promoted as 0.4.0), and the packager's 0.3.0, as earlier steps kept them.
- **The new fixture is swept outside the suite** (every value of its play documents, and every value of its tables),
  as steps 2 and 3's were, and is not among the nine packages the suite itself sweeps.

**For the next builder, who draws a population.** The reader's calls are those above. `run.entitiesAt(track, time,
side)` on a population's track answers `{ status, epoch, count, width, numbers, values, valid, population, ... }`;
`values` holds `width` numbers for each member in the table's order (`numbers[k]` is the member at place `k`, its id
`<population>:<numbers[k]>`), and `valid[k]` is 1 where the member is alive at the time on the side and its sample is
given. On a saved sample `values` is a view over the store's chunk; between two samples, the track's own buffer, made
once for the entry; both are written anew at each call, so a caller that keeps them copies them. Nothing that grows
with the members is made for a call. A shape of the population names its tracks; a member followed closely has a
shape of its own (`entity_id`), which the view draws from its own tracks and not a second time as a member
("The followed few"). The view's list of what it draws (`DRAWS`, in `src/lenses/spatial.js`) gains `populations@1`
when it draws one.

**For the lead, answered on 10 December 2026.** Confirmation of the choices above: confirmed as built (O16). The
limit of 2<sup>19</sup> stays provisional (the lead, 9 December 2026), with resources of 30.9 MB at it; rows cut
along the entity axis and a static resource for each epoch are not built.

**Built, 9 December 2026, on the lane's branch of revision 2.0: the second half of step 5, a large
sheet and summaries as data, drawing nothing.** On the branch `spatial-replay-20-sheet-summaries`, made from
`spatial-replay-20` at `34d229972` and merged into it, with answers 10 and 11 and what they add. What the first
round refused by name as a later round's is now read: each of those refusals, its rows of the table of breaches and of
the schemas' breaches, and the recorder's row, is replaced by the rules below and rows for each, not dropped.

- **A large sheet, in both validators, code for code** ("A large sheet" in `schema/SPATIAL_REPLAY.md` has the rules): a
  surface's epoch that names `face_population: {domain_id, epoch_id}` in place of `face_entity_ids`, face *f* the
  population's row *f*; a population of junctions that says `joins`, with its columns `from` and `to`, `seam` and
  `has_seam`; a constant end, `from_entity_id` or `to_entity_id`, each end given exactly one way; a quantity of junctions
  on the junctions' rows, `directed` as built. The lead's two checks are built: a surface's `face_count` is the
  population epoch's `member_count` and its time lies inside that epoch's (`surface.entities`), and two ends in one
  population are two members (`population.table`). Both forms of a sheet pass, and one surface's epoch gives its faces'
  entities one way. The reader's validator holds a face's member alive throughout its epoch, a face id across epochs, and
  an end against the population it joins, in its whole check, once the tables are read; both hold a surface listed
  before its population, and junctions before the cells they join (a sound variant and rows in the other order).
- **Summaries recorded over a population, in both validators**: `summary: {population_id, statistic, of_track_id, q,
  where}` on a quantity of the population's own entity; the statistics as a table in the name table
  (`summary_statistics`); `where` a box or a category; a distribution's bins its quantity's members, half open, in order
  and not overlapping. The code the document names, `quantity.summary`, is new.
- **What the validators hold of a summary's numbers, and what they do not.** They hold the declaration above, and of the
  numbers only what any quantity's values are held to: finite, masked where missing, each chunk's least and most. They
  never work a count, a mean or a bin out again from the members' rows, though both may be in the package: "What the
  validators would hold" chose so ("Neither validator would hold ... that a recorded summary is what the members give"),
  and this is built as it chose. A summary whose numbers are not its members' passes both. Agreed by the lead on 9
  December 2026: a summary is checked for its form, its domain and that its numbers are finite, and no more. What
  working them out again would have cost, measured on the fixture `populations` at 2,000 and 524,288 members (its count
  in a box, its mean size and its five bins, at every saved time; the lane's machine, processors 12 to 15 and 28 to 31
  shared with other work, once):

  | Members | What must be read, each saved time | The tools' validator (Python, standard library), each saved time | The reader's validator (typed arrays), each saved time |
  | --- | --- | --- | --- |
  | 2,000 | 68 KB: the places, the sizes and their masks | 4.9 ms | 2.1 ms |
  | 524,288 | 17.8 MB | 1.23 s | 0.26 s |

  Both agree with the numbers the fixture records, at each of its ten saved rows. Over a run it scales with the saved times: at
  524,288 members and 2,000 saved times, the case "The sizes, for three cases" calls large, 35.6 GB read and about 41
  minutes in the tools' validator, where its whole check of the fixture today takes 14 s. That is the cost of the choice
  not taken; a validator that worked summaries out again would also have to say which rows a run that saved every tenth
  member summarised, which it cannot.
- **The recorder** (version kept, promoted as 0.4.0) takes both as "What a producer would write" shows: a surface's
  epoch with `face_population`, a population `Domain` that joins another with its end columns, constants and seam,
  and a quantity whose `quantity` gives `summary`. It works out `junctions@1` where a population joins another, and
  refuses with words, before anything is written, what a validator would refuse: an end given no way or both ways,
  two ends at one member, an end no number of the population joined, a constant end that is no declared entity, a
  surface's epoch of another number of faces than its population's epoch has members, outside it, or with a member
  not alive throughout it, faces named both ways, and a summary that is not the contract's. Its test gains a sheet
  whose cells are a population and three summaries, each written, six new rows of refusals, and its two rows that
  refused a large sheet and a summary by name rewritten to what they now find wrong.
- **The packager** carries both as it is: a seam is a static array of the run, and a summary a quantity. Its code is not
  changed and its version stays 0.3.0.
- **The reader** keeps them with nothing made for a face or a junction: `run.surface(id, time)` gives a large sheet's
  `facePopulation` ({ population, epoch }) and `faceNumbers`, the table's own column of numbers (face *f* is
  `<population>:<faceNumbers[f]>`), beside the faces as before; `run.population(id, time)` gives a population of
  junctions' columns `from`, `to`, `seam` and `has_seam` typed, and `joins`, `fromEntity` and `toEntity`; `run.member(id,
  time)` of a junction gives its two ends, each a member's id or the constant entity, and its seam's two places or null.
  A summary is read as the quantity it is (`run.sample`), its declaration beside it on the track (`run.tracks.get(id)
  .summary`, frozen), and a distribution's bins as its members, each with `low` and `high`.
- **The two forms of a sheet, shown equal.** The fixture `junctions-compact` states the sheet of the fixture `junctions`
  through populations: its four cells the population `cells`, named by the surface for its faces; its seven junctions
  three populations that join it (five between two cells, the fifth with its seam; one from the bath, its first end the
  constant `bath-0`; one to the node, its second the constant `node-0`). The junctions test reads both side by side at
  six times, saved and between two, and holds them the same: the surface's vertices and what joins what, each face's
  entity (`cell-k` and `cells:k`), each junction's two ends and seam, and the values of the cells' amounts, the flows,
  the differences, the flows of each member, the vectors and the categories of the junctions, and the bath's, the
  node's and the sheet's.
- **The fixture `populations`** gains three summaries whose numbers are its members' own: how many bodies lie in a box,
  the mean of their sizes, and their sizes in five bins `[k, k + 1)`. They are appended: its other arrays are the same
  bytes and its other tracks the same declarations as the first round's, and its run requires `quantity_members@1` as
  well (the bins are members). A test reads them by hand at two times and between them.
- **For measuring,** the maker's `--cells` writes a square sheet stated as tables (never committed). At 2<sup>19</sup>
  cells a square sheet has nearly twice as many junctions as cells, past the limit of members an epoch: the maker
  states them as two populations, those across x and those across y. Measured once, as above:

  | Cells | The play package | Its static resource; a row of the three tracks | Checked whole: the tools' validator, the reader's | The reader's first frame: fetched; made ready; read | The reader's heap |
  | --- | --- | --- | --- | --- | --- |
  | 19,881 | 2.88 MB | 1.43 MB; all three rows in one resource of 1.42 MB | 0.35 s, 0.15 s | 2.86 MB; 12 ms; 13 ms | 6.1 MB |
  | 524,176 | 75.5 MB | 37.8 MB; 12.6 MB a row | 6.0 s, 1.6 s | 50.3 MB; 177 ms; 64 ms | 6.1 MB |

- **The arc's bits in the suite.** The comparison of `arcInto` with `arc` and `slerp` that the first round held in a
  scratch script is now rows of the test of a heading: 1,212 pairs, equal, opposite, near and nearly opposite, with
  signed zeros and of no length, and two planted faults, each caught.

**Built and not exercised:** that a junction standing in two epochs has the same two ends in both, and a face id
that two epochs list read through members. No fixture has a sheet stated as tables over two epochs, and no row makes one;
both are built in both validators, alike.

**The choices this round made, each the lane's, confirmed as built by the lead on 10 December 2026 (O17).** The
document's own marks are turned to the lead's answers (the names `from_entity_id` and `to_entity_id`, O19, among
them). These are new, each made by holding of the compact form what the explicit form holds, and nothing where it
holds nothing:

- **A face's member alive throughout its surface's epoch**, as a face's declared entity is (`surface.entities`); and a
  face id that two epochs list names one entity, a member where an epoch names a population.
- **`junctions@1` where a population joins another**, as a junction's relationships need it.
- **One pair of ends for a junction in every epoch it stands in**, as its two relationships are one pair; a seam is not
  held across epochs.
- **A constant end is a declared entity, never a member**, as the document says "a declared entity"; `from_entity_id`
  and `to_entity_id` are places that take no member's id.
- **A population does not join itself**, and joins one the view declares; one that is declared and not sound is said
  of itself only.
- **A seam's axes:** `["entity", "end", "xyz"]`, its two places of three numbers after its rows, the end axis not
  mapped (place 0 the first end's side). Its places are in the frame of the surface whose faces are the members joined:
  the surface's own frame, agreed by the lead on 9 December 2026, and held since step 6's second half, with the origin
  the population states once, `seam_origin`, required where a seam's columns are and only there (agreed by the lead on 9 December 2026).
- **What is held only where the tables are read:** an end against the population it joins needs both held; a face's
  member's life needs its population held. In the reader's validator these are its whole check's.
- **A summary's code for a number that is not finite** is `value.finite`, as a rule's and a parameter's are (agreed by
  the lead on 9 December 2026: `value.finite` wherever a number of JSON is checked for being finite).
- **A summary's `of_track_id`** names a quantity track of the population of one number; what else is wrong with that
  track is said of it (`population.track`), not of the summary.
- **A category `where`** gives the stored number its categories name (a whole number), not the category's word.
- **A bin's edge on a quantity that is no distribution is refused** (`quantity.summary`), so that no edge is passed over
  in silence; any statistic but a distribution is one number.
- **No unit and no whole count are held** of a summary: a count's unit, a mean's against its quantity's, and a count's
  being a whole number from 0 are the run's statement (O18, the lead, 10 December 2026: yes, both are left as the
  run's own statement).
- **A summary on a field's quantity** is `field.field`, as the other keys a field's quantity cannot give.

**For the builder who draws a large sheet and a recorded summary.** The calls above. A face of a large sheet is coloured
by a quantity of its population read with `run.entitiesAt(track, time)` on the population's track, whose places are the
table's rows in order, and `faceNumbers[f]` is the number of row *f*, so a face's value is at place *f*: nothing has to
be looked up for a face. A junction's two ends are the columns `from` and `to` of `run.population(junctions, time)`,
numbers of the population it `joins`, read with `standsIn` (bisection) where a cell's place is wanted, or the constant
entity where `fromEntity` or `toEntity` is given; its seam's places are the six numbers of `seam` at its row where
`has_seam` is 1. A summary is a quantity of the population's own entity: it stands on the card and charts with no
`entity_id`, `track.summary` says what it is of, and a distribution's `members` are its bins. The cost at 2<sup>19</sup>
cells is in the table above: 50 MB and 177 ms for a first frame. **What the merge did in the view's files:** the drawing
of a population, merged first, refused a large sheet by presence in the view (a surface's epoch with `face_population`,
a population with `joins`) until the view drew it, and showed a summary as a quantity of the population's entity; both
are drawn since, a summary said as what it is ("Built, 9 December 2026 ... a large sheet and a recorded summary, drawn",
below).

**Built, 9 December 2026, on the lane's branch of revision 2.0: a population drawn, the view's side of
step 5.** Built as "How the view would draw it" and "What the view must never draw" hold it, but a large sheet and a
recorded summary (the next paragraph), on the branch `spatial-replay-20-population-view`, made from the lane's local
integration branch `spatial-replay-20` at `34d229972` and merged into it. `VIEWER_AND_PACKAGER.md`, section 13, says
what stands, where, and what it costs. The view now draws `populations@1` (it is in its `DRAWS`). In short: each shape of a
population is drawn in one draw of its form's triangles and one of its flat marks, however many members, from one buffer
of seven numbers a member (its place about the picture's local origin, composed in 64 bits, its heading and its value),
which the scene writes from the reader's typed rows with nothing made for a member or at a frame; every kind a
population's shape may be is drawn (a marker, a sphere, a capsule, a heading glyph and the six forms), and one placed by a
pose track, or see-through, is named and not played; a member that covers a few pixels is a flat mark, which the legend
says is the picture's detail; a member is drawn only where the reader gives its place, and a followed member only by its
own shape; colour by a member's quantity is the scale's own map, on the field's scale where it is sampled from one; a press
picks a member, whose panel gives its life, its parent and its daughters, each a press away, and its values; the list of
parts has one line for a population, with the viewer's count at the playhead, and finds a member by its number, as the
card does; a chart of a member names it (`track@bodies:17`), and one that names none is said and never spread; the
viewer's own count and histogram are labelled as its own; lineage is off as it opens and is the picture's own; two arms
each with a population stand side by side and in one space, over a field. Each of "What the view must never draw" is held
by a check with a fault planted, but a roll, which no number of the buffer can carry. Measured once on the lane's graphics
card from 8 to 2<sup>19</sup> members (section 13, "What it costs"): what grows is typed, the page's heap staying at 16 MB;
2<sup>19</sup> members as flat marks are a still frame of 7 ms judged and 14 ms drawn, as forms 79 ms drawn; up to 20,000
every frame of a play shows a new state at the screen's rate, at 65,536 each still does but 56 ms apart, and at 200,000
and past it a play skips most states while each one-row resource arrives (30.9 MB at 2<sup>19</sup>; a seek that fetches
one, 0.58 s). The finding (the lead, 9 December 2026: the limit stays provisional): 2<sup>19</sup> can stay the most
that opens, steps and seeks, and about 2<sup>15</sup> is where playing at the run's own speed holds, inferred from where
a row of the tracks passes half the 4 MiB a resource aims at (from 35,546 members), between the sizes measured; rows cut
along the entity axis would move it.

**Built, 9 December 2026, on the lane's branch of revision 2.0: a large sheet and a recorded summary,
drawn.** On the branch `spatial-replay-20-sheet-view`, made from `spatial-replay-20` at `5a206c60a`
(`VIEWER_AND_PACKAGER.md`, section 13.1). A large sheet is drawn as surfaces are, its cells the faces the surface names,
coloured by row *f* with nothing looked up and each drawn only while its member is alive, its junctions found in their
tables (a band on the edge their two cells share, found by `from` and `to` among the faces' numbers; a seam where the
run states one, drawn as a segment's; one with a constant end, as an explicit junction whose end has no shape, not at
all): the fixtures `junctions-compact` and `junctions` give one picture, held pixel for pixel at five times, but the
seam, which `junctions` states an illustration and a table cannot. A sheet's cells and junctions have what a
population's members have (a press, a panel with their junctions' quantities and the way each counts, the list, a chart,
the viewer's own count and histogram, the steps), and a summary is said as what it is, its count beside the viewer's own
and its distribution beside the viewer's own histogram, its bins half open, each labelled, never merged. Measured once
on the lane's card: a large sheet plays at the screen's rate at 65,536 cells (2<sup>16</sup>) and not at 200,704 (between
them not measured); past it the frame is the card's draw of every face and every junction's band, 205 ms for 524,176
cells and 1,046,904 junctions.

**How the answers are numbered.** The lead numbered them as `NEXT_REVISION.md` gathers the questions, 1 to 23. This
proposal's six questions are 7 to 12 there, and "answer 7" to "answer 12" in this text are the lead's on them. An
answer on another document is named with its document.

## What is missing, and why it is general

In revision 1.6 every entity is an object in the view's JSON, every shape names one entity, every track lists its
entities by id, and every array lists them again in its index. That is right for a few bodies that differ. It does
not hold for many that are alike:

- **The view's cap.** A body declared one by one costs about 130 bytes as an entity (`SURFACES.md`, question 11)
  and about 250 as a shape (counted on the guide's heading shape). About 22,000 bodies fill the 8 MiB of a view.
- **The index's cap.** Each array lists its entities' ids, about 14 bytes each. 200,000 bodies on eight arrays are
  22 MB of ids for each segment.
- **Lives and descent.** A body that is born, divides or is retired is a `lifetime` object and a relationship,
  each in JSON.

The need has nothing to do with what the bodies are. Many like bodies moving in a medium, the cells of a large
sheet and the junctions between them all ask for the same thing: rows of a table in place of objects in JSON. The
specification foresaw it twice: section 8.3 names "entity sets" as a kind of domain that revision 1.6 never needed,
and section 11.2 says that a population may keep one table of all its entities and leave out what is not alive by a
mask.

## The main choice

**A member of a population is an entity. Only its declaration is compact.**

A population is a domain of kind `population`. Each of its epochs has a table of members in typed arrays: a number
for each that keeps its meaning for the whole run, and its life. A track, or a shape, names the population in place
of a list of entities. Its arrays keep the axis they have today, `entity`, and that axis is the epoch's table, row
for row.

What follows from members being entities:

- **Every kind of track that lies on entities serves a population as it is:** a position, a direction, a pose, a
  phase, a quantity of numbers, of a vector or of a category, and a quantity with members. The masks are today's,
  `[sample, entity]`, and rule 5 already says that no sample is given outside a life.
- **A member has an id,** derived and never stored: the population's id, a colon and the member's number, as
  `bodies:4172`. Wherever the contract takes an entity's id it takes a member's.
- **A chosen few are followed in full detail with nothing new.** A track of their own on a finer stream, a frame
  driven by their own pose, shapes, a curve, events: each names the member's id, as it would any entity's.

**Set aside:**

- **Members that are not entities,** on an axis of their own. Every kind of track would need a second form, and the
  followed few a second declaration tied to their rows.
- **A list of who is there at each saved time,** as formats for particles have it. It is the most compact where
  bodies come and go quickly, but it is a second layout of a sampled array: a row would no longer be a fixed number
  of places, and a member could not be read across time without a search. Epochs bound the waste instead.
- **A new epoch at every birth.** Each change of epoch cuts the stream (as a curve's does), so a run with a thousand
  births would have a thousand segments. An epoch's table lists everyone alive at some time in it, and the mask
  leaves out who is not there yet.
- **A member named by an object,** `{population, member}`, wherever an id stands. It is safer to read than a string,
  but it changes every place of the contract that takes an entity's id today. The string's form is held instead.

## One mechanism, or three?

Asked with this proposal: does one mechanism serve a large sheet's cells, many like bodies and the members of a
quantity (`SURFACES.md`, "What the answers add")?

- **A large sheet and many bodies: one.** The cells of a sheet are a population, and its junctions are another
  ("A large sheet", below).
- **A quantity's members: not the same axis.** A quantity's members are what is measured (kinds, channels, sites); a
  population's are whom it is measured on. A run with an amount of each of three kinds in each of 2,000 bodies needs
  both at once, as `[sample, entity, member]`, and has both here with no change to either.
- **They meet in two places.** A recorded distribution over a population uses a quantity's members as its bins
  ("Summaries"). And both are one idea, an axis whose places are named once: in JSON where they are few and each has
  a label of its own, in a table where they are many and alike.
- **The word.** "Member" then has two senses in the text. The axes cannot be confused: a population's members lie on
  `entity`. The lead answered that the JSON keys are unambiguous, and that prose may write "population member" and
  "quantity member", or "individual" (answer 7). This text writes "population member" and "quantity member" where
  the two meet, and "member" alone where only a population's can be meant.

## What a package would hold

### A population (`domains[]`, kind `population`)

| Field | Type | Required | What it means |
| --- | --- | --- | --- |
| `domain_id` | id | required | The population's id, and the first part of every member's id. It is of the contract's id form, which has no colon ("A member's id"). |
| `kind` | `population` | required | |
| `entity_id` | entity id | required | A declared entity: the population as a whole, of instance kind `context`, as a sheet's own entity is. Its recorded summaries are that entity's quantities. |
| `of` | object | required | What each member is: `type` (namespaced, as an entity's) and `label` (words). A member is shown as the label and its number: "Body 4172". Every member is of instance kind `individual`. |
| `epochs` | list | required | Held as any domain's. Each gives `member_count` (at least 1) and `arrays`. |
| `joins` | id | optional | For a population of junctions: the population its two ends are members of ("A large sheet"). |
| `from_entity_id`, `to_entity_id` | entity id | optional, only with `joins` | For a population of junctions: a declared entity that is the first end, or the second, of every junction in it, in place of the `from` or the `to` column ("A large sheet"). |

A population has no frame of its own: each of its tracks states the frame its values are in.

**An epoch's table.** Static arrays over `[entity]`, the axis its tracks' arrays have, each one chunk, in one order:

| Array | Type | Required | What it holds |
| --- | --- | --- | --- |
| `numbers` | `uint32` | required | Each member's number, strictly increasing. A number stands for one member for the whole run and is never used again, as an entity's id is not. |
| `birth_s`, with `born` | `float64`, `uint8` | optional, together | When each member was born. `born` is 0 for a member there at the run's start, whose `birth_s` is not read. Absent, all are there at the start. |
| `death_s`, with `retired` | `float64`, `uint8` | optional, together | When each was retired, and 0 for one there at the run's end. A member is alive over `[birth_s, death_s)`, as an entity is. |
| `parent`, with `has_parent` | `uint32`, `uint8` | optional, together | The number of the member each descends from. Division retires the parent and gives the daughters new numbers (section 6.2). |

- **What a row must satisfy** (answer 8). A `birth_s` is finite where `born` is 1, and a `death_s` where `retired`
  is 1. Where a member is both born and retired within the run, its birth is strictly before its death:
  `birth_s < death_s`. Where `has_parent` is 1, `parent` is not the member's own number.
- **No least and most.** The chunks of a table's arrays give no `value_min` and no `value_max`: they are tables of
  ids, of flags and of lives, and no scale is read from them (`FIELDS.md`, "Which arrays give them").
- **Who is in an epoch's table:** every member alive at some time in the epoch, and no other.
- **One epoch for the whole run** is the simple case, and is section 11.2's table of all entities. A run with a
  high turnover makes more, so that a row is not kept for a member long gone. Its streams are cut where an epoch
  changes, as a curve's are, and a member there on both sides has a row on each.

### A member's id

`<domain_id>:<number>` (answer 7). No declared entity has an id of that form for a declared population. It is taken
wherever an entity's id is: a track's `entity_ids`, a shape's `entity_id`, a domain's `entity_id`, a relationship's
ends, an event's `entity_ids`, and what a declaration of detail applies to.

- **The number is written one way:** the decimal digits of its `uint32` value, with no sign, no space and no leading
  zero, except that the number zero is `0`. So `bodies:17` is a member's id, and `bodies:017` and `bodies:+17` are
  not.
- **The id parts one way.** A `domain_id` holds no colon. That is already so: revision 1.6 holds a `domain_id` to
  its id form (letters and digits, joined by single dots, underscores or hyphens; `domain.field`), which has none.
  The lead asked that the colon be forbidden there so that `<domain_id>:<number>` parses unambiguously, and the id
  form does it. An entity's id is held to no such form and may hold a colon, which is why no declared entity may
  have an id of a member's form.
- **The mark between the two parts is settled: the colon stands** ("Built", "The mark between the two parts,
  settled"). It was to be settled against the viewer's address grammar (answer 7). A
  member's id will stand in the viewer's addresses, whose grammar is another builder's, and an address keeps some
  marks for itself (`#` is one). Until it is settled the colon stands.

### A track of a population

A track gives exactly one of `entity_ids` and `population_id`. With `population_id`:

- its kind is `position`, `direction`, `rigid_pose`, `phase` or `quantity` (and `exchange`, where `FIELDS.md` is
  taken up). It is never `field`: a field's track names the field's one entity (`FIELDS.md`, answer 1);
- each entry names its `topology_epoch`, and each array has the epoch's `member_count` places along `entity`, in the
  table's order, with no list of ids in the index;
- its mask is `[sample, entity]`, and is 0 wherever a member is not alive;
- a `rigid_pose` gives `parent_frame_id` and no `frame_ids`: a member's pose drives no declared frame, and nothing
  is parented to it. This is rule 18's one exception (answer 9). A member that others stand on is one of the
  followed few, with a frame and a pose track of its own.

### A shape of a population

A shape gives exactly one of `entity_id` and `population_id`. With `population_id` it is drawn once for each member
alive: a `marker`, a `sphere`, a `capsule`, a `heading_glyph` or one of the six forms (`SHAPES.md`), with one set
of dimensions for all. It is placed by a track of the same population: `position_track_id` or `pose_track_id`. A
`heading_glyph`, and any form that has an `axis`, may follow `direction_track_id`. It follows these tracks directly,
with no frame for each member (answer 9).

### The followed few

Nothing new. A member that needs more than a row is named by its id: `"entity_ids": ["bodies:17"]` on a pose track
that drives a declared frame, a shape with `"entity_id": "bodies:17"`, a curve whose domain is that member's. The
view draws such a member from its own tracks, and does not draw the population's shape for it a second time.

### Summaries

- **Recorded by the run:** a quantity of the population's own entity, the context entity, whose `quantity` says what
  it summarises: `summary: {population_id, statistic, of_track_id, where}` (answer 11).
  - `statistic` is from a table: `count`, `sum`, `mean`, `least`, `most`, `quantile` (with `q`, from 0 to 1) or
    `distribution`.
  - `of_track_id` names the population's quantity it is a statistic of, and is absent for a `count`.
  - `where`, optional, narrows it: `{"kind": "box", "frame_id", "low", "high"}` for the population members in a
    region, or `{"kind": "category", "track_id", "value"}` for those in a state.
  - A `distribution` is a quantity with members (`quantity_members@1`): each quantity member is a bin that gives
    `low` and `high`.
  - **A bin is half open** (answer 11): it holds the values from `low` up to `high` and not `high` itself,
    `[low, high)`. The bins are in order and do not overlap: each bin's `low` is below its `high`, and no bin's
    `low` is below the `high` of the bin before it.
- **Worked out by the viewer:** allowed, and always labelled as its own, as worked out from the saved rows only
  ("How the view would draw it").

### A large sheet (the lead's answer 11 on `SURFACES.md`)

| Answer 11 on `SURFACES.md` asks for | Here |
| --- | --- |
| The entities of the sheet's faces, as typed arrays for each epoch | A population of cells. The surface's epoch names it (`face_population: {domain_id, epoch_id}`) in place of `face_entity_ids`, and face *f* is its row *f* |
| Each junction's two ends as a pair of rows | A population of junctions that says `joins`, with two more columns in its table, `from` and `to`: members' numbers of the population it joins |
| A seam's two places where it has one | `seam`, `float64` over `[entity, end, xyz]`, with `has_seam`, in the frame of the surface whose faces are the members joined (agreed by the lead on 9 December 2026), with the origin `seam_origin` its population states (step 6's second half) |
| A quantity of junctions lying on the junctions' rows | A quantity that names the junctions' population, with `directed` as built |
| Declaring each entity in JSON stays for small sheets and for entities that differ | It stays. An end that is one declared entity for every row, such as a bath, is named once on the domain, as `from_entity_id` or `to_entity_id`, in place of that column |

The lead answered that this is exactly the compact form meant, and added two checks (answer 10).

- **A surface's epoch and the population's epoch it names agree.** Where a surface's epoch gives `face_population`,
  its `face_count` equals that population epoch's `member_count`, and its time, from `start_s` to `end_s`, lies
  inside the population epoch's.
- **A constant end has a field of its own.** `from_entity_id` on the junctions' domain names one declared entity as
  the first end of every junction, and `to_entity_id` as the second. Each end is given exactly one way: by its
  column in every epoch's table, or by its field on the domain, never by both. *The names are the lane's choice,
  agreed by the lead on 10 December 2026 (O19):* answer 10 asks that the exact name be fixed, and gives these two as
  its example.
- **Two ends in one population are two members.** Where both ends are columns, so that both are members of the
  population the junctions join, a row's `from` and `to` are different numbers.

### A worked example

Invented numbers. 2,000 like bodies, of which one is followed, with a recorded count of those in the left half.

```json
{
 "entities": [
  {"id": "all-bodies", "label": "The bodies", "type": "example.bodies", "instance_kind": "context",
   "lifetime": {"birth_s": null, "death_s": null}}
 ],
 "domains": [
  {"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies",
   "of": {"type": "example.body", "label": "Body"},
   "epochs": [
    {"epoch_id": "p0", "start_s": 0.0, "end_s": null, "member_count": 2000,
     "arrays": {"numbers": "bodies-p0-numbers", "birth_s": "bodies-p0-birth", "born": "bodies-p0-born",
      "death_s": "bodies-p0-death", "retired": "bodies-p0-retired",
      "parent": "bodies-p0-parent", "has_parent": "bodies-p0-has-parent"}}]}
 ],
 "frames": [
  {"frame_id": "body-17-frame", "parent_frame_id": "world", "pose_track_id": "body-17-pose",
   "origin": {"kind": "simulated", "says": "Invented numbers, written as a model's output would be."}}
 ],
 "representations": [
  {"representation_id": "body-arrows", "population_id": "bodies", "frame_id": "world", "kind": "heading_glyph",
   "length": 3.0, "radius": 0.5, "position_track_id": "places", "direction_track_id": "headings",
   "origin": {"kind": "illustrative", "says": "Drawn for the picture: the model has a place and a heading, and no size."}}
 ],
 "tracks": [
  {"track_id": "places", "kind": "position", "population_id": "bodies", "frame_id": "world", "stream_id": "steps",
   "origin": {"kind": "simulated", "says": "Invented numbers, written as a model's output would be."},
   "segments": [
    {"segment_id": "s0", "topology_epoch": "p0", "arrays": {"value": "places-s0", "validity": "places-valid-s0"},
     "interpolation": {"value": "linear", "max_gap_s": 0.25, "basis": "Invented: a constant velocity between samples"}}]},
  {"track_id": "body-17-pose", "kind": "rigid_pose", "entity_ids": ["bodies:17"], "frame_ids": ["body-17-frame"],
   "parent_frame_id": "world", "stream_id": "fine-steps",
   "origin": {"kind": "simulated", "says": "Invented numbers, written as a model's output would be."},
   "segments": []},
  {"track_id": "count-left", "kind": "quantity", "entity_ids": ["all-bodies"], "stream_id": "steps",
   "quantity": {"meaning": "Bodies alive in the left half", "unit": "1", "role": "state",
    "summary": {"population_id": "bodies", "statistic": "count",
     "where": {"kind": "box", "frame_id": "world", "low": [-640.0, -640.0, -320.0], "high": [0.0, 640.0, 320.0]}}},
   "origin": {"kind": "simulated", "says": "Invented numbers, written as a model's output would be."},
   "segments": []}
 ]
}
```

The two tracks with no entries are cut short here; a track's entries are as revision 1.6 has them.

## What the validators would hold

Both validators, each rule under a code. Four codes are new.

- **`population.table`:** an epoch's `numbers` is a static `uint32` array of `member_count` rows in one chunk,
  strictly increasing. The optional arrays come in their pairs, with the same rows, their flags 0 and 1. A
  `birth_s` is finite where `born` is 1, and a `death_s` where `retired` is 1; where both flags are 1 the birth is
  strictly before the death (answer 8). Every member is alive at some time in its epoch. A member that stands in two
  epochs has the same birth, death and parent in both. A parent is a number of the population, and never the
  member's own (answer 8). A population that says `joins` names a declared population, and its `from` and `to` are
  numbers of it. Each end of a junction is given exactly one way, its column or `from_entity_id` / `to_entity_id` on
  the domain, which names a declared entity; where both ends are columns, a row's `from` and `to` differ
  (answer 10).
- **`surface.entities`,** widened (answer 10): a surface's epoch that gives `face_population` names a declared
  population and one of its epochs; its `face_count` is that epoch's `member_count`; and its time lies inside that
  epoch's.
- **`population.track`:** a track gives exactly one of `entity_ids` and `population_id`; with a population its kind
  is one of those above, and so never `field`; each entry names an epoch and lies in it; its arrays have
  `member_count` places along `entity` and no index map for it; a `rigid_pose` gives `parent_frame_id` and no
  `frame_ids` (answer 9).
- **`population.shape`:** a shape gives exactly one of `entity_id` and `population_id`; with a population its kind is
  one that can be drawn for each member, and the tracks it follows are of that population and of the right kinds.
- **`quantity.summary`:** a summary names a declared population, a statistic of the table, a quantity of that
  population where the statistic needs one, and a region or a category that is well formed; a `distribution` has
  members that give their edges as half-open bins, `[low, high)`, each `low` below its `high`, in order and with no
  overlap (answer 11).
- **`entity.id`,** widened: no declared entity has the id of a member's form for a declared population, and an id of
  that form names a number, written the one way a member's is, that stands in one of the population's tables
  (answer 7).
- **`lifetime.sample`,** as rule 5 has it, read from the table: no unmasked sample of a member outside its life,
  on the population's tracks and on its own.
- **Capabilities** (`capability.undeclared`): `populations@1` where a domain of kind `population` stands;
  `lifetimes@1` where any member is born or retired within the run.

**The codes of the added checks.** Answer 8 names `population.table` for its three. Where answers 7, 10 and 11 add
a check and name no code, the code written above is the lane's choice, agreed by the lead on 10 December 2026 (O20):
`population.table` for a junction's ends, `surface.entities` for a surface's epoch against its population's,
`quantity.summary` for the bins, and `entity.id` for the way a member's number is written.

**Neither validator would hold:** that a followed member's own track agrees with its row of the population's; that a
recorded summary is what the members give (a run may summarise at every step and save its members at every tenth);
that a parent was alive when its daughter was born; that a table of junctions names each pair once.

## What a producer would write

A sketch of the recorder's interface, written before any recorder wrote this; the recorder now does ("Built",
above).

```python
bodies = rec.Domain(
    {"domain_id": "bodies", "kind": "population", "entity_id": "all-bodies",
     "of": {"type": "example.body", "label": "Body"},
     "epochs": [{"epoch_id": "p0", "start_s": 0.0, "end_s": None, "member_count": 2000}]},
    {"p0": {"numbers": numbers,                       # uint32 [entity], as the model numbers them
            "birth_s": born_at, "born": was_born,      # float64 and uint8 [entity]
            "death_s": retired_at, "retired": was_retired,
            "parent": parent, "has_parent": has_parent}},
)
places = rec.Track(
    {"track_id": "places", "kind": "position", "population_id": "bodies", "frame_id": "world",
     "stream_id": "steps", "origin": INVENTED},
    {"value": {"p0": where}},                          # float64 [time, entity, xyz], by the epoch's id
    {"value": "linear", **LINEAR},
)
```

- **A population is a `Domain`,** as a curve's points and a surface's faces are: one class, one more kind in its
  table.
- **Arrays come one for each epoch,** by the epoch's id, as a curve's do.
- **The recorder masks a member outside its life,** from the table: that is mechanical. It refuses a mask of the
  producer's that gives a value there, a number used twice, and a table that is not in order.
- **A run that saved every tenth body** says so in `detail.recording_reduction` (`selection`), and records the count
  of all of them as a summary.

## What the reader keeps, and what it fetches

**Kept while an epoch is shown:** its table, 27 bytes a member with every column, as typed arrays. A member's id is
made when it is asked for, and no object stands for a member.

**Fetched for a frame:** for each track shown, the two rows about the playhead's time, read as typed arrays over the
resource they lie in, with no copy. One pass blends them into the buffer the card draws from.

**Not read:** one member's value over the whole run is one place of every row. Charting it means reading the whole
track, so a chart of a member is offered where that fits the reader's budget, and for the followed few, whose own
tracks are small.

**A chart of a population's track names its member.** The one form in which a chart is asked for, by a package's
hint or by an address, lets a series leave `entity_id` out, and that means every entity of a track that lists its
entities. A population's track lists none. On it a series gives `entity_id`, a member's id: a series that gives
none is never spread over the members, of which there may be twenty thousand and more (`PRESENTATION.md`, answer
22, item 4, and "A series" there, with how such a series is met).

### The sizes, for three cases

Invented cases. Each member has a place and a heading at 64 bits (24 bytes each), a number at 32 bits, a category
in a byte, and a byte in each of the four masks: 57 bytes at a saved time.

| | Small | Middling | Large |
| --- | --- | --- | --- |
| Members | 2,000 | 20,000 | 200,000 |
| Saved times | 500 | 1,000 | 2,000 |
| One saved time | 111 KiB | 1.09 MiB | 10.9 MiB |
| The whole run | 54 MiB | 1.06 GiB | 21.2 GiB |
| The table | 53 KiB | 527 KiB | 5.15 MiB |
| One row of places | 47 KiB | 469 KiB | 4.58 MiB |
| Played through in 30 s | 1.8 MiB a second | 36 MiB a second | 725 MiB a second |
| The buffer sent to the card each frame (seven numbers of 32 bits a member) | 55 KiB | 547 KiB | 5.3 MiB |
| Triangles, at 2 a member and at 60 | 4,000 and 120,000 | 40,000 and 1,200,000 | 400,000 and 12,000,000 |
| The same bodies declared one by one today: entities and shapes | 0.76 MB | 7.6 MB, near the cap | 76 MB |
| Their ids in the index today, eight arrays, one segment | 0.22 MB | 2.2 MB | 22 MB |

- **Small** fits today's budget of 64 MiB whole. It could be declared one by one today, at three quarters of a
  megabyte of JSON.
- **Middling** is where the table is needed: today's form is near the view's cap before a track is declared.
- **Large** opens, since nothing is read but a table of 5 MiB and two rows for each track. It does not play through
  at speed from a server: 725 MiB a second is more than a line carries. It plays by stepping over saved times, each
  shown as saved. With places and headings at 32 bits a member costs 33 bytes and not 57, which waits for the rule that
  section 7.2 asks for: a stated and checked error for 32-bit coordinates. That rule is not proposed here.

### The limit proposed, provisional

**An epoch has at most 524,288 members** (2<sup>19</sup>). The lead adopted the limit as provisional (answer 12),
pending the measurements named under "What it waits for": the draw on a graphics card, and the fetch of a resource
of 5 to 12 MiB.

- **Why.** It is the most that today's budget of 64 MiB shows with a place and a heading. Two saved times of both,
  with their masks, are 100 bytes a member, 50 MiB. The whole table is 27 bytes a member, 13.5 MiB. Together they
  are 63.5 MiB. A column of the table at 64 bits is then 4 MiB, the size a resource aims at.
- **What is known.** For a surface of 100,000 faces the reader blends two saved rows in one to two milliseconds, and
  the view places a moving surface in 9 to 10 ms (`SURFACES.md`, measured once on a loaded machine). No population
  has been drawn.
- **What it waits for.** A frame's time and a pick's time for 100,000 and for 500,000 bodies, at 2 and at 60
  triangles each, on the lane's card and on a laptop's. And the time to fetch and check one resource of 5 MiB and
  of 12 MiB: above 174,762 members a row of 64-bit places no longer fits the 4 MiB a resource aims at.
- **Past it:** rows cut along the entity axis too, as `FIELDS.md` cuts a grid into bricks. Not proposed here.

## How the view would draw it

- **One draw for each shape of a population,** however many members: the form's triangles once, and for each member
  a place, a heading and a value in one buffer, about a local origin (`VIEWER_AND_PACKAGER.md`, section 3). Places
  are composed in 64 bits on the processor.
- **Detail by size on the screen.** A member that covers a few pixels is drawn as a flat mark of 2 triangles. That
  is rendering detail, and the legend says so.
- **Colour by a member's quantity,** on one scale for the runs shown, with the look of no value where it is masked.
- **A press picks a member.** Its panel gives its id and label, its life, its parent and its daughters, and each
  value at the saved time. The camera can keep it in the middle. A chosen member may show its trail: its saved
  places, joined only where its policy joins them.
- **The list of parts** has one line for a population, with its count, and finds a member by its number.
- **A followed member** is drawn from its own tracks, in the detail they give.
- **A recorded summary** stands on the card and charts under the population's name, with its origin. It is a
  quantity of the population's own entity, on a track that lists that one entity, so a chart's series of it needs
  no `entity_id`.
- **A chart of a member's quantity** names the member. A series on a population's track that names none is left
  out and said, never spread over the members (`PRESENTATION.md`, answer 22, item 4).
- **The viewer's own working out.** The number alive at the playhead's time, read from the recorded lives, and the
  least, the most and a histogram of a quantity at the saved time shown. Each is visibly labelled as worked out by
  the viewer from the saved rows only (answer 11), drawn apart from recorded series, and never over more than the
  reader has read.
- **A large sheet** is drawn as surfaces are (`SURFACES.md`), its cells and junctions found in their tables.

## What the view must never draw

- **A member where it is not recorded:** outside its life, where its mask is 0, or between two saved times past its
  policy and its `max_gap_s`.
- **A birth, a death or a division as a process.** A daughter is there from its first sample. Nothing splits,
  grows or fades, since nothing recorded says how.
- **Descent as a thing in space.** A line from a parent to a daughter, where drawn, is the picture's own and is
  labelled as lineage.
- **Members merged for speed as an aggregate.** A mark that stands for several far members is the picture's, and its
  count is the viewer's. An entity of instance kind `aggregate` is a different, recorded thing.
- **Its own count as the run's.** Where the recording was thinned, the viewer's count is of the members saved and
  says so. A recorded count is never replaced by it.
- **A density as a field.** A map of how many members lie where is the viewer's binning, and is labelled so. A
  field is recorded (`FIELDS.md`).
- **A smoothed path, or a roll.** As today: saved places only, and no turn about a heading.

## What it changes or removes in revision 1.6

- **A kind of domain, `population`.** It takes up section 8.3's "entity sets", which revision 1.6 lists and never
  needed a domain for.
- **A track gives exactly one of `entity_ids` and `population_id`.** In 1.6 `entity_ids` is required.
- **A shape gives exactly one of `entity_id` and `population_id`.** In 1.6 `entity_id` is required, and only a
  marker and a heading follow a position track. A population's shape of any allowed kind does.
- **Rule 18 gains its one exception** (answer 9): a pose track of a population gives `parent_frame_id`, lists no
  frames and drives none.
- **Rule 5 reads a member's life from its table.**
- **Rule 14 (one array, one place) gains places that name an array:** each array of an epoch's table.
- **An entity id of a member's form is reserved** for a declared population.
- **Removed: `index_maps.entity`,** for every track and not only a population's, in revision 2.0 (answer 12). A
  track already names its entities once, and the part of rule 14 that holds the two lists equal is there only
  because the list is written twice. A population's arrays would otherwise be the one case with no map.
- **Section 11.2's table of all entities** becomes this mechanism with one epoch.
- **In revision 1.7** (on the lane's branch when this was written, and not in 1.6): `face_entity_ids` and a
  junction's two relationships stay for a small sheet,
  and a large one names populations. The code `surface.entities` gains the check of a surface's epoch against the
  population's epoch it names (answer 10).

## Names proposed

- The capability `populations@1`; the domain kind `population`; `population_id` on a track and on a shape; `of`,
  `joins` and `member_count`; `from_entity_id` and `to_entity_id` (the lane's choice, agreed by the lead on
  10 December 2026, O19); the arrays
  `numbers`, `birth_s`, `born`, `death_s`, `retired`, `parent`, `has_parent`, `from`, `to`, `seam` and `has_seam`;
  `face_population`; a quantity's `summary`.
- Codes: `population.table`, `population.track`, `population.shape`, `quantity.summary`.

## Questions for the lead, with the answers

The lead answered on 7 December 2026, on `NEXT_REVISION.md` at `dc8391c13`, as the owner relayed it. The answers are
numbered as that page gathers the questions: this proposal's questions 1 to 6 are its 7 to 12. Each answer stands
under its question in the lead's words.

1. A member as an entity whose declaration is a row: a domain of kind `population`, every kind of track on the
   `entity` axis as it is, and the member's id derived as `<population>:<number>`?

   > Answer 7 (the lead, 7 December 2026): As proposed. Members stay entities on the existing `entity` axis,
   > declared via `domains[]` kind `population`, derived id `<domain_id>:<number>` (canonical `uint32` decimal, no
   > leading zeros except `0`). Forbid `:` inside `domain_id` itself so that `<domain_id>:<number>` parses
   > unambiguously, and settle the separator against the viewer's address grammar. (JSON keys are unambiguous; in
   > prose you may write "population member" and "quantity member", or "individual".)

2. Membership by epochs, with one epoch for the whole run as the simple case?

   > Answer 8 (the lead, 7 December 2026): As proposed. Membership by epochs, one epoch for the whole run as the
   > simple case. Under `population.table`, require strict `birth_s < death_s` when `born == 1` and
   > `retired == 1`, finite `birth_s`/`death_s` when their flag is 1, and `parent != own number` when
   > `has_parent == 1`.

3. A pose track and a shape of a population with no frame for each member, as rule 18's one exception?

   > Answer 9 (the lead, 7 December 2026): As proposed. Rule 18's one exception: a population `rigid_pose` track
   > declares `parent_frame_id` and no `frame_ids` (driving no child frames), and a population shape follows
   > `position_track_id` / `pose_track_id` / `direction_track_id` directly.

4. A large sheet as two populations, the junctions' ends given as members' numbers: is that the compact form your
   answer 11 meant?

   > Answer 10 (the lead, 7 December 2026): As proposed: this is exactly the compact form answer 11 on
   > `SURFACES.md` meant. Add two validator checks:
   >
   > - When a surface epoch names `face_population: {domain_id, epoch_id}`, require
   >   `face_count == population_epoch.member_count` and require the surface epoch's time span to lie inside the
   >   population epoch's span.
   > - Fix the exact field name for a constant declared entity end (for example `from_entity_id` / `to_entity_id`,
   >   mutually exclusive with the `from` / `to` array column), and when both ends join the same population,
   >   require `from != to`.

5. A recorded summary as a quantity of the population's own entity that says `summary`, with a distribution's bins
   as the quantity's members; and whatever the viewer works out always labelled as its own?

   > Answer 11 (the lead, 7 December 2026): As proposed. Recorded summaries carry `summary` on the population's
   > context entity (distribution bins via `quantity_members@1`, specifying the `[low, high)` half-open bin
   > convention with ordered non-overlapping edges); viewer-computed counts and histograms stay visibly labelled as
   > viewer-derived from saved rows only.

6. `index_maps.entity` removed for every track, and the limit of 2<sup>19</sup> members until a population is
   measured?

   > Answer 12 (the lead, 7 December 2026): As proposed. Remove `index_maps.entity` globally across all tracks in
   > 2.0, and adopt the provisional 2^19 (524,288) members an epoch limit pending GPU draw and 5 to 12 MiB resource
   > fetch measurements.

## What the answers add

All six are as proposed. What follows is every addition and change the answers make. Each is written into the text
above, in the place named.

- **A member's number is written one way** (answer 7): the decimal of its `uint32` value, with no leading zero
  except for `0`. In "A member's id" and in `entity.id`.
- **No colon in a `domain_id`** (answer 7). Nothing is added: the id form that revision 1.6 holds a `domain_id` to
  has none, and "A member's id" now says so.
- **The mark between the two parts** was to be settled against the viewer's address grammar (answer 7). In "A
  member's id". It is settled: the colon stands ("Built").
- **The two senses of "member"** (answer 7): the JSON keys are unambiguous, and the prose writes "population member"
  and "quantity member" where the two meet. In "One mechanism, or three?" and in "Summaries".
- **Three checks under `population.table`** (answer 8): a birth strictly before its death where a member is both
  born and retired within the run; a finite `birth_s` and `death_s` where its flag is 1; a parent that is not the
  member itself. Under the epoch's table and in `population.table`.
- **Rule 18's one exception, stated whole** (answer 9): a population's pose track gives `parent_frame_id` and no
  `frame_ids`, and a population's shape follows its tracks directly. In "A track of a population", "A shape of a
  population" and `population.track`.
- **A surface's epoch against the population's epoch it names** (answer 10): the same count, and its time inside.
  In "A large sheet" and in `surface.entities`.
- **A constant end's field,** `from_entity_id` or `to_entity_id`, never beside its column; and two different members
  where both ends are columns (answer 10). In the population's fields, in "A large sheet", in `population.table` and
  in "Names proposed". The two names are the lane's choice, agreed by the lead on 10 December 2026 (O19): they are
  the answer's own example.
- **A distribution's bins are half open,** `[low, high)`, in order and without overlap (answer 11). In "Summaries"
  and in `quantity.summary`.
- **The viewer's own counts and histograms** are visibly labelled as worked out from the saved rows only
  (answer 11). In "Summaries" and in "How the view would draw it".
- **`index_maps.entity` goes for every track in revision 2.0,** and the limit of 2<sup>19</sup> members an epoch is
  provisional until a graphics card's draw and a fetch of 5 to 12 MiB are measured (answer 12). In "The limit
  proposed" and in "What it changes or removes in revision 1.6".
- **From answers on `FIELDS.md`:** a population's track is never of kind `field` (answer 1 there), and the arrays of
  an epoch's table give no least and most (answer 4 there). In "A track of a population" and under the epoch's
  table.
- **From the lead's second set, later on 7 December 2026:**
  - **A chart's series on a population's track names its `entity_id`** (answer 22 on `PRESENTATION.md`, item 4).
    In "What the reader keeps, and what it fetches" and in "How the view would draw it". Which of the three ways
    the item names is taken, and how a series that lacks it is met, is the lane's choice in `PRESENTATION.md`,
    agreed by the lead on 10 December 2026 (O21).
  - **A package of revision 2.0 writes its formats as `@3` and `schema_version` as `3.0.0`** (the ruling on
    versions). In "Where it stands". The index that loses `index_maps.entity` is then a `cells.source_arrays@3` or
    a `cells.visualizer.replay@3`, and a reader of revision 1.6 or 1.7 refuses it by its format. No name of this
    proposal changes.

**The lane's choices, each agreed by the lead on 10 December 2026,** gathered: the names `from_entity_id` and
`to_entity_id` (O19); and the codes of the checks for which an answer names none (`population.table` for a
junction's ends, `surface.entities` for a surface's epoch against its population's, `quantity.summary` for the bins,
`entity.id` for the way a member's number is written; O20).

**The worked example is not changed.** Its one population has no junction and its one summary is a count, so no
answer reaches it. Its followed member's id, `bodies:17`, is written the one way answer 7 fixes.

**What an answer asks of a text this document does not hold.** Answer 9 changes rule 18 of the contract's text.
Answer 10 settles what answer 11 on `SURFACES.md` left for later, and adds to the code `surface.entities`, which is
of the surfaces proposal. Answer 12 removes `index_maps.entity` from section 11 and from rule 14. None of those texts
is changed here.

## Not in this proposal

A table of events (one for each of many divisions would not fit an events file, and lives are in the table
already); 32-bit places with a stated error; rows cut along the entity axis; members of different sizes, which may
meet `BODY_MODELS.md`; a population whose members change their kind.
