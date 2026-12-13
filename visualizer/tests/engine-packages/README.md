# Runs of the engine, committed as their source packages

Each folder here is a source package of the spatial replay (`cells.experiment_package@3`, level `source`) that the
engine's recorder wrote of a real run, committed byte for byte. Every other package of the viewer's tests is a
fixture with invented numbers (`tools/make_replay_fixtures.py`). These hold the engine's own.

| Folder | The run | Recorded | Size |
| --- | --- | --- | --- |
| `m0-free-rotor` | Milestone 0's (`docs/spatial_replay_v2/MILESTONE_0.md`): one free overdamped rotor under an outside torque that is set, reversed and taken away, in two arms that differ in their drag, which the package states as a sweep over the drag; its rotor's physical approximation names the pieces that compute it and its drag as it ran (`docs/spatial_replay_v2/MODELLED_PARTS.md`). For development only, not judged | **Recorded at revision 2.0 promotion on 11 December 2026 (D499)** by `validation/spatial_replay/m0_rotor.py` with recorder `0.4.0` from a clean frozen full snapshot of the promotion head (`git_revision`: `ec30e32a2bde9048e8fbd5a5dbcadda7ecf99abd`, `clean`: `true`, `patch_sha256`: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`, `snapshot_manifest_sha256`: `9cee0ff07bb00090814864a74fb36d5a4217e3a1f3371f6fd76a6509693dcd20`, `snapshot_name`: `m0-snap`), replacing the lane's checkout stand-in (`e7f783d52`). Checked readable (`0` problems) by `visualizer/tools/check_replay_package.py` | 11 files, 75,095 bytes |
| `coupled-bioenergetic-swimmers` | Demo A (`Coupled bioenergetic swimmers in a buffered 3D field`): two 1 fL bioenergetic cells (`cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3`) with membrane transport cycles, reversible intracellular saturable metabolism (`cells.operator.local_species_reactions@1`), rapid binding (`cells.binding.rapid_binding@1`), coupled two-shaft overdamped rotary motors (`cells.kind.transporter@1`), and low-Reynolds rigid-body propulsion swimming in a 6x4x4 buffered 3D continuum (`cells.operator.continuum_field_exchange@1`) with periodic y/z walls, reflecting x walls, overlapping trilinear footprints, and mid-interval motor reversal. Public (`MIT`), for development only, not judged | **Recorded on 13 December 2026** by `validation/spatial_replay/wave2_coupled_swimmers.py` (cold CPU JAX `float64`, `40` inner steps, `k_exch=2`) with recorder `cells.records.continuum_replay` `0.4.0` from a clean frozen full snapshot of `main` (`git_revision`: `f4996e40fa39f083cf7c1632dd6acda6863bd80c`, `clean`: `true`, `patch_sha256`: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`, `snapshot_manifest_sha256`: `89635137dc4bd59f6b338096d7db369e0649b3390b7e5326e45103fb8701e44b`, `snapshot_name`: `snapshot`). Checked readable (`0` problems, `0` notes) raw and packed by `visualizer/tools/check_replay_package.py`, `visualizer/tools/pack_replay.py`, and `visualizer/src/spatial/package.js` (`67` tracks, `612` arrays, `28` events, `8` 3D fields, `2` `rod_bacterium` body models) | 7 files, 746,792 bytes |

## What reads them

- `tests/spatial_replay.test.mjs`: both validators, the packager and the reader, held to numbers derived by hand from
  the run's own parameters (`m0-free-rotor`, its one constant `M0`).
- `tests/spatial_replay_view_parity.test.mjs`: the source the recording names, one of the two forms a run of the engine
  is recorded with (a checkout, as the stand-in; a frozen snapshot, as the lead's recording), with that form's own
  fields in full, as the reader and the view's card name it (`m0-free-rotor`, its one constant `M0`).
- `tools/check_spatial.mjs`: the view in a browser (its constant `ROTOR_SOURCE`).
- `tools/measure_spatial.mjs`: the measurements of `docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md`, section 6 (the
  same), `tests/spatial_view.test.mjs`, which reads its manifest's source (either form, in full), and
  `tests/spatial_part_card.test.mjs`, which packs it.

Each of them packs the source package into a scratch folder under `out/`, under the run's own name, `m0-free-rotor`.
No play package is committed.

## The rules for a folder here

`docs/spatial_replay_v2/DECISIONS.md`, decision 14.

- **Byte for byte, and never edited.** A package is committed as the recorder wrote it. A later recording is a new
  folder under a new name, but for the lead's recording at promotion, which takes this folder's place under the run's
  own name.
- **Named by its own identity.** The manifest's `provenance.source` gives the revision and the snapshot the run was
  made from. No file here names a path of any machine. A development recording from a checkout has no snapshot to
  name: its manifest says so in words, and this page names the revision it was made at (the row above).
- **Public and licensed.** Only a package whose manifest says `visibility: public` and states a licence is committed.
- **Small.** A package here is read by every run of the tests: tens of kilobytes, not megabytes.
- **Checked as it stands:** `python3 -I tools/check_replay_package.py tests/engine-packages/m0-free-rotor`.

The repository's top `.gitignore` leaves out every folder named `runs/`, which is a package's own layout. This
folder's packages are excepted in `visualizer/.gitignore`.

## How the stand-in `m0-free-rotor` was confirmed

The lead said yes on 10 December 2026 to the lane preparing the promotion (`docs/spatial_replay_v2/FOR_THE_LEAD.md`,
"The promotion prepared by the lane"): the recorder's version is 0.4.0, and Milestone 0 is recorded again into this
folder, so that the lead's promotion pass records it once more from a frozen snapshot and changes no file that reads
it. Both validators of the branch pass it. Compared with `m0-free-rotor-lane-5`, the lane's last development
recording (below), file by file: each run's data file, its events, its array index and its view are the same bytes;
each run's evidence differs in the recorder's version (`0.3.0+lane.1` to `0.4.0`) and in the digest of the engine's
own run manifest (`run_manifest_sha256`), whose run was made again; and the manifest in the recorder's version and
`created_utc` alone. The two documents that differ were read whole before it was committed; the rest are the bytes of
`m0-free-rotor-lane-5`, read when it was committed.

## The lane's development recordings (removed, and in the history)

`m0-free-rotor-lane-5` and `m0-free-rotor-lane-4` left the tree on 10 December 2026, when the stand-in took their
place and every file that read them was renamed to `m0-free-rotor`. They stay in the history, as the earlier ones do.

| Folder | The run | Recorded | Size |
| --- | --- | --- | --- |
| `m0-free-rotor-lane-5` | Milestone 0's, as `m0-free-rotor-lane-4` below, its rotor's physical approximation naming the pieces that compute it and its drag as it ran | The lane's development recording of revision 2.0 with step 8, on its branch `spatial-replay-20-body-models`, 9 December 2026: by `validation/spatial_replay/m0_rotor.py` with recorder 0.3.0+lane.1, from a checkout of that branch at `e510b5816` | 11 files, 74,713 bytes |
| `m0-free-rotor-lane-4` | Milestone 0's, its two arms stated as a sweep over the drag | The lane's development recording of revision 2.0 with step 4, on its branch `spatial-replay-20-storage`, 9 December 2026: by `validation/spatial_replay/m0_rotor.py` with recorder 0.3.0+lane.1, from a checkout of that branch at `09dc8024a` | 11 files, 73,862 bytes |

## How `m0-free-rotor-lane-5` was confirmed (removed, and in the history)

Step 8 lets a physical approximation name the pieces of code that compute what it applies to and the numbers they ran
with (`docs/spatial_replay_v2/MODELLED_PARTS.md`, with the lead's answers of 9 December 2026), and Milestone 0's driver
now gives both for its rotor: the model and the kind its sentence `model` names (`cells.model.resolved_pump_tissue@3`,
role `model`; `cells.kind.transporter@1`, role `kind`), no law, and its drag as it ran (0.25 and 0.5 pN nm s/rad, the
arms' own parameter, which both validators hold equal to the run's), with its source in words. Both validators of the
branch pass `m0-free-rotor-lane-4` as well: nothing it has became wrong. Compared with `m0-free-rotor-lane-4`, file by
file: each run's data file, its events and its source arrays are the same bytes; each run's view differs only in the
rotor's entry's `pieces` and `parameters`, added (13,109 to 13,535 and 13,534 bytes); each run's evidence in the
digest of the engine's own run manifest alone (`run_manifest_sha256`), whose run was made again; and the manifest in
`created_utc` alone. Every JSON document of it was read before it was committed.

`m0-free-rotor-lane-4` was left in place while `tools/check_spatial.mjs` and `tools/measure_spatial.mjs` named it
in their constant `ROTOR_SOURCE` and `tests/spatial_view.test.mjs` read its manifest; when the view was merged with
step 8 they moved to `m0-free-rotor-lane-5`, and on 10 December 2026 to `m0-free-rotor`.

## How `m0-free-rotor-lane-4` was confirmed (removed, and in the history)

Step 4 removes `index_maps.entity` for every track and asks each chunk of a quantity of numbers for its least and its
most (`docs/spatial_replay_v2/FIELDS.md`, "Storage"; `POPULATIONS.md`, answer 12), so both validators of the branch
refuse `m0-free-rotor-lane-3` (`array.descriptor`, for each of the 30 arrays that map an entity axis, which are then not
read on), and the recorder of step 4 writes neither the map nor an index without the pair. Compared with `m0-free-rotor-lane-3`, file by file:
each run's data file, its events and its view are the same bytes; each run's array index differs only in the 15 maps
of an entity axis it no longer gives and in the least and the most it now gives on ten chunks, those of the speed, the
work, the heat and the torque (the speed's masked left-limit rows not counted: 32, -32 and 0 rad/s at the first drag,
16, -16 and 0 at twice it, the torque over the drag); each run's evidence in the digest of the engine's own run manifest
alone (`run_manifest_sha256`), whose run was made again; and the manifest in `created_utc` alone. Every JSON document
of it was read before it was committed.

`m0-free-rotor-lane-3` was left in place for a while, as `m0-free-rotor-lane-2` was at step 3, since
`tools/check_spatial.mjs` and `tools/measure_spatial.mjs` named it in their constant `ROTOR_SOURCE`. When the view was
merged with step 4 on 9 December 2026, both moved to `m0-free-rotor-lane-4`, and `m0-free-rotor-lane-3` was removed.
It stays in the history.

## How `m0-free-rotor-lane-3` was confirmed (removed, and in the history)

It was the lane's development recording of revision 2.0 with step 3 (11 files, 73,734 bytes).

Step 3 makes a view's `fields` a required section, possibly empty (`docs/spatial_replay_v2/FIELDS.md`), so both
validators of the branch refuse `m0-free-rotor-lane-2`, whose views have none (`view.field`), and the recorder of step 3
writes the section in every view. Compared with `m0-free-rotor-lane-2`, file by file: each run's data file, its events
and its array index are the same bytes; each run's view differs in one value alone, `fields: []`, which step 3 adds;
each run's evidence in the digest of the engine's own run manifest alone (`run_manifest_sha256`), whose run was made
again; and the manifest in `created_utc` alone. Its parameters and its sweep over the drag are those of
`m0-free-rotor-lane-2`, below.

`m0-free-rotor-lane-2` was left in place for a while, since `tools/check_spatial.mjs` and
`tools/measure_spatial.mjs` still named it and were the files of the builder of the comparison's view. When that
view was merged into the integration branch on 9 December 2026, both tools' constant `ROTOR_SOURCE` moved to
`m0-free-rotor-lane-3`, and `m0-free-rotor-lane-2` was removed. It stays in the history.

## How `m0-free-rotor-lane-2` was confirmed (removed, and in the history)

It was the lane's development recording of revision 2.0 with step 2 (8 December 2026, from a checkout of the
branch at `c35f20abc`: the cut and comparisons; 11 files, 73,704 bytes). It took the place of
`m0-free-rotor-lane-1`, the lane's first development recording of revision 2.0 (8 December 2026, from `757c01ea4`:
the cut alone), which is removed and stays in the history. Compared with it, file by file:
each run's data file, its events, its view and its array index are the same bytes; each run's evidence differs in the
digest of the engine's own run manifest alone (`run_manifest_sha256`), whose run was made again; and the manifest
differs in what step 2 adds and in `created_utc`. It declares the run's parameters (the drag, the step and the end,
each with its label and its unit) and states the two arms as a sweep over the drag, `across-the-drag`: neither arm
is called a control in the driver or in `MILESTONE_0.md`, so they are stated as two points of the one parameter they
differ in. The torque's schedule, a list, is no parameter's value any more (a parameter's value is a number, words,
or true or false): the package holds it as the torque's track and its events, as it did before.

`m0-free-rotor-lane-1` took the place of `m0-free-rotor`, the package the lead recorded with recorder 0.1.0 from the
frozen snapshot of revision `abd21c06f` at the landing of Milestone 0 (D458 in `docs/DECISIONS.md`; tag
`spatial-replay-m0-landed-2026-12-02`), which was committed here on 2 December 2026 and is removed: revision 2.0 reads
no package of the formats `@2`, so no reader of that package is left on this branch. It stays in the history, and on
main until revision 2.0 lands. Compared with it, file by file:

- **The same bytes:** each run's data file (`data/arrays.bin`, 9,352 bytes each) and its events.
- **The same but for the format and the version:** each run's view and its array index, whose `format` moved from
  `@2` to `@3` and whose `schema_version` from `2.0.0` to `3.0.0`, and nothing else.
- **The manifest and each run's evidence** differ in what names the recording: the manifest's format and version as
  above, the recorder's version (`0.1.0` to `0.3.0+lane.1`), the source (a frozen snapshot's identity, and now the
  words of a checkout), `created_utc`, and in the evidence the digest of the engine's own run manifest
  (`run_manifest_sha256`), whose run was made again. Every other value is the same.

The earlier confirmations of `m0-free-rotor` hold for these arrays, since they are its bytes: its times, angle, work
and heat were the bytes of the engine's own saved arrays of the two runs, and its speed the engine's observed speed,
with the row at each change of the torque given to the later segment and the earlier segment's last row masked
(compared element by element on 2 December 2026, by the builder of the test and again by the lane at the merge).
