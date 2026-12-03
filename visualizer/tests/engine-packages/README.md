# Runs of the engine, committed as their source packages

Each folder here is a source package of the spatial replay (`cells.experiment_package@2`, level `source`) that the
engine's recorder wrote of a real run, committed byte for byte. Every other package of the viewer's tests is a
fixture with invented numbers (`tools/make_replay_fixtures.py`). These hold the engine's own.

| Folder | The run | Recorded | Size |
| --- | --- | --- | --- |
| `m0-free-rotor` | Milestone 0's (`docs/spatial_replay_v2/MILESTONE_0.md`): one free overdamped rotor under an outside torque that is set, reversed and taken away, in two arms that differ in their drag. For development only, not judged | By `validation/spatial_replay/m0_rotor.py` with recorder 0.1.0, from the frozen snapshot of revision `abd21c06f`, at the lead's landing of Milestone 0 (D458 in `docs/DECISIONS.md`; tag `spatial-replay-m0-landed-2026-12-02`) | 11 files, 73,689 bytes |

## What reads them

- `tests/spatial_replay.test.mjs`: both validators, the packager and the reader, held to numbers derived by hand from
  the run's own parameters.
- `tools/check_spatial.mjs`: the view in a browser.
- `tools/measure_spatial.mjs`: the measurements of `docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md`, section 6.

Each of them packs the source package into a scratch folder under `out/`. No play package is committed.

## The rules for a folder here

`docs/spatial_replay_v2/DECISIONS.md`, decision 14.

- **Byte for byte, and never edited.** A package is committed as the recorder wrote it. A later recording is a new
  folder under a new name.
- **Named by its own identity.** The manifest's `provenance.source` gives the revision and the snapshot the run was
  made from. No file here names a path of any machine.
- **Public and licensed.** Only a package whose manifest says `visibility: public` and states a licence is committed.
- **Small.** A package here is read by every run of the tests: tens of kilobytes, not megabytes.
- **Checked as it stands:** `python3 -I tools/check_replay_package.py tests/engine-packages/m0-free-rotor`.

The repository's top `.gitignore` leaves out every folder named `runs/`, which is a package's own layout. This
folder's packages are excepted in `visualizer/.gitignore`.

## How `m0-free-rotor` was confirmed

- It is the same bytes as the package the lead recorded with the landing (a recursive comparison, 2 December 2026).
- Its times, angle, work and heat are the bytes of the engine's own saved arrays of the two runs, and its speed is
  the engine's observed speed, with the row at each change of the torque given to the later segment and the earlier
  segment's last row masked. Compared element by element on 2 December 2026, by the builder of the test and again
  by the lane at the merge.
- A rerun of the driver from a checkout, with recorder 0.2.0, wrote the same bytes in each run's arrays, view, events
  and array index. The manifest and the evidence differ where they name the recorder's version, the source and the
  engine's run manifest.
