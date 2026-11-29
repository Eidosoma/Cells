# The format sample's second dated hash note (the lead, 29 November 2026)

`FORMAT-SAMPLE-SHA256SUMS-2026-11-29` lists the sha256 of each of the format sample's 45 files, relative to
`validation/liquid_routing/format_sample/`, as filed for the tooling's landing. It supersedes the note of 28 November
for every later use; that note stays as the record of the sample the judge's reader first parsed.

**Why a second note.** The first sample's records named their snapshot by a path inside a worktree of the user's home
folder, which the public repository may not hold. The builder regenerated the sample from two frozen, clean snapshots
under `/mnt/workspaces/Cells/` (the landed engine with the tooling, and the lift branch for arm 6), as registered runs
are made. Against the first sample, every file is equal key by key and type by type, and every value is equal once the
revision strings, the hashes they feed and the snapshot paths are masked. Only `README.md` and
`takeover_map_sample.json` are byte-identical, since the rest record the new engine revision.

**How the hashes were made.** The lead recomputed each file's sha256 from the landing branch's commit (`git show`),
independently of the builder's list, and the two lists agree line for line. The judge's reader re-parses this sample
before the registration tag.

## A reading at the registration head (the lead, 29 November 2026, before the registration tag)

The sample regenerated at the registration head (protocol §5 step 10) is compared with the filed one with the revision
strings, the hashes they feed and the snapshot paths masked. One further field is read as one of those hashes:
`extra.restart_leg.manifest_sha256` in the restart record. It is the sha256 of the restart checkpoint's manifest, whose
`source_hashes` record the engine's `src/cells` files, so it changes with the engine's source exactly as
`engine_revision` does. Every other field of the restart record (the spec and its sha256, the state's sha256, the clock,
the random state and the runtime) is compared and must be equal. No band, criterion or plant changes.
