// The range of a quantity over a run, for a scale that colours by it (src/lenses/spatial_colour.js;
// docs/spatial_replay_v2/SPECIFICATION.md, section 13.2, "Quantity selection, legend"). It is read from the run's index
// alone, from no resource, however large the run (revision 2.0, step 4: docs/spatial_replay_v2/FIELDS.md, "Storage"):
// each chunk of a quantity's values that are numbers gives value_min and value_max, the least and the most of its values
// that are read (a masked sample is no value), which both validators hold against the values. A value between two
// samples, by any policy a track may declare, lies between saved values, so no value the playhead shows falls outside the
// range. With members (quantity_members@1) the pair is over the whole chunk, every member together (the lead's answer 4):
// the range of one member is not in the index, and the range given for any member is the quantity's, which bounds it. A
// category gives no least and most: its scale is its named numbers. Nothing here knows of drawing.

/**
 * The range of a scalar quantity of a run: { low, high, count, codes, note }. `low` and `high` are the least and the
 * most over the chunks of the track's values in every segment of its stream; `count` is the number of chunks that give
 * them (a chunk none of whose values is read gives neither), 0 where none does; `codes` is the set of the numbers a
 * categorical quantity names, whose `count` is the number of its chunks of values. Nothing is fetched, and it throws
 * nothing: where the run did not save the track, or the track is no quantity of numbers or of named numbers, `note`
 * says so. `options.member` (the place of a member among a quantity's members, which the view passes) is taken and
 * changes nothing: the index gives one pair for every member of a chunk; `options.limit`, the bytes the pass of revision
 * 1.7 read at most, is gone with that pass. The call keeps its form (async, with its options), so that the view's code
 * needs no change.
 */
export async function rangeOf(run, trackId, options = {}) {
  const track = run.tracks.get(trackId), store = run.store;
  const out = { low: Infinity, high: -Infinity, count: 0, codes: new Set(), note: null };
  if (!track || !store) return { ...out, note: "This run did not save it." };
  const segments = run.streams.get(track.stream)?.segments ?? [];
  const chunks = segments.flatMap((segment) => {
    const id = track.entries.get(segment.id)?.arrays.value;
    return id ? store.descriptor(id).chunks : [];
  });
  if (track.categories) {
    // A category's scale is its named numbers; its chunks give no least and most.
    for (const key of Object.keys(track.categories)) out.codes.add(Number(key));
    out.low = Math.min(...out.codes);
    out.high = Math.max(...out.codes);
    out.count = chunks.length;
    return out;
  }
  if (track.kind !== "quantity" || track.layout?.value === undefined || track.declared?.quantity?.components) return { ...out, note: "Its values are not one number, and no scale is read of them." };
  for (const chunk of chunks) {
    if (typeof chunk.value_min !== "number" || typeof chunk.value_max !== "number") continue; // none of its values is read
    out.count += 1;
    if (chunk.value_min < out.low) out.low = chunk.value_min;
    if (chunk.value_max > out.high) out.high = chunk.value_max;
  }
  return out;
}
