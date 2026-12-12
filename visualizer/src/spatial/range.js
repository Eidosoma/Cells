// The range of a quantity over a run, for a scale that colours by it (src/lenses/spatial_colour.js;
// docs/spatial_replay_v2/SPECIFICATION.md, section 13.2, "Quantity selection, legend"). A masked sample is no value and is
// not counted. A value between two samples, by any policy a track may declare, lies between saved values, so no value the
// playhead shows falls outside the range. Nothing here knows of drawing. Two ways, by what the quantity is:
//
//   - A quantity of one number (revision 2.0, step 4: docs/spatial_replay_v2/FIELDS.md, "Storage"): read from the run's
//     index alone, and from no resource, however large the run. Each chunk of its values gives value_min and value_max,
//     the least and the most of its values that are read, which both validators hold against the values.
//   - One member of a quantity that lists members (quantity_members@1): the member's own least and most, read from the
//     track's arrays whole through the run's store, as revision 1.7's pass read them, every unmasked value of that member,
//     at most RANGE_LIMIT bytes of resources. The index cannot give it: its pair is chunk-wide, over every member together
//     (the lead's answer 4), and members may differ by orders of magnitude, so that a small one on its quantity's range
//     would be one flat colour. Past the limit, the range is its quantity's from the index, which holds the member's
//     values; `note` says so, and the legend shows the note.
//
// A category gives no least and most: its scale is its named numbers. A vector has no scale.

/** Bytes of a run's resources one member's range is read from at most: past this, its quantity's range bounds it. */
export const RANGE_LIMIT = 32 << 20;

/** Whether a range has ends: a value was found, in the arrays or in the index. */
export const hasEnds = (range) => Boolean(range) && range.low <= range.high;

/** What a range past the limit says, in the legend: its ends are the quantity's, every member together. */
export const BOUNDED = "Too many samples to read this member's own range here: the scale is its quantity's, every member together, which holds the member's values.";

/**
 * The range of a scalar quantity of a run, or of one member of it: { low, high, count, codes, note }. `low` and `high`
 * are its least and its most (Infinity and -Infinity where no value is found: hasEnds); `count` is the number of saved
 * values this call read from the arrays to find them, one for each unmasked element at each sample, as revision 1.7's
 * pass counted: 0 where the ends were read from the index (a quantity of one number, or a member past the limit), which
 * reads no value; `codes` is the set of the numbers a categorical quantity names. Throws nothing: where the run did not
 * save the track, the track is no quantity of numbers or of named numbers, or a member's samples could not be read,
 * `note` says so and there are no ends. `member` is the place of the member among each element's numbers, for a
 * quantity that lists members; `limit` the bytes of resources a member's range is read from at most.
 */
export async function rangeOf(run, trackId, { limit = RANGE_LIMIT, member = 0 } = {}) {
  const track = run.tracks.get(trackId), store = run.store;
  const out = { low: Infinity, high: -Infinity, count: 0, codes: new Set(), note: null };
  if (!track || !store) return { ...out, note: "This run did not save it." };
  const segments = run.streams.get(track.stream)?.segments ?? [];
  const entries = segments.map((segment) => ({ segment, entry: track.entries.get(segment.id) })).filter((item) => item.entry);
  if (track.categories) {
    // A category's scale is its named numbers; its chunks give no least and most, and none is read. A run that saved no
    // chunk of it has no value of it, and no ends.
    for (const key of Object.keys(track.categories)) out.codes.add(Number(key));
    if (!entries.some(({ entry }) => store.descriptor(entry.arrays.value).chunks.length)) return out;
    return { ...out, low: Math.min(...out.codes), high: Math.max(...out.codes) };
  }
  if (track.kind !== "quantity" || track.layout?.value === undefined || track.declared?.quantity?.components) return { ...out, note: "Its values are not one number, and no scale is read of them." };
  const fromIndex = () => {
    // The chunks' least and most (step 4): a chunk none of whose values is read gives neither.
    const found = { ...out };
    for (const { entry } of entries) {
      for (const chunk of store.descriptor(entry.arrays.value).chunks) {
        if (typeof chunk.value_min !== "number" || typeof chunk.value_max !== "number") continue;
        if (chunk.value_min < found.low) found.low = chunk.value_min;
        if (chunk.value_max > found.high) found.high = chunk.value_max;
      }
    }
    return found;
  };
  const per = track.members?.length ?? 0; // each element's numbers: one for each member
  if (!per) return fromIndex();
  // One member's own range, from the arrays: the resources its values and masks lie in, each once, and their bytes.
  const names = new Set();
  for (const { entry } of entries) for (const id of [entry.arrays.value, entry.arrays.validity].filter(Boolean)) for (const chunk of store.descriptor(id).chunks) names.add(chunk.resource);
  const bytes = [...names].reduce((sum, name) => sum + (store.index.resources[name]?.byte_length ?? 0), 0);
  if (bytes > limit) return { ...fromIndex(), note: BOUNDED };
  try {
    for (const name of names) await store.read(name);
    for (const { segment, entry } of entries) {
      const value = entry.arrays.value, mask = entry.arrays.validity ?? null;
      for (let row = 0; row < segment.rows; row += 1) {
        const at = store.row(value, row), flags = mask ? store.row(mask, row) : null;
        if (!at || (mask && !flags)) return { ...out, low: Infinity, high: -Infinity, count: 0, note: "Its samples could not all be read." };
        for (let place = member, element = 0; place < at.width; place += per, element += 1) {
          if (flags && !flags.values[flags.offset + element]) continue;
          const number = at.values[at.offset + place];
          out.count += 1;
          if (number < out.low) out.low = number;
          if (number > out.high) out.high = number;
        }
      }
    }
  } catch (error) {
    return { ...out, low: Infinity, high: -Infinity, count: 0, note: String(error?.says || error?.message || error) };
  }
  return out;
}
