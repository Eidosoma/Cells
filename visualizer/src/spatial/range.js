// The range of a quantity over a run: the least and the most of every saved sample it holds, for a scale that colours
// by it (src/lenses/spatial_colour.js; docs/spatial_replay_v2/SPECIFICATION.md, section 13.2, "Quantity selection,
// legend"). It reads the track's own arrays whole, through the run's store, as the card's chart does: every unmasked
// value of every entity (or of every point of a curve) in every segment. A masked sample is no value and is not
// counted. A value between two samples, by any policy a track may declare, lies between saved values, so no value the
// playhead shows falls outside the range. Nothing here knows of drawing.

/** Bytes of a run's resources a range is read from at most: past this, the range is not read here yet. */
export const RANGE_LIMIT = 32 << 20;

/**
 * The range of a scalar quantity of a run: { low, high, count, codes } where `codes` is the set of the numbers a
 * categorical quantity stores; `count` is the number of saved values counted, 0 where none is. Where the track cannot
 * be read whole here, { count: 0, note } says why. Throws nothing: a problem of reading is said in `note`. For a
 * quantity that lists members (quantity_members@1), `member` is the place of the one whose range is read among each
 * element's numbers: only its values are counted, and an element's one place in the mask holds for all its members.
 */
export async function rangeOf(run, trackId, { limit = RANGE_LIMIT, member = 0 } = {}) {
  const track = run.tracks.get(trackId), store = run.store;
  const out = { low: Infinity, high: -Infinity, count: 0, codes: new Set(), note: null };
  if (!track || !store) return { ...out, note: "This run did not save it." };
  const per = track.members?.length ?? 1; // each element's numbers
  const segments = run.streams.get(track.stream)?.segments ?? [];
  const entries = segments.map((segment) => ({ segment, entry: track.entries.get(segment.id) })).filter((item) => item.entry);
  // The resources its values and masks lie in, each once, and how many bytes they are.
  const names = new Set();
  for (const { entry } of entries) for (const id of [entry.arrays.value, entry.arrays.validity].filter(Boolean)) for (const chunk of store.descriptor(id).chunks) names.add(chunk.resource);
  const bytes = [...names].reduce((sum, name) => sum + (store.index.resources[name]?.byte_length ?? 0), 0);
  if (bytes > limit) return { ...out, note: "Too many samples to read its range here yet." };
  try {
    for (const name of names) await store.read(name);
    for (const { segment, entry } of entries) {
      const value = entry.arrays.value, mask = entry.arrays.validity ?? null;
      for (let row = 0; row < segment.rows; row += 1) {
        const at = store.row(value, row), flags = mask ? store.row(mask, row) : null;
        if (!at || (mask && !flags)) return { ...out, count: 0, note: "Its samples could not all be read." };
        for (let place = per > 1 ? member : 0, element = 0; place < at.width; place += per, element += 1) {
          if (flags && !flags.values[flags.offset + element]) continue;
          const number = at.values[at.offset + place];
          out.count += 1;
          if (number < out.low) out.low = number;
          if (number > out.high) out.high = number;
          if (track.categories) out.codes.add(number);
        }
      }
    }
  } catch (error) {
    return { ...out, count: 0, note: String(error?.says || error?.message || error) };
  }
  return out;
}
