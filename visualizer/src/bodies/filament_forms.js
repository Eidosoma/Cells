// A flagellum's form as its motor's recorded turning has it, and the bundle by rule (docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 19; BODY_MODELS.md, point 8). The picture's own, from the species' file: nothing here
// draws, reads a run or names a species.
//
//   filamentOf(spec, u)       a flagellum's forms, hook, turning and times of change from its species' entry
//                             (schema/SPECIES.md, "A flagellum's forms"), lengths in the run's unit; null where it gives none
//   senseRuns(series, way, breaks)
//                             a motor's turning, read once from its part's unwrapped angle (a series the charts' reader
//                             gives, src/spatial/series.js): where its sense changes, as seen from the thread's far end
//   senseAt(runs, time)       that sense at a time: +1 counter-clockwise, -1 clockwise, 0 standing still, null unread
//   threadState(runs, time, filament, length, out)
//                             what a thread is at a time: up to three forms along it from its foot, with the fronts of the
//                             changes under way, and its place in the bundle
//   sideOf(places, time, window, axis, lean)
//                             which end of the rod the bundle stands behind, and how strongly, from the body's places
//
// The rules (section 19). A motor's sense is that of the change of its unwrapped angle between two saved rows that follow
// one another in one segment, both unmasked, no event breaking the track between them; the two angles the same number,
// or within the rounding of numbers of their size, is a motor standing still. A positive phase is a right-handed turn
// about the part's axis (the contract, section 7.4), so seen from the far end of a thread that leaves along +axis it is
// counter-clockwise: the sense is the sign of the change times the way the thread leaves (`way`). Nothing between two
// saved rows is invented: a change of sense stands on the saved row where its interval begins.
//
// A thread whose motor turns in the sense its species swims by takes the swimming form and joins the bundle; one turning
// the other way takes the reversed forms, in order, each after the dwell the file gives, and leaves the bundle; one
// standing still stands as it is. A change of form runs from the foot to the tip over the file's time for it, its front
// moving only while the motor turns. The state at a time is worked out from the motor's changes before it alone, never
// from the frames drawn before: a seek, a pause or a step back draws the same thread at the same time.

const TURN = 2 * Math.PI;
/** How many earlier changes of sense a thread's state is worked out from at most (beyond them every change has settled, or the picture takes it as settled). */
const LOOK_BACK = 64;
/** How many forms a thread is drawn with at once along its length: three, with two fronts between them (section 19.3). */
export const ZONES = 3;

const middle = (value) => (Array.isArray(value) ? (value[0] + value[1]) / 2 : value);

/**
 * A flagellum's forms and how they follow its motor, from its species' entry, every length in the run's unit (`u`: the
 * micrometres of one unit): { forms: [{ id, label, hand, radius, pitch, kappa, sources }], swims: { sense, form, sources },
 * reversed: { forms, sources }, hook: { length, sources }, changes: { leave, dwell, join, basis, sources }, widest, sources }.
 * `hand` is +1 for a right-handed helix and -1 for a left-handed one; `kappa` is the helix's signed wavenumber, hand times a
 * whole turn over its pitch (a right-handed helix turns the right-handed way about its axis as it runs out along it);
 * `swims.sense` is +1 where the species swims with its motors turning counter-clockwise seen from the thread's far end.
 * Null where the entry gives no forms: the thread is then the rigid helix of before.
 */
export function filamentOf(spec, u) {
  if (!spec || !Array.isArray(spec.forms) || !spec.forms.length || !spec.swims || !spec.reversed || !spec.changes || !spec.hook) return null;
  const forms = spec.forms.map((form) => {
    const radius = (form.radius_um ?? middle(form.across_um) / 2) / u, pitch = middle(form.pitch_um) / u, hand = form.hand === "right" ? 1 : -1;
    return { id: form.id, label: form.label, hand, radius, pitch, kappa: (hand * TURN) / pitch, sources: form.sources ?? [] };
  });
  const index = (id) => forms.findIndex((form) => form.id === id);
  const swim = index(spec.swims.form), reversed = (spec.reversed.forms ?? []).map(index);
  if (swim < 0 || !reversed.length || reversed.some((k) => k < 0 || k === swim)) return null;
  const changes = spec.changes;
  return {
    forms,
    swims: { sense: spec.swims.turning === "clockwise" ? -1 : 1, form: swim, sources: spec.swims.sources ?? [] },
    reversed: { forms: reversed, sources: spec.reversed.sources ?? [] },
    hook: { length: spec.hook.length_nm / 1000 / u, nm: spec.hook.length_nm, sources: spec.hook.sources ?? [] },
    changes: { leave: changes.leave_s, dwell: changes.dwell_s, join: changes.join_s, basis: changes.basis, sources: changes.sources ?? [] },
    widest: Math.max(...forms.map((form) => form.radius)),
    sources: [...new Set([...forms.flatMap((form) => form.sources), ...(spec.swims.sources ?? []), ...(spec.reversed.sources ?? []), ...(changes.sources ?? []), ...(spec.hook.sources ?? [])])],
  };
}

/** Within the rounding of two numbers of their size: four units in the last place of the larger. */
const same = (a, b) => Math.abs(b - a) <= 4 * Number.EPSILON * Math.max(Math.abs(a), Math.abs(b), Number.MIN_VALUE / Number.EPSILON);

/**
 * A motor's turning, read once from its part's angle (`series`: { n, t, v, ok, segs }, src/spatial/series.js): every
 * change of its sense, { start: Float64Array, sense: Int8Array, count, first, last, intervals }, each change standing on
 * the saved row where the interval of its new sense begins. `way` is +1 where the thread leaves along +axis and -1 along
 * -axis. `breaks` lists the times of exact events at which the run says the track is not continuous: an interval that
 * holds one (after its first row, up to and with its last) says nothing of the sense, and neither does one across a
 * segment's boundary or beside a masked row; such an interval begins no change. `first` and `last` are the times of the
 * first and last saved rows read. What is kept is a time and a sense for each change: the series may be let go.
 */
export function senseRuns(series, way, breaks = []) {
  const { t, v, ok, segs } = series, start = [], sense = [];
  let current = null, intervals = 0;
  const broken = (a, b) => {
    for (const time of breaks) if (time > a && time <= b) return true;
    return false;
  };
  for (let g = 0; g + 1 < segs.length; g += 1) {
    for (let n = segs[g]; n + 1 < segs[g + 1]; n += 1) {
      if ((ok && (!ok[n] || !ok[n + 1])) || !Number.isFinite(v[n]) || !Number.isFinite(v[n + 1]) || broken(t[n], t[n + 1])) continue;
      intervals += 1;
      const here = same(v[n], v[n + 1]) ? 0 : Math.sign(v[n + 1] - v[n]) * (way < 0 ? -1 : 1);
      if (here === current) continue;
      start.push(t[n]);
      sense.push(here);
      current = here;
    }
  }
  return { start: Float64Array.from(start), sense: Int8Array.from(sense), count: start.length, first: series.n ? t[0] : null, last: series.n ? t[series.n - 1] : null, intervals };
}

/**
 * The last change at or before a time (-1: before the first). On the side `before`, the limit from the left: a change that
 * stands on the time itself has not happened yet (on a saved row, the interval it ends).
 */
function changeAt(runs, time, side = "at") {
  const before = side === "before";
  let low = 0, high = runs.count;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (before ? runs.start[mid] < time : runs.start[mid] <= time) low = mid + 1;
    else high = mid;
  }
  return low - 1;
}

/** The motor's sense at a time on a side, as read (senseRuns): +1, -1 or 0; before the first change, the first; null where nothing was read. */
export function senseAt(runs, time, side = "at") {
  if (!runs?.count) return null;
  return runs.sense[Math.max(0, changeAt(runs, time, side))];
}

/** The form a sense settles in: the swimming form, or the last of the reversed ones; null for standing still. */
const settledOf = (filament, sense) => (sense > 0 === filament.swims.sense > 0 && sense !== 0 ? filament.swims.form : sense !== 0 ? filament.reversed.forms.at(-1) : null);

/**
 * A thread's state at a time, worked out from its motor's changes before it (senseRuns) and the species' forms
 * (filamentOf), into `out` (made once by the caller): { sense, swimming, forms: [three form indices from the foot out],
 * fronts: [two lengths along the filament from the hook's end], join (0 to 1: its place in the bundle), changing, toward
 * (the form a change under way is to, or -1), done (how far along it, 0 to 1) }. `length` is the filament's length (the
 * thread's past its hook). Where nothing was read, the thread is in the swimming form and out of the bundle, and `sense` is
 * null. On the side `before`, a change that stands on the time itself has not begun.
 */
export function threadState(runs, time, filament, length, out, side = "at") {
  const swim = filament.swims.form, { leave, dwell, join } = filament.changes, reversedForms = filament.reversed.forms;
  out.fronts[0] = out.fronts[1] = 0;
  out.changing = false;
  out.toward = -1;
  out.done = 1;
  if (!runs?.count) {
    out.sense = null;
    out.swimming = false;
    out.forms[0] = out.forms[1] = out.forms[2] = swim;
    out.join = 0;
    return out;
  }
  const isSwim = (sense) => sense !== 0 && sense > 0 === filament.swims.sense > 0;
  const settleTime = Math.max(join, leave, (reversedForms.length - 1) * (leave + dwell) + leave);
  const here = Math.max(0, changeAt(runs, time, side));
  // Where to begin: after the latest change before which the motor turned one way long enough for every change to have
  // settled (a motor standing still settles nothing: what it stood in came from before). Before the first change, the
  // thread is taken as settled in the form of its first sense that turns: the run records no change there.
  let from = here, steps = 0;
  while (from > 0 && steps < LOOK_BACK) {
    const before = from - 1;
    if (runs.sense[before] !== 0 && runs.start[from] - runs.start[before] >= settleTime) break;
    from -= 1;
    steps += 1;
  }
  let baseSense = from > 0 ? runs.sense[from - 1] : 0;
  if (baseSense === 0) for (let k = from; k < runs.count && baseSense === 0; k += 1) baseSense = runs.sense[k];
  let base = settledOf(filament, baseSense) ?? swim;
  // In the bundle as the sense before says; at the first change read, as that sense says (standing still: out of it).
  let joined = isSwim(from > 0 ? runs.sense[from - 1] : runs.sense[0]) ? 1 : 0;
  // The changes under way, oldest first, each { form, born, lasts } on the turning clock (time that the motor turns).
  const changes = (out.changes ??= []);
  changes.length = 0;
  let clock = 0;
  for (let k = from; k <= here; k += 1) {
    const sense = runs.sense[k], begins = runs.start[k], ends = k < here ? runs.start[k + 1] : Math.max(time, begins), span = Math.max(0, ends - begins);
    // At the first change read, nothing is begun: the thread already stands in its form there.
    const first = k === 0;
    if (sense !== 0 && !first) {
      if (isSwim(sense)) changes.push({ form: swim, born: clock, lasts: join });
      else for (let n = 0; n < reversedForms.length; n += 1) {
        const born = clock + n * (leave + dwell);
        if (born <= clock + span) changes.push({ form: reversedForms[n], born, lasts: leave });
      }
    } else if (sense !== 0 && first) {
      // The first sense read: settled in it, and in the bundle or not as it says.
      base = settledOf(filament, sense);
      joined = isSwim(sense) ? 1 : 0;
    }
    if (sense !== 0) clock += span;
    // Its place in the bundle: eased in over the joining time while the motor turns the way the species swims, out over
    // the leaving time while it turns the other way, and out over the joining time while it stands still (it relaxes).
    if (!first) joined = isSwim(sense) ? Math.min(1, joined + span / join) : Math.max(0, joined - span / (sense === 0 ? join : leave));
    // A change whose front has reached the tip is the thread's form from there on, and every older change is gone.
    for (let c = changes.length - 1; c >= 0; c -= 1) {
      const one = changes[c];
      if (one.born <= clock && clock - one.born >= one.lasts) {
        base = one.form;
        changes.splice(0, c + 1);
        break;
      }
    }
  }
  // The fronts, newest first: a change not yet begun on the clock (a reversed form waiting its dwell) has none. An older
  // change whose front a newer one has passed is gone (where the two times differ).
  const live = (out.live ??= []);
  live.length = 0;
  for (let c = changes.length - 1; c >= 0; c -= 1) {
    const one = changes[c];
    if (one.born > clock) continue;
    const front = Math.min(1, (clock - one.born) / one.lasts) * length;
    if (live.length && front <= live[live.length - 1].front) continue;
    live.push({ form: one.form, front, done: Math.min(1, (clock - one.born) / one.lasts) });
  }
  out.sense = runs.sense[here];
  out.swimming = isSwim(out.sense);
  out.join = joined;
  // Three forms from the foot out: the newest change's behind its front, the next's behind its own, and beyond the second
  // front the third newest change's form where there is one (the picture's own where more are under way), else the form
  // the thread had settled in.
  out.forms[0] = live[0]?.form ?? base;
  out.forms[1] = live[1]?.form ?? base;
  out.forms[2] = live[2]?.form ?? base;
  out.fronts[0] = live[0]?.front ?? 0;
  out.fronts[1] = live[1]?.front ?? out.fronts[0];
  out.changing = live.length > 0;
  out.toward = live[0]?.form ?? -1;
  out.done = live[0]?.done ?? 1;
  return out;
}

/** A new state for threadState, made once. */
export const newThreadState = () => ({ sense: null, swimming: false, forms: [0, 0, 0], fronts: [0, 0], join: 0, changing: false, toward: -1, done: 1 });

/**
 * Which end of the rod the bundle stands behind at a time, and how strongly: D from -1 to 1, its sign the end (+1 the end
 * at +axis), its size the bundle's strength. From the body's saved places (`places`, src/spatial/places.js: { t, xyz, ok,
 * segs }) over the last `window` of run time, and its long axis at the time drawn (`axis`, a unit vector in the world):
 * each interval between two saved places that follow one another in a segment counts +1 where the body moved along its
 * axis towards +axis (its motion along the axis larger than across it), -1 the other way, 0 where it stood or moved
 * across; D is minus the share of the window moving towards +axis less the share moving the other way (the bundle stands
 * behind), and the rest of the window takes the end its parts' axes lean to (`lean`, -1, 0 or +1: the run's own mounts).
 * A function of the time alone: where the motion along the axis turns round, D passes through naught.
 */
export function sideOf(places, time, window, axis, lean) {
  if (!places?.n || !(window > 0)) return lean;
  const { t, xyz, ok, segs } = places, from = time - window;
  let moving = 0, along = 0;
  for (let g = 0; g + 1 < segs.length; g += 1) {
    const a = segs[g], b = segs[g + 1];
    if (b - a < 2 || t[b - 1] <= from || t[a] >= time) continue;
    // The first interval that ends after the window's start, found by halves.
    let low = a, high = b - 1;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (t[mid + 1] <= from) low = mid + 1;
      else high = mid;
    }
    for (let n = low; n + 1 < b && t[n] < time; n += 1) {
      const lo = Math.max(t[n], from), hi = Math.min(t[n + 1], time);
      if (!(hi > lo) || (ok && (!ok[n] || !ok[n + 1]))) continue;
      const dx = xyz[3 * n + 3] - xyz[3 * n], dy = xyz[3 * n + 4] - xyz[3 * n + 1], dz = xyz[3 * n + 5] - xyz[3 * n + 2];
      const on = dx * axis[0] + dy * axis[1] + dz * axis[2], across = Math.hypot(dx - on * axis[0], dy - on * axis[1], dz - on * axis[2]);
      const size = Math.max(Math.abs(xyz[3 * n]), Math.abs(xyz[3 * n + 1]), Math.abs(xyz[3 * n + 2]), Math.abs(xyz[3 * n + 3]), Math.abs(xyz[3 * n + 4]), Math.abs(xyz[3 * n + 5]));
      if (!(Math.abs(on) > across) || Math.abs(on) <= 4 * Number.EPSILON * size) continue;
      const share = (hi - lo) / window;
      moving += share;
      along += Math.sign(on) * share;
    }
  }
  // Within the rounding of the window's shares, a body that moved one way through all of it stands wholly so.
  const side = -along + (moving >= 1 - 1e-9 ? 0 : (1 - moving) * lean);
  return Math.abs(side) >= 1 - 1e-9 ? Math.sign(side) : side;
}
