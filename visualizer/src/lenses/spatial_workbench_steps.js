// What the timeline's steps stop at in the spatial replay's view (src/lenses/spatial.js): the saved samples of a
// stream, as before, or the changes of a state (docs/spatial_replay_v2/SPECIFICATION.md, section 13.2).
//
// A state is a quantity of one number that is a category, or that is held from each sample to the next: it keeps a
// value and then takes another. One member of a held quantity that lists members is a state too: the member the view
// has chosen of that quantity, so that the steps follow the choice of member where it changes. So is the member of a
// population chosen on the page: each state of its population at its row, as an entity's (memberStates). Chosen, the timeline's
// steps (its arrow keys, the card's two buttons) go from change to change of it: of one state of one part, or of
// every state of a part. A step rests just before a change first, where
// the run has another state there, and then at it (src/spatial/changes.js), on the playhead's own clock. With two runs
// shown, the changes are those of both: each run's own time put on the playhead's (src/spatial/lineup.js: `stop`, so
// that the run is read at its own recorded time exactly there).
//
// The choice lives here, on the view's workbench; the card reads it and holds none.

import { offered, offeredMembers } from "../charts/sheet.js";
import { memberFits, memberSeries } from "../charts/members.js";
import { changesOf, neighbourChange, sidesAt } from "../spatial/changes.js";
import { isMemberOf, memberName, numberOf } from "./spatial_population.js";

export class StepChoice {
  constructor(view) {
    this.view = view;
    this.choice = null; // the id of what the steps stop at, or null: the saved samples
    this.found = null; // { key, changes }: the changes of the choice, for the arms and the lineup they were read for
  }

  /**
   * The states of the runs shown: what `offered` gives of them (src/charts/sheet.js) that is a category or is held;
   * and of each held quantity that lists members (`offeredMembers`), one member's, the member the view has chosen of
   * that quantity (the card's choice where it charts or colours by the quantity, else its first): `member_id`, with
   * the member's label in the state's. A quantity's members are never each a state of the list, however many they are.
   */
  states() {
    if (!this.view.built) return [];
    const runs = this.view.arms.map((arm) => arm.run);
    const ofMembers = offeredMembers(runs).filter((item) => item.held).flatMap((item) => {
      const member = item.members.find((one) => one.member_id === this.view.memberOf?.(item.track_id)?.member_id) ?? item.members[0];
      return member ? [{ ...item, member_id: member.member_id, label: `${item.label}: ${member.label}` }] : [];
    });
    return [...offered(runs).filter((item) => item.category || item.held), ...ofMembers, ...this.memberStates()];
  }

  /**
   * The states of the member of a population chosen on the page (populations@1), as an entity's are: each quantity of
   * its population of one number that is a category or is held, at the member's row, where one member's series of it
   * fits what a chart of one member reads (src/charts/members.js, memberFits). Its `entity_id` is the member's id.
   */
  memberStates() {
    const chosen = this.view.chosenMember?.();
    if (!chosen) return [];
    const run = chosen.arm.run, population = [...(run.populations?.values() ?? [])].find((item) => isMemberOf(chosen.member, item.id));
    if (!population) return [];
    const held = (track) => [...track.entries.values()].every((entry) => entry?.policy.value === "hold");
    return [...run.tracks.values()]
      .filter((track) => track.population === population && track.kind === "quantity" && !track.members && !track.onPoints && Object.keys(track.layout ?? {}).length === 1 && track.layout.value === 1 && (track.categories || held(track)) && memberFits(run, track.id))
      .map((track) => ({ track_id: track.id, entity_id: chosen.member, label: `${track.label} · ${memberName(run, population, numberOf(chosen.member))}`, category: Boolean(track.categories), held: held(track), member: true }));
  }

  /** What the steps can stop at besides saved samples: [{ id, label, states }], each state alone, then every state of a part that has several. */
  choices() {
    const states = this.states(), run = this.view.arms[0]?.run, out = states.map((item) => ({ id: `${item.track_id}@${item.entity_id}`, label: `Changes of ${item.label}`, states: [item] }));
    for (const entity of [...new Set(states.map((item) => item.entity_id))]) {
      const mine = states.filter((item) => item.entity_id === entity);
      if (mine.length > 1) out.push({ id: `part:${entity}`, label: `Changes of any state of ${run?.entities.get(entity)?.label ?? entity}`, states: mine });
    }
    return out;
  }

  /** Stop at the changes of one of `choices()` (its id), or at saved samples (null). */
  set(id) {
    this.choice = this.choices().some((item) => item.id === id) ? id : null;
    this.found = null;
    this.view.onChrome?.();
  }

  /** The words of the two controls that step. */
  words() {
    return this.chosen() ? { before: "Change before", after: "Change after", group: "Changes of state" } : { before: "Sample before", after: "Sample after", group: "Saved samples" };
  }

  /** The choice as it stands for the runs shown: one of `choices()`, or null where the steps stop at saved samples. */
  chosen() {
    return this.choice ? (this.choices().find((item) => item.id === this.choice) ?? null) : null;
  }

  /**
   * The changes of the choice in the runs shown, on the playhead's clock, in order, each time once: [{ time, sides }]
   * (src/spatial/changes.js). Read once for the arms and the lineup they are of.
   */
  async changes() {
    const view = this.view, chosen = this.chosen();
    if (!chosen) return [];
    // The member chosen of a quantity is part of what the changes are of: another member chosen, they are read again.
    const key = `${chosen.id}\n${chosen.states.map((state) => state.member_id ?? "").join(",")}\n${view.arms.map((arm) => arm.run.id).join(",")}\n${view.lining.choice?.id ?? ""}`;
    if (this.found?.key === key && this.found.arms === view.arms) return this.found.changes;
    const arms = view.arms, lining = view.lining, at = new Map(); // a playhead time -> who changes there
    for (const arm of arms) {
      for (const state of chosen.states) {
        // A member's state (memberStates) is read as one member's series of its population's track (src/charts/members.js).
        const track = arm.run.tracks.get(state.track_id);
        if (!(track?.population ? isMemberOf(state.entity_id, track.population.id) : track?.entities?.includes(state.entity_id))) continue;
        const series = track.population ? await memberSeries(view.series, arm.run, state.track_id, state.entity_id) : await view.series.read(arm.run, state.track_id, state.entity_id, state.member_id ?? null);
        for (const own of changesOf(series)) {
          const time = lining.stop(arm.k, own);
          if (!at.has(time)) at.set(time, []);
          at.get(time).push({ run: arm.run, series, own });
        }
      }
    }
    const changes = [...at.entries()].sort((a, b) => a[0] - b[0]).map(([time, who]) => {
      let asked = null;
      // Whether any state that changes there is another just before: asked of the reader, once, when a step looks at it.
      const sides = () => (asked ??= Promise.all(who.map((one) => sidesAt(one.run, one.series, one.own))).then((all) => all.some((found) => found.differ)));
      return { time, sides };
    });
    if (arms === view.arms && lining === view.lining) this.found = { key, arms, changes };
    return changes;
  }

  /**
   * The place the timeline steps to from a place, where the steps stop at changes: a promise of { time, side }, or of
   * null where no change lies that way. Null (no promise) where the steps stop at saved samples: the view's own way.
   */
  neighbour(time, direction, side) {
    if (!this.chosen()) return null;
    return this.changes().then((changes) => neighbourChange(changes, time, direction, side));
  }

  /** How many changes the choice has in the runs shown, in words; null where the steps stop at saved samples. */
  async said() {
    const chosen = this.chosen();
    if (!chosen) return null;
    const count = (await this.changes()).length;
    return count ? `${count.toLocaleString("en-US")} ${count === 1 ? "change is" : "changes are"} saved. A step rests just before a change, then at it.` : "No change of it is saved: a step stays where it is.";
  }
}
