"""A composite's values for the readers of a model's values (FR-8's engine gap,
validation/long_duration/RESULTS_20261118.md §7).

surface_pump_projective.settling reads the channel gates' targets as values.channel_targets. A
composite's values nest the inner model's under `ionic`, so the lookup found nothing and the readout
silently dropped the channel gates: at FR-8's W0's initial row it reported the junction gates'
largest distance (1.8e-4) where the channel gates' is 0.022, 124 times larger. The composite's
values now forward the inner's targets as a property, with no field added, so settling on the
composite equals settling on the inner model at the composite's view and effective control, as
FR-8's M4 evaluates it. Planted: the values without the property, as the composite's were, report
the junction gates' distance only, which the test tells apart.
"""

import jax
import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.schedule import control_values
from cells.models import surface_pump_projective as projective
from cells.registry.models import get_model
from validation.long_duration import worlds


def w0():
    """FR-8's W0 (validation/long_duration/worlds.w0), bound, with its control at t = 0."""
    spec = parse_spec(worlds.w0(end=0.01))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    controls = control_values(spec, [0.0])
    control = type(controls)(*(np.asarray(v)[0] for v in controls))
    return model, state, control, p


def at_the_view(model, state, control, p):
    """settling on the inner model at the composite's view and effective control (FR-8's M4)."""
    return projective.settling(
        model.inner,
        model.inner_state(state),
        model.control_view(control, state, p, xp=np),
        model.view(p, state, xp=np),
    )


def test_settling_on_a_composite_reads_its_channel_gates():
    model, state, control, p = w0()
    values = model.readouts(state, control, p, xp=np)
    assert values.channel_targets is values.ionic.channel_targets
    # A property, not a field: the values' fields, and so every record and traced program, are
    # unchanged; a rebuilt or traced copy keeps it.
    assert "channel_targets" not in type(values)._fields
    assert type(values._replace(valid=values.valid)) is type(values)
    assert type(jax.tree_util.tree_map(lambda x: x, values)) is type(values)
    direct = projective.settling(model, state, control, p)
    assert direct[0] and direct == at_the_view(model, state, control, p)

    # Planted: the values without the property, as the composite's were before the fix.
    plain = type(values).__bases__[0]

    class Before:
        def readouts(self, *args, **kwargs):
            return plain(*model.readouts(*args, **kwargs))

    before = projective.settling(Before(), state, control, p)
    assert before[0] and before[1] == direct[1]
    assert direct[2] > 100 * before[2] > 0  # The channel gates were dropped (FR-8: 124 times).


def test_departing_occupant_rate_uses_actual_preceding_step_controls():
    """Finding 7 regression: halving a reaction multiplier at 10 ms followed by replacement at
    11 ms (dt = 1 ms, where 0.011 - 0.001 = 0.009999999999999998 < 0.010) must observe the
    departing occupant at 0.5x across direct, windowed, restart-at-event, deferred-history,
    and off-grid preceding-change slices."""
    from cells.execution.grid import EventGrid
    from cells.registry.inventory_species import add_inventory_species
    from validation.tissue import secreted_species_fixtures as sfx_sec
    from validation.tissue import site_occupancy_fixtures as sfx_site
    from validation.tissue import species_reactions_fixtures as rfx

    dt, t_change, t_event, end = 1e-3, 0.010, 0.011, 0.012
    assert t_event - dt < t_change  # The binary64 subtraction underflow that doubled the rate.

    def build(changes):
        pops = [
            sfx_site.population("o1", patch="contact_1", theta0=0.5),
            sfx_site.population("i1", patch="wall_cell_1", face="inside", theta0=0.3),
            sfx_site.population("o0", patch="contact_0", theta0=0.4),
        ]
        raw = sfx_site.replaced_sites(
            pops,
            {"o1": (0.1, 2.0, None), "i1": (0.9, 0.5, None)},
            t_e=t_event,
            dt=dt,
            end=end,
            observation_times=[0.0, t_change, t_event, end],
        )
        raw = add_inventory_species(
            raw, "P", trace_mM=1e-9, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
        )
        species = [
            rfx.species(sfx_sec.SPECIES, moieties={"X": 1}),
            rfx.species("P", moieties={"X": 1}, mu=-1.0),
        ]
        reaction = rfx.mass_action(
            "convert", {"cells": ["cell_1"]}, {sfx_sec.SPECIES: 1}, {"P": 1}, 2.0
        )
        raw = rfx.with_reactions(raw, species, [reaction], [("convert", None, changes)])
        raw["model"]["operators"][-1]["templates"] = [
            dict(template_id="T", multipliers={"convert": 0.25})
        ]
        return parse_spec(raw)

    spec = build([(0.0, 1.0), (t_change, 0.5)])
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    grid = EventGrid(spec)
    s_idx = list(spec.model.species_ids).index(sfx_sec.SPECIES)
    cell_s = float(
        np.asarray(p.amount_reference)[s_idx, 1] + np.asarray(state.amount_increment)[s_idx, 1]
    )

    def broadcast_history(n_rows):
        return model.STATE_TYPE(
            *(
                np.broadcast_to(np.asarray(v), (n_rows, *np.asarray(v).shape)).copy()
                for v in state
            )
        )

    # Direct full-grid observation: 10 ms and departing 11 ms both 0.5x; incoming 12 ms is 0.25x.
    full_times = grid.slice_array(0, len(grid) - 1)
    direct = model.observe_history(
        full_times, broadcast_history(len(full_times)), p, [t_change, t_event, end], spec
    )
    rates = np.asarray(direct.reaction_rate_fmol_per_s)[:, 0]
    assert np.isclose(rates[0], 2.0 * 0.5 * cell_s, rtol=1e-14, atol=0.0)
    assert np.isclose(rates[1], 2.0 * 0.5 * cell_s, rtol=1e-14, atol=0.0)
    assert np.isclose(rates[2], 2.0 * 0.25 * cell_s, rtol=1e-14, atol=0.0)

    # Windowed slices: ending at 11 ms, restart/window starting at 11 ms, deferred single-row slice.
    for slice_times, req in (
        (grid.slice_array(0, 11), [t_change, t_event]),
        (grid.slice_array(11, 12), [t_event, end]),
        (np.array([t_event], dtype=np.float64), [t_event]),
    ):
        obs = model.observe_history(
            slice_times, broadcast_history(len(slice_times)), p, req, spec
        )
        j = req.index(t_event)
        assert np.asarray(obs.reaction_rate_fmol_per_s)[j, 0].tobytes() == rates[1].tobytes()

    # Off-grid inner membrane schedule split at 10.4 ms before replacement at 11 ms:
    # EventGrid's preceding step starts at 10.4 ms (still in the 0.5x reaction regime).
    raw_split = spec.to_dict()
    raw_split["experiment"]["membrane_controls"][0]["schedule"].append(
        {"time": 0.0104, "availability": 0.75}
    )
    spec_split = parse_spec(raw_split)
    grid_split = EventGrid(spec_split)
    assert grid_split[grid_split.exact_index(t_event) - 1] == 0.0104
    obs_split = model.observe_history(
        np.array([t_event], dtype=np.float64), broadcast_history(1), p, [t_event], spec_split
    )
    assert np.asarray(obs_split.reaction_rate_fmol_per_s)[0, 0].tobytes() == rates[1].tobytes()
