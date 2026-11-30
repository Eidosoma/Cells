"""P3: a slip mode at a twentieth of the capacity, and the angle read from the population's ion transfer.

The planted law (LAWS.md §11) gains a slip mode with zero steps and no load, J_s = (κ/20)(c_P/c°)(1 − e^x), and reads
the rotor's angle from the population's ion transfer: θ advances by Θ (j + j_s), j_s = J_s n_f/N_r. The turning
mode's booked cycles, its heat, the rotor's works and drag heat and the speed readout stay the step mode's, so the
slip enters the angle alone. The patch adds Θ j_s to the rate of each turned rotor's angle
(cells.kinds.transporter._population_rates, `rotor_angle_rad`), with J_s formed sign-exactly from the turning mode's
own ln S (the law's ln (c_P/c°)), its affinity x and k a/20, where the mode runs (so a locked rotor stays still). So
`rotor_turns`, which compares θ with Θ (n_f/N_r) times the booked cycles, gains Θ j_s t (R₃), and every other ledger
closes.

**Its echo** (TABLE.md §4) holds the slip mode that the patch declares: `population.slip` is
{"capacity_fmol_s": κ/20}, κ the parsed population's capacity (`echoed`, which the driver applies to the echo of a
plant whose module has it).
"""

import copy

ID = "P3"
CHANGE = "a slip mode at a twentieth of the capacity, and the angle read from the population's ion transfer"
FRACTION = 20.0  # The slip mode's capacity is the population's over FRACTION.


def echoed(echo, definition):
    """The echo with the declared change: the slip mode's capacity, read from the parsed population's."""
    (population,) = definition["model"]["transporters"]["populations"]
    out = copy.deepcopy(echo)
    out["population"]["slip"] = {"capacity_fmol_s": float(population["capacity_fmol_s"]) / FRACTION}
    return out


def apply():
    from cells.kinds import transporter
    from cells.laws.cycles.forms import sign_exact_flux

    rates = transporter._population_rates

    def planted(state, potentials, control, p, *, xp):
        out = rates(state, potentials, control, p, xp=xp)
        if transporter.ROTOR_LAYOUT_FIELDS[0] not in type(p)._fields or not p.cycle_turns.shape[0]:
            return out  # Static: no rotor, or no population that turns one.
        e = transporter._evaluate(state, potentials, control, p, xp=xp)
        t = e.turning
        mode = p.cycle_turning_mode
        capacity = p.cycle_capacity_fmol_s * control.cycle_availability / FRACTION
        log_slip = xp.log(xp.where(t.running, capacity, 1.0)) + transporter._take(e.log_s, mode, xp=xp)
        slip = xp.where(t.running, sign_exact_flux(log_slip, t.x, xp=xp), 0.0)  # J_s, fmol/s.
        pop = p.rotor_population
        extra = xp.where(p.rotor_turned, p.cycle_step_angle[pop] * (slip[pop] * p.cycle_rotor_scale[pop]), 0.0)
        derivatives = dict(out.derivatives, rotor_angle_rad=out.derivatives["rotor_angle_rad"] + extra)
        return out._replace(derivatives=derivatives)

    transporter._population_rates = planted
