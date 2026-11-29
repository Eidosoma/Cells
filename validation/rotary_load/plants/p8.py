"""P8: the angle advanced per fmol of cycles, not per rotor.

The rotor's angle advances by Θ J, J the turning mode's net rate in fmol of cycles per second, in place of Θ j, with
j = J n_f/N_r the rate of one rotor (LAWS.md §11): θ_p = θ* N_r/n_f. The patch sets the rate of each turned rotor's
angle (cells.kinds.transporter._population_rates, `rotor_angle_rad`) to Θ J; a locked rotor's J is 0. Its speed
readout, drag heat and works stay the rotor's. So `rotor_turns`, which compares θ with Θ (n_f/N_r) times the booked
cycles, gains θ*(N_r/n_f − 1) (R₈), and every other ledger closes.
"""

ID = "P8"
CHANGE = "the angle advanced per fmol of cycles, not per rotor"


def apply():
    from cells.kinds import transporter

    rates = transporter._population_rates

    def planted(state, potentials, control, p, *, xp):
        out = rates(state, potentials, control, p, xp=xp)
        if transporter.ROTOR_LAYOUT_FIELDS[0] not in type(p)._fields or not p.cycle_turns.shape[0]:
            return out  # Static: no rotor, or no population that turns one.
        e = transporter._evaluate(state, potentials, control, p, xp=xp)
        pop = p.rotor_population
        per_fmol = p.cycle_step_angle[pop] * e.turning.j[pop]  # Θ J, J in fmol of cycles per second.
        angle = xp.where(p.rotor_turned, per_fmol, out.derivatives["rotor_angle_rad"])
        return out._replace(derivatives=dict(out.derivatives, rotor_angle_rad=angle))

    transporter._population_rates = planted
