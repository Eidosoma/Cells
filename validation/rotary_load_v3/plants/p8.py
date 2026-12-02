"""P8: the angle advanced per fmol of cycles, not per rotor (spec/LAWS.md §11).

Replaces `cells.kinds.transporter._population_rates` so each turned rotor's angle rate is
`theta * J` (with `J` in fmol/s) instead of `theta * j`, producing `theta_p = theta* N_r / n_f`
and `rotor_turns` residual `R_8(t) = theta*(t)(N_r / n_f - 1)` at `P8 L3-1 h=0.00390625`.
"""

ID = "P8"
CHANGE = "the angle advanced per fmol of cycles, not per rotor"


def apply():
    from cells.kinds import transporter

    rates = transporter._population_rates

    def planted(state, potentials, control, p, *, xp):
        out = rates(state, potentials, control, p, xp=xp)
        if transporter.ROTOR_LAYOUT_FIELDS[0] not in type(p)._fields or not p.cycle_turns.shape[0]:
            return out
        e = transporter._evaluate(state, potentials, control, p, xp=xp)
        pop = p.rotor_population
        per_fmol = p.cycle_step_angle[pop] * e.turning.j[pop]
        angle = xp.where(p.rotor_turned, per_fmol, out.derivatives["rotor_angle_rad"])
        return out._replace(derivatives=dict(out.derivatives, rotor_angle_rad=angle))

    transporter._population_rates = planted
