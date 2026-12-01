"""P3: slip mode at kappa/20 and angle read from the population's ion transfer.

Implements spec/LAWS.md §11 for P3 (`P3 S h=0.0625`): adds slip flux
`J_s = (kappa / 20) (c_P / c^0) (1 - exp(x))` to the turned rotor's angle rate (`theta * j_s`
with `j_s = J_s n_f / N_r`) while leaving booked cycles, heats, works, and speed readout at the
turning mode's step rate, giving `rotor_turns` residual `R_3(t) = theta j_s t`.

Declares the slip capacity `kappa / 20` in `echoed` per baseline TABLE.md §4.
"""

import copy

ID = "P3"
CHANGE = (
    "a slip mode at a twentieth of the capacity, "
    "and the angle read from the population's ion transfer"
)
FRACTION = 20.0


def echoed(echo, definition):
    """Echo P3's declared slip capacity `kappa / 20` from the parsed population."""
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
            return out
        e = transporter._evaluate(state, potentials, control, p, xp=xp)
        t = e.turning
        mode = p.cycle_turning_mode
        capacity = p.cycle_capacity_fmol_s * control.cycle_availability / FRACTION
        log_slip = xp.log(xp.where(t.running, capacity, 1.0)) + transporter._take(
            e.log_s, mode, xp=xp
        )
        slip = xp.where(t.running, sign_exact_flux(log_slip, t.x, xp=xp), 0.0)
        pop = p.rotor_population
        extra = xp.where(
            p.rotor_turned, p.cycle_step_angle[pop] * (slip[pop] * p.cycle_rotor_scale[pop]), 0.0
        )
        derivatives = dict(
            out.derivatives, rotor_angle_rad=out.derivatives["rotor_angle_rad"] + extra
        )
        return out._replace(derivatives=derivatives)

    transporter._population_rates = planted
