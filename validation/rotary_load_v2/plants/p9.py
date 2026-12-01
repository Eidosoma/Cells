"""P9: the drag torque lagged one step (spec/LAWS.md §11).

Lags the drag torque by one step (`w = w0 + r j_{n-1}`, `j_0 = 0`, no root solve) at
`P9 L2-0 h=0.00390625` by storing the applied step speed in `rotor_angle_scale_rad` via
`TRANSPORTER.book`, shifting torque by `-gamma * omega_lag` with zero drag inside `_evaluate`,
and reading back the lagged speed in `_population_readouts`.
"""

ID = "P9"
CHANGE = "the drag torque lagged one step"


def apply():
    from cells.kinds import transporter

    kind = transporter.TRANSPORTER
    book, evaluate, readouts = kind.book, transporter._evaluate, transporter._population_readouts

    def rotors(p):
        return transporter.ROTOR_LAYOUT_FIELDS[0] in type(p)._fields and p.rotor_count.shape[0]

    def planted_book(applied, start, end, control, p, dt, *, xp):
        values, ok = book(applied, start, end, control, p, dt, xp=xp)
        return dict(values, rotor_angle_scale_rad=applied("rotor_angle_rad")), ok

    def planted_evaluate(read, potentials, control, p, *, xp, voltage_ab=None):
        if rotors(p):
            lagged = xp.where(p.rotor_turned, p.rotor_gamma * read.rotor_angle_scale_rad, 0.0)
            control = control._replace(rotor_torque_pN_nm=control.rotor_torque_pN_nm - lagged)
            p = p._replace(rotor_gamma=xp.where(p.rotor_turned, 0.0, p.rotor_gamma))
        return evaluate(read, potentials, control, p, xp=xp, voltage_ab=voltage_ab)

    def planted_readouts(read, potentials, control, p, *, xp):
        out = readouts(read, potentials, control, p, xp=xp)
        if not rotors(p):
            return out
        *rest, speed, torque = out
        locked = (control.rotor_lock > 0.5) | ~transporter._rotor_active(p, xp=xp)
        turned = p.rotor_turned & ~locked
        kept = xp.where(turned, read.rotor_angle_scale_rad, xp.where(p.rotor_turned, 0.0, speed))
        torque = xp.where(
            turned,
            p.rotor_gamma * kept - control.rotor_torque_pN_nm,
            xp.where(p.rotor_turned, 0.0, torque),
        )
        return (*rest, kept, torque)

    object.__setattr__(kind, "book", planted_book)
    transporter._evaluate, transporter._population_readouts = planted_evaluate, planted_readouts
