"""P5: the drag heat booked from the mean speed since t = 0 (spec/LAWS.md §11).

Replaces `transporter.TRANSPORTER.book` so free-rotor drag heat at each step end (`t > 0`) is
booked as `N_r gamma theta(t)^2 / t * 1e-9` pJ, carrying elapsed time `t` in
`rotor_angle_scale_rad` (unused by free-rotor `rotor_turns`, which is identically 0). Gives
`rotor_energy` residual `R_5(t) = D*(t) - D_p(t)` at `P5 T5f h=0.00390625`.
"""

ID = "P5"
CHANGE = "the drag heat booked from the mean speed since t = 0"


def apply():
    from cells.kinds import transporter
    from cells.laws.mechanics import overdamped_rotor as rotor

    kind = transporter.TRANSPORTER
    book = kind.book

    def planted(applied, start, end, control, p, dt, *, xp):
        t = start.rotor_angle_scale_rad + dt
        theta = end.rotor_angle_rad
        drag = rotor.PJ_PER_PN_NM * p.rotor_count * p.rotor_gamma * (theta * theta) / t
        values, ok = book(
            applied, start, end._replace(rotor_dissipated_energy_pJ=drag), control, p, dt, xp=xp
        )
        return dict(values, rotor_dissipated_energy_pJ=drag, rotor_angle_scale_rad=t), ok

    object.__setattr__(kind, "book", planted)
