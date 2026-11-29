"""P5: the drag heat booked from the mean speed since t = 0.

At the end of every step (t > 0) the rotor's drag heat is booked as N_r γ θ(t)²/t × 10⁻⁹ pJ (LAWS.md §11), the heat
of a rotor turning at its mean speed θ/t since t = 0, in place of the integral of N_r γ ω². The patch replaces the
rotor axis's step-end booking (cells.kinds.transporter.book, the registered kind's `book` hook): it books that drag
heat after the step, and the rotor_energy scale's increment with it (the original book's formula, at the booked drag
heat). The elapsed time t it needs is kept in the rotor's angle scale, `rotor_angle_scale_rad`, which bounds
`rotor_turns` alone; at its place the rotor is free (`P5 T5f`, and the invented `inv-Tf`), and a free rotor's
`rotor_turns` is identically zero (cells.kinds.transporter._population_ledger_terms), so no check reads it otherwise.

So `rotor_energy`'s residual (the works less the drag heat; a free rotor's W_x = D*) is D*(t) − N_r γ θ*(t)²/t × 10⁻⁹
(R₅), and the shared energy ledger, which books the same drag heat, carries it too.

**Its side effect** (ruled in the protocol's reading 6: admitted, nothing scored): carrying t in
`rotor_angle_scale_rad` changes `rotor_turns`' bound, and so the tolerance of its pair in the entry's `checks`, under
the plant; nothing scored reads that pair.
"""

ID = "P5"
CHANGE = "the drag heat booked from the mean speed since t = 0"


def apply():
    from cells.kinds import transporter
    from cells.laws.mechanics import overdamped_rotor as rotor

    kind = transporter.TRANSPORTER
    book = kind.book

    def planted(applied, start, end, control, p, dt, *, xp):
        t = start.rotor_angle_scale_rad + dt  # The step end's time, kept since t = 0.
        theta = end.rotor_angle_rad
        drag = rotor.PJ_PER_PN_NM * p.rotor_count * p.rotor_gamma * (theta * theta) / t
        values, ok = book(applied, start, end._replace(rotor_dissipated_energy_pJ=drag), control, p, dt, xp=xp)
        return dict(values, rotor_dissipated_energy_pJ=drag, rotor_angle_scale_rad=t), ok

    object.__setattr__(kind, "book", planted)  # Read by kind_registry.bound when the world is built.
