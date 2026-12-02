"""P1: the population's work on its rotor is not booked (spec/LAWS.md §11).

Wraps `cells.kinds.transporter._rotor_values` so `population_work` is booked as 0 while
`drag_heat`, `external_work`, `kinetic_heat`, and ion transfers remain unchanged. The rotor's
`rotor_energy` ledger therefore carries residual `R_1(t) = -D*(t)` at `P1 L2-0 h=0.00390625`.
"""

ID = "P1"
CHANGE = "the population's work on its rotor is not booked"


def apply():
    from cells.kinds import transporter

    original = transporter._rotor_values

    def planted(e, control, p, *, xp):
        values = original(e, control, p, xp=xp)
        return values._replace(population_work=0.0 * values.population_work)

    transporter._rotor_values = planted
