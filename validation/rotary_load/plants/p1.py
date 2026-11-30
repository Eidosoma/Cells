"""P1: the population's work on its rotor is not booked.

The rotor axis's rates (cells.kinds.transporter._rotor_values) give the population's work on the rotor, RT J w, as
zero, so the rotor's record `rotor_population_energy_pJ` stays 0 while its drag heat and its external agent's work
are booked as before: the rotor's own ledger `rotor_energy` (the works less the drag heat) no longer closes. Nothing
else changes: the population's heat is still −RT J X, and its readouts, slopes and moves are unchanged.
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
