"""P2: the load's work enters the affinity with its sign reversed (spec/LAWS.md §11).

At zero drag (`P2 Z-h h=0.0625`, `gamma = 0`), the load is `w = w0 = -theta * tau_x / k_BT`.
Passing `-tau_x` into `cells.kinds.transporter._turning` evaluates rates and kinetic heat at
loaded affinity `x - w`, while negating `population_work` in `_rotor_values` restores `RT J w`
so rotor ledgers close and the shared energy ledger carries `R_2(t) = 2 W_{x,p}(t)`.
"""

ID = "P2"
CHANGE = "the load's work enters the affinity with its sign reversed"


def apply():
    from cells.kinds import transporter

    turning, values = transporter._turning, transporter._rotor_values

    def planted_turning(p, control, *args, xp):
        reversed_load = control._replace(rotor_torque_pN_nm=-control.rotor_torque_pN_nm)
        return turning(p, reversed_load, *args, xp=xp)

    def planted_values(e, control, p, *, xp):
        books = values(e, control, p, xp=xp)
        return books._replace(population_work=-books.population_work)

    transporter._turning, transporter._rotor_values = planted_turning, planted_values
