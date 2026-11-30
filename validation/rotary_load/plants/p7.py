"""P7: the reverse step's ion not moved.

The population's ion rows move by J⁺ in place of J (LAWS.md §11): the turning mode's forward rate alone carries the ion
from P to N, at both ends alike, so the cell loses and the outside node gains J⁺ while the population books J, its
heats, its works and its one-way records as before, and the rotor turns at the root. The patch forms the rows' moves
and their crossing of the membrane again, as cells.kinds.transporter._population_rates forms them, with J⁺ on each
turning mode in place of J (every other mode's J unchanged), and puts them in the rates in place of the original's.
A locked rotor's turning mode is off, J⁺ = 0, so the rows rest there too.

So the material ledger (its `local`, the material role, and its `outside`) gains ∫ J⁻ dt (R₇m), the energy ledger
∫ RT x J⁻ dt (R₇e), and no charge ledger sees it: the ion leaves P and enters N alike.
"""

ID = "P7"
CHANGE = "the reverse step's ion not moved"


def apply():
    from cells.kinds import transporter

    rates = transporter._population_rates

    def planted(state, potentials, control, p, *, xp):
        out = rates(state, potentials, control, p, xp=xp)
        e = transporter._evaluate(state, potentials, control, p, xp=xp)
        if e.turning is None:  # Static: no rotor.
            return out
        j = xp.where(e.turning.mask, e.j_plus, e.j)  # J+ on each turning mode, in place of J.
        n, o = p.active.size, p.outside_active.size
        species = state.amount_increment.shape[0]
        moved = p.cycle_row_present & ~p.cycle_row_held
        row_rate = xp.where(moved, transporter.entity_sum(p.cycle_nu * j[:, None, :], axis=0, xp=xp), 0.0)
        nodes = transporter._flat_scatter(row_rate, p.cycle_row_species, e.row_node, (species, n + o), xp=xp)
        at_p = moved & ~p.cycle_row_at_n
        outward = xp.where(p.cycle_n_at_b, -1.0, 1.0)[None, :]
        crossing = xp.where(at_p, row_rate * outward, 0.0)
        hosts = xp.broadcast_to(p.cycle_host[None, :], crossing.shape)
        flux = transporter.scatter(
            crossing, xp.zeros((species, p.membrane_active.size)), (p.cycle_row_species, hosts), xp=xp
        )
        return out._replace(cell=nodes[:, :n], outside=nodes[:, n:], membrane_flux=flux)

    transporter._population_rates = planted
