"""P7: the reverse step's ion not moved (spec/LAWS.md §11).

Replaces `cells.kinds.transporter._population_rates` so the turning mode moves its ion rows and
membrane crossing flux by `J+` instead of `J`, while booked cycles, heats, works, and one-way
records stay at `J` (`P7 W4a h=0.0078125`).
"""

ID = "P7"
CHANGE = "the reverse step's ion not moved"


def apply():
    from cells.kinds import transporter

    rates = transporter._population_rates

    def planted(state, potentials, control, p, *, xp):
        out = rates(state, potentials, control, p, xp=xp)
        e = transporter._evaluate(state, potentials, control, p, xp=xp)
        if e.turning is None:
            return out
        j = xp.where(e.turning.mask, e.j_plus, e.j)
        n, o = p.active.size, p.outside_active.size
        species = state.amount_increment.shape[0]
        moved = p.cycle_row_present & ~p.cycle_row_held
        row_rate = xp.where(
            moved, transporter.entity_sum(p.cycle_nu * j[:, None, :], axis=0, xp=xp), 0.0
        )
        nodes = transporter._flat_scatter(
            row_rate, p.cycle_row_species, e.row_node, (species, n + o), xp=xp
        )
        at_p = moved & ~p.cycle_row_at_n
        outward = xp.where(p.cycle_n_at_b, -1.0, 1.0)[None, :]
        crossing = xp.where(at_p, row_rate * outward, 0.0)
        hosts = xp.broadcast_to(p.cycle_host[None, :], crossing.shape)
        flux = transporter.scatter(
            crossing,
            xp.zeros((species, p.membrane_active.size)),
            (p.cycle_row_species, hosts),
            xp=xp,
        )
        return out._replace(cell=nodes[:, :n], outside=nodes[:, n:], membrane_flux=flux)

    transporter._population_rates = planted
