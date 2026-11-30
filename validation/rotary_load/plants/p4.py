"""P4: no load in the reverse rate.

The turning mode's reverse rate drops the load (LAWS.md §11): J⁻ = J⁺ e^x in place of J⁺ e^(x + w), so that
J = J⁺ (1 − e^x), and at a held neutral drive the loop's root solves j = (b⁺ − b⁻) e^(−λ (w₀ + r j)). The patch
changes the two places where the engine forms the reverse rate:
- the rotor module's one-way rates of one rotor (cells.laws.mechanics.overdamped_rotor.one_way), through which the
  loop's root is solved (overdamped_rotor.solve: its bracket, its polish and its residual);
- the turning modes' rates at that root (cells.kinds.transporter._turning): J⁻ and J formed again from the engine's
  own ln J⁺ (its drag-free part, the voltage share's term and −λ w, in its order) and x, and their slopes by the
  engine's formulas at those rates.

J⁺, the load w = w₀ + r j and the loop's f′ are the engine's at the planted root. Every readout follows LAWS.md §4 at
that root, with X = x + w: the speed Θ j, the drag heat, the works and the kinetic heat −RT J X. Every ledger closes
(the rotor's identities hold for any j), so only the series see it.
"""

ID = "P4"
CHANGE = "no load in the reverse rate"


def apply():
    import jax.numpy as jnp

    from cells.kinds import transporter
    from cells.laws.cycles.forms import sign_exact_flux
    from cells.laws.mechanics import overdamped_rotor

    turning = transporter._turning

    def planted_one_way(log_plus0, x, w, share, scale, *, xp=jnp):
        log_plus = log_plus0 - share * w
        plus = scale * xp.exp(log_plus)
        minus = scale * xp.exp(log_plus + x)  # No load: e^x, not e^(x + w).
        net = scale * sign_exact_flux(log_plus, x, xp=xp)
        return plus, minus, net

    def planted_turning(p, control, x, q, psi, psi_parts, log_plus, d_log_s, d_log_s_psi, nu, on, ka_parts,
                        rate_parts, x_parts, *, xp):  # fmt: skip
        t = turning(p, control, x, q, psi, psi_parts, log_plus, d_log_s, d_log_s_psi, nu, on, ka_parts, rate_parts,
                    x_parts, xp=xp)  # fmt: skip
        mode, take = p.cycle_turning_mode, transporter._take
        q_t, x_t = take(q, mode, xp=xp), take(x, mode, xp=xp)
        zeta, share = p.cycle_voltage_share, p.cycle_load_share
        log_loaded = take(log_plus, mode, xp=xp) + zeta * q_t * psi - share * t.w  # ln J+, as _turning forms it.
        minus = xp.where(t.running, xp.exp(log_loaded + x_t), 0.0)
        net = xp.where(t.running, sign_exact_flux(log_loaded, x_t, xp=xp), 0.0)
        d_psi = (net * (take(d_log_s_psi, mode, xp=xp) + zeta * q_t) + q_t * minus) / t.f_prime
        d_ln_c = (net[None, :] * take(d_log_s, mode, xp=xp) - minus[None, :] * take(nu, mode, xp=xp)) / t.f_prime[None, :]
        return t._replace(j=net, j_minus=minus, d_j_d_psi=d_psi, d_j_d_ln_c=d_ln_c)

    overdamped_rotor.one_way = planted_one_way
    transporter._turning = planted_turning
