"""P4: no load in the reverse rate (spec/LAWS.md §11).

Replaces `overdamped_rotor.one_way` and `transporter._turning` so the reverse rate omits load `w`:
`J- = J+ exp(x)` instead of `J+ exp(x + w)`, while `J+`, `w = w0 + r j`, and `X = x + w` stay
at the planted root (`P4 L2-h h=0.00390625` and `P4 T5c h=0.00390625`).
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
        minus = scale * xp.exp(log_plus + x)
        net = scale * sign_exact_flux(log_plus, x, xp=xp)
        return plus, minus, net

    def planted_turning(
        p,
        control,
        x,
        q,
        psi,
        psi_parts,
        log_plus,
        d_log_s,
        d_log_s_psi,
        nu,
        on,
        ka_parts,
        rate_parts,
        x_parts,
        *,
        xp,
    ):
        t = turning(
            p,
            control,
            x,
            q,
            psi,
            psi_parts,
            log_plus,
            d_log_s,
            d_log_s_psi,
            nu,
            on,
            ka_parts,
            rate_parts,
            x_parts,
            xp=xp,
        )
        mode, take = p.cycle_turning_mode, transporter._take
        q_t, x_t = take(q, mode, xp=xp), take(x, mode, xp=xp)
        zeta, share = p.cycle_voltage_share, p.cycle_load_share
        log_loaded = take(log_plus, mode, xp=xp) + zeta * q_t * psi - share * t.w
        minus = xp.where(t.running, xp.exp(log_loaded + x_t), 0.0)
        net = xp.where(t.running, sign_exact_flux(log_loaded, x_t, xp=xp), 0.0)
        d_psi = (net * (take(d_log_s_psi, mode, xp=xp) + zeta * q_t) + q_t * minus) / t.f_prime
        d_ln_c = (
            net[None, :] * take(d_log_s, mode, xp=xp) - minus[None, :] * take(nu, mode, xp=xp)
        ) / t.f_prime[None, :]
        return t._replace(j=net, j_minus=minus, d_j_d_psi=d_psi, d_j_d_ln_c=d_ln_c)

    overdamped_rotor.one_way = planted_one_way
    transporter._turning = planted_turning
