"""P9: the drag torque lagged one step.

The drag torque of step n is γ times the rotor's speed at the end of step n − 1, and 0 in the first (LAWS.md §11): the
turning mode runs at the load w = w₀ + r j_(n−1), with no root, so j_n = j⁺(w) − j⁻(w), ω_p(t_n) = Θ j_n and
θ_p(t_n) = Θ h Σ_(i ≤ n) j_i. The patch changes three places:
- **the step's end** (cells.kinds.transporter.book, the registered kind's `book` hook): each rotor's speed over the
  step that ends, the step's applied rate of its angle, is kept in `rotor_angle_scale_rad` (0 at t = 0). That field
  bounds `rotor_turns` alone, which P9 leaves closed (the angle and the booked cycles move by one rate), and whose
  bound keeps the solve's share (cells.kinds.transporter.ledger_bounds);
- **the evaluation** (cells.kinds.transporter._evaluate): each turned rotor's turning mode runs at the external torque
  τ_x − γ ω_lag and no drag, so the loop's load is w₀ + r j_(n−1) and its rate the drag-free one at that load (r = 0:
  no root), by the engine's own arithmetic. The rotor axis's books keep the true drag and torque
  (cells.kinds.transporter._rotor_values): the speed Θ j_n, the drag heat N_r γ ω², the external work N_r τ_x ω and the
  population's work RT J w at the lagged load;
- **the speed readout** at a row (cells.kinds.transporter._population_readouts): the speed kept, ω_p(t_n) (0 at
  t = 0), and the population's torque γ ω_p − τ_x there, 0 where the rotor is locked.

So `rotor_energy`'s residual is N_r γ Θ² h Σ_(i ≤ n) j_i (j_(i−1) − j_i) × 10⁻⁹ (R₉), whatever the torque.

**Its side effects** (ruled in the protocol's reading 6: admitted, nothing scored):
- carrying the speed in `rotor_angle_scale_rad` changes `rotor_turns`' bound, and so the tolerance of its pair in the
  entry's `checks`, under the plant; nothing scored reads that pair;
- the lag reaches the one-way records (`forward`, `reverse`): their trapezoid evaluates each step's end at the speed
  kept there, the next step's lag; they are not judged under P9.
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
        return dict(values, rotor_angle_scale_rad=applied("rotor_angle_rad")), ok  # The speed over the step.

    def planted_evaluate(read, potentials, control, p, *, xp, voltage_ab=None):
        if rotors(p):  # Static.
            lagged = xp.where(p.rotor_turned, p.rotor_gamma * read.rotor_angle_scale_rad, 0.0)  # γ ω at n − 1.
            control = control._replace(rotor_torque_pN_nm=control.rotor_torque_pN_nm - lagged)
            p = p._replace(rotor_gamma=xp.where(p.rotor_turned, 0.0, p.rotor_gamma))
        return evaluate(read, potentials, control, p, xp=xp, voltage_ab=voltage_ab)

    def planted_readouts(read, potentials, control, p, *, xp):
        out = readouts(read, potentials, control, p, xp=xp)
        if not rotors(p):  # Static.
            return out
        *rest, speed, torque = out
        locked = (control.rotor_lock > 0.5) | ~transporter._rotor_active(p, xp=xp)
        turned = p.rotor_turned & ~locked
        kept = xp.where(turned, read.rotor_angle_scale_rad, xp.where(p.rotor_turned, 0.0, speed))
        torque = xp.where(turned, p.rotor_gamma * kept - control.rotor_torque_pN_nm, xp.where(p.rotor_turned, 0.0, torque))
        return (*rest, kept, torque)

    object.__setattr__(kind, "book", planted_book)  # Read by kind_registry.bound when the world is built.
    transporter._evaluate, transporter._population_readouts = planted_evaluate, planted_readouts
