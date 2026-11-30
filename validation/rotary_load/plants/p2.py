"""P2: the load's work enters the affinity with its sign reversed.

The turning mode's rates and its kinetic heat see the loaded affinity x − w in place of X = x + w (LAWS.md §11):
J⁺ = κ (c_P/c°) e^(ζ z ψ) e^(+λ w), J⁻ = J⁺ e^(x − w), and the kinetic heat −RT J (x − w). At its place the drag is
zero (`P2 Z-h`, γ = 0), so the load is w₀ = −Θ τ_x/k_BT, the loop has no root to solve (r = 0), and the planted rate
is j_p = b⁺ e^(λ w₀) − b⁻ e^(−(1 − λ) w₀). The patch hands the turning modes' evaluation
(cells.kinds.transporter._turning) the external torque −τ_x, so that it forms the rates, the load the kinetic heat
books and the stage's guard at −w₀ with the engine's own arithmetic. The rotor axis's books keep the load's own sign
(cells.kinds.transporter._rotor_values): the population's work on the rotor RT J w₀, the external agent's work
N_r τ_x ω and the drag heat, each at the planted rate. So `rotor_energy` and `rotor_turns` close, and the shared energy
ledger's residual (the free energy drawn, plus the external work, less the heats) is 2 W_x (R₂).

Defined where the drag is zero, as at its place and at the invented `inv-Z`: with drag, the torque's sign alone would
not reverse the load's r j part.
"""

ID = "P2"
CHANGE = "the load's work enters the affinity with its sign reversed"


def apply():
    from cells.kinds import transporter

    turning, values = transporter._turning, transporter._rotor_values

    def planted_turning(p, control, *args, xp):
        reversed_load = control._replace(rotor_torque_pN_nm=-control.rotor_torque_pN_nm)  # w0 -> -w0 at r = 0.
        return turning(p, reversed_load, *args, xp=xp)

    def planted_values(e, control, p, *, xp):
        books = values(e, control, p, xp=xp)
        return books._replace(population_work=-books.population_work)  # RT J w, the load's own sign.

    transporter._turning, transporter._rotor_values = planted_turning, planted_values
