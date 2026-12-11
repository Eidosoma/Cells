"""An overdamped rotor, and the loop that turns it by a rotary step (FR-61, FR-62).

docs/ROTARY_LOAD_DESIGN.md §3, §13 and §14. A law-side module of the cycle kind's rotor axis
(kinds/transporter.py): it binds no law and imports nothing from Cells beyond laws/, so the
surface's guard admits it. It holds the rotor's physics, the loop's root and **every unit
conversion of the rotor**, so that no other place converts a drag, a torque or a rate.

**The rotor** (§3.1). With θ the unwrapped angle of each of the entity's N_r identical rotors
(rad), γ the drag (pN·nm·s/rad), τ_x the external torque (pN·nm, signed and scheduled) and τ_u
the torque of the population that turns it (zero for a free rotor),

    γ ω = τ_u + τ_x,   dθ/dt = ω.

A free rotor has ω = τ_x / γ, exact within a step, since a schedule's breakpoints are step
boundaries. A locked rotor has ω = 0.

**The step** (§3.2). A turning mode moves s steps of its rotor per cycle, Θ = 2π s / c rad with c
the steps per turn, and carries the load's work per forward cycle, in k_BT,

    w = Θ (γ ω − τ_x) / k_BT = w₀ + r j,   w₀ = −Θ τ_x / k_BT,   r = Θ² γ / k_BT (s),

with j the cycles per second of one rotor. The mode's one-way rates of one rotor are

    j⁺ = b⁺ e^(−λ w),   j⁻ = j⁺ e^X,   X = x + w,   j = j⁺ − j⁻,

with b⁺ the mode's drag-free forward rate per rotor (its law's k a S, including the voltage
share's term), x its affinity and λ its load share. Detailed balance holds for every λ:
j⁺/j⁻ = e^(−X).

**The loop's root** (§3.3). With drag, j solves f(j) = j − j⁺(j) + j⁻(j) = 0, whose slope
f′ = 1 + r (λ j⁺ + (1 − λ) j⁻) is at least 1, so the root is unique and lies between 0 and the
drag-free rate j_free = j⁺(0) − j⁻(0), and within |x + w₀| / r of 0, where X is 0. It is found
in two parts, each of fixed length (so one program serves every world):
- **a bisection** of t in [0, 1], j = t e, for BISECTIONS halvings, with e = sign(j_free)
  min(|j_free|, |x + w₀| / r), the nearer of the two bounds (the farther one overflows the
  exponentials under a heavy drag). Halving t in [0, 1] is exact for 52 halvings, so the
  bracket's width is then exactly 2⁻⁵² |e| ≤ 2⁻⁵² |j_free|, up to the one rounding of t e: the
  protocol's L_br is 52;
- **a Newton polish** of POLISH steps, each held inside that bracket, which brings j to the
  rounding of its own representation.

A stage is admitted only where the computed residual meets the check below; a stage that does not
is refused through the population's stage validity (a `domain` refusal: the engine reports a
stage's validity as yes or no). The check bounds |f(j)| at the returned j by the evaluation's own
error and the rounding of j itself:

    |f(j)| ≤ u (2 |j| + (c₊ + 2) j⁺ + (c₋ + 2) j⁻) + 2 u f′ |j|,

with c₊ and c₋ the forward and reverse terms' evaluation bounds (FORWARD_BOUND and
REVERSE_BOUND, in units of u times the term, derived over the argument domain below). Since 2 u |j| ≤ 2⁻⁵² |j_free|, the check
implies the protocol's premise, |f(j)| ≤ 2⁻⁵² |j_free| f′ plus the evaluation's error. Since
r |j| = |w − w₀| ≤ |X| + |x| ≤ LOAD_BOUND, f′ |j| ≤ |j| + LOAD_BOUND (j⁺ + j⁻), so the residual
is bounded by the turnover j⁺ + j⁻, which the rotor's two ledgers use for the solve's share.

**At zero drag** (r = 0) the root is j_free, formed sign-exactly with no iteration.

**The argument domain** (the protocol's LAWS §9.4, B10 and B15). An exponential's argument is a
sum of parts, and its rounding grows with the absolute sum of the parts, not with its value. The
kind forms each turning mode's two arguments as

    ln J⁺ = ((ln k + ln a) + ln S + ζ q ψ) − λ (w₀ + r j),   ln J⁻ = ln J⁺ + (x + w),

and refuses a stage where either argument's absolute sum of parts exceeds ARGUMENT_BOUND, a_max:
for ln J⁺, |ln k|, |ln a|, ln S's (|log k| and each order times |ln c| + |ln c°|), ζ |q| times ψ's
and λ times the load's, |w₀| + r |j|; for ln J⁻ also x's (|μ°/RT|, Σ |ν| |ln c| and |q| times ψ's)
and the load's again. A part that holds the voltage counts both node potentials,
(F/RT)(|φ_N| + |φ_P|), since ψ is formed as their difference. Since |x| and |w| are parts of
ln J⁻'s sum, an admitted stage has |x|, |w| and |X| at most a_max.

**The evaluation bounds c±** (the protocol's CRITERIA §11). A part computed through k roundings errs
by at most k u its size, so an argument errs by at most u K a_max, K its longest chain of roundings
from a stage's inputs (each rounded operation and each constant's representation; a logarithm
counted twice, for its one-ulp bound). As the code forms them (kinds/transporter.py's _turning):
- **r j:** π and the division by c in Θ, so 2 + 2 + 1 = 5 in Θ²; a per-Hz drag's π and division,
  2; their product, 1; k_BT's constant and its product with T, 2, and the division by it, 1: r
  holds 11; then its product with j, the sum with w₀, the product with λ and the subtraction from
  the drag-free part: 15 in ln J⁺, and with ln J⁻'s last sum 16;
- **ψ:** F's three (N_A's and e's representations and their product), R T's four, F / RT, φ_N − φ_P
  and the product, 10 in ψ; ζ q's product (q is ±1 or ±2, an exact scaling), the two sums: 13 in
  ln J⁺ and 14 in ln J⁻;
- **w₀:** Θ's two, the product with τ, k_BT's two and the division: 6; the sum, the product with λ
  and the subtraction: 9 and 10;
- **ln k, ln a and ln c:** each log's two, and at most four sums: at most 7.
So K is 15 for ln J⁺ and 16 for ln J⁻. With the exponential's own 2 ulps (at most 4 u) and the
per-rotor scale's two roundings, c₊ = 15 a_max + 6 = 906 and c₋ = 16 a_max + 6 = 966, within the
protocol's ceiling of 1024; a_max = 60 holds the registered worlds' sums (at most about 43, from
their inputs) with room.

**Units, the only conversions of the rotor:**
- N_PER_FMOL = 602,214,076 rotors in a fmol of rotors, so j = J N_PER_FMOL / N_r;
- 1 pN·nm = 10⁻⁹ pJ;
- k_BT in pN·nm is k_B T × 10²¹ (BOLTZMANN_PN_NM_PER_K, SI's exact k_B), so that
  k_BT × N_PER_FMOL × 10⁻⁹ = 10⁻³ R T in exact arithmetic (R = N_A k_B): a per-rotor energy and a
  per-fmol one are the same law;
- a drag declared per Hz (torque per revolution per second) is converted once, at parse, to
  per rad/s: γ = value / (2π).

**Provenance.** The rotor's balance and the step's local detailed balance under a load are standard
physics, derived in the design note (§3) and checked against references the protocol registers; the
load share λ is the load-distribution factor of the motor literature that the rotary step law
cites (laws/cycles/ion_rotary_step.py). No number is taken from any source.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.cycles.forms import sign_exact_flux
from cells.laws.electrochemistry import F, R

N_PER_FMOL = 602214076.0  # Rotors (or cycles) in a fmol: N_A x 1e-15, exact.
PJ_PER_PN_NM = 1e-9
DRAG_CONVENTIONS = ("rad_per_s", "Hz")  # A drag's declared unit: per rad/s, or per Hz.
BISECTIONS = 52  # Exact halvings of t in [0, 1]: the bracket's guaranteed reduction, L_br.
POLISH = 4  # Newton steps held inside the bisection's last bracket.
COUPLED_NEWTON_STEPS = 24  # Fixed damped-Newton iterations for coupled SPD viscous loads (FR-78).
COUPLED_MAX_STEP = 4.0  # Max |dw| (k_BT) per damped-Newton iteration to guard exponentials.
MAX_COUPLED_ROTORS = 16  # Max rotors in one coupled viscous group in version 1.
UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2  # u = 2^-53.
BOLTZMANN_PN_NM_PER_K = 1.380649e-2  # k_B in pN·nm/K: 1.380649e-23 J/K (SI, exact) x 1e21.
ARGUMENT_BOUND = 60.0  # a_max: the largest admitted absolute sum of an argument's parts.
# c+ and c-: each turning term's evaluation bound, in units of u times the term (one rotor's j+ or
# j-), over the argument domain (the module docstring's derivation): u times the longest chain of
# roundings to the argument times a_max, the exponential's own error (2 ulps, at most 4 u) and the
# per-rotor scale's two roundings.
FORWARD_ROUNDINGS = 15  # The longest chain to ln j+ (the per-Hz drag's r j part).
REVERSE_ROUNDINGS = 16  # The longest chain to ln j- (the same part, and the last sum).
EXPONENTIAL_ULPS = 2  # The exponential's own error in ulps (tests/unit/test_cycle_kind.py's M2).
SCALE_ROUNDINGS = 2  # The per-rotor scale N_PER_FMOL / N_r, and its product with the rate.
FORWARD_BOUND = FORWARD_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS + SCALE_ROUNDINGS
REVERSE_BOUND = REVERSE_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS + SCALE_ROUNDINGS
EVALUATION_BOUND = max(FORWARD_BOUND, REVERSE_BOUND)  # c+ = 906 and c- = 966: both <= 1024.
LOAD_BOUND = ARGUMENT_BOUND  # |w| <= |w0| + r |j|, a part of ln j-'s sum: at most a_max.


def kbt_pn_nm(temperature_K):
    """k_BT in pN·nm: k_B T x 1e21, in two roundings (module docstring); in exact arithmetic it is
    the per-fmol RT per rotor, k_BT x N_PER_FMOL x 1e-9 = 1e-3 R T, since R = N_A k_B."""
    return BOLTZMANN_PN_NM_PER_K * temperature_K


def drag_per_rad(value, per):
    """A declared drag in pN·nm·s/rad: the value where `per` is rad_per_s, the value over 2π where
    it is Hz (torque per revolution per second). The rotor's one conversion of a drag."""
    if per == "rad_per_s":
        return float(value)
    if per == "Hz":
        return float(value) / (2.0 * math.pi)
    raise ValueError(f"a drag's per is one of {', '.join(DRAG_CONVENTIONS)}")


def step_angle(steps, steps_per_turn):
    """Θ, the rotor's angle per cycle (rad): 2π s / c for s steps per cycle of c per turn."""
    return 2.0 * math.pi * steps / steps_per_turn


def psi_parts(phi_n, phi_p, temperature_K, *, xp=jnp):
    """A voltage part's magnitude in an argument: (F/RT)(|φ_N| + |φ_P|), since ψ = (F/RT)(φ_N −
    φ_P) is formed as a difference of two potentials (B15)."""
    return (F / (R * temperature_K)) * (xp.abs(phi_n) + xp.abs(phi_p))


def one_way(log_plus0, x, w, share, scale, *, xp=jnp):
    """(j⁺, j⁻, j) of one rotor at load w (k_BT per cycle): log_plus0 the drag-free ln J⁺ (fmol/s),
    x the affinity, share λ and scale N_PER_FMOL / N_r. j is formed sign-exactly."""
    log_plus = log_plus0 - share * w
    loaded = x + w
    plus = scale * xp.exp(log_plus)
    minus = scale * xp.exp(log_plus + loaded)
    net = scale * sign_exact_flux(log_plus, loaded, xp=xp)
    return plus, minus, net


class Root(NamedTuple):
    """The loop's root at one stage, each [entities]: j (cycles/s per rotor), w (k_BT per cycle),
    j⁺, j⁻, the drag-free rate j_free, f′ and the computed residual f(j)."""

    j: object
    w: object
    j_plus: object
    j_minus: object
    j_free: object
    f_prime: object
    residual: object


def _loop(count, body, carry, *, xp):
    """carry after `count` applications of body(carry): a Python loop on the host, a fori_loop
    under jax.numpy, so a traced program holds the body once."""
    if xp is np:
        for _ in range(count):
            carry = body(carry)
        return carry
    return jax.lax.fori_loop(0, count, lambda _, c: body(c), carry)


def solve(log_plus0, x, w0, r, share, scale, *, xp=jnp):
    """The loop's root (module docstring), elementwise over entities: log_plus0 the turning mode's
    drag-free ln J⁺ (fmol/s), x its affinity, w0 = −Θ τ_x / k_BT, r = Θ² γ / k_BT (s), share λ
    and scale N_PER_FMOL / N_r. Returns a Root."""
    _, _, j_free = one_way(log_plus0, x, w0, share, scale, xp=xp)
    if xp is np and not np.any(r > 0):
        # Host-only fast path: line ``j = xp.where(r > 0, j, j_free)`` replaces every entry with
        # j_free when no drag is positive, so the bisection and polish loops are dead work.
        j = np.where(r > 0, 0.0, j_free)
        w = w0 + r * j
        plus, minus, net = one_way(log_plus0, x, w, share, scale, xp=np)
        slope = 1.0 + r * (share * plus + (1.0 - share) * minus)
        return Root(j, w, plus, minus, j_free, slope, j - net)
    sign = xp.where(j_free < 0, -1.0, 1.0)
    # The bracket's far end: the drag-free rate, or the rate at which the loaded affinity X reaches
    # zero, j = -(x + w0)/r, if that is nearer (there f(j) = j has j_free's sign, since j+ = j-).
    cap = xp.abs(x + w0) / xp.where(r > 0, r, 1.0)
    end = xp.where(r > 0, sign * xp.minimum(xp.abs(j_free), cap), j_free)

    def residual(j):
        _, _, net = one_way(log_plus0, x, w0 + r * j, share, scale, xp=xp)
        return j - net

    def halve(carry):
        low, high = carry
        middle = 0.5 * (low + high)
        below = sign * residual(middle * end) < 0
        return xp.where(below, middle, low), xp.where(below, high, middle)

    zero = xp.zeros_like(j_free)
    t_low, t_high = _loop(BISECTIONS, halve, (zero, zero + 1.0), xp=xp)
    a, b = t_low * end, t_high * end
    low, high = xp.minimum(a, b), xp.maximum(a, b)

    def newton(j):
        plus, minus, net = one_way(log_plus0, x, w0 + r * j, share, scale, xp=xp)
        slope = 1.0 + r * (share * plus + (1.0 - share) * minus)
        step = j - (j - net) / slope
        step = xp.where(xp.isfinite(step), step, j)
        return xp.minimum(xp.maximum(step, low), high)

    j = _loop(POLISH, newton, 0.5 * (t_low + t_high) * end, xp=xp)
    j = xp.where(r > 0, j, j_free)  # No drag: the root is the drag-free rate, exactly.
    w = w0 + r * j
    plus, minus, net = one_way(log_plus0, x, w, share, scale, xp=xp)
    slope = 1.0 + r * (share * plus + (1.0 - share) * minus)
    return Root(j, w, plus, minus, j_free, slope, j - net)


def root_admitted(root, *, xp=jnp):
    """Whether a stage's root meets the check (module docstring): finite, and its computed
    residual within the evaluation's error and the rounding of j."""
    u = UNIT_ROUNDOFF
    j, plus, minus = xp.abs(root.j), root.j_plus, root.j_minus
    terms = (FORWARD_BOUND + 2.0) * plus + (REVERSE_BOUND + 2.0) * minus
    bound = u * (2.0 * j + terms) + 2.0 * u * root.f_prime * j
    finite = xp.isfinite(root.j) & xp.isfinite(plus) & xp.isfinite(minus) & xp.isfinite(root.f_prime)
    return finite & (xp.abs(root.residual) <= bound)


# The solve's share of the rotor's two ledgers (kinds/transporter.py), per unit of the turning
# mode's cumulative turnover in cycles of one rotor. At an admitted stage the true residual is at
# most twice the evaluation's error plus 2 u f' |j|, which is at most
# u (6 |j| + (2 c + 4 + 2 LOAD_BOUND)(j+ + j-)) <= u (2 c + 10 + 2 LOAD_BOUND)(j+ + j-) once |j| is
# bounded by the turnover; SOLVE_SAFETY covers the explicit pair's weights (their magnitudes sum to
# 1 + 2^(1/2)) and the stages' turnover against the one-way records' trapezoid of the step's ends.
SOLVE_SAFETY = 8.0
SOLVE_SHARE = SOLVE_SAFETY * (2.0 * EVALUATION_BOUND + 10.0 + 2.0 * LOAD_BOUND) * UNIT_ROUNDOFF


def serial_one_way(log_k_rot, x, w, energy_kT, drive_split, *, xp=jnp):
    """Two-step serial reversible loaded motor rates per rotor (FR-78).

    Returns (j+, j-, j, lambda_eff, zeta_eff, -dj/dw), evaluated in shifted log space for
    overflow safety while preserving strict local detailed balance j+/j- = exp(-(x + w)) and
    sign-exact net flux j = j+ - j-.
    """
    drive = -x
    delta = drive - energy_kT
    l1 = drive_split * delta
    l2 = -(1.0 - drive_split) * delta
    l3 = xp.zeros_like(l1)
    l4 = w - energy_kT
    m = xp.maximum(xp.maximum(l1, l2), xp.maximum(l3, l4))
    e1 = xp.exp(l1 - m)
    e2 = xp.exp(l2 - m)
    e3 = xp.exp(l3 - m)
    e4 = xp.exp(l4 - m)
    s = e1 + e2 + e3 + e4
    log_denom = m + xp.log(s)
    log_plus = log_k_rot + l1 - log_denom
    loaded = x + w
    plus = xp.exp(log_plus)
    minus = xp.exp(log_plus + loaded)
    net = sign_exact_flux(log_plus, loaded, xp=xp)
    # Subtraction-free forms avoid catastrophic cancellation when one term dominates s.
    lambda_eff = e4 / s
    one_minus_lambda = (e1 + e2 + e3) / s
    zeta_eff = (e2 + drive_split * (e3 + e4)) / s
    dj_dw_neg = lambda_eff * plus + one_minus_lambda * minus
    return plus, minus, net, lambda_eff, zeta_eff, dj_dw_neg


def solve_serial_scalar(log_k_rot, x, w0, r, energy_kT, drive_split, *, xp=jnp):
    """Uncoupled scalar root for a serial_loaded motor (FR-78): 52 bisections + 4 Newton steps."""
    _, _, j_free, _, _, _ = serial_one_way(log_k_rot, x, w0, energy_kT, drive_split, xp=xp)
    if xp is np and not np.any(r > 0):
        # Host-only fast path: matches ``j = xp.where(r > 0, j, j_free)`` bitwise.
        j = np.where(r > 0, 0.0, j_free)
        w = w0 + r * j
        plus, minus, net, _, _, d_neg = serial_one_way(
            log_k_rot, x, w, energy_kT, drive_split, xp=np
        )
        slope = 1.0 + r * d_neg
        return Root(j, w, plus, minus, j_free, slope, j - net)
    sign = xp.where(j_free < 0, -1.0, 1.0)
    cap = xp.abs(x + w0) / xp.where(r > 0, r, 1.0)
    end = xp.where(r > 0, sign * xp.minimum(xp.abs(j_free), cap), j_free)

    def residual(j):
        _, _, net, _, _, _ = serial_one_way(log_k_rot, x, w0 + r * j, energy_kT, drive_split, xp=xp)
        return j - net

    def halve(carry):
        low, high = carry
        middle = 0.5 * (low + high)
        below = sign * residual(middle * end) < 0
        return xp.where(below, middle, low), xp.where(below, high, middle)

    zero = xp.zeros_like(j_free)
    t_low, t_high = _loop(BISECTIONS, halve, (zero, zero + 1.0), xp=xp)
    a, b = t_low * end, t_high * end
    low, high = xp.minimum(a, b), xp.maximum(a, b)

    def newton(j):
        _, _, net, _, _, d_neg = serial_one_way(
            log_k_rot, x, w0 + r * j, energy_kT, drive_split, xp=xp
        )
        slope = 1.0 + r * d_neg
        step = j - (j - net) / slope
        step = xp.where(xp.isfinite(step), step, j)
        return xp.minimum(xp.maximum(step, low), high)

    j = _loop(POLISH, newton, 0.5 * (t_low + t_high) * end, xp=xp)
    j = xp.where(r > 0, j, j_free)
    w = w0 + r * j
    plus, minus, net, _, _, d_neg = serial_one_way(log_k_rot, x, w, energy_kT, drive_split, xp=xp)
    slope = 1.0 + r * d_neg
    return Root(j, w, plus, minus, j_free, slope, j - net)


class CoupledRoot(NamedTuple):
    """Coupled SPD viscous-load root at one stage, each [W]: j (cycles/s/rotor), w (k_BT/cycle),
    j+, j-, -dj/dw, residual w - w0 - R_tilde @ j, and effective dimensionless R_tilde [W, W]."""

    j: object
    w: object
    j_plus: object
    j_minus: object
    dj_dw_neg: object
    residual: object
    r_tilde: object


def motor_frame_load(resistance, torque, direction, *, xp=jnp):
    """Transform physical SPD viscous resistance R_phys and external torque tau_ext into motor
    coordinates under shaft gear/sense Gamma = diag(direction), direction in {+1, -1} (FR-85).

    Because Gamma is an orthogonal involution (Gamma^2 = I):
        R_motor = Gamma @ R_phys @ Gamma  (strictly SPD whenever R_phys is SPD),
        tau_motor = Gamma @ tau_phys_ext,
    leaving motor-frame balance tau_motor_u + tau_motor_ext = R_motor @ omega_motor identically
    equivalent to physical balance tau_phys_u + tau_phys_ext = R_phys @ omega_phys with
    omega_phys = Gamma @ omega_motor and viscous power omega_phys^T R_phys omega_phys =
    omega_motor^T R_motor omega_motor >= 0.
    """
    return direction[:, None] * resistance * direction[None, :], direction * torque


def schur_free_elimination(resistance, torque, turned_mask, free_mask, *, xp=jnp):
    """Eliminate free unlocked rotors from an SPD resistance matrix via static-masked Schur
    complement (FR-78).

    Returns (R_eff, tau_eff, free_tau_sol, free_rt_sol):
    - R_eff [W, W]: effective SPD resistance on turned_mask (identity on inactive diagonals);
    - tau_eff [W]: effective external torque on turned_mask;
    - free_tau_sol [W] and free_rt_sol [W, W]: so free rotor speeds are
      where(free_mask, free_tau_sol - free_rt_sol @ omega_turned, 0).
    """
    W = resistance.shape[0]
    eye = xp.eye(W, dtype=resistance.dtype)
    r_ff = xp.where(free_mask[:, None] & free_mask[None, :], resistance, eye)
    r_tf = xp.where(turned_mask[:, None] & free_mask[None, :], resistance, 0.0)
    tau_f = xp.where(free_mask, torque, 0.0)
    free_tau_sol = xp.where(free_mask, xp.linalg.solve(r_ff, tau_f), 0.0)
    free_rt_sol = xp.where(free_mask[:, None], xp.linalg.solve(r_ff, r_tf.T), 0.0)
    r_schur = resistance - r_tf @ free_rt_sol
    r_eff = xp.where(turned_mask[:, None] & turned_mask[None, :], r_schur, 0.0)
    tau_eff = xp.where(turned_mask, torque - r_tf @ free_tau_sol, 0.0)
    return r_eff, tau_eff, free_tau_sol, free_rt_sol


def solve_coupled(eval_motor, w0, r_tilde, w_init, active_mask, *, xp=jnp):
    """Solve w - w0 - r_tilde @ j(w) = 0 on active_mask for SPD r_tilde and monotone motor law
    (-dj/dw >= 0) via fixed-length damped Newton with step clamp and monotone backtracking."""
    W = w0.shape[0]
    eye = xp.eye(W, dtype=w0.dtype)
    mask2 = active_mask[:, None] & active_mask[None, :]
    r_act = xp.where(mask2, r_tilde, 0.0)
    w0_act = xp.where(active_mask, w0, 0.0)
    if xp is np and not np.any(active_mask):
        # Host-only fast path: every Newton iterate stays zero when active_mask is all False.
        w = np.where(active_mask, w_init, 0.0)
        plus, minus, j_net, d_neg = eval_motor(w)
        j_act = np.where(active_mask, j_net, 0.0)
        res = np.where(active_mask, w - w0_act - r_act @ j_act, 0.0)
        return CoupledRoot(
            j_act,
            np.where(active_mask, w, 0.0),
            np.where(active_mask, plus, 0.0),
            np.where(active_mask, minus, 0.0),
            np.where(active_mask, d_neg, 0.0),
            res,
            r_act,
        )

    def _res(w):
        _, _, j_net, _ = eval_motor(w)
        j_act = xp.where(active_mask, j_net, 0.0)
        return xp.where(active_mask, w - w0_act - r_act @ j_act, 0.0)

    def step(w):
        _, _, j_net, d_neg = eval_motor(w)
        j_act = xp.where(active_mask, j_net, 0.0)
        d_act = xp.where(active_mask, d_neg, 0.0)
        f = xp.where(active_mask, w - w0_act - r_act @ j_act, 0.0)
        jac = eye + r_act * d_act[None, :]
        dw = xp.where(active_mask, -xp.linalg.solve(jac, f), 0.0)
        dw = xp.where(xp.isfinite(dw), dw, 0.0)
        max_dw = xp.max(xp.abs(dw))
        cap = xp.where(
            max_dw > COUPLED_MAX_STEP,
            COUPLED_MAX_STEP / xp.where(max_dw > COUPLED_MAX_STEP, max_dw, 1.0),
            1.0,
        )
        dw = dw * cap
        f_norm = xp.sum(f * f)
        best_w = w
        best_norm = f_norm
        for alpha in (0.0625, 0.125, 0.25, 0.5, 1.0):
            cand = xp.where(active_mask, w + alpha * dw, 0.0)
            fc = _res(cand)
            cn = xp.sum(fc * fc)
            ok = xp.all(xp.isfinite(cand)) & xp.isfinite(cn) & (cn <= f_norm)
            best_w = xp.where(ok, cand, best_w)
            best_norm = xp.where(ok, cn, best_norm)
        # If residual already at zero, best_w stays w; otherwise take best decreasing alpha.
        return xp.where(best_norm <= f_norm, best_w, w)

    w = xp.where(active_mask, w_init, 0.0)
    if xp is np:
        # Host-only exact bitwise fixed-point break: step(w) is pure and deterministic, so
        # exact IEEE-754 bit identity guarantees step^k(w) == w to 0 ULP for all remaining steps.
        for _ in range(COUPLED_NEWTON_STEPS):
            next_w = step(w)
            if np.array_equal(next_w, w) and next_w.tobytes() == w.tobytes():
                w = next_w
                break
            w = next_w
    else:
        w = _loop(COUPLED_NEWTON_STEPS, step, w, xp=xp)
    plus, minus, j_net, d_neg = eval_motor(w)
    j_act = xp.where(active_mask, j_net, 0.0)
    res = xp.where(active_mask, w - w0_act - r_act @ j_act, 0.0)
    return CoupledRoot(
        j_act,
        xp.where(active_mask, w, 0.0),
        xp.where(active_mask, plus, 0.0),
        xp.where(active_mask, minus, 0.0),
        xp.where(active_mask, d_neg, 0.0),
        res,
        r_act,
    )


def coupled_root_admitted(croot, w0, active_mask, *, xp=jnp):
    """Per-rotor admission check for a coupled SPD Newton root (FR-78)."""
    scale_w = (
        xp.abs(croot.w)
        + xp.abs(w0)
        + xp.abs(croot.r_tilde) @ (xp.abs(croot.j) + croot.j_plus + croot.j_minus)
    )
    bound = UNIT_ROUNDOFF * (2.0 * EVALUATION_BOUND + 128.0) * xp.maximum(scale_w, 1.0)
    finite = (
        xp.isfinite(croot.w)
        & xp.isfinite(croot.j)
        & xp.isfinite(croot.j_plus)
        & xp.isfinite(croot.j_minus)
        & xp.isfinite(croot.dj_dw_neg)
        & xp.isfinite(croot.residual)
    )
    return xp.where(active_mask, finite & (xp.abs(croot.residual) <= bound), True)


def coupled_derivative_operator(r_tilde, dj_dw_neg, active_mask, *, xp=jnp):
    """[W, W] exact implicit response matrix (I + diag(-dj/dw) @ R_tilde)^(-1) on active_mask."""
    W = r_tilde.shape[0]
    eye = xp.eye(W, dtype=r_tilde.dtype)
    mask2 = active_mask[:, None] & active_mask[None, :]
    r_act = xp.where(mask2, r_tilde, 0.0)
    d_act = xp.where(active_mask, dj_dw_neg, 0.0)
    mat = eye + d_act[:, None] * r_act
    return xp.linalg.solve(mat, eye)
