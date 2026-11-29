# The laws: the rotor, the rotary step, the loop, the pools, the register, the rounding counts

Every input is in `inputs.json`. Work in the standard library's `decimal` at 60 digits or more, and read each declared
number as the exact value of its nearest double. Nothing here is engine code: these are the physical laws the
registration compares the engine with, written so that they can be evaluated from this folder alone.

## 0. Conventions

- **Units.** Time s; angle rad; speed rad/s; torque pN·nm; drag pN·nm·s/rad, or pN·nm per Hz (pN·nm·s per
  revolution); energy pJ, with 1 pN·nm = 10⁻⁹ pJ; amount fmol; volume pL; concentration mM (= fmol/pL), c° = 1 mM;
  voltage mV; capacitance pF; temperature K. The register (§8) counts molecules and books energy in k_BT.
- **Constants, read as their literal decimals:** N_A = 6.02214076 × 10²³ mol⁻¹, k_B = 1.380649 × 10⁻²³ J/K and
  e = 1.602176634 × 10⁻¹⁹ C, the SI defining constants, exact by definition; and n_f = 602214076 (rotors in a fmol of
  rotors, N_A × 10⁻¹⁵). Every declared number of `inputs.json` is still read as its nearest double's exact value, T
  among them.
- **Derived constants, by formula from those:** k_BT = k_B T × 10²¹ (pN·nm); RT = k_BT × 10⁻⁹ × n_f (pJ/fmol), which
  equals N_A k_B T × 10⁻³ exactly; F = N_A e (C/mol). So a per-rotor energy and a per-fmol one are the same law, and the
  identities of §4 close exactly in decimal. The engine's doubles of these constants differ from them by a few u
  relative, inside the counts of §9.
- **u = 2⁻⁵³,** binary64's unit roundoff.
- **Sides.** The ion's forward step moves one ion from side P to side N. V_PN = φ_P − φ_N, in mV.
- **Signs.** A turned rotor's positive sense is its population's forward sense. A free rotor's positive sense is that of
  a positive torque. Heats are never negative. External work is the work the torque's agent does on the rotor, signed.
- **Schedules.** A schedule is a list of `[time_s, value]`; each value is in force from its time, inclusive, to the next
  time. A torque is in pN·nm; a lock is 0 (free) or 1 (locked). Every schedule time is a time of the step grid
  (SPEC.md §0).

## 1. The rotor

    γ ω = τ_u + τ_x,        dθ/dt = ω

- **γ** in pN·nm·s/rad is the declared drag where `per` is `rad_per_s`, and the declared drag divided by 2π where `per`
  is `Hz`.
- **A free rotor** (`turned` false) has τ_u = 0 and ω = τ_x/γ.
- **A turned rotor** (`turned` true) is turned by the world's one population: ω = Θ j (§2, §3).
- **Locked:** ω = 0, and on a turned rotor the turning mode is off: J⁺ = J⁻ = 0.
- **`count`** N_r identical rotors make up the entity. θ and ω are each rotor's. Energies are the entity's totals.

## 2. The ion's rotary step

- **Θ = 2π/c** rad per step, with c the population's `steps_per_turn`. One step per cycle, one ion per step.
- **The drive.** With z the ion's valence and ψ = e V_PN × 10⁻³/(k_B T):

      x = ln(c_N/c_P) − z ψ,        A = −x

  x is the free energy of one forward step without its load, in k_BT.
- **The load.** w = Θ (γ ω − τ_x)/k_BT, the load's work per forward step in k_BT, and X = x + w, the loaded affinity.
- **The one-way rates** of the population, in fmol/s, with κ = `capacity_fmol_s`, λ = `load_share` and
  ζ = `voltage_share`:

      J⁺ = κ (c_P/c°) e^(ζ z ψ) e^(−λ w),        J⁻ = κ (c_N/c°) e^(−(1 − ζ) z ψ) e^((1 − λ) w)

  so that J⁺/J⁻ = e^(−X) for every λ and ζ. J = J⁺ − J⁻.
- **Per rotor:** j = J n_f/N_r and j± = J± n_f/N_r, in cycles per second of one rotor.

## 3. The loop: drag and the root

With b⁺ = κ (c_P/c°) e^(ζ z ψ) n_f/N_r, b⁻ = κ (c_N/c°) e^(−(1 − ζ) z ψ) n_f/N_r (per s), r = Θ² γ/k_BT (s) and
w₀ = −Θ τ_x/k_BT, the load is w = w₀ + r j and j solves

    f(j) = j − b⁺ e^(−λ (w₀ + r j)) + b⁻ e^((1 − λ)(w₀ + r j)) = 0.

- **One root.** f′(j) = 1 + r (λ j⁺(j) + (1 − λ) j⁻(j)) ≥ 1, with j⁺(j) = b⁺ e^(−λ(w₀ + rj)) and
  j⁻(j) = b⁻ e^((1 − λ)(w₀ + rj)).
- **The drag-free rate** j_free = b⁺ e^(−λ w₀) − b⁻ e^((1 − λ) w₀) is the root at r = 0. f(0) = −j_free, and f(j_free)
  has j_free's sign or is zero, so the root lies between 0 and j_free and has j_free's sign.
- **Closed forms,** with W Lambert's principal branch, whose arguments here are positive:
  - γ = 0: j = j_free;
  - λ = 0: j = b⁺ − W(r b⁻ e^(w₀ + r b⁺))/r;
  - λ = 1: j = W(r b⁺ e^(r b⁻ − w₀))/r − b⁻.
- **Every other λ** (the registered ½): the root to 50 digits by a bracketed iteration in decimal. At λ = 0 and 1 the
  root and the closed form are two methods, and must agree (SPEC.md §8).
- **The stage values** that every readout uses are the root's: ω = Θ j, w = w₀ + r j, j± = j±(j), X = x + w.
- **f′\*** denotes f′ at the root.

## 4. The bookings, as rates

| Readout | Rate | Locked |
| --- | --- | --- |
| θ | ω | 0 |
| drag heat D | N_r γ ω² × 10⁻⁹ pJ/s | 0 |
| external work W_x | N_r τ_x ω × 10⁻⁹ | 0 |
| population's work W_p | N_r k_BT j w × 10⁻⁹ (= RT J w) | 0 |
| kinetic heat Q_k | −N_r k_BT j X × 10⁻⁹ (= −RT J X) | 0 |
| forward n⁺ | J⁺ (fmol/s) | 0 |
| reverse n⁻ | J⁻ | 0 |

- A free rotor has θ, D and W_x only, and W_x = D.
- **The identities** (exact for any j, since per rotor k_BT j w = γ ω² − τ_x ω):
  - W_p + W_x = D (the rotor's energy);
  - −RT J x = Q_k + W_p (the free energy drawn, read and not stored);
  - together, FR-62's: −RT J x + W_x = Q_k + D.
- **The angle and the steps.** With one ion per step and no slip, θ advances by Θ (n_f/N_r) for each fmol of net
  cycles: dθ/dt = Θ (n_f/N_r)(J⁺ − J⁻).
- **The rotor's two ledgers,** as this registration reads them, each cumulative from t = 0: `rotor_energy`'s residual is
  W_p + W_x − D (pJ), and `rotor_turns`'s is θ − Θ (n_f/N_r) × the turning mode's booked net cycles (rad), the cycles in
  fmol. Both are zero in exact arithmetic. The builder confirmed from the code that the engine's ledgers compare these
  (the protocol's §12, B5), and §11's planted residuals rest on them.
- **A root's residual shows in both.** At each stage the angle advances by the solved j, while the booked cycles and
  W_p follow the population's flux at the solved load, so each ledger gains a term in proportion to the residual f(j)
  of §3: `rotor_turns` at the rate Θ f(j), and `rotor_energy` at k_BT w f(j) per rotor. The engine's bounds on the two
  ledgers therefore carry the solve's share besides rounding (the builder's reading of the build), as C4.2's turns do.

## 5. A held drive (arms 3 and 5)

c_P and c_N are held, and z = 0, so x is constant and ψ does not enter. On each torque segment b⁺, b⁻ and w₀ are
constant, so the root and every rate of §4 are constant there. A readout's value at t is the sum over segments of its
rate times the segment's overlap with [0, t].

## 6. Finite pools with the capacitor (arm 4)

- **The state** is m(t), the net ions moved from P to N, in fmol: n_P = n_P0 − m, n_N = n_N0 + m, c = n/V, with
  n_P0 = V_P c_P0 and n_N0 = V_N c_N0 formed exactly from the declared doubles.
- **The capacitor:** V_PN = V₀ − z F m/C (mV, with m in fmol and C in pF). The moved charge is the capacitor's; no
  neutrality is imposed on the two sides.
- **The motion:** dm/dt = J(m, t) while unlocked and 0 while locked, J by §2 and §3 at the state's c_P, c_N and ψ and
  the torque in force. Every rate of §4 follows the state, and θ(t) = Θ (n_f/N_r) m(t) exactly.
- **How to compute.** On each segment of the merged torque and lock schedules, dm/dt = g(m) is autonomous and scalar,
  and m moves monotonically toward g's zero, which it does not reach in finite time. So
  t − t_k = ∫ from m_k to m of dm′/g(m′), and each readout y has y(t) − y(t_k) = ∫ from m_k to m(t) of ẏ(m′)/g(m′) dm′.
  Two methods of different kinds must agree (SPEC.md §3, §8): for example this quadrature inverted for m(t), and a
  high-order integration in t.
- **The free energies,** for the references' checks: F_pools = RT Σ over P and N of n (ln(n/(V c°)) − 1), and
  F_cap = ½ C V_PN² × 10⁻⁶ pJ. Then d(F_pools + F_cap)/dm = RT x, so the free energy drawn is −RT x J, and
  F(0) − F(t) + W_x(t) = Q_k(t) + D(t).

## 7. A two-level torque (arm 5)

τ_x is piecewise constant, switching between two levels at the times of `inputs.json`'s schedule.
- **A free rotor:** ω_k = τ_k/γ on segment k, θ(t) = Σ τ_k Δt_k/γ, and D(t) = W_x(t) = N_r Σ τ_k² Δt_k/γ × 10⁻⁹,
  with Δt_k each segment's overlap with [0, t].
- **A turned rotor at a held drive:** on segment k, j_k is §3's root at w₀ = −Θ τ_k/k_BT, and every readout follows §5.
- **The mean-speed shortcut** books N_r γ θ(t)²/t × 10⁻⁹. By Cauchy and Schwarz it is at most D(t), with equality only
  where ω is constant on [0, t].

## 8. The register (arm 6)

- **The process.** One molecule per lane, in one of three states. From every state the forward step i → i + 1 and the
  reverse step i → i − 1 (mod 3) fire at constant propensities

      κ⁺ = k₀ e^(σ A − λ w),        κ⁻ = k₀ e^(−(1 − σ) A + (1 − λ) w)

  with k₀ = `rate_per_s`, A = `drive_kBT`, w = `load_kBT`, σ = `drive_share` and λ = `load_share`, so κ⁺/κ⁻ = e^(A − w).
  Each step is R_i + D_hi + L_lo → R_(i+1) + D_lo + L_hi, where (D_hi, D_lo) is the held drive pair and (L_lo, L_hi) the
  held load pair.
- **Starts.** Lane ℓ = 0 … M − 1 starts in state ℓ mod 3, with M = `lanes`.
- **Counts.** Over the fixed horizon T = `end_s`, a lane's forward count n⁺ and reverse count n⁻ are independent and
  Poisson, with means μ⁺ = κ⁺ T and μ⁻ = κ⁻ T: every state shares one exit rate κ⁺ + κ⁻, and each event is forward or
  reverse independently. The net ν = n⁺ − n⁻ is Skellam.
- **Moments.** Poisson(μ): mean μ, variance μ, fourth central moment μ + 3μ². Skellam(μ⁺, μ⁻): mean μ⁺ − μ⁻, variance
  μ⁺ + μ⁻, fourth central moment (μ⁺ + μ⁻) + 3 (μ⁺ + μ⁻)².
- **The final state** is (start + ν) mod 3.
- **The holds,** per lane, in molecules (positive where the hold adds, negative where it removes): D_hi supplied = ν,
  D_lo supplied = −ν, L_lo supplied = ν, L_hi supplied = −ν.
- **The books** per lane, in k_BT: the reservoirs' work (A from the drive pair, less w to the load pair, per net step)
  is (A − w) ν, and the heat is (A − w) ν, since every state has the same free energy and each event's heat is its
  affinity. So, per lane, the free energy drawn less the load work delivered equals the heat (FR-62's identity).
- **The ratio.** With N± the sums of n± over the lanes, ln(N⁺/N⁻) estimates A − w with the standard error
  √(1/(M μ⁺) + 1/(M μ⁻)).
- **The angle,** (2π/3) ν, is formed and reported by the judge, never judged.

## 9. Rounding

**The model of arithmetic.** Each rounded operation errs by at most u times its result. The counts below are this
folder's derivation, without the engine's arithmetic, so the rehearsal must meet them (CRITERIA.md §10).

### 9.1 The root's error

For a turned rotor, on each segment (arm 4: at each state),

    e_j = 2^(−L_br) |j_free| f′* + u (4 |j*| + (2 c₊ + 4) j⁺* + (2 c₋ + 4) j⁻*)

with j*, j_free, j±* and f′* the reference's, and L_br, c₊ and c₋ the engine constants of §9.4.
- **Why.** Suppose the engine returns a j at which its own evaluation of f is at most its bracket's last width times
  f′, plus the evaluation's own error, and each of f's two exponential terms is evaluated within c± u of itself from the
  stage's inputs. Then the true |f(j)| is at most 2^(−L_br) |j_free| f′ plus twice the evaluation's error, in which the
  stored j and the two additions add 4 u |j*| and 4 u j±*. Since f′ ≥ 1, |j − j*| ≤ |f(j)|.
- **ē_j** is e_j at the ceilings: L_br = 52, c₊ = c₋ = 1024. The references publish it, and every plant margin uses it.

### 9.2 The rate-error bounds

On a segment where the root errs by at most e_j, each readout's rate errs by at most E_y:

| y | E_y |
| --- | --- |
| θ, and ω itself | Θ e_j |
| D | N_r γ Θ² (2 |j*| + ē_j) e_j × 10⁻⁹ |
| W_x | N_r |τ_x| Θ e_j × 10⁻⁹ |
| W_p | N_r k_BT (|w₀ + 2 r j*| + r ē_j) e_j × 10⁻⁹ |
| Q_k | N_r k_BT (|x + w₀ + 2 r j*| + r ē_j) e_j × 10⁻⁹ |
| n⁺ | (N_r/n_f) (λ r j⁺* (1 + 2 λ r ē_j) e_j + c₊ u j⁺*) |
| n⁻ | (N_r/n_f) ((1 − λ) r j⁻* (1 + 2 (1 − λ) r ē_j) e_j + c₋ u j⁻*) |

- Each is the exact difference of the rate at j and at j*, bounded with |j − j*| ≤ e_j ≤ ē_j. The exponential's
  factor uses e^y ≤ 1 + 2y for 0 ≤ y ≤ 1, which holds since r ē_j ≤ 2⁻²⁰ in every registered world (SPEC.md §8, check 9).
- **A free rotor** has no root: E_y = 0, and its one division is inside the counts of §9.3.

### 9.3 The counts of accumulation, and the scales

Each count is a sum of roundings per step, each relative to the larger of the step's increment and the running sum,
which are at most the scale s_y.
- **K = 32, an accumulated readout of arms 3 and 5** (θ, D, W_x, W_p, Q_k, n⁺, n⁻):
  - each of the step's two stage rates, 7: the root's value read (1), the readout's rate formed by at most four
    products (4), and its conversion to pJ, fmol or rad (2); 14 for both;
  - the stage combination, 10: two products by δ and 1 − δ, their sum and the product by h (4), each error scaled by
    |δ| + |1 − δ| = 1 + √2 < 2.5;
  - the store into the running sum, 1; the export's read-back and conversion, 2;
  - a second booking path, 5: an implementation that books a readout as the sum of two booked parts, each with its own
    combination and store.

  14 + 10 + 1 + 2 + 5 = 32.
- **K = 8, `omega` at a row:** the root's value read (1); Θ = 2π/c formed (2) and its product (1); the conversion and
  read-back (2); and a speed formed as Θ (J⁺ − J⁻) n_f/N_r, whose two further products are 2 (its subtraction is inside
  e_j). 1 + 2 + 1 + 2 + 2 = 8.
- **K₄ = 64 + c₊ + c₋, arm 4,** for step-halving's rounding term and for the identities on a run's own rows. c₊ and c₋
  carry the exponentials' terms (§9.4). The 64, per step:
  - each of two stages, 15: the voltage from the charge and ψ from it (3), the two concentrations from their amounts (2),
    the readout's rate (7), and the amounts' and charge's increments (3); 30 for both;
  - the stage combination, 10, as above;
  - the implicit stage's solve of the capacitor's voltage and its update of the state, 12: three state components, each
    a product, a sum and a division, and their stores;
  - the store, 1; the export's read-back and conversion, 2;
  - a second booking path, 5, as above;
  - the identities' own forming by the judge from the rows, 4: two subtractions and two products, for the turns and the
    rotor's energy.

  30 + 10 + 12 + 1 + 2 + 5 + 4 = 64.
- **16 roundings per event, arm 6's books:** the event's four held potentials, each a logarithm and a sum (8); their
  signed sum (3); the accumulation into the lane's books (1); the drive's and the load's parts booked apart and summed
  (2); the conversion to k_BT at export, at most 2 per event. 8 + 3 + 1 + 2 + 2 = 16.
- **The scale** s_y(t) of an accumulated readout is the total variation of the reference's y from 0 to t. On each
  torque or lock segment every series of arms 3 to 5 is monotone (arm 3 and 5's rates are constant there, and arm 4's
  state moves monotonically, §6), so s_y(t) = Σ over segments of |y(min(t, t_(k+1))) − y(t_k)| exactly, and in arms 3
  and 5 it is Σ_k |ẏ_k| Δt_k.
- **The scale of a pool's amount,** `n_P` or `n_N`, is the largest |n| of the reference to t, since a stored amount
  rounds relative to itself; of `V_PN`, its total variation to t; of `omega`, |ω*| at the row.

### 9.4 The engine constants, and their ceilings

- **L_br:** the guaranteed reduction of the root's bracket. The engine's last bracket width is at most
  2^(−L_br) |j_free|. Ceiling: L_br ≥ 52.
- **c₊, c₋:** bounds on the evaluation errors of f's forward and reverse terms from the stage's inputs (the
  exponentials' errors in ulps added to their arguments' rounding), in units of u times the term. Ceilings: c₊ ≤ 1024
  and c₋ ≤ 1024.
- **Over a declared domain.** An argument's rounding grows with the absolute sum of its parts, not with its value: a
  small argument can be the difference of large parts. So c± are derived over a declared domain in which, for each of
  f's two exponential terms, the absolute sum of its argument's parts, as the engine sums them and as the constants
  note's derivation lists them, is at most a_max, the note's `argument_bound`. The engine refuses a stage outside it
  through the stage's validity: kind `domain`, named by the exporter's naming pass (TABLE.md §5), since the engine's own
  message is generic. a_max is small enough that c± stay within their ceilings.
- **A part that holds the membrane voltage** counts the two node potentials, |φ_P| + |φ_N|, scaled as the part scales
  the voltage, and not their difference: the kind forms the voltage term as one term, but its rounding grows with both
  potentials. In arm 4 one node is the gauge, at 0 V, so this is the kind's own count. The build's refusal counts the
  same (the builder's answer B15). The pools' charges and the counter-ion's amounts enter no argument: their rounding
  reaches one only through the voltage's own.
- **A root defect** inside the domain has no stop of its own: the engine reports a stage's validity only as yes or no.
  CRITERIA.md §3.7 says what judges it.
- **The filed value is the derivation's,** never raised above it toward a ceiling.
- Their values come from the build, by the dated route of CRITERIA.md §11. The references use the ceilings.

## 10. A step-error model, for sizing plants only

For arm 4's plants alone, the expected honest tolerance is formed from the published explicit pair of ARS(2,2,2)
(Ascher, Ruuth and Spiteri, 1997), γ_a = 1 − 1/√2 and δ = 1 − 1/(2 γ_a):

    Y₂ = y + γ_a h g(y),        y⁺ = y + h [δ g(y) + (1 − δ) g(Y₂)]

applied to dm/dt = g(m) and to every readout's rate at the same two stages, in decimal at the three registered steps,
with CRITERIA.md §3.3's est. The model's τ_expected = 3 est. No honest tolerance reads it.

## 11. The planted laws and series

**Engine plants** (in-process patches of the build; the references compute each planted value from the law here):

| Plant | The planted law |
| --- | --- |
| P1 | W_p is booked as 0. The `rotor_energy` residual at t is −D*(t) (its place has τ_x = 0): R₁(t) = −D*(t) |
| P2 | X = x − w in the rates and in the kinetic heat: J⁺ = κ (c_P/c°) e^(ζ z ψ) e^(+λ w), J⁻ = κ (c_N/c°) e^(−(1 − ζ) z ψ) e^(−(1 − λ) w), and Q_k = −RT J (x − w); W_p, W_x and D by §4 at the planted rates. At its place γ = 0, so j_p = b⁺ e^(λ w₀) − b⁻ e^(−(1 − λ) w₀). The shared energy ledger's residual (free energy drawn, plus external work, less the heats, cumulative) is R₂(t) = 2 W_x,p(t) |
| P3 | The law gains a slip mode, J_s = (κ/20)(c_P/c°)(1 − e^x) (zero steps, no load), and the angle advances by Θ (j + j_s), j_s = J_s n_f/N_r. The `rotor_turns` residual is R₃(t) = Θ j_s t |
| P4 | J⁻ = J⁺ e^x, with no load in the reverse rate. At a held neutral drive the root solves j = (b⁺ − b⁻) e^(−λ (w₀ + r j)); every readout follows §4 at the planted root, with X = x + w |
| P5 | D is booked as N_r γ θ(t)²/t × 10⁻⁹ at the end of every step (t > 0). The `rotor_energy` residual is R₅(t) = D*(t) − N_r γ θ*(t)²/t × 10⁻⁹ |
| P6 | A drag declared per Hz is taken as per rad/s: γ_p = the declared value. A free rotor's readouts are the honest ones divided by 2π; a turned rotor's follow the root at r_p = 2π r |
| P7 | The population's ion rows move by J⁺ in place of J. The planted trajectory: dm/dt = J⁺ (fmol/s) at the state of m, while unlocked; θ, the books and the one-way records follow the root at that state; n_P, n_N and V_PN follow m by §6. Its residuals, each cumulative: the material ledger's (the rows' change less the booked transfer: the engine's `local`, the material role, while its `outside` carries the same magnitude) R₇m(t) = ∫ J⁻ dt along the planted trajectory, in fmol; and the energy ledger's R₇e(t) = ∫ RT x J⁻ dt, in pJ. No charge ledger sees it, since it moves the ion at both ends alike |
| P8 | The angle advances by Θ J (fmol/s), per fmol of cycles: θ_p = θ* N_r/n_f. The `rotor_turns` residual is R₈(t) = θ*(t)(N_r/n_f − 1) |
| P9 | The drag torque of step n is γ times the speed at the end of step n − 1, and 0 in the first: j_n = j⁺(w₀ + r j_(n−1)) − j⁻(w₀ + r j_(n−1)), j_0 = 0, with no root. θ_p(t_n) = Θ h Σ over i ≤ n of j_i and ω_p(t_n) = Θ j_n. The `rotor_energy` residual is R₉(t_n) = N_r γ Θ² h Σ over i ≤ n of j_i (j_(i−1) − j_i) × 10⁻⁹ |

**Record and mapping plants** (the judge forms each from the honest run it reads, but P14, whose series the
references compute; the references size every one):

| Plant | The planted series |
| --- | --- |
| P10 | The rows read one output late: y_p(t_k) = y(t_(k+1)) at every output but the last |
| P11 | n_P_p = n_P(0) at every row: the source pool is never debited |
| P12 | θ_p = Θ (n_f/N_r) n⁺: the angle from the forward record alone |
| P13 | D_p = ½ D: the drag heat at half |
| P14 | Arm 4's readouts by explicit Euler, y⁺ = y + h g(y), at the three registered steps, in decimal (the references' series) |
| P15 | Inside the lock, θ_p = θ(t_lock) + 2⁻²⁰ Θ (t − t_lock): the rotor creeps |
| P16 | The restart's rows read against the uninterrupted run's next output |
| P17 | Inside each zero-torque residence of the free rotor, θ_p = θ + h τ_high/γ at every row after the residence's first |
| P18 | The holds counted from the forward events alone: D_hi = L_lo = n⁺, D_lo = L_hi = −n⁺ |
| P19 | The final state as (start + n⁺) mod 3 |
| P20 | The load pair's work not booked: reservoirs' work = heat = A ν |
| P21 | Each register world's lanes read against the next world's reference (G6a against G6b's, G6b against G6c's, G6c against G6a's) |

- **P7's register form is P18:** an exact count that misses every reverse step.
- **P2, P4, P6 and P9** are formed by the references at their places' steps and outputs; P9 at every step time of its
  run. R₁, R₂, R₃, R₅, R₇m, R₇e, R₈ and R₉ are published at every step time of their runs (SPEC.md §6,
  `plants_reported`), each with its scale s_R.
- **s_R(t),** a planted residual's scale, is the sum over the terms that its ledger sums, as the planted run books them,
  of each term's total variation from 0 to t: for `rotor_energy`, s_Wp + s_Wx + s_D; for `rotor_turns`, s_θ plus Θ
  (n_f/N_r) times the booked cycles' total variation; for the material ledger, the rows' and the transfer's; for the
  energy ledger, the free energy drawn's and each heat's and work's.
