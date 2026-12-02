# The laws and post-D460 arithmetic bounds (`rotary-load-v3`)

Every registered world input is in `worlds.json` (generated deterministically by `draw_worlds.py` from `DRAW_SEED = 20261202`). References compute in the Python standard library's `decimal` at 70 significant digits or more inside explicit `localcontext(prec=70)` (or higher) blocks — with ALL derived `Decimal` constants (`TWO_PI = Decimal(2) * PI`, `U = Decimal(1) / (2**53)`, `TWO_POW_NEG_52`, etc.) computed inside that high-precision context, never at module import time under Python's 28-digit default context — reading each declared literal as the exact value of its nearest binary64 double. Sections §0–§8 and §10–§11 state the physical laws, step-error sizing model, and planted laws (P1–P22) in self-contained, code-free mathematical form. Section §9 gives the complete, line-cited floating-point rounding derivations and post-D460 X2 floor audit against the engine source baseline.

## 0. Conventions

- **Units.** Time s; angle rad; speed rad/s; torque pN·nm; drag pN·nm·s/rad, or pN·nm per Hz (pN·nm·s per revolution); energy pJ, with $1\text{ pN}\cdot\text{nm} = 10^{-9}\text{ pJ}$; amount fmol; volume pL; concentration mM ($= \text{fmol/pL}$), $c^\circ = 1\text{ mM}$; voltage mV; capacitance pF; temperature K; relative one-way gap dimensionless (`1`). The register (§8) counts molecules and books energy in $k_B T$, with pool volume $V_{\text{pool}} = 10^{-21}\text{ L}$ and standard concentration $c^\circ_{\text{reg}} = 1000\text{ mM} = 1\text{ M}$, giving the dilute pool extent $X_{\text{pool}} = N_A V_{\text{pool}} c^\circ_{\text{reg}} = 602.214076$ ($\ln X_{\text{pool}} \approx 6.4006127$).
- **SI defining constants, exact by definition:** $N_A = 6.02214076 \times 10^{23}\text{ mol}^{-1}$, $k_B = 1.380649 \times 10^{-23}\text{ J/K}$, $e = 1.602176634 \times 10^{-19}\text{ C}$, and $n_f = 602214076$ (rotors or cycles per fmol, $N_A \times 10^{-15}$). Every declared number of `worlds.json` is still read as its nearest binary64 double's exact value, $T$ among them.
- **Derived constants:** $k_B T = k_B T \times 10^{21}\text{ pN}\cdot\text{nm}$; $RT = k_B T \times 10^{-9} \times n_f = N_A k_B T \times 10^{-3}\text{ pJ/fmol}$; $F = N_A e\text{ C/mol}$. Per-rotor and per-fmol energy laws close identically in exact arithmetic; binary64 constant representation roundings are counted inside §9.
- **Unit roundoff:** $u = 2^{-53}$ (IEEE-754 binary64).
- **Normal binary64 floor:** $x_{\min} = 2^{-1022} \approx 2.2250738585072014 \times 10^{-308}$.
- **Sides and signs.** Forward steps move one ion from side $P$ to side $N$; $V_{PN} = \phi_P - \phi_N$ in mV. A turned rotor's positive sense is its population's forward sense; a free rotor's positive sense is that of a positive torque. Heats are non-negative. External work is the signed work done by the external torque agent on the rotor.
- **Schedules.** A schedule is a list of `[time_s, value]`; each value holds on $[t_k, t_{k+1})$ and the last segment holds on $[t_{\text{last}}, t_{\text{end}}]$ (horizon included). Every schedule, output, and restart time divides the coarsest step of its world's runs in exact rational arithmetic.

## 1. The rotor

$$\gamma \omega = \tau_u + \tau_x, \qquad \frac{d\theta}{dt} = \omega.$$

- **$\gamma$** (pN·nm·s/rad) is the declared drag value where `per` is `rad_per_s`, and $\text{value}/(2\pi)$ where `per` is `Hz`.
- **Free rotor** (`turned` false): $\tau_u = 0$ and $\omega = \tau_x / \gamma$.
- **Turned rotor** (`turned` true): turned by the world's one population, $\omega = \Theta j$ (§2, §3).
- **Locked** (`lock == 1`): $\omega = 0$, and on a turned rotor $J^+ = J^- = 0$.
- **`count` $N_r$:** $N_r$ identical rotors form the entity; $\theta$ and $\omega$ are per rotor, and energies are entity totals.

## 2. The ion's rotary step

- **Step angle:** $\Theta = 2\pi / c\text{ rad/step}$, with $c =$ `steps_per_turn`. One step per cycle, one ion per step.
- **Drive:** with ion valence $z$ and $\psi = e V_{PN} \times 10^{-3} / (k_B T)$,
  $$x = \ln(c_N / c_P) - z \psi, \qquad A = -x.$$
- **Load:** $w = \Theta(\gamma \omega - \tau_x) / k_B T$ (in $k_B T$ per forward step) and loaded affinity $X = x + w$.
- **One-way rates** (fmol/s), with $\kappa =$ `capacity_fmol_s`, $\lambda =$ `load_share`, $\zeta =$ `voltage_share`:
  $$J^+ = \kappa (c_P / c^\circ) e^{\zeta z \psi} e^{-\lambda w}, \qquad J^- = \kappa (c_N / c^\circ) e^{-(1-\zeta) z \psi} e^{(1-\lambda) w}, \qquad J = J^+ - J^-,$$
  satisfying exact local detailed balance $J^+ / J^- = e^{-X}$ for every $\lambda, \zeta \in [0, 1]$.
- **Per rotor** (cycles/s): $j = J n_f / N_r$ and $j^\pm = J^\pm n_f / N_r$.

## 3. The loop: drag and the root

With $b^+ = \kappa (c_P/c^\circ) e^{\zeta z \psi} n_f / N_r$, $b^- = \kappa (c_N/c^\circ) e^{-(1-\zeta) z \psi} n_f / N_r$ ($\text{s}^{-1}$), $r = \Theta^2 \gamma / k_B T$ (s), and $w_0 = -\Theta \tau_x / k_B T$, the load is $w = w_0 + r j$ and $j$ solves

$$f(j) = j - j_{\text{net}}(j) = j - b^+ e^{-\lambda(w_0 + r j)} + b^- e^{(1-\lambda)(w_0 + r j)} = 0.$$

- **Uniqueness and bracket:** $f'(j) = 1 + r\big(\lambda j^+(j) + (1-\lambda) j^-(j)\big) \ge 1$. With drag-free rate $j_{\text{free}} = b^+ e^{-\lambda w_0} - b^- e^{(1-\lambda) w_0}$, $f(0) = -j_{\text{free}}$ and $f(j_{\text{free}})$ has the sign of $j_{\text{free}}$ (or is 0), so the unique root $j^*$ lies between $0$ and $j_{\text{free}}$ (and within $|x + w_0|/r$ of $0$ when $r > 0$).
- **Closed forms** (principal Lambert branch $W$ on positive arguments):
  - $\gamma = 0$: $j^* = j_{\text{free}}$;
  - $\lambda = 0$: $j^* = b^+ - W\big(r b^- e^{w_0 + r b^+}\big) / r$;
  - $\lambda = 1$: $j^* = W\big(r b^+ e^{r b^- - w_0}\big) / r - b^-$.
- **General $\lambda$** ($\lambda = 1/2$): bracketed iteration in decimal to $\ge 50$ digits (inside `localcontext(prec=70)` or higher). At $\gamma = 0, \lambda = 0, \lambda = 1$, closed form and bracketed root are two independent methods.
- **Stage quantities at the root:** $\omega^* = \Theta j^*$, $w^* = w_0 + r j^*$, $j^\pm_* = j^\pm(j^*)$, $X^* = x + w^*$, $f'^* = f'(j^*)$.

## 4. The bookings, as rates, and the one-way gap

| Readout | Exact rate | Locked |
| --- | --- | --- |
| `theta` ($\theta$) | $\omega$ (rad/s) | 0 |
| `drag_heat` ($D$) | $N_r \gamma \omega^2 \times 10^{-9}$ (pJ/s) | 0 |
| `external_work` ($W_x$) | $N_r \tau_x \omega \times 10^{-9}$ (pJ/s) | 0 |
| `population_work` ($W_p$) | $N_r k_B T j w \times 10^{-9} = RT J w$ (pJ/s) | 0 |
| `kinetic_heat` ($Q_k$) | $-N_r k_B T j X \times 10^{-9} = -RT J X$ (pJ/s) | 0 |
| `forward` ($n^+$) | $J^+$ (fmol/s) | 0 |
| `reverse` ($n^-$) | $J^-$ (fmol/s) | 0 |
| `cycle_one_way_gap_relative` | Exact reference value $0$ at every $t \ge 0$ (running max of step gap $r_m \in [0, 1]$) | held constant |

- **Exact identities:** $W_p + W_x = D$; $-RT J x = Q_k + W_p$; $-RT J x + W_x = Q_k + D$; and $d\theta/dt = \Theta (n_f/N_r)(J^+ - J^-)$.
- **Rotor ledgers** (cumulative from $t = 0$): `rotor_energy` $= W_p + W_x - D$ (pJ); `rotor_turns` $= \theta - \Theta (n_f/N_r) C$ (rad), where $C$ is the turning mode's booked net cycles (fmol). Both vanish in exact arithmetic. Because $\theta$ advances by the solved root flux $j$ while booked net cycles $C$ and $W_p$ advance by the re-evaluated net flux $j_{\text{net}}(j)$ (§9.1), both ledgers carry a term proportional to $f(j) = j - j_{\text{net}}(j)$.

## 5. A held drive (arms 3 and 5)

$c_P$ and $c_N$ are held neutral ($z = 0$), so $x = \ln(c_N/c_P)$ is constant and $\psi = 0$. On each torque segment $k$, $b^+, b^-, w_0, j^*$ and every rate of §4 are constant; any accumulated readout at $t$ is $\sum_k \dot{y}_k \Delta t_k$, with $\Delta t_k = |[t_k, t_{k+1}) \cap [0, t]|$.

## 6. Finite pools with the capacitor (arm 4)

- **State:** $m(t)$ (fmol moved $P \to N$), with $n_P = n_{P0} - m$, $n_N = n_{N0} + m$, $c_X = n_X / V_X$, $n_{X0} = V_X c_{X0}$.
- **Capacitor:** $V_{PN}(t) = V_0 - z F m(t) / C$ (mV, with $m$ in fmol and $C$ in pF).
- **Dynamics:** $dm/dt = J(m, t)$ while unlocked and $0$ while locked; $\theta(t) = \Theta (n_f/N_r) m(t)$ identically.
- **Two independent reference methods:** on each segment of the merged torque and lock schedules, $dm/dt = g(m)$ is autonomous and scalar, moving monotonically toward its zero, so $t - t_k = \int_{m_k}^m dm'/g(m')$ and $y(t) - y(t_k) = \int_{m_k}^{m(t)} (\dot{y}(m')/g(m'))\,dm'$ must agree to $10^{-30}$ of each series' scale with a second high-order time integrator.
- **Free energy:** $F_{\text{pools}} = RT \sum_{X \in \{P, N\}} n_X (\ln(n_X/(V_X c^\circ)) - 1)$, $F_{\text{cap}} = \frac{1}{2} C V_{PN}^2 \times 10^{-6}\text{ pJ}$, giving $F(0) - F(t) + W_x(t) = Q_k(t) + D(t)$.

## 7. A two-level torque (arm 5)

$\tau_x(t)$ switches between two levels at the 18 grid times of `worlds.json`.
- **Free rotor:** $\omega_k = \tau_k / \gamma$, $\theta(t) = \sum_k (\tau_k/\gamma)\Delta t_k$, $D(t) = W_x(t) = N_r \sum_k (\tau_k^2/\gamma)\Delta t_k \times 10^{-9}$.
- **Turned rotor:** segment-wise root $j_k^*$ at $w_{0,k} = -\Theta \tau_k / k_B T$, readouts by §5.
- **Mean-speed shortcut:** $D_{\text{short}}(t) = N_r \gamma \theta(t)^2 / t \times 10^{-9} \le D(t)$ by Cauchy–Schwarz, with strict inequality whenever $\omega$ varies.

## 8. The register (arm 6)

- **Process:** one molecule per lane in states $\{0, 1, 2\}$, starting in state $\ell \bmod 3$ ($\ell = 0, \dots, M-1$, $M = 2048$). From every state, $R_i + D_{\text{hi}} + L_{\text{lo}} \rightleftharpoons R_{(i+1)\bmod 3} + D_{\text{lo}} + L_{\text{hi}}$ fires at constant propensities
  $$\kappa^+ = k_0 e^{\sigma A - \lambda w}, \qquad \kappa^- = k_0 e^{-(1-\sigma) A + (1-\lambda) w}, \qquad \frac{\kappa^+}{\kappa^-} = e^{A - w}.$$
- **Exact distributions and moments:** over horizon $T$, per-lane counts $n^+ \sim \text{Poisson}(\mu^+)$ and $n^- \sim \text{Poisson}(\mu^-)$ are independent with $\mu^\pm = \kappa^\pm T$; net steps $\nu = n^+ - n^- \sim \text{Skellam}(\mu^+, \mu^-)$.
  - $\text{Poisson}(\mu)$: mean $\mu$, variance $\mu$, $\mu_4 = \mu + 3\mu^2$.
  - $\text{Skellam}(\mu^+, \mu^-)$: mean $\mu^+ - \mu^-$, variance $\mu^+ + \mu^-$, $\mu_4 = (\mu^+ + \mu^-) + 3(\mu^+ + \mu^-)^2$.
- **Exact lane invariants:** $\text{final} = (\text{start} + \nu) \bmod 3$; supplied holds $D_{\text{hi}} = L_{\text{lo}} = \nu$, $D_{\text{lo}} = L_{\text{hi}} = -\nu$; exact lane work and heat $= (A - w)\nu$ ($k_B T$).
- **Log-ratio estimator:** with lane sums $N^\pm = \sum_{\ell=0}^{M-1} n^\pm_\ell$, $\ln(N^+/N^-)$ estimates $A - w$ with asymptotic standard error $\sqrt{1/(M\mu^+) + 1/(M\mu^-)}$.

---

## 9. Rounding and post-D460 arithmetic derivations (all five D455 paths + D460 X2 floor)

### 9.0 Model of arithmetic, verified source baseline, and engine constants

**Model of arithmetic.** Each IEEE-754 binary64 rounded operation errs by at most $u = 2^{-53}$ times its result (first-order linear error model; a transcendental bound of $m$ ulps contributes at most $2 m u$, since $1\text{ ulp}(y) \le 2 u |y|$).

**Exact post-D460 source baseline audited:** `main` at `cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8` (post-D453 `9bd987c41` / tag `d453-rotor-closure-landed-2026-12-01` and post-D460 `5f8ed90a9` / tag `x2-rotor-solve-floor-landed-2026-12-02`).

| Constant | Symbol | Key in `ENGINE-CONSTANTS` | Derived value (`cb1a5c4d4`) | Ceiling (`CRITERIA.md §1`) | Source citation |
| --- | --- | --- | --- | --- | --- |
| Bracket halvings | $L_{\text{br}}$ | `bracket_halvings` | `52` | $\ge 52$ | `src/cells/laws/mechanics/overdamped_rotor.py:117` (`BISECTIONS = 52`) |
| Forward rate eval bound | $c_+$ | `c_forward` | `906.0` | $0 \le c_+ \le 1024$ | `overdamped_rotor.py:126-130` ($15 \times 60 + 4 + 2$) |
| Reverse rate eval bound | $c_-$ | `c_reverse` | `966.0` | $0 \le c_- \le 1024$ | `overdamped_rotor.py:127-131` ($16 \times 60 + 4 + 2$) |
| Net flux eval bound (`t.j`) | $c_{\text{net}}$ | `c_net` | `973.0` | $0 \le c_{\text{net}} \le 1024$ | `src/cells/laws/cycles/forms.py:1607-1612`, `tests/unit/test_cycle_kind.py:3418` ($16 \times 60 + 4 + 8 + 1$; per-rotor in `one_way` L170 adds `SCALE_ROUNDINGS = 2` $\to 975.0$) |
| Argument part-sum bound | $a_{\max}$ | `argument_bound` | `60.0` | keeps $c_+, c_-, c_{\text{net}} \le 1024$ | `overdamped_rotor.py:121` (`ARGUMENT_BOUND = 60.0`) |

All plant discrimination margins in `CRITERIA.md` are formed at the **ceilings** ($L_{\text{br}} = 52$, $c_+ = c_- = c_{\text{net}} = 1024$), never on the filed values.

---

### 9.1 Path (a): Root flux `root.j` vs evaluated flux `t.j = sign_exact_flux`, derivation of `c_net`, and updated `e_j`

**Where the two fluxes live in `src/`.** In `src/cells/kinds/transporter.py:2673-2686`:
1. `root = rotor.solve(log0, x_t, w0, r, share, scale)` (`overdamped_rotor.py:197-235`) returns `root.j` (cycles/s per rotor) and `root.w = fl(w0 + fl(r * root.j))`.
2. `t.solved = root.j` drives the mechanical axis (`_rotor_values` L2752: `turned_omega = p.cycle_step_angle[pop] * t.solved[pop]`), so `omega`, `theta`, `drag_heat`, and `external_work` read **`root.j`**.
3. `t.j = forms.sign_exact_flux(log_loaded, loaded)` (L2682, in fmol/s, with `loaded = x_t + w` and `log_loaded = log0 - share * w`, **without** multiplying by `scale = N_PER_FMOL / N_r`) drives `cycle_count` (L2794), `population_work` (L2753), `kinetic_heat` (L2779, L2804), and ion transfers (L2776).

**Step-by-step derivation of $c_{\text{net}} = 973 \le 1024$.** From `src/cells/laws/cycles/forms.py:1607-1612`:
```python
def sign_exact_flux(log_plus, x, *, xp=jnp):
    magnitude = xp.exp(log_plus + xp.maximum(x, 0.0))
    departure = xp.where(x >= 0, xp.expm1(-x), -xp.expm1(x))
    return magnitude * departure
```
Transcendental bounds verified on device under `jax.jit` and in NumPy (`tests/unit/test_cycle_kind.py:3418`): `M2 = {"log": 1.0, "exp": 2.0, "expm1": 4.0, "log1p": 2.0}` ulps, so `exp` errs by at most $4 u$ and `expm1` by at most $8 u$ relative to their values.

Inside the declared argument domain (`transporter.py:2687-2692`), with $\text{plus\_parts} \le \text{minus\_parts} = \text{plus\_parts} + x_{\text{parts}} + \text{load\_parts} \le a_{\max} = 60$, the longest rounding chains from stage inputs (`transporter.py:2446-2472, 2667-2682`; `overdamped_rotor.py:70-87`) are:
- `kbt = BOLTZMANN_PN_NM_PER_K * T`: $1 + 1 = 2$.
- `theta = 2 * pi * steps / steps_per_turn`: $1 + 1 = 2$; `theta * theta`: $2 + 2 + 1 = 5$.
- `gamma` (per-Hz `value / (2 * pi)`): $2$; `theta * theta * gamma`: $5 + 2 + 1 = 8$; `r = theta * theta * gamma / kbt`: $8 + 2 + 1 = 11$.
- `w0 = -theta * torque / kbt`: $(2 + 1) + 2 + 1 = 6$.
- `r * j`: $12$; `w = w0 + r * j`: chain $13$ on `r * j` and $7$ on `w0`.
- `psi = (F / (R * T)) * (phi_N - phi_P)`: $F$ ($3$), $R T$ ($4$), $F/(RT)$ ($8$), $\phi_N - \phi_P$ ($1$), product ($10$).
- `loaded = x_t + w`: chain $K_X = \mathbf{14}$ (on `r * j`; `psi` part $13$, logs $\le 7$), so $|\delta_X| \le 14 u (x_{\text{parts}} + \text{load\_parts}) \le 14 a_{\max} u$.
- `log_loaded = log0 - share * w`: chain $K_+ = \mathbf{15}$ (on `r * j`; `psi` part $13$, `w0` part $9$, logs $\le 7$), so $|\delta_+| \le 15 u \cdot \text{plus\_parts} \le 15 a_{\max} u$.
- `log_minus = log_loaded + loaded`: chain $K_- = \mathbf{16}$ (one sum beyond $K_+ = 15$, with $|\delta_-| \le 15 u \cdot \text{plus\_parts} + 14 u (x_{\text{parts}} + \text{load\_parts}) + u \cdot \text{minus\_parts} \le 16 u \cdot \text{minus\_parts} \le 16 a_{\max} u$).

Now evaluate the exact mathematical function $g(u_1, X) = e^{u_1}(1 - e^X) = J^+ - J^-$ on both branches at fixed $j = \text{root.j}$:
1. **Branch $X < 0$ ($J^+ > J^-$, $|J| = J^+ - J^-$):** $\widehat{J}_{\text{se}} = \text{fl}\big(\exp(\widehat{u}_1) \cdot (-\text{expm1}(\widehat{X}))\big)$.
   - Argument error in $\exp(\widehat{u}_1)$: $|\delta_+| \cdot e^{u_1}(1 - e^X) = |\delta_+| |J| \le 15 a_{\max} u |J|$.
   - Argument error in $-\text{expm1}(\widehat{X})$: since $\frac{d}{dX}(1 - e^X) = -e^X$, this contributes $e^{u_1} e^X |\delta_X| = J^- |\delta_X| \le 14 a_{\max} u J^-$.
   - Because $|J| + J^- = (J^+ - J^-) + J^- = J^+$ identically for $X < 0$:
     $$15 a_{\max} u |J| + 14 a_{\max} u J^- \le 15 a_{\max} u (|J| + J^-) = 15 a_{\max} u J^+.$$
   - Adding `exp` ($4 u |J|$), `expm1` ($8 u |J|$), and final product ($1 u |J|$) with $|J| \le J^+$:
     $$|\widehat{J}_{\text{se}}(j) - J_{\text{exact}}(j)| \le (15 a_{\max} + 4 + 8 + 1) u J^+_{\text{exact}}(j) = 913 u J^+_{\text{exact}}(j).$$
2. **Branch $X \ge 0$ ($J^- \ge J^+$, $|J| = J^- - J^+$):** $\widehat{J}_{\text{se}} = \text{fl}\big(\exp(\widehat{u}_-) \cdot \text{expm1}(-\widehat{X})\big)$ with $u_- = u_1 + X$.
   - Argument error in $\exp(\widehat{u}_-)$: $|\delta_-| |J| \le 16 a_{\max} u |J|$.
   - Argument error in $\text{expm1}(-\widehat{X})$: since $\frac{d}{dX}(e^{-X} - 1) = -e^{-X}$, this contributes $e^{u_-} e^{-X} |\delta_X| = J^+ |\delta_X| \le 14 a_{\max} u J^+$.
   - Because $|J| + J^+ = (J^- - J^+) + J^+ = J^-$ identically for $X \ge 0$:
     $$16 a_{\max} u |J| + 14 a_{\max} u J^+ \le 16 a_{\max} u (|J| + J^+) = 16 a_{\max} u J^-.$$
   - Adding `exp` ($4 u |J|$), `expm1` ($8 u |J|$), and final product ($1 u |J|$) with $|J| \le J^-$:
     $$|\widehat{J}_{\text{se}}(j) - J_{\text{exact}}(j)| \le (16 a_{\max} + 4 + 8 + 1) u J^-_{\text{exact}}(j) = 973 u J^-_{\text{exact}}(j).$$
3. **Branch-crossing near $X = 0$ (stall):** both branches represent the identical smooth function $g(u_1, X) = e^{u_1} - e^{u_1 + X}$; by the mean-value theorem on the segment joining exact and rounded arguments, $|J| \approx 0$ and the error is dominated by $J^+ |\delta_X| \le 14 a_{\max} u \max(J^+, J^-) < 973 u \max(J^+, J^-)$.

Hence across the entire admitted domain $a_{\max} = 60$:
$$c_{\text{net}} = K_- a_{\max} + 2 \cdot \text{EXPONENTIAL\_ULPS} + 2 \cdot \text{EXPM1\_ULPS} + 1 = 16 \times 60 + 4 + 8 + 1 = \mathbf{973} \le 1024,$$
$$|\widehat{J}_{\text{se}}(j) - J_{\text{exact}}(j)| \le c_{\text{net}} u \max\!\big(J^+_{\text{exact}}(j), J^-_{\text{exact}}(j)\big).$$
Inside `overdamped_rotor.one_way` (`overdamped_rotor.py:170`), multiplication by `scale = N_PER_FMOL / N_r` adds `SCALE_ROUNDINGS = 2`, giving $c_{\text{net,rotor}} = c_{\text{net}} + 2 = \mathbf{975} \le 1024$.

**Updated root error $e_j$ and exact monotonic-splitting identity.**
In `overdamped_rotor.py:238-246`, `root_admitted` guarantees that the computed residual $\widehat{f}(j) = \text{fl}(j - \widehat{j}_{\text{se}}(j))$ satisfies
$$|\widehat{f}(j)| \le 2 u f' |j| + u \big(2 |j| + (c_+ + 2) j^+ + (c_- + 2) j^-\big),$$
where $2 u |j| = 2^{-52} |j| \le 2^{-L_{\text{br}}} |j_{\text{free}}|$ (for $L_{\text{br}} = 52$). The evaluation error $|\widehat{f}(j) - f(j)|$ of `j - scale * sign_exact_flux(...)` is at most $u |j - j_{\text{net}}| + (c_{\text{net}} + 2) u \max(j^+, j^-) \le u |j| + (c_{\text{net}} + 3) u \max(j^+, j^-)$ (and at $r = 0$, $j = \widehat{j}_{\text{free}}$ has $|j - j^*| \le (c_{\text{net}} + 2) u \max(j^+_*, j^-_*)$). Summing $|\widehat{f}(j)| + |\widehat{f}(j) - f(j)|$ (keeping $4 u |j^*|$ for storage/rounding of $j$) yields the updated root-residual bound:
$$e_j = 2^{-L_{\text{br}}} |j_{\text{free}}| f'^* + u \Big(4 |j^*| + (c_+ + 2) j^+_* + (c_- + 2) j^-_* + (c_{\text{net}} + 3) \max(j^+_*, j^-_*)\Big),$$
with ceiling value $\bar{e}_j$ evaluated at $L_{\text{br}} = 52$, $c_+ = c_- = c_{\text{net}} = 1024$.

**Monotonic-splitting theorem (no $f'^*$ blow-up for $j_{\text{net}}(j)$).** Write $\Delta j = j - j^*$ and $\delta_{\text{net}} = j_{\text{net}}(j) - j^* = j_{\text{net}}(j) - j_{\text{net}}(j^*)$. Because $j_{\text{net}}'(j) = -(f'(j) - 1) \le 0$, the mean-value theorem gives $\xi$ between $j$ and $j^*$ such that
$$\delta_{\text{net}} = -(f'(\xi) - 1)\,\Delta j, \qquad f(j) = \Delta j - \delta_{\text{net}} = f'(\xi)\,\Delta j.$$
Thus $\Delta j$ and $-\delta_{\text{net}}$ always have the **same sign**, whence
$$|\Delta j| + |\delta_{\text{net}}| = |f(j)| \le e_j, \qquad |\Delta j| = \frac{|f(j)|}{f'(\xi)} \le e_j, \qquad |\delta_{\text{net}}| = \frac{f'(\xi) - 1}{f'(\xi)} |f(j)| \le e_j.$$
Even at heavy drag ($f'^* \gg 1$), the root-propagated error in $j_{\text{net}}(j)$ never exceeds $e_j$.

---

### 9.2 Path (b): D453 `"larger, clamped"` one-way closure, gap bound, binary64 FTZ boundary, and `< 0.5` clamp premise

**Code path audited (`cb1a5c4d4`):** `src/cells/numerics/one_way_split.py:67-110`, `src/cells/models/surface_pump_v3.py:3572-3613, 3871-3897, 4111-4125`, `src/cells/models/surface_pump.py:259-264`, `src/cells/kinds/transporter.py:3532-3565`.

Over step $m$ of duration $h$:
- Uncorrected trapezoids: $F_{t,m} = \text{fl}\big(\text{fl}(0.5\,h) \cdot \text{fl}(J^+_0 + J^+_1)\big)$, $B_{t,m} = \text{fl}\big(\text{fl}(0.5\,h) \cdot \text{fl}(J^-_0 + J^-_1)\big)$.
- Booked net increment: $\text{net}_m = \text{fl}(C_{m+1} - C_m)$, where `surface_pump._combine` updates `cycle_count` via two sequential explicit ARS(2,2,2) adds:
  $$C_{\text{mid}} = \text{fl}\big(C_m + \text{fl}(\text{fl}(\delta\,h) \cdot d_0)\big), \qquad C_{m+1} = \text{fl}\big(C_{\text{mid}} + \text{fl}(\text{fl}((1 - \delta)\,h) \cdot d_1)\big),$$
  with $\gamma_a = 1 - 1/\sqrt{2}$, $\delta = 1 - 1/(2\gamma_a) \approx -0.707107$, $|\delta| + |1 - \delta| = 1 + \sqrt{2} < 2.5$, and $d_0, d_1$ evaluated by `t.j = sign_exact_flux`.
- Pre-correction gap and relative gap:
  $$g_m = \text{net}_m - (F_{t,m} - B_{t,m}), \qquad r_m = \frac{|g_m|}{\max(F_{t,m} + B_{t,m},\; |g_m|)} \in [0, 1] \quad (0\text{ if denominator is }0).$$
- **D453 `"larger, clamped"` closure (`one_way_split.close_one_way`):**
  - If $F_{t,m} \ge B_{t,m}$: $f_m = \max(B_{t,m} + \text{net}_m, 0)$ and $b_m = \max(B_{t,m}, -\text{net}_m)$.
  - Otherwise ($B_{t,m} > F_{t,m}$): $f_m = \max(F_{t,m}, \text{net}_m)$ and $b_m = \max(F_{t,m} - \text{net}_m, 0)$.
- Running records (`surface_pump_v3._record_step`, L3600-3612): $F_{m+1} = \text{fl}(F_m + f_m)$, $B_{m+1} = \text{fl}(B_m + b_m)$, $G_{m+1} = \max(G_m, r_m)$ (with $G_0 = 0$; unresolved/non-finite sets $G = 2.0 = \text{ONE\_WAY\_UNRESOLVED}$).
- **Plant P22 hook (`one_way_split.py:38-40`, `transporter.py:3532-3539`):** P22 wraps `transporter._population_one_way` to multiply `forward` ($J^+$) alone by $1 + 2^{-20}$ while leaving $J^-$ and `cycle_count` unchanged. Because `close_one_way` never reads $F_{t,m}$ when $F_{t,m} \ge B_{t,m}$ and $r_m < 0.5$, both closed records stay honest while `cycle_one_way_gap_relative` reveals the injected larger-direction defect.

**Exact proof of the `< 0.5` clamp premise.**
- Suppose $F_{t,m} \ge B_{t,m} \ge 0$. Then $F_{t,m} \ge \frac{1}{2}(F_{t,m} + B_{t,m})$. If $r_m < \frac{1}{2}$, then $|g_m| < \frac{1}{2}(F_{t,m} + B_{t,m}) \le F_{t,m}$, whence $B_{t,m} + \text{net}_m = F_{t,m} + g_m > 0$ strictly. Consequently the clamp **cannot fire**: $b_m = B_{t,m}$ **bit for bit**, and $f_m = \text{fl}(B_{t,m} + \text{net}_m)$.
- Symmetrically, if $B_{t,m} > F_{t,m} \ge 0$ and $r_m < \frac{1}{2}$, then $|g_m| < B_{t,m}$, $F_{t,m} - \text{net}_m = B_{t,m} - g_m > 0$, so $f_m = F_{t,m}$ **bit for bit**, and $b_m = \text{fl}(F_{t,m} - \text{net}_m)$.
- Therefore $G(t) = \text{cycle\_one\_way\_gap\_relative}(t) < 0.5$ is a sufficient condition guaranteeing that **no step up to $t$ clamped**. If `cycle_one_way_gap_relative >= 0.5`, the no-clamp premise fails: `CRITERIA.md` evaluates `d <= tol` first so a **fail always dominates**, and otherwise marks `forward`/`reverse` **inconclusive** (never `pass`; `owed = False` in Arm 4), or **refused** if `cycle_one_way_gap_relative` is missing or non-finite.

**Smaller-record and larger-record counts ($K_{\text{small}}, K_{\text{large}}$) and rate errors on arms 3 and 5.**
On a held-drive segment $k$, start, stage 0, stage 1, and end all solve the identical deterministic equation, so `root.j` is identical at all four evaluations. Define a segment to be at a **stall tie** when $|j^+_* - j^-_*| \le 4096 u (j^+_* + j^-_*)$ (guaranteeing that on every non-tie segment, $F_t$ and $B_t$ cannot invert order under rounding).
1. **Smaller record (against net, non-tie):** receives its own trapezoid $B_{t,m}$ (or $F_{t,m}$) bit for bit — **zero** ARS stage combination, **zero** `cycle_count` import, **zero** second booking path.
   - Operation count per step: `0.5 * dt` ($1$, exact for dyadic $h$) + `start + end` ($1$) + product ($1$) + accumulator store `B_m + B_{t,m}` ($1$) $= \mathbf{4}$ pure arithmetic, or **$K_{\text{small}} = 6$** including the generic `+2` export allowance (used in `CRITERIA.md`).
   - Rate error:
     $$E_{n^+,\text{small}} = \frac{N_r}{n_f}\Big(\lambda r j^+_* (1 + 2\lambda r \bar{e}_j) e_j + c_+ u j^+_*\Big), \qquad E_{n^-,\text{small}} = \frac{N_r}{n_f}\Big((1-\lambda) r j^-_* (1 + 2(1-\lambda) r \bar{e}_j) e_j + c_- u j^-_*\Big).$$
2. **Larger record (along net, and BOTH sides at a stall tie):** receives $f_m = \text{fl}(B_{t,m} + \text{net}_m)$ (forward larger) or $b_m = \text{fl}(F_{t,m} - \text{net}_m)$ (reverse larger).
   - **Rate error:** at the shared `root.j`, $J^-_{\text{exact}}(j) + J_{\text{exact}}(j) \equiv J^+_{\text{exact}}(j)$ identically, so the root-error propagation stays $\lambda r j^+_*(1 + 2\lambda r \bar{e}_j) e_j$ (no extra $e_j$ term), while the evaluation error adds `t.j`'s $c_{\text{net}}$ term ($\beta_{\text{net}}$) to the smaller trapezoid's evaluation error:
     $$E_{n^+,\text{large}} = \frac{N_r}{n_f}\Big(\lambda r j^+_* (1 + 2\lambda r \bar{e}_j) e_j + \big(c_{\text{net}} j^+_* + c_- j^-_*\big) u\Big),$$
     $$E_{n^-,\text{large}} = \frac{N_r}{n_f}\Big((1-\lambda) r j^-_* (1 + 2(1-\lambda) r \bar{e}_j) e_j + \big(c_{\text{net}} j^-_* + c_+ j^+_*\big) u\Big).$$
   - **Operation count per step:** smaller trapezoid ($2$ dyadic, $3$ general non-dyadic `0.5 * dt`) + ARS stage-weight combination of `cycle_count` ($10$: four weight/product roundings scaled by $|\delta| + |1 - \delta| < 2.5$) + two `cycle_count` accumulator adds ($2$) + `net = C_{m+1} - C_m` subtraction ($1$) + `smaller ± net` add ($1$) + record accumulator store ($1$) $= \mathbf{17}$ (dyadic, no export) or **$K_{\text{large}} = 20$** (general `0.5 * dt` $+1$ and generic export allowance $+2$; used in `CRITERIA.md`).
3. **Reversal term $2(S_r + 1) u C_{\max}(t)$.** When net flow does not reverse sign on $[0, t]$, the larger record's own scale satisfies $s_y(t) \ge C_{\max}(t) = \max_{0 \le \tau \le t} |C^*(\tau)|$, so the two `cycle_count` accumulator adds are bounded by $2 u s_y(t)$ inside $K_{\text{large}}$. If net flow reverses sign (as in `W4a`, or any multi-segment held world whose net flips), the newly-larger record may temporarily have $s_y(t) < C_{\max}(t)$ while `cycle_count` still rounds at scale $C_{\max}(t)$. Over the $S_r$ steps up to $t$ on which record $y$ is the larger side after a net reversal (with $S_r = 0$ whenever net flow keeps one sign), those two adds contribute at most
   $$2 (S_r + 1) u C_{\max}(t).$$

**Judged `cycle_one_way_gap_relative` rounding bound (arms 3 and 5, including multi-segment `T5c`).**
At step $m$ in segment $k$, exact $g^*_m = h J^*_k - (h J^+_{*,k} - h J^-_{*,k}) = 0$, and at the shared `root.j` the root error $e_j$ cancels identically in $J_{\text{exact}}(j) - (J^+_{\text{exact}}(j) - J^-_{\text{exact}}(j)) \equiv 0$. Counting every rounding inside $\hat{g}_m = \text{fl}\big(\widehat{\text{net}}_m - \text{fl}(\widehat{F}_{t,m} - \widehat{B}_{t,m})\big)$:
- Flux evaluations at $j$: $h u \big(c_+ J^+_{*,k} + c_- J^-_{*,k} + c_{\text{net}} \max(J^+_{*,k}, J^-_{*,k})\big)$.
- Trapezoid + subtraction $\widehat{F}_t - \widehat{B}_t$: $4 u h (J^+_{*,k} + J^-_{*,k})$.
- ARS stage-weight combination ($10$) + `C_{m+1} - C_m` ($1$) + final subtraction/division/export buffer ($3$): $14 u h (J^+_{*,k} + J^-_{*,k})$, giving constant $4 + 14 = 18$.
- Two `cycle_count` accumulator adds at $|C_{\text{mid}}| \le C_{\max,k}(t) + h|J^*_k|$ and $|C_{m+1}| \le C_{\max,k}(t)$: at most $2 u \big(C_{\max,k}(t) + h |J^*_k|\big)$, where $C_{\max,k}(t) = \max\big(|C^*(t_k)|,\; |C^*(\min(t, t_{k+1}))|\big)$ is the exact maximum of $|C^*|$ over segment $k \cap [0, t]$.

Dividing by the step denominator $h (J^+_{*,k} + J^-_{*,k})$ and taking the running maximum over active segments $k$ overlapping $[0, t)$ gives:
$$r_{\text{bound},k}(t) = u \left[\frac{c_+ J^+_{*,k} + c_- J^-_{*,k} + c_{\text{net}} \max(J^+_{*,k}, J^-_{*,k})}{J^+_{*,k} + J^-_{*,k}} + 18 + \frac{2 \big(C_{\max,k}(t) + h |J^*_k|\big)}{h \big(J^+_{*,k} + J^-_{*,k}\big)}\right],$$
$$e_{\text{gap}}(t) = \max_{k : t_k < t,\; J^+_{*,k} + J^-_{*,k} > 0} r_{\text{bound},k}(t) \qquad (e_{\text{gap}}(0) = 0,\text{ class E}).$$
On multi-segment `T5c`, when a lower-flux high-torque segment follows higher-flux segments, $C_{\max,k}(t) / (h (J^+_{*,k} + J^-_{*,k}))$ explicitly captures the magnification of `cycle_count` rounding into the step gap.

**Arm 4 order of `cycle_one_way_gap_relative` ($p = 2$).** On smooth time-varying Arm 4 trajectories, both ARS(2,2,2)'s $\text{net}_m$ and the trapezoid $F_{t,m} - B_{t,m}$ are second-order integrators with $O(h^3)$ local truncation error, so $g_m = O(h^3)$, while $F_{t,m} + B_{t,m} = h(J^+ + J^-) + O(h^2) = O(h)$. Hence $r_m = |g_m| / (F_{t,m} + B_{t,m}) = O(h^2)$, and its running maximum `cycle_one_way_gap_relative` converges to `0` at exact order $p = 2$ (class S, scale $s_{\text{gap}} = 1$).

**Normal binary64 / XLA:CPU FTZ domain boundary (`one_way_split.py:30-36`, commit `63cf5d27f`).** Exact closure, smaller-record bit-preservation, and host-NumPy vs compiled-XLA:CPU bit-identity hold on finite zero and **normal binary64** values ($|x| = 0$ or $|x| \ge 2^{-1022} \approx 2.225 \times 10^{-308}$, without overflow). Compiled XLA:CPU flushes binary64 subnormal inputs and intermediates to zero (FTZ/DAZ), whereas host NumPy preserves them. Every registered world of `rotary-load-v3` keeps all non-zero fluxes, step amounts, net increments, and running records $\ge 10^{-20} \gg 2^{-1022}$ (and $\ll 10^{100}$), strictly inside the normal binary64 domain.

---

### 9.3 Path (c): `population_work` & `kinetic_heat` using `t.j = sign_exact_flux`, work-subtraction cancellation, and per-Hz `drag_heat`

**Code path audited (`cb1a5c4d4`):** `src/cells/kinds/transporter.py:2673-2686, 2741-2761, 2778-2817`.

1. **`population_work`** (`transporter.py:2753`): `work = 1e-3 * R * p.temperature * t.j[pop] * t.w[pop]`.
   - **Root-error propagation (fixes v1's opposition-sign bug):** at $j = \text{root.j}$, write $j_{\text{net}}(j) = j^* + \delta_{\text{net}}$ and $w(j) = w^* + r \Delta j$. Then
     $$j_{\text{net}}(j)\,w(j) - j^* w^* = \delta_{\text{net}} w^* + r j^* \Delta j + r \delta_{\text{net}} \Delta j.$$
     Because $\delta_{\text{net}}$ and $\Delta j$ have **opposite signs** (§9.1), opposing $w^*$ and $r j^*$ **add** rather than cancel (v1's $|w_0 + 2 r j^*| = |w^* + r j^*|$ assumed `root.j * w` and vanished when $w^* = -r j^*$). By $|\Delta j| + |\delta_{\text{net}}| \le e_j$ (§9.1),
     $$|j_{\text{net}}(j)\,w(j) - j^* w^*| \le \big(|w^*| + r |j^*| + r \bar{e}_j\big) e_j.$$
   - **`t.j = sign_exact_flux` evaluation error:** $|\widehat{J}_{\text{se}}(j) - J_{\text{exact}}(j)| \cdot RT |w^*| \le N_r k_B T \times 10^{-9} \cdot c_{\text{net}} |w^*| \max(j^+_*, j^-_*) u$.
   - **`t.w = fl(w0 + fl(r * root.j))` cancellation error:** `w0` carries chain $6$, `r * j` carries chain $12$, and `w0 + r * j` adds $1$, so $|\widehat{w}(j) - w_{\text{exact}}(j)| \le 7 u |w_0| + 13 u r |j^*| \le 13 u (|w_0| + r |j^*|)$. When $w_0$ and $r j^*$ oppose (`T`, `P`, `T5c`, `W4a`), $|w^*| \ll |w_0| + r |j^*|$, so this error does not scale with $|W_p^*|$; it enters $E_{W_p}$ explicitly as $13 u N_r k_B T |j^*| (|w_0| + r |j^*|) \times 10^{-9}$.
   - Product roundings (`1e-3 * R * T * t.j * t.w`, $\le 8 u$) scale with $|W_p^*|$ and remain inside $K = 32$.

2. **`kinetic_heat`** (`transporter.py:2778-2779, 2804`):
   ```python
   rt = R * p.temperature
   heat = -1e-3 * rt * entity_sum(e.j * e.x, axis=0, xp=xp)
   ...
   heat = heat - 1e-3 * rt * t.j * t.w
   ```
   The engine does **not** factor `x + w`; it forms `-1e-3 * rt * (t.j * x)` (magnitude $RT|J||x|$) and `1e-3 * rt * t.j * t.w` (magnitude $RT|J||w|$) separately and subtracts them. Near heavy drag or stall (`L3`, `S`, `P`, `T5c`, `W4a`), $x$ and $w$ oppose so $|X| = |x + w| \ll |x| + |w|$:
   - **Root-error propagation:** identically to `population_work`, $|j_{\text{net}}(j)\,X(j) - j^* X^*| \le (|X^*| + r |j^*| + r \bar{e}_j) e_j$.
   - **`t.j = sign_exact_flux` evaluation error:** because the identical stored value `t.j` multiplies both `x` and `t.w`, its error factors as $(\widehat{J}_{\text{se}} - J_{\text{exact}})(x + w)$, contributing $N_r k_B T \times 10^{-9} \cdot c_{\text{net}} |X^*| \max(j^+_*, j^-_*) u$.
   - **Work-subtraction cancellation scaling $RT |J| (|x| + |w|)$:**
     - `1e-3 * rt * (t.j * x)`: `1e-3` ($1$) + `R` ($3$) + `* T` ($1$) + `1e-3 * rt` ($1$) + `t.j * x` ($1$) + product ($1$) $= 8 u$ relative to $RT |J| |x|$.
     - `1e-3 * rt * t.j * t.w`: identically $8 u$ relative to $RT |J| |w|$.
     - Final subtraction `heat - (1e-3 * rt * t.j * t.w)`: $1 u |Q_k| \le 1 u RT |J| (|x| + |w|)$.
     - Combined product + subtraction cancellation term: $9 u RT |J^*| (|x| + |w^*|)$.
   - **`x` and `t.w` input-argument evaluation errors:** on held neutral drive ($z = 0$), `x = ln(c_N) - ln(c_P)` has error $\le 3 u x_{\text{parts}}$ where $x_{\text{parts}} = |\ln(c_P/c^\circ)| + |\ln(c_N/c^\circ)|$ (`log` is 1 ulp $\le 2 u$ each, plus $1 u$ subtraction); and `t.w` has error $\le 13 u (|w_0| + r |j^*|)$.

3. **Complete rate-error table $E_y$ for arms 3 and 5** (with $x_{\text{parts}} = |\ln(c_P/c^\circ)| + |\ln(c_N/c^\circ)|$, $E_y = 0$ for a free rotor, and $r \bar{e}_j \le 2^{-20}$ verified in every turned world):

| Readout $y$ | Rate-error bound $E_y$ |
| --- | --- |
| `theta`, `omega` | $\Theta e_j$ |
| `drag_heat` | $N_r \gamma \Theta^2 (2 |j^*| + \bar{e}_j) e_j \times 10^{-9}$ |
| `external_work` | $N_r |\tau_x| \Theta e_j \times 10^{-9}$ |
| `population_work` | $N_r k_B T \times 10^{-9}\Big[(|w^*| + r |j^*| + r \bar{e}_j) e_j + c_{\text{net}} |w^*| \max(j^+_*, j^-_*) u + 13 |j^*| (|w_0| + r |j^*|) u\Big]$ |
| `kinetic_heat` | $N_r k_B T \times 10^{-9}\Big[(|X^*| + r |j^*| + r \bar{e}_j) e_j + c_{\text{net}} |X^*| \max(j^+_*, j^-_*) u + |j^*|\big(9(|x| + |w^*|) + 3 x_{\text{parts}} + 13(|w_0| + r |j^*|)\big) u\Big]$ |
| `forward` (smaller, non-tie) | $(N_r / n_f)\big(\lambda r j^+_* (1 + 2\lambda r \bar{e}_j) e_j + c_+ j^+_* u\big)$ |
| `forward` (larger, or stall tie) | $(N_r / n_f)\big(\lambda r j^+_* (1 + 2\lambda r \bar{e}_j) e_j + (c_{\text{net}} j^+_* + c_- j^-_*) u\big)$ |
| `reverse` (smaller, non-tie) | $(N_r / n_f)\big((1-\lambda) r j^-_* (1 + 2(1-\lambda) r \bar{e}_j) e_j + c_- j^-_* u\big)$ |
| `reverse` (larger, or stall tie) | $(N_r / n_f)\big((1-\lambda) r j^-_* (1 + 2(1-\lambda) r \bar{e}_j) e_j + (c_{\text{net}} j^-_* + c_+ j^+_*) u\big)$ |

4. **Per-Hz `drag_heat` held-drive factorization check (`transporter.py:2758`).**
   `drag = ((((1e-9 * count) * gamma) * omega) * omega)`: `1e-9` ($1$) + `* count` ($1$) + `gamma` per Hz ($2$) + product ($1$) + `omega` ($3$, for both turned $\Theta j$ and free $\tau_x/\gamma$) + product ($1$) + `omega` ($3$) + product ($1$) $= \mathbf{13\,u}$ relative error in the stage rate $d$.
   - On arms 3 and 5 (held drive, piecewise-constant torque on grid-aligned segments), both explicit stages of a step evaluate identical inputs, so $d_0 = d_1 = d^*(1 + \epsilon_d)$ bit for bit. Therefore $\delta d_0 + (1 - \delta) d_1 = (\delta + 1 - \delta) d^*(1 + \epsilon_d) = d^*(1 + \epsilon_d)$: the systematic rate error $\epsilon_d$ is multiplied by $|\delta + 1 - \delta| = 1$, **not** by $|\delta| + |1 - \delta| = 1 + \sqrt{2}$.
   - Only the stage-weight multiplications ($3 (1 + \sqrt{2}) < 8$), the two accumulator adds in `_combine` ($2$), and the generic export allowance ($2$) add per step: $13 + 8 + 2 + 2 = \mathbf{25 \le 32} = K_{\text{acc}}$. (Without held-drive factorization, an un-factored worst-case count would reach $14(1 + \sqrt{2}) + 10.7 \approx 44.5 > 32$, which on Arm 4 is easily covered by $K_4 \ge 2909$.)

---

### 9.4 Path (d): Arm 6 C6.2 sequential running sums (`lane.heat + heat`, `lane.work + work`)

**Code path audited (`cb1a5c4d4`):** `src/cells/models/assembly_lineages_v2/kernel.py:270-306, 377-382, 511-544`, `src/cells/models/assembly_lineages_v2/model.py:80-96, 140-158`, `src/cells/models/assembly_lineages_v2/mass_action.py:116-141`.

In each lane, $N = n^+ + n^-$ events fire sequentially with signs $s_k \in \{+1, -1\}$ ($k = 1, \dots, N$, $\sum_{k=1}^N s_k = n^+ - n^- = \nu$). Let $q = A - w$ be the exact per-step increment (in decimal from the declared doubles) and $\widehat{q}_k = s_k q + \eta_k$ be the binary64 summand added at event $k$. Lines 536 and 538 of `kernel.py` (`heat=lane.heat + heat`, `work=lane.work + work`) perform a sequential float64 running sum:
$$S_0 = 0, \qquad S_k = \text{fl}(S_{k-1} + \widehat{q}_k) = S_{k-1} + \widehat{q}_k + \rho_k, \qquad |\rho_k| \le u |S_{k-1} + \widehat{q}_k|,$$
unrolling to
$$S_N - q \nu = \sum_{k=1}^N \eta_k + \sum_{k=1}^N \rho_k.$$

**Crucial distinction between actual error and worst-case bound.**
- **Actual error does NOT necessarily grow quadratically:**
  - *Dyadic exact-sum case* (such as `rotary-load-v1`'s `G6a`/`G6c`, where $A - w = \pm 2$): every partial sum $S_k = \pm 2 M_k$ is an exact binary64 integer, so $\rho_k \equiv 0$ at every event and the sequential addition error is identically zero. (`rotary-load-v1` passed its linear C6.2 bound only because of this dyadic cancellation.)
  - *Exact stall case* ($A - w = 0$, `G6b`): $q = 0$, so there is no $O(N^2 u |q|)$ growth; only the per-event contribution error $\sum \eta_k$ contributes at first order.
  - *Non-dyadic biased case* ($q = A - w$ non-dyadic, e.g., `rotary-load-v3`'s $A = 4.1, w = 1.8 \implies q = 2.3$): random-sign rounding errors grow typically at RMS rate $O(N^{3/2} u |q|)$, while binade-coherent non-dyadic additions can exceed linear bounds.
- **Worst-case absolute error bound grows as $O(N^2 u |q|)$:** let $M_k = \sum_{j=1}^k s_j$ be the partial net count after event $k$. Up to $O(u^2)$ terms, $|\rho_k| \le u |q| |M_k|$. Across **all** orderings of $n^+$ forward and $n^-$ reverse events, $\sum_{k=1}^N |M_k|$ is maximized by placing all $\max(n^+, n^-)$ steps of the majority sign first and all $\min(n^+, n^-)$ opposing steps last:
  $$\sum_{k=1}^N |M_k| \le \frac{1}{2} N(N + 1) - \min(n^+, n^-)\big(\min(n^+, n^-) + 1\big) \le \frac{1}{2} N(N + 1).$$
  Thus $\left|\sum_{k=1}^N \rho_k\right| \le \frac{1}{2} N(N + 1) u |A - w|$ covers every possible forward/backward event sequence and cancellation order.

**Per-event contribution error $|\eta_k|$ (`work` and `heat`).**
1. **Held activities** (driver construction + `model.py:88-89`): each held species $s \in \{D_{\text{hi}}, D_{\text{lo}}, L_{\text{lo}}, L_{\text{hi}}\}$ is built as `held_mM = C0_MM * exp(mu_s)` and parsed as `log(held_mM / C0_MM)`:
   - `sigma * A` (or `(1 - sigma) * A`, `lam * w`, `(1 - lam) * w`): $\le 2 u |\mu_s|$.
   - `exp` ($\le 4 u$ relative) + `* C0_MM` ($1 u$) + `/ C0_MM` ($1 u$) become $6 u$ additive inside `log`; `log` itself adds $\le 2 u |\mu_s|$ (1 ulp).
   - Summing the four held species ($\sum |\mu_s| = |A| + |w|$): $\le 4 u (|A| + |w|) + 24 u$.
2. **`work` (`layout.step_work`, `model.py:150-152`):** `_fold` performs 3 additions across the four held potentials, adding $\le 3 u (|A| + |w|)$, so
   $$|\eta_{k,\text{work}}| \le u \big(7(|A| + |w|) + 24\big).$$
3. **`heat` (`kernel.py:515-521`, `mass_action.py:116-140`):** `heat = jnp.log(lane.rates[channel]) - jnp.log(back)`.
   - Inside `mass_action.log_direction`, each direction folds `-log_extent`, `mu_1`, `mu_2` left-to-right and then adds `+log_extent` back (`activity + extent`). Although `-log_extent` and `+log_extent` are bitwise identical (`log_extent(world, "pool") = ln X_pool`) and cancel in exact arithmetic, the intermediate fold additions carry rounding at scale $|\ln X_{\text{pool}}|$, contributing at most $2 u |\ln X_{\text{pool}}| + 3 u (|\mu_1| + |\mu_2|)$ per direction ($4 u |\ln X_{\text{pool}}| + 3 u (|A| + |w|)$ across both directions).
   - `rates = kf * exp(parts)` (`kernel.py:381`): `exp` ($4 u$) + `* kf` ($1 u$) $= 5 u$ relative per direction $\to 10 u$ additive after `jnp.log`.
   - `jnp.log(rate_fwd)` and `jnp.log(rate_rev)`: 1 ulp $\le 2 u$ relative to $|\ln k_0| + |\mu_1| + |\mu_2|$ each $\to 4 u |\ln k_0| + 2 u (|A| + |w|)$ across both directions.
   - Final subtraction `log(rate_fwd) - log(rate_rev)`: $1 u |A - w| \le 1 u (|A| + |w|)$.
   - Summing all contributions:
     $$|\eta_{k,\text{heat}}| \le u \Big(10(|A| + |w|) + 4 |\ln X_{\text{pool}}| + 4 |\ln k_0| + 34\Big),$$
     which strictly dominates $|\eta_{k,\text{work}}|$.

**Complete C6.2 lane bound** (with $N = n^+ + n^-$, $N + 1$ so $e_b > 0$ even at $N = 0$):
$$e_b(n^+, n^-) = \frac{1}{2} N(N + 1) u |A - w| + (N + 1) u \Big(10(|A| + |w|) + 4 |\ln X_{\text{pool}}| + 4 |\ln k_0| + 34\Big),$$
where $A - w$ is exact in decimal from the declared doubles and $X_{\text{pool}} = N_A V_{\text{pool}} c^\circ_{\text{reg}} = 602.214076$. This covers both dyadic and non-dyadic regimes, exact stall cancellation ($A - w = 0$), `log_extent` and `ln k_0` cancellation in `heat`, and arbitrary forward/backward event orderings.

---

### 9.5 Path (e): Arm 4 `V_PN` rounding scaling with $\max(|V_0|, s_{V_{PN}}(t))$ and $K_4$

**Code path audited (`cb1a5c4d4`):** `src/cells/models/surface_pump.py:267-270` (`node_charge`), `src/cells/models/surface_pump_v3.py:3871-3897` (`node_charge` L3878, `solve_operator` L3879, `CHARGE_ATOL_C + CHARGE_RTOL * scale` L3884), `src/cells/numerics/surface_field.py:47-48, 506-512`.

At every stage and observed row of Arm 4:
1. `node_charge` forms $Q(t) = \text{fl}(Q_0 + q(t))$, where $Q_0 = \pm C V_0$ is the declared charge anchor and $q(t) = \mp z F m(t)$ is the accumulated charge increment.
2. The linear capacitive field solve solves $C \phi = Q(t)$ (verified against `CHARGE_ATOL_C + CHARGE_RTOL * |Q(t)|`, `CHARGE_ATOL_C = 3e-25 C`, `CHARGE_RTOL = 2e-12`).
3. Export forms $V_{PN}(t) = (\phi_P - \phi_N) \times 10^3\text{ mV}$.

In `rotary-load-v1`, `V_PN`'s scale was its total variation $s_{V_{PN}}(t) = \int_0^t |dV_{PN}|$ alone. At early outputs (e.g., $t = 1/32\text{ s}$) or near small excursions from $V_0 \ne 0$, $s_{V_{PN}}(t) \ll |V_0|$, even though $Q(t) = Q_0 + q(t)$, the field solve, and the mV export all round relative to $\max_{0 \le \tau \le t} |V_{PN}(\tau)| \le |V_0| + s_{V_{PN}}(t) \le 2 \max(|V_0|, s_{V_{PN}}(t))$. Therefore:
- **`V_PN` scale:** $\tilde{s}_{V_{PN}}(t) = \max\big(|V_0|,\; s_{V_{PN}}(t)\big)$ (reducing seamlessly to $|V_0|$ at $t = 0$).
- **Pool amount scales (`n_P`, `n_N`):** $\tilde{s}_{n_X}(t) = \max\big(\max_{0 \le \tau \le t} |n_X(\tau)|,\; s_m(t)\big)$, covering both stored magnitude and non-monotone total variation $s_m(t)$ during reversal.
- **Arm 4 `cycle_one_way_gap_relative` scale:** dimensionless $s_{\text{gap}}(t) = 1$ (always positive, matching the $[0, 1]$ range of the gap).
- **Arm 4 accumulation count:** $K_4 = 64 + c_+ + c_- + c_{\text{net}}$ (adding $c_{\text{net}}$ for `t.j = sign_exact_flux` and one-way closure; $K_4 = 2909$ at filed constants, $K_4 = 3136$ at ceilings). The 64 base roundings per step match v1: two stages (30) + ARS combination (10) + implicit field solve/update (12) + store (1) + export (2) + second booking path (5) + identity formation (4).

---

### 9.6 Post-D460 X2 turned-rotor solve-share floor (`energy_check.py`, `runner.py`)

**Code path audited (`cb1a5c4d4`, post-D460 `5f8ed90a9` / `8fca87db8`):**
- `src/cells/laws/mechanics/overdamped_rotor.py:132-133, 255-256`:
  - `EVALUATION_BOUND = max(FORWARD_BOUND, REVERSE_BOUND) = 966.0` (L132)
  - `LOAD_BOUND = ARGUMENT_BOUND = 60.0` (L133)
  - `SOLVE_SAFETY = 8.0` (L255)
  - `SOLVE_SHARE = SOLVE_SAFETY * (2.0 * EVALUATION_BOUND + 10.0 + 2.0 * LOAD_BOUND) * UNIT_ROUNDOFF = 16496 * 2^-53 ≈ 1.8314239014216582e-12` (L256)
- `src/cells/kinds/transporter.py:3072-3087` (`ledger_bounds`):
  - `rotor_energy` bound (L3083-3085): `rounding * row.rotor_energy_scale_pJ + (1e-3 * rt * rotor.LOAD_BOUND * rotor.SOLVE_SHARE * turnover)`
- `src/cells/execution/energy_check.py:33-40, 93, 587-644, 646-700, 785-802` and `src/cells/execution/runner.py:663-690`:
  - `ROTOR_FLOOR_FIELD = "rotor_energy_scale_pJ"` (L93).
  - `rotor_solve_floor(history, layout)` (L587-615) and `rotor_solve_floor_at(state, layout)` (L618-643) inspect state fields and `layout.rotor_turned` statically, returning `None` for every non-rotor and free-rotor world (preserving exact D148 bitwise identity and zero device-program change).
  - On turned-rotor worlds, `runner._energy_segment` passes `extra_floor=energy.rotor_solve_floor(history, checkpoint.layout)` (L682) into `energy.check_segment` (L646-700), which adds `extra_arr` to `allowance = rounding + extra_arr + KAPPA * sum_abs` (L685-689) and refuses any non-finite or negative `extra_arr` (L695-696); `energy.end_pair` (L785-802, called at `runner.py:688`) adds `rotor_solve_floor_at(checkpoint.state, checkpoint.layout)` identically.
  - Because `t.solved` (`root.j`) and `t.j` (`sign_exact_flux`) differ by at most the root-solve residual $f(j) = O(\text{SOLVE\_SHARE} \cdot (J^+ + J^-))$, the resulting constant-rate energy mismatch $RT\,w\,(J_{\text{solved}} - J_{\text{net}})$ in whole-world X2 is bounded verbatim by `1e-3 * R * T * LOAD_BOUND * SOLVE_SHARE * turnover`, while constant-rate misbookings remain caught by X2's order condition (`median step ratio` outside `[3.5, 4.6]`) and larger step jumps are caught at step 1 by `|C| > allowance`.

---

## 10. Step-error model, for sizing Arm 4 plants only

For sizing Arm 4 plants before any engine run, the expected honest truncation tolerance uses the explicit pair of ARS(2,2,2) (Ascher, Ruuth & Spiteri 1997), $\gamma_a = 1 - 1/\sqrt{2}$, $\delta = 1 - 1/(2\gamma_a)$:
$$Y_2 = y + \gamma_a h g(y), \qquad y^+ = y + h \big[\delta g(y) + (1 - \delta) g(Y_2)\big],$$
applied to $dm/dt = g(m)$ and every readout rate at the three registered steps in decimal, with $\tau_{\text{expected}} = 3\,\text{est} + e_{\text{round}}$ (at ceilings). No honest tolerance reads this model.

## 11. The planted laws and series (P1–P22)

**Engine plants** (in-process patches on a clean snapshot, reviewed by a non-builder before the judge tag):

| Plant | Planted law |
| --- | --- |
| P1 | $W_p$ booked as $0$; `rotor_energy` residual $R_1(t) = -D^*(t)$ (its place has $\tau_x = 0$). |
| P2 | Loaded affinity $x - w$ in rates and $Q_k$: $J^+ = \kappa (c_P/c^\circ) e^{\zeta z \psi} e^{+\lambda w}$, $J^- = J^+ e^{x - w}$, $Q_k = -RT J (x - w)$; $W_p, W_x, D$ by §4 at planted rates. At $\gamma = 0$, $j_p = b^+ e^{\lambda w_0} - b^- e^{-(1-\lambda) w_0}$, shared energy ledger residual $R_2(t) = 2 W_{x,p}(t)$. |
| P3 | Slip mode $J_s = (\kappa / 20)(c_P/c^\circ)(1 - e^x)$ (zero steps, no load) with $\dot{\theta} = \Theta(j + j_s)$, $j_s = J_s n_f / N_r$; `rotor_turns` residual $R_3(t) = \Theta j_s t$. |
| P4 | No load in reverse rate: $J^- = J^+ e^x$. On held neutral drive, $j = (b^+ - b^-) e^{-\lambda(w_0 + r j)}$; all readouts by §4 at planted root with $X = x + w$. |
| P5 | Drag heat booked from mean speed since $t = 0$: $D_p(t) = N_r \gamma \theta(t)^2 / t \times 10^{-9}$ ($t > 0$); `rotor_energy` residual $R_5(t) = D^*(t) - D_p(t)$. |
| P6 | Drag declared `per: "Hz"` read as `per: "rad_per_s"`: $\gamma_p = \text{value}$ (free rotor readouts divided by $2\pi$; turned rotor solved at $r_p = 2\pi r$). |
| P7 | Ion rows move by $J^+$ instead of $J$: $dm/dt = J^+$ while unlocked; $\theta$, books, and one-way records follow the root at $m$; $n_P, n_N, V_{PN}$ follow $m$ by §6. Material residual $R_{7m}(t) = \int J^-\,dt$ (fmol, `local`); energy residual $R_{7e}(t) = \int RT x J^-\,dt$ (pJ). |
| P8 | Angle advances per fmol of cycles: $\dot{\theta} = \Theta J$, so $\theta_p = \theta^* N_r / n_f$; `rotor_turns` residual $R_8(t) = \theta^*(t)(N_r / n_f - 1)$. |
| P9 | Drag torque lagged one step: $j_n = j^+(w_0 + r j_{n-1}) - j^-(w_0 + r j_{n-1})$, $j_0 = 0$ (no root); $\theta_p(t_n) = \Theta h \sum_{i \le n} j_i$, $\omega_p(t_n) = \Theta j_n$; `rotor_energy` residual $R_9(t_n) = N_r \gamma \Theta^2 h \sum_{i \le n} j_i (j_{i-1} - j_i) \times 10^{-9}$. |
| **P22** | Scales the one-way forward flux $J^+$ alone by $1 + 2^{-20}$ (leaving $J^-$ and the booked net flux $J$ unchanged) on forward-dominant `SR-h` at $h = 1/256$. Under the `"larger, clamped"` one-way closure rule, because $F_t > B_t$ and $r < 0.5$, the closed amounts compute $b = B_t$ and $f = B_t + \text{net}$ without reading $F_t$, so BOTH `forward` and `reverse` remain **honest (pass C3.1)**, while `cycle_one_way_gap_relative` jumps to $r_p = \frac{2^{-20} J^+_*}{(1 + 2^{-20}) J^+_* + J^-_*} \approx 2^{-20} \approx 9.54 \times 10^{-7}$ (**fails C3.1**). Directly probes the D453 larger-kernel blind spot (implementation detail in `LAWS.md §9.2`). |

**Record and mapping plants** (formed by the judge from honest runs, except P14 computed by references):

| Plant | Planted series |
| --- | --- |
| P10 | Rows read one output late: $y_p(t_k) = y(t_{k+1})$ ($k < K_{\text{last}}$). |
| P11 | $n_{P,p}(t) = n_P(0)$ at every row (source pool never debited). |
| P12 | $\theta_p = \Theta (n_f / N_r) n^+$ (angle from forward record alone). |
| P13 | $D_p = \frac{1}{2} D$ (drag heat halved). |
| P14 | Arm 4 readouts by explicit Euler $y^+ = y + h g(y)$ at the three registered steps, in decimal. |
| P15 | Inside the lock ($t_{\text{lock}} < t \le t_{\text{unlock}}$), $\theta_p = \theta(t_{\text{lock}}) + 2^{-20} \Theta (t - t_{\text{lock}})$ (creep). |
| P16 | Restart rows read against uninterrupted run's next output. |
| P17 | Inside each zero-torque residence of `T5f`, $\theta_p = \theta + h \tau_{\text{high}} / \gamma$ after the residence's first output. |
| P18 | Arm 6 holds from forward events alone: $D_{\text{hi}} = L_{\text{lo}} = n^+$, $D_{\text{lo}} = L_{\text{hi}} = -n^+$. |
| P19 | Arm 6 final state as $(\text{start} + n^+) \bmod 3$. |
| P20 | Arm 6 load pair work omitted: `reservoir_work` $= \text{heat} = A \nu$. |
| P21 | Each Arm 6 world's lanes scored against the next world's reference (`G6a`$\to$`G6b`, `G6b`$\to$`G6c`, `G6c`$\to$`G6a`). |
