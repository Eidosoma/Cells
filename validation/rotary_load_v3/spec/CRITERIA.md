# Criteria, domains, tolerances, plants P1–P22, and verdicts (`rotary-load-v3`)

**Fixed before any reference output or engine run exists (D308, D453, D459, D460).** Every tolerance is a derived formula (derived against post-D460 engine arithmetic in `LAWS.md §9`, and stated self-contained and code-free below). No number is fitted to a run or read from a reference output. Every criterion and sub-rule has either a named plant (P1–P22) or a judge self-test (T1–T21).

- **Three kinds of tolerance, never mixed (D370):** rounding bounds from operation counts (class **R** and Arm 4 own-row identities), truncation tolerances from step-halving (class **S**), and statistical bands (class **Z**). Exact properties are class **E** (zero of either sign, or bit-for-bit identical); completion is class **D**; stop messages on plant stop paths are class **M**.
- **Nothing hides a fail.** Every entry that can be formed is judged, and `FAIL` always dominates `INCONC` and `REFUSED` (including the D453 `< 0.5` clamp premise).
- **Nothing passes empty.** Any run, arm, or request line with no judged entry formed is `INCONC`, never `PASS`.

## 0. Supported domains (exact post-D460 boundaries)

All arithmetic bounds in this specification hold inside the following explicitly stated domains (derivation details in `LAWS.md §9`):
1. **Argument part-sum domain (`ARGUMENT_BOUND = 60.0`):** in every turned-rotor stage, both `plus_parts <= 60.0` and `minus_parts <= 60.0` (which implies $|x|, |w|, |X| \le 60.0$). Stages outside this domain are refused by name (`"the argument bound"`, kind `domain`).
2. **Normal binary64 / XLA:CPU FTZ domain:** all non-zero fluxes, step amounts $F_t, B_t$, net increments, gaps, and running records lie in the normal binary64 range ($|x| = 0$ or $|x| \ge 2^{-1022} \approx 2.225 \times 10^{-308}$, without overflow). Compiled XLA:CPU flushes binary64 subnormals to zero (FTZ/DAZ) whereas host NumPy preserves them; every registered world of `worlds.json` keeps non-zero fluxes $\ge 10^{-20} \gg 2^{-1022}$.
3. **Exponential linearization premise:** $r \bar{e}_j \le 2^{-20}$ in every turned world.
4. **Explicit step admission:** $\Delta t \cdot \text{material\_rate} \le 1.0$ and $\Delta t \cdot \text{membrane\_rate} \le 1.0$ at every stage, and Arm 4 heat rates never fall below half their step-start value at $t_n + \gamma_a h$ (preventing negative ARS(2,2,2) heat increments).
5. **D453 no-clamp premise:** `0 <= cycle_one_way_gap_relative < 0.5` on every turned-rotor row where `forward` or `reverse` is judged.

## 1. Symbols, 70-digit Decimal constant precision, and tolerance formulas (code-free, self-contained)

- **Mandatory 70-digit `Decimal` constant precision (D459 finding 2):** In both `references/` and `judge/`, **ALL derived `Decimal` constants** — including `TWO_PI = Decimal(2) * PI`, `U = Decimal(1) / (2**53)`, `TWO_POW_NEG_52 = Decimal(1) / (2**52)`, `R_GAS`, `F_CONST`, `K_B_T`, and any derived scaling factor — **MUST be computed inside `localcontext(prec=70)` (or higher)**, NEVER at module import time under Python's 28-digit default `Decimal` context. Every reference computation and every C0 verification MUST satisfy the strict 80-digit C0 check (`§4`, `0` discrepancies across all 5 sets at `1e-30` relative tolerance) prior to tagging `references` or `judge`.
- **$u = 2^{-53}$.** **$S = t / h$** in exact rational arithmetic on the registered grid (never read from a table).
- **Engine constants** (`§6 (Engine constants)`): $L_{\text{br}}, c_+, c_-, c_{\text{net}}, a_{\max}$.
  - Ceilings (fixed here, used for all plant margins): $L_{\text{br}} \ge 52$, $0 \le c_+ \le 1024$, $0 \le c_- \le 1024$, $0 \le c_{\text{net}} \le 1024$, with $a_{\max} = 60.0$ keeping $c_+, c_-, c_{\text{net}}$ within their ceilings.
  - Filed values enter through the dated `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` note (`§6 (Engine constants)`, derived in `LAWS.md §9.0`).
- **Root error $e_j$** (with $\bar{e}_j$ evaluated at the ceilings $L_{\text{br}} = 52$, $c_+ = c_- = c_{\text{net}} = 1024$):
  $$e_j = 2^{-L_{\text{br}}} |j_{\text{free}}| f'^* + u \Big(4 |j^*| + (c_+ + 2) j^+_* + (c_- + 2) j^-_* + (c_{\text{net}} + 3) \max(j^+_*, j^-_*)\Big).$$
- **Rate-error bounds $E_{y,k}$ on a held-drive segment $k$ (arms 3 and 5):**
  On each turned-rotor torque segment $k$, every rate-error bound takes the linear form
  $$E_{y,k} = \alpha\, e_{j,k} + \big(\beta_+\, c_+ + \beta_-\, c_- + \beta_{\text{net}}\, c_{\text{net}} + \beta_{\text{const}}\big) u,$$
  with $x_{\text{parts}} = |\ln(c_P / c^\circ)| + |\ln(c_N / c^\circ)|$, stall tie defined by $|j^+_* - j^-_*| \le 4096 u (j^+_* + j^-_*)$, and $E_{y,k} = 0$ for a free rotor:

| Readout $y$ | $\alpha$ | $\beta_+$ | $\beta_-$ | $\beta_{\text{net}}$ | $\beta_{\text{const}}$ |
| --- | --- | --- | --- | --- | --- |
| `theta`, `omega` | $\Theta$ | $0$ | $0$ | $0$ | $0$ |
| `drag_heat` | $N_r \gamma \Theta^2 (2 |j^*| + \bar{e}_j) \times 10^{-9}$ | $0$ | $0$ | $0$ | $0$ |
| `external_work` | $N_r |\tau_x| \Theta \times 10^{-9}$ | $0$ | $0$ | $0$ | $0$ |
| `population_work` | $N_r k_B T (|w^*| + r |j^*| + r \bar{e}_j) \times 10^{-9}$ | $0$ | $0$ | $N_r k_B T |w^*| \max(j^+_*, j^-_*) \times 10^{-9}$ | $13\, N_r k_B T |j^*| (|w_0| + r |j^*|) \times 10^{-9}$ |
| `kinetic_heat` | $N_r k_B T (|X^*| + r |j^*| + r \bar{e}_j) \times 10^{-9}$ | $0$ | $0$ | $N_r k_B T |X^*| \max(j^+_*, j^-_*) \times 10^{-9}$ | $N_r k_B T |j^*| \big(9(|x| + |w^*|) + 3 x_{\text{parts}} + 13(|w_0| + r |j^*|)\big) \times 10^{-9}$ |
| `forward` (smaller, non-tie) | $(N_r / n_f) \lambda r j^+_* (1 + 2\lambda r \bar{e}_j)$ | $(N_r / n_f) j^+_*$ | $0$ | $0$ | $0$ |
| `forward` (larger, or stall tie) | $(N_r / n_f) \lambda r j^+_* (1 + 2\lambda r \bar{e}_j)$ | $0$ | $(N_r / n_f) j^-_*$ | $(N_r / n_f) j^+_*$ | $0$ |
| `reverse` (smaller, non-tie) | $(N_r / n_f) (1 - \lambda) r j^-_* (1 + 2(1 - \lambda) r \bar{e}_j)$ | $0$ | $(N_r / n_f) j^-_*$ | $0$ | $0$ |
| `reverse` (larger, or stall tie) | $(N_r / n_f) (1 - \lambda) r j^-_* (1 + 2(1 - \lambda) r \bar{e}_j)$ | $(N_r / n_f) j^+_*$ | $0$ | $(N_r / n_f) j^-_*$ | $0$ |

- **Accumulation counts:**
  - $K_{\text{acc}} = 32$ for `theta`, `drag_heat`, `external_work`, `population_work`, `kinetic_heat` on arms 3 & 5 (and Arm 1).
  - $K_\omega = 8$ for `omega` at a row.
  - $K_{\text{small}} = 6$ for the smaller one-way record (`forward` or `reverse` against net, non-tie); $K_{\text{large}} = 20$ for the larger one-way record (along net, and both sides at a stall tie $|j^+_* - j^-_*| \le 4096 u (j^+_* + j^-_*)$).
  - $K_4 = 64 + c_+ + c_- + c_{\text{net}}$ for Arm 4 (`3136` at ceilings; filed value formed from `ENGINE-CONSTANTS-<yyyy-mm-dd>.json`).
- **Tolerance of an R entry on arms 3 and 5** (accumulated series $y$ at output $t$, torque segments $k$, overlaps $\Delta t_k = |[t_k, t_{k+1}) \cap [0, t]|$, $E_{y,k}$ formed by the judge from the root quantities using the table above):
  - Non-one-way accumulated series (`theta`, `drag_heat`, `external_work`, `population_work`, `kinetic_heat`):
    $$e_y(t) = \sum_k \Delta t_k E_{y,k} + 32 (S + 1) u s_y(t) + a_y(t).$$
  - One-way records (`forward`, `reverse`), with $K_y = K_{\text{small}} = 6$ if $y$ is strictly the smaller record on every active segment overlapping $[0, t)$, else $K_y = K_{\text{large}} = 20$, and with $S_r$ the count of steps up to $t$ on which $y$ is the larger record **after** a net-flux sign reversal ($S_r = 0$ if net flux never flips sign on $[0, t]$) and $C_{\max}(t) = \max_{0 \le \tau \le t} |C^*(\tau)|$:
    $$e_y(t) = \sum_k \Delta t_k E_{y,k} + K_y (S + 1) u s_y(t) + 2 (S_r + 1) \mathbf{1}_{S_r > 0} u C_{\max}(t) + a_y(t).$$
  - `omega` at a row (segment $k$ in force at $t$, including $t = 0$ and switch times; $E_\omega = 0$ for free rotors):
    $$e_\omega(t) = \Theta e_{j,k} + 8 u |\omega^*| + a_\omega(t).$$
  - `cycle_one_way_gap_relative` at $t > 0$ (reference value `0`, $a_{\text{gap}} = 0$):
    $$e_{\text{gap}}(t) = \max_{k : t_k < t,\; J^+_{*,k} + J^-_{*,k} > 0} u \left[\frac{c_+ J^+_{*,k} + c_- J^-_{*,k} + c_{\text{net}} \max(J^+_{*,k}, J^-_{*,k})}{J^+_{*,k} + J^-_{*,k}} + 18 + \frac{2 \big(C_{\max,k}(t) + h |J^*_k|\big)}{h \big(J^+_{*,k} + J^-_{*,k}\big)}\right],$$
    where $C_{\max,k}(t) = \max\big(|C^*(t_k)|,\; |C^*(\min(t, t_{k+1}))|\big)$.
- **Scales:**
  - Accumulated series on arms 3–5: $s_y(t) = \text{total variation of } y^* \text{ on } [0, t]$.
  - `omega`: $|\omega^*|$ at the row.
  - Arm 4 `V_PN`: $\tilde{s}_{V_{PN}}(t) = \max\big(|V_0|,\; s_{V_{PN}}(t)\big)$ (reducing to $|V_0|$ at $t = 0$).
  - Arm 4 pools (`n_P`, `n_N`): $\tilde{s}_{n_X}(t) = \max\big(\max_{0 \le \tau \le t} |n^*_X(\tau)|,\; s_m(t)\big)$ (reducing to $|n_{X0}|$ at $t = 0$).
  - `cycle_one_way_gap_relative` across **Arms 3, 4, and 5**: $s_{\text{gap}}(0) = 0$ (class E at $t = 0$) and $s_{\text{gap}}(t) = 1$ for all $t > 0$ (class R on Arms 3 & 5; class S on Arm 4), satisfying C0's non-zero scale rule for every non-E entry.

## 2. Steps and retry structure across Arms 1–6

| Arm | Acceptance mode (D430 / D454 A4) | Worlds & steps | Retry |
| --- | --- | --- | --- |
| 1 | Independent acceptance (non-builder reviewer + planted failures) | FR-61 free-rotor algebraic/closed-form rows (constant torque, doubled drag, reversed torque, locked rotor, per-Hz units) | None |
| 2 | Independent acceptance (non-builder reviewer + planted failures) | FR-62 detailed-balance rate-ratio table ($\lambda \in \{0, \frac{1}{2}, 1\}$, neutral & charged ions) | None |
| 3 | Registered comparison (`worlds.json`) | 22 held-drive worlds: `L1/L2/L3/SR-{0,h,1}` (12 worlds) at $h = 1/16, 1/256$ s; `T/Z-{0,h,1}, S, P, R, H` (10 worlds) at $h = 1/16$ s; horizon 1 s, outputs every 1/16 s | None |
| 4 | Registered comparison (`worlds.json`) | 2 finite-pool capacitor worlds (`W4a`, `W4b`) at $h = 1/32, 1/64, 1/128$ s + support restart `W4a h=0.015625 restart` at `2.5 s`; horizon 8 s, outputs every 1/32 s | $h_4 = 1/256$ s (once per world if owed by `§6 (Retry)`) |
| 5 | Registered comparison (`worlds.json`) | 3 two-level torque worlds (`T5f`, `T5r`, `T5c`) at $h = 1/64, 1/256$ s; horizon 4 s, outputs every 1/16 s | None |
| 6 | Registered comparison (`worlds.json`) | 3 exact-event register worlds (`G6a`, `G6b`, `G6c`; non-dyadic $A - w = \pm 2.3$ and stall $0$), 2048 lanes, seeds `62062701..03` | Retry seeds `62062711..13` (once per world if owed by `§6 (Retry)`) |

## 3. Pass, fail, inconclusive, and refused criteria by arm (Arms 1–6)

### 3.0a Arm 1: FR-61 free-rotor algebraic & closed-form rows (independent acceptance, D430 / D454 A4)

- **C1.1 (R):** For each free-rotor row (constant torque $\tau_x$, doubled drag $2\gamma$, reversed torque $-\tau_x$, per-Hz drag $\gamma_{\text{Hz}} = 2\pi\gamma$):
  - $|\omega_{\text{run}} - \tau_x/\gamma| \le 8 u |\tau_x/\gamma|$;
  - $|\theta_{\text{run}}(t) - (\tau_x/\gamma) t| \le 32 (S + 1) u |(\tau_x/\gamma) t|$;
  - $|D_{\text{run}}(t) - N_r (\tau_x^2/\gamma) t \times 10^{-9}| \le 32 (S + 1) u s_D(t)$ and identically for $W_x$, with $|W_x - D| \le 64(S+1) u s_D(t)$.
- **C1.2 (E):** Locked free rotor holds $\omega = 0$, $\theta = 0$, $D = 0$, $W_x = 0$ identically (zero of either sign at $t = 0$, bit-for-bit held inside lock).
- **C1.3 (Planted failures & verdict):** Reviewed by a non-builder agent with at least four planted failures (wrong $2\pi$ in per-Hz conversion, missing factor 2 in drag, wrong torque sign, creep inside lock). Passes iff every honest row passes C1.1–C1.2, every run completes without refusal, and every plant fails its named check (margin $\ge 10$); fails if any honest row fails or any plant is not caught; otherwise inconclusive.

### 3.0b Arm 2: FR-62 detailed-balance rate-ratio table (independent acceptance, D430 / D454 A4)

- **C2.1 (R):** Across $\lambda \in \{0, \frac{1}{2}, 1\}$ and $\zeta \in \{0, \frac{1}{2}, 1\}$ for both neutral ($z = 0$) and charged ($z = \pm 1$) ions inside `ARGUMENT_BOUND = 60` and the normal binary64 domain:
  - $|J^+_{\text{run}} - J^+_*| \le c_+ u J^+_*$, $|J^-_{\text{run}} - J^-_*| \le c_- u J^-_*$, and $|J_{\text{run}} - J^*| \le c_{\text{net}} u \max(J^+_*, J^-_*)$;
  - $|\ln(J^+_{\text{run}} / J^-_{\text{run}}) + X^*| \le (c_+ + c_- + 6) u$ (detailed balance $J^+/J^- = e^{-X}$ independent of $\lambda$ and $\zeta$; evaluated in high-precision `Decimal` inside `localcontext(prec=70)` from the reported doubles $J^+_{\text{run}}, J^-_{\text{run}}$ and exact $X^*$, since binary64 `math.log` adds up to $2 u |X^*|$).
- **C2.2 (Planted failures & verdict):** Reviewed by a non-builder agent with at least three planted failures (reversed load sign $x - w$, omitted load in $J^-$, mismatched voltage share). Passes iff every honest row passes C2.1 and every plant fails its named check (margin $\ge 10$); fails if any honest row fails or any plant passes; otherwise inconclusive.

### 3.1 Arm 3: The loop at a held drive (22 worlds, registered)

- **C3.1 (R):** Every series carried by the world (`theta`, `omega`, `drag_heat`, `external_work`, `population_work`, `kinetic_heat`, `forward`, `reverse`, `cycle_one_way_gap_relative`), at every output ($t = 0$ included for `omega`; non-E entries), at every step that runs:
  $$|y_{\text{run}}(t) - y_{\text{ref}}(t)| \le e_y(t)$$
  using §1's exact formula (`cycle_one_way_gap_relative` compared against reference `0` with $e_{\text{gap}}(t)$).
  - **D453 `< 0.5` clamp premise on `forward` and `reverse`:** for every judged `forward` and `reverse` entry at $t > 0$, evaluate $|y_{\text{run}}(t) - y_{\text{ref}}(t)| \le e_y(t)$ **first**.
    1. If $|y_{\text{run}}(t) - y_{\text{ref}}(t)| > e_y(t)$: outcome is **`FAIL`** (**fail always dominates**).
    2. Otherwise read $v_{\text{gap}} =$ `cycle_one_way_gap_relative` at the same output row $t$:
       - if $v_{\text{gap}}$ is missing, mistyped, non-finite, or $< 0$: outcome is **`REFUSED`**;
       - if $v_{\text{gap}} \ge 0.5$: outcome is **`INCONC`** (clamp premise violated; never `PASS`);
       - if $0 \le v_{\text{gap}} < 0.5$: outcome is **`PASS`**.
- **C3.2 (E, zero of either sign):** At $t = 0$, `theta`, every accumulated series, and `cycle_one_way_gap_relative` are zero (of either sign). In every world whose torque schedule holds only `0.0` (`L1..L3`, `SR`, `R`, `H`), `external_work` is zero at every output; in every zero-drag world (`Z-0`, `Z-h`, `Z-1`), `drag_heat` is zero at every output.
- **C3.3 (D):** Every judged run completes (§3.7).

### 3.2 Arm 4: Finite pools with the capacitor (`W4a`, `W4b`, registered)

- **C4.1 (S, $p = 2$):** Every series (`theta`, `omega`, `drag_heat`, `external_work`, `population_work`, `kinetic_heat`, `forward`, `reverse`, `n_P`, `n_N`, `V_PN`, `cycle_one_way_gap_relative`), over `compare_s` (every output after $t = 0$, excluding E entries), by §3.3, using $\tilde{s}_{V_{PN}}(t) = \max(|V_0|, s_{V_{PN}}(t))$, $\tilde{s}_{n_X}(t) = \max(\max_{\tau \le t}|n^*_X(\tau)|, s_m(t))$, $s_{\text{gap}}(t) = 1$, and $K_4 = 64 + c_+ + c_- + c_{\text{net}}$.
  - **D453 `< 0.5` clamp premise on `forward` and `reverse`:** run §3.3 **first**. If §3.3 yields `FAIL`, outcome stays **`FAIL`** (`owed = False`). Otherwise inspect `cycle_one_way_gap_relative` at every row $t \in \text{compare\_s}$ of the finest run of the triple:
    1. if any row is missing, mistyped, non-finite, or $< 0$: outcome is **`REFUSED`** (`owed = False`);
    2. otherwise let $v_{\text{gap}} = \max_{t \in \text{compare\_s}} \text{cycle\_one\_way\_gap\_relative}(t)$: if $v_{\text{gap}} \ge 0.5$, outcome is **`INCONC`** with **`owed = False`** (clamp violation is never passed and owes no retry);
    3. otherwise ($0 \le v_{\text{gap}} < 0.5$) keep §3.3's outcome (`PASS` or `INCONC` by order).
- **C4.2 (R, own-row identities and starts):** At every output of every judged Arm 4 run, with $K_4 = 64 + c_+ + c_- + c_{\text{net}}$ and $S = t / h$:
  - **material:** $|n_P + n_N - n_P(0) - n_N(0)| \le K_4 (S + 1) u (n_{P0} + n_{N0})$;
  - **turns:** $|\theta - \Theta (n_f / N_r)(n_N - n_N(0))| \le K_4 (S + 1) u \big(s_\theta + \Theta (n_f / N_r)(n_{N0} + s_m)\big) + 2 \Theta e_{j,\max} t$;
  - **rotor energy:** $|W_p + W_x - D| \le K_4 (S + 1) u (s_{W_p} + s_{W_x} + s_D) + 2 N_r k_B T w_{\max} e_{j,\max} t \times 10^{-9}$;
  - **starts at $t = 0$:** $|n_P(0) - V_P c_{P0}| \le 4 u V_P c_{P0}$, $|n_N(0) - V_N c_{N0}| \le 4 u V_N c_{N0}$, $|V_{PN}(0) - V_0| \le 10^{-6}\text{ mV}$, and $|\omega(0) - \omega^*(0)| \le e_\omega(0)$ (using $e_j$ at $t = 0$, no voltage cancellation term since $V(0)$ solves declared anchors $\pm C V_0$ alone).
- **C4.3 (E):**
  - **Zero of either sign:** at $t = 0$ as C3.2 (`cycle_one_way_gap_relative` included); `external_work` up to first non-zero torque (`W4b` all outputs; `W4a` through `2.5 s`); `omega` during lock (`4.5 s <= t < 5.5 s`).
  - **Lock bit for bit:** at every output $t$ with `4.5 s < t <= 5.5 s`, every series except `omega` (`cycle_one_way_gap_relative` included) equals its value at `4.5 s` bit for bit.
  - **Restart bit for bit:** `W4a h=0.015625 restart` (checkpoint written at `2.5 s` and loaded in a second process, same machine & snapshot, one thread) equals `W4a h=0.015625` bit for bit (sign of zero included) on every series at every registered output at and after `2.5 s`.
- **C4.4 (D):** Every honest run completes (§3.7).

### 3.3 Class S rule

For series $y$ on triple $h_1 > h_2 > h_3$ (each half the last) over `compare_s`:
$$d_2 = \max_t |y_{h_2} - y_{h_1}|, \qquad d_1 = \max_t |y_{h_3} - y_{h_2}|, \qquad \text{est} = \max\!\Big(\frac{d_1}{3},\; \frac{d_2}{12}\Big), \qquad \tau = 3\,\text{est} + a_{\min} + e_{\text{round}},$$
with
$$e_{\text{round}} = K_4 (S_3 + 1) u \tilde{s}_y(t_{\text{last}}) + 2 (S_r + 1) \mathbf{1}_{S_r > 0} u C_{\max}(t_{\text{last}})$$
(using §1's updated scales $\tilde{s}_{V_{PN}}, \tilde{s}_{n_X}, s_{\text{gap}} = 1$; the second term applies only to one-way records $y \in \{\text{forward}, \text{reverse}\}$ on worlds whose net flux reverses sign across torque/lock segments, where $C_{\max}(t_{\text{last}}) = \max_{0 \le \tau \le t_{\text{last}}} |n^*_N(\tau) - n^*_N(0)|$ (equivalently $\max_\tau |m^*(\tau)|$, computed by the judge from the reference's `n_N` values at all outputs and segment ends) and $S_r$ is the exact rational count of unlocked steps on $[0, t_{\text{last}})$ of the finest run ($h_3$, or $h_4$ on retry) on which record $y$ is the larger side after a net-flux sign reversal — e.g., $S_r = 0$ on `W4b` and on `W4a` `forward`, and $S_r = (2.0 + 2.5)/h_3 = 576$ on `W4a` `reverse` at $h_3 = 1/128$ s, or `1152` at $h_4 = 1/256$ s on retry).
- **Resolved** ($d_1 > 10 e_{\text{round}}$ and $d_2 > 10 e_{\text{round}}$): $q = \log_2(d_2 / d_1)$ must lie in $[1.5, 2.5]$. Outside $[1.5, 2.5]$ $\to$ `INCONC` by order (owes retry). Inside $[1.5, 2.5]$: `PASS` if $\max_t |y_{h_3} - y_{\text{ref}}| \le \tau$, else `FAIL`.
- **Unresolved** ($d_1 \le 10 e_{\text{round}}$ and $d_2 \le 10 e_{\text{round}}$): passes or fails by $\tau$ alone (no retry owed).
- **One-sided** (exactly one of $d_1, d_2 \le 10 e_{\text{round}}$): `FAIL` if error $> \tau$, else `INCONC` by order (owes retry).
- **Retry:** same rule on $(h_2, h_3, h_4)$ with $\tau'$; still inconclusive stays `INCONC`. The dropped coarse run $h_1$ must satisfy $\max_t |y_{h_1} - y_{\text{ref}}| \le (h_1/h_4)^{5/2} \tau'$, or the entry `FAIL`s.

### 3.4 Arm 5: Two-level torque (`T5f`, `T5r`, `T5c`, registered)

- **C5.1 (R):** Every series the world carries (`T5f`/`T5r`: `theta`, `omega`, `drag_heat`, `external_work`; `T5c`: all 9 turned series including `cycle_one_way_gap_relative`), at every output ($t = 0$ and switch times included for `omega`), at both $h = 1/64, 1/256$ s, with §1's segment-summed $e_y(t)$, multi-segment $e_{\text{gap}}(t)$, and the `< 0.5` clamp premise on `T5c`'s `forward` and `reverse` (same rule as C3.1: `FAIL` dominates; missing/mistyped/non-finite/$< 0 \to$ `REFUSED`; $\ge 0.5 \to$ `INCONC`).
- **C5.2 (E):** Structural zeros at $t = 0$ (as C3.2). In every zero-torque segment of free rotor `T5f` ($[t_k, t_{k+1}]$, last segment to horizon `4.0 s` included): `theta`, `drag_heat`, and `external_work` equal their value at the segment's first output bit for bit, and `omega` is zero of either sign on $[t_k, t_{k+1})$ (and at `4.0 s` in the final zero-torque segment `[3.296875, 4.0]`).
- **C5.3 (D):** Every judged run completes (§3.7).

### 3.5 Arm 6: The register (`G6a`, `G6b`, `G6c`, registered)

With $\nu = n^+ - n^-$, $N = n^+ + n^-$, $M = 2048$, $A, w, k_0$ from `worlds.json`, and $X_{\text{pool}} = 602.214076$ (`LAWS.md §0, §8`):
- **C6.1 (E):** In every lane $\ell \in \{0, \dots, M-1\}$: `start` $= \ell \bmod 3$; `final` $= (\text{start} + \nu) \bmod 3$; `supplied_drive_hi` $=$ `supplied_load_lo` $= \nu$; `supplied_drive_lo` $=$ `supplied_load_hi` $= -\nu$. One wrong lane fails.
- **C6.2 (R, updated sequential running-sum bound):** In every lane, with $A - w$ exact in decimal from the declared doubles:
  $$|\text{reservoir\_work} - (A - w)\nu| \le e_b(n^+, n^-), \qquad |\text{heat} - (A - w)\nu| \le e_b(n^+, n^-),$$
  $$e_b(n^+, n^-) = \frac{1}{2} N(N + 1) u |A - w| + (N + 1) u \Big(10(|A| + |w|) + 4 |\ln X_{\text{pool}}| + 4 |\ln k_0| + 34\Big).$$
- **C6.3 (Z):** For $y \in (n^+, n^-, \nu)$, with exact reference mean $m_y$, variance $v_y$, and fourth central moment $\mu_{4,y}$ (`LAWS.md §8`):
  $$z_{\text{mean}} = \frac{\bar{y} - m_y}{\sqrt{v_y / M}}, \qquad z_{\text{spread}} = \frac{s_y^2 - v_y}{\sqrt{(\mu_{4,y} - v_y^2 (M - 3)/(M - 1))/M}}, \qquad z_L = \frac{\ln(N^+/N^-) - (A - w)}{\sqrt{1/(M\mu^+) + 1/(M\mu^-)}}.$$
  Each $|z| \le 4.5$ passes; any $|z| > 6$ fails; $4.5 < |z| \le 6$ is `INCONC` and owes one retry (`§6 (Retry)`, recomputed over all $2M = 4096$ lanes).
- **C6.4 (D):** Every judged run completes (§3.7).

### 3.6 M1 & M2 (stop messages on plant stop paths) and 3.7 D (stopped honest runs)

Unchanged from `rotary-load-v1` (`validation/rotary_load/spec/CRITERIA.md §3.6–§3.7`: strict ledger-boundary regex `<ledger> ledger: residual <num> <unit>, tolerance <num> <unit>` with finite `|residual| > tolerance > 0`; M2 checks `||residual| - |R_p(t_stop)|| <= tolerance + 0.5*ulp_printed + 32(S_stop + 1)u s_R + tau_R` on every row clause; a refusal of ANY kind whose message meets M1's form is a stop; an honest run that stops `FAIL`s; a completed honest run whose `checks` hold `|residual| > tolerance` `FAIL`s; a stage refused by the argument bound or root guard without M1 is kind `domain` $\to$ `REFUSED`, arm at best `INCONC`).

## 4. Faults, refusals, export contract (`version 3`), and strict 80-digit C0

**Baseline inheritance.** The frozen v1 specification documents `validation/rotary_load/spec/{SPEC.md,READOUTS.md,TABLE.md}` remain the baseline layout, readout, table-export, and 12 internal reference-check (`SPEC.md §8`) contracts for `rotary-load-v3`, amended by the **`version 3` schema & C0 delta table** below (and `worlds.json` in place of v1's `inputs.json`):

| Contract item | `version 3` rule (amending frozen v1 `SPEC.md`/`READOUTS.md`/`TABLE.md`) |
| --- | --- |
| Schema & kind literals | Every `version 1` literal bumps to `version 3`: `worlds.json` schema `"rotary-load inputs, version 3"`; reference kind `"rotary-load reference, version 3"`; engine table kind `"rotary-load engine table, version 3"`; registered strings kind `"rotary-load registered strings, version 3"`; engine constants kind `"rotary-load engine constants, version 3"`; retry owed kind `"rotary-load retry owed, version 3"`. |
| Table `units` & `ENGINE-CONSTANTS` | Engine table `"units"` adds `"gap": "1"`. `ENGINE-CONSTANTS-<date>.json` adds key `"c_net"` (7 required keys total, no duplicates). |
| `cycle_one_way_gap_relative` in references & tables | Exported on every turned-rotor world (Arms 3, 4, 5). In `reference_arm{3,4,5}.json` and `reference_invented.json`: at $t = 0$, `class="E", value="0", accuracy="0", scale="0"`; at every $t > 0$, `class="R"` (Arms 3 & 5) or `class="S"` (Arm 4) with **`value="0", accuracy="0", scale="1"`** (satisfying C0's non-zero scale rule for all non-E entries). |
| `cases.<world>.segments[].rate_error` JSON keys | Every turned-rotor segment entry carries **all five** decimal-string keys **`{"alpha", "beta_plus", "beta_minus", "beta_net", "beta_const"}`** (with `"0"` where a term is absent), defining $E_{y,k} = \alpha e_{j,k} + (\beta_+ c_+ + \beta_- c_- + \beta_{\text{net}} c_{\text{net}} + \beta_{\text{const}}) u$ per `§1`'s table. C0 recomputes all five coefficients in $\ge 70$-digit (and strict 80-digit) decimal against `§1`'s formulas (using the sum of terms' magnitudes for cancelling sums). |
| Arm 4 scales | `V_PN` publishes `scale = max(|V_0|, s_{V_PN}(t))`; `n_P` and `n_N` publish `scale = max(max_{tau <= t} |n*_X(tau)|, s_m(t))`; `cycle_one_way_gap_relative` publishes `scale = "1"` for $t > 0$. |
| `plants` JSON row for **P22** | `reference_arm3.json`'s `plants` array carries **one** margin row for P22: `{"plant": "P22", "check": "C3.1", "series": "cycle_one_way_gap_relative", "class": "R", "world": "SR-h", "step_s": 0.00390625, "time_s": 1.0, "honest": "0", "planted": "<r_p22>", "distance": "<r_p22>", "expected_tolerance": "<e_gap at ceilings>", "margin": "<ratio >= 10>", "no_margin": false, "expected_count": null, "planted_order": null}`. The companion requirement that `forward` and `reverse` both pass C3.1 is scored by the judge (`§5.1`) against the honest `SR-h` reference, not published as `margin >= 10` fail rows. |
| **70-digit `Decimal` constants & strict 80-digit C0 gate** | ALL derived `Decimal` constants (`TWO_PI = Decimal(2) * PI`, `U = Decimal(1) / (2**53)`, `TWO_POW_NEG_52`, etc.) in both `references/` and `judge/` MUST be computed inside `localcontext(prec=70)` (or higher), NEVER at module import time under Python's 28-digit default context. Before tagging `rotary-load-v3-references-2026-12-02` or `rotary-load-v3-judge-2026-12-02`, a strict **80-digit C0 verification** MUST record **`0` discrepancies across all 5 sets** (`invented`, `arm3`, `arm4`, `arm5`, `arm6`) at `1e-30` relative tolerance. |

All v1 fault/refusal rules (departing echo, provenance fault, duplicate-key refusal, `SHA256SUMS` binding, format-sample rejection, non-finite leaf = `FAIL` in completed honest run) carry forward unchanged, with C0 verifying every item in the delta table above plus all 22 plant places (P1–P22) clearing margin $\ge 10$ at ceilings (`L_br = 52, c_+ = c_- = c_net = 1024`).

## 5. Plants P1–P22 and Planted-Fault Discrimination Table

### 5.1 Definitions and scoring rules

Plants P1–P9 and **P22** are in-process engine patches reviewed by a non-builder before the judge tag (12 runs total, no X2 per D417 reading 1). Plants P10–P21 are record and mapping plants (no extra runs).

- **P22 scoring rule (D453 blind-spot probe):** P22 scales the one-way forward flux $J^+$ alone by $1 + 2^{-20}$ (leaving $J^-$ and the booked net flux unchanged) on `SR-h h=0.00390625`. P22 is **CAUGHT** iff **`cycle_one_way_gap_relative` FAILS C3.1** **AND** **both `forward` and `reverse` PASS C3.1** (confirming both that `cycle_one_way_gap_relative` detects a larger-direction kernel defect and that the D453 `"larger, clamped"` blind spot behaves exactly as designed). If `cycle_one_way_gap_relative` passes, or if either `forward` or `reverse` fails unexpectedly, P22 is **NOT CAUGHT** (failing FR-62).
- **All other plants P1–P21:** scored identically to `rotary-load-v1` (caught iff every named series fails its named check, or for stop-path engine plants, stops with M1 and M2 on every row clause). A plant not caught fails its request; an unscorable plant leaves its request at best inconclusive.

### 5.2 Planted-Fault Discrimination Table on redrawn `rotary-load-v3` worlds (`DRAW_SEED = 20261202`)

Every ratio below is `(plant signal) / (expected honest tolerance at ceilings L_br = 52, c_+ = c_- = c_net = 1024)` computed deterministically from `worlds.json` alone by `check_spec.py` (pure Python stdlib, zero engine runs, zero reference files written). All ratios are dimensionless 3-significant-digit discrimination factors; the pre-registered margin floor is **`10.0`** (D366).

| Plant | Kind | Place(s) (`worlds.json`) | Named check(s) that must catch | Request | Discrimination ratio `signal / bound` (at ceilings) | Margin $\ge 10$? |
| --- | --- | --- | --- | --- | --- | --- |
| **P1** | Engine | `P1 L2-0 h=0.00390625` | `rotor_energy` stop (M1+M2, $R_1$); else C3.1 `population_work` | FR-62 | **`6.63 × 10¹¹`** | YES |
| **P2** | Engine | `P2 Z-h h=0.0625` | C3.1 on 7 series (`omega..kinetic_heat`); or `energy` stop (M1+M2, $R_2$) | FR-62 | **`7.16 × 10¹²`** (min of 7) | YES |
| **P3** | Engine | `P3 S h=0.0625` | `rotor_turns` stop (M1+M2, $R_3$); else C3.1 `theta` | FR-62 | **`1.89 × 10¹²`** | YES |
| **P4** | Engine | `P4 L2-h h=0.00390625`, `P4 T5c h=0.00390625` | C3.1 (7 series) and C5.1 (8 series) | FR-62 | **`3.85 × 10⁹`** (`L2-h`), **`8.17 × 10⁹`** (`T5c`) | YES |
| **P5** | Engine | `P5 T5f h=0.00390625` | `rotor_energy` stop (M1+M2, $R_5$); else C5.1 `drag_heat` | FR-61 | **`1.90 × 10¹¹`** | YES |
| **P6** | Engine | `P6 H h=0.0625`, `P6 T5f h=0.00390625` | C3.1 (`H`, 7 series) and C5.1 (`T5f`, 4 series) | FR-61 | **`1.91 × 10¹¹`** (`H`), **`2.31 × 10¹¹`** (`T5f`) | YES |
| **P7** | Engine | `P7 W4a h=0.0078125` | C4.1 (`n_P`, `n_N`, `V_PN`) & C4.2 `turns`; or `local`/`energy` stop (M1+M2) | FR-62 | **`2.14 × 10⁵`** (C4.1 min), **`1.40 × 10⁹`** (C4.2) | YES |
| **P8** | Engine | `P8 L3-1 h=0.00390625` | `rotor_turns` stop (M1+M2, $R_8$); else C3.1 `theta` | FR-61 | **`8.55 × 10¹¹`** | YES |
| **P9** | Engine | `P9 L2-0 h=0.00390625` | `rotor_energy` stop (M1+M2, $R_9$); else C3.1 `theta` | FR-61 | **`7.46 × 10⁷`** | YES |
| **P10** | Mapping | `L1-0 h=0.00390625` | C3.2 structural zero (`theta`, `drag_heat` at $t = 0$) | FR-62 | **EXACT** (class E, `tol = 0`, non-zero offset) | YES |
| **P11** | Record | `W4a h=0.0078125` | C4.2 `material` and C4.1 `n_P` | FR-62 | **`1.31 × 10⁵`** (min of C4.2 / C4.1) | YES |
| **P12** | Record | `W4a h=0.0078125` | C4.2 `turns` and C4.1 `theta` | FR-62 | **`8.50 × 10⁵`** (min of C4.2 / C4.1) | YES |
| **P13** | Record | `W4a h=0.0078125` | C4.2 `rotor_energy` and C4.1 `drag_heat` | FR-61 | **`5.04 × 10⁴`** (min of C4.2 / C4.1) | YES |
| **P14** | Record | `W4a` 3 registered steps | C4.1 (`n_N`, `V_PN`, `theta`) by error at $h_3$ AND order $q \notin [1.5, 2.5]$ | FR-62 | **`3.79 × 10²`** (min error/$\tau$; Euler $q = 1.005 \le 1.25$) | YES |
| **P15** | Record | `W4a h=0.0078125` | C4.3 lock bit-for-bit on `theta` (`4.5 s < t <= 5.5 s`) | FR-61 | **EXACT** (class E, creep $2^{-20}\Theta\Delta t > 0$) | YES |
| **P16** | Mapping | `W4a h=0.015625 restart` & twin | C4.3 restart bit-for-bit on `theta` | FR-61 | **EXACT** (class E, 1-output shift) | YES |
| **P17** | Record | `T5f h=0.00390625` | C5.2 zero-torque residence equality on `theta` | FR-61 | **EXACT** (class E, non-zero drift) | YES |
| **P18** | Record | `G6a` | C6.1 four holds (`n+` only) | FR-62 | **EXACT** (class E, integer mismatch whenever $n^- > 0$) | YES |
| **P19** | Record | `G6a` | C6.1 `final` state (`(start + n+) mod 3`) | FR-62 | **EXACT** (class E, mismatch whenever $n^- \not\equiv 0 \pmod 3$) | YES |
| **P20** | Record | `G6a` | C6.2 `reservoir_work` and `heat` (load work omitted, $A\nu$ vs $(A-w)\nu$) | FR-62 | **`9.00 × 10¹²`** (under quadratic-bound $e_b$) | YES |
| **P21** | Mapping | `G6a`, `G6b`, `G6c` | C6.3 ratio $z_L$ against next world's reference (fail edge `6`) | FR-62 | **`1.28 × 10²`** (`|z_L| >= 764.9` vs `6`) | YES |
| **P22** | Engine | `P22 SR-h h=0.00390625` | C3.1 `cycle_one_way_gap_relative` FAILS **and** `forward`, `reverse` PASS | FR-62 | **`3.33 × 10⁶`** (`9.54 × 10⁻⁷` vs `2.86 × 10⁻¹³`) | YES |

**Discrimination conclusion:** Across all 22 named plants (P1–P22), every non-E plant clears the `10.0` margin floor by at least **`127×`** (`P21` = `1.28 × 10²`, `P14` = `3.79 × 10²` with Euler order `1.005 <= 1.25`, `P13` = `5.04 × 10⁴`, `P22` = `3.33 × 10⁶`, and every other non-E plant at `10⁵` to `10¹²`).

### 5.3 Judge self-tests T1–T21

All 20 judge self-tests T1–T20 from `rotary-load-v1` (`validation/rotary_load/spec/CRITERIA.md §6.4`) and `rotary-load-v2` carry forward (updated to `version 3` schema, `c_net`, `cycle_one_way_gap_relative`, `W4a` lock `4.5..5.5 s` & restart `2.5 s`, `T5f` redrawn zero-torque segments including `[3.296875, 4.0]`, and C6.2's updated $e_b$), including:
- **T19 (Clamp premise $\ge 0.5$, negative, & missing gap):** on fabricated `forward` and `reverse` entries that pass $|y_{\text{run}} - y_{\text{ref}}| \le \text{tol}$ (in Arms 3, 4, and 5): (a) setting `cycle_one_way_gap_relative = 0.5` yields **`INCONC`** (never `PASS`, and `owed = False` in Arm 4); (b) removing `cycle_one_way_gap_relative`, setting it to `NaN`, or setting any compared row to a negative value (`-1e-6`, even alongside positive rows in Arm 4) yields **`REFUSED`** (`owed = False` in Arm 4).
- **T20 (Fail dominates clamp premise):** on fabricated `forward` and `reverse` entries that **fail** $|y_{\text{run}} - y_{\text{ref}}| > \text{tol}$ (in Arms 3, 4, and 5), setting `cycle_one_way_gap_relative = 0.6` (or `2.0`, `-1e-6`, `NaN`, or missing) STILL yields **`FAIL`**, proving `INCONC`/`REFUSED` from the clamp premise can never mask a failing readout.
- **T21 (70-digit `Decimal` constant precision & strict 80-digit C0 guard):** verifies that every derived `Decimal` constant used by the judge (`TWO_PI`, `U`, `TWO_POW_NEG_52`, etc.) agrees with an independent 80-digit evaluation to `< 1e-65` relative error (proving no constant was truncated under Python's 28-digit default context), verifies strict 80-digit C0 reports `0` discrepancies across all 5 reference sets (`invented`, `arm3`, `arm4`, `arm5`, `arm6`) at `1e-30` relative tolerance, and confirms that injecting a 28-digit-truncated `TWO_PI` or `U` into a reference causes C0 to reject at `1e-30`.

## 6. Retry, verdicts, rehearsal, engine constants, and X2

- **Retry:** `W4a`/`W4b` at $h_4 = 1/256$ s (`retry.arm4_step_s`), `G6a`/`G6b`/`G6c` at seeds `62062711..13` (`retry.arm6_seeds`), written to `table-retry/retry_owed.json` (`"kind": "rotary-load retry owed, version 3"`). Never owed for a refused, stopped, or clamp-violating entry.
- **Verdicts & permanent prior-registration disclosure:**
  - **FR-61** reads Arms 3, 4, 5 (three registered lines) and plants P5, P6, P8, P9, P13, P15, P16, P17, alongside Arm 1's independent acceptance.
  - **FR-62** reads Arms 3, 4, 5, 6 (four registered lines) and plants P1–P4, P7, P10–P12, P14, P18–P21, **and P22**, alongside Arm 2's independent acceptance.
  - A request passes iff every registered line passes, every one of its plants is caught, and its independent acceptance arm (Arm 1 / Arm 2) passes. A fail is final for this registration.
  - **Permanent record of prior failed registrations:** BOTH failed `rotary-load-v1` (D439, D441: Arm 3 failure on 13 `reverse` entries under pre-D453 one-sided closure) AND failed `rotary-load-v2` (D459: `49/50` non-plant runs `PASS`, `16,438/16,438` produced readouts `PASS`, `0` clamp violations `max_gap = 4.56e-5`, `22/22` plants `CAUGHT`; sole failure on honest Arm 3 `P h=0.0625` X2 step 1 `ratio = 1.331`; plus checker-isolated correlated 28-digit `Decimal` import-truncation defect in `TWO_PI`/`U`) remain permanently frozen and on record beside `rotary-load-v3`, with all v1 and v2 tags and evidence untouched.
- **Two-stage rehearsal:** (1) failing-shape & past-stall scan rehearsal (`48 + 8 + 8`, new rehearsal seed, X2 on honest runs, 0 clamps, P1–P9 + P22 caught); (2) standard invented rehearsal (`inputs_invented.json` / `reference_invented.json`, every class E/R/S/Z/D/M and all 22 plants exercised, restart across two processes). No bound changes after the registration tag.
- **Engine constants:** filed in `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` (`kind: "rotary-load engine constants, version 3"`) holding the 7 required keys `kind`, `build_revision`, `bracket_halvings`, `c_forward`, `c_reverse`, `c_net`, `argument_bound`, verified against `src/` before the judge tag and against the frozen snapshot by the independent checker (missing/refused/out-of-ceiling note falls back to ceilings and leaves Arms 3–5 at best `INCONC`).
- **X2:** `cells.execution.step_doubled_energy@1` with `cap = 0.002` (`other = {}`) on every honest run of Arms 3–5 (judged, support, retry; post-D460 turned-rotor solve-share floor active on turned-rotor worlds and statically absent on non-rotor and free-rotor worlds, documented in `PROTOCOL.md §1` and `LAWS.md §9.6`); omitted (`null`) on all plant runs (D417 reading 1) and all Arm 6 runs.
