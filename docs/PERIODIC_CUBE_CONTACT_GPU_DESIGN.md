# Continuous Periodic Cube-Contact Continuum Operator (CUDA FP64 Design)

## 1. Overview & Motivation

`cells.execution.cuda_fused.periodic_contact` provides a general-purpose, grid-free
FP64 continuous diffusion solver on a 3D periodic rectangular domain
$\Omega = [0, L_x) \times [0, L_y) \times [0, L_z)$ of volume $V = L_x L_y L_z$
coupled to $N$ moving cubic contact volumes of side $W \in (0, \min(L_x, L_y, L_z))$.
It supports simultaneous batched execution of $M \ge 1$ chambers on GPU and exposes
both host-array and zero-host-copy device-pointer ABIs for direct coupling with
persistent GPU cell-integration sessions (`FusedCudaSession.step_device`).

### Physical Units

| Quantity | Unit | Notes |
|---|---|---|
| Box lengths $(L_x, L_y, L_z)$, cube side $W$, positions $\mathbf{x}$ | $\mu\text{m}$ | Periodic modulo $(L_x, L_y, L_z)$ |
| Solute diffusivity $D$ | $\mu\text{m}^2/\text{s}$ | Strictly positive, isotropic |
| Exchange interval $\Delta t$ | $\text{s}$ | Uniform step duration $t_n = n\,\Delta t$ |
| Concentrations $c_{\text{bg}}, c_{\text{offer}}, \bar{u}$ | $\mu\text{M}$ | $1\,\mu\text{M} = 10^{-6}\,\text{mol/L}$ |
| Body withdrawal $q_i^{(n)}$ | $\text{zmol}$ | $1\,\text{zmol} = 10^{-21}\,\text{mol} = 1\,\mu\text{M}\cdot\mu\text{m}^3$ |

Because $1\,\text{zmol} \equiv 1\,\mu\text{M}\cdot\mu\text{m}^3$, dividing any
withdrawal $q$ ($\text{zmol}$) by box volume $V$ ($\mu\text{m}^3$) produces a
mean concentration deficit directly in $\mu\text{M}$ with unit factor $1$.

---

## 2. Mathematical Formulation

Let the concentration deficit field be $u(\mathbf{r}, t) = c_{\text{bg}} - c(\mathbf{r}, t)$,
initialized to $u(\mathbf{r}, 0) = 0$ and driven by piecewise-constant withdrawals
distributed uniformly over each body's cube indicator
$\phi_W(\mathbf{r}) = W^{-3}\mathbf{1}_{[-W/2, W/2]^3}(\mathbf{r})$:

$$\partial_t u - D \nabla^2 u = \sum_{n \ge 0} \sum_{j=0}^{N-1} \frac{q_j^{(n)}}{\Delta t} \mathbf{1}_{[t_n, t_{n+1})}(t)\, \phi_W^{\text{per}}(\mathbf{r} - \mathbf{x}_j^{(n)}).$$

The space-time averaged concentration offered to body $i$ over $[t_n, t_{n+1})$
splits cleanly into **short-lag real-space** contributions (lags $0$ and $1$,
where the heat kernel is sharply peaked) and **long-lag spectral** contributions
(lags $\ge 2$, where high-wavenumber modes are exponentially damped):

$$c_{\text{offer}, i}^{(n)} = c_{\text{bg}} - u_{\text{short}, i}^{(n)} - u_{\text{old}, i}^{(n)} - u_{\text{shift}, i}^{(n)}.$$

### 2.1 Exact 1D Periodic Cube Heat Kernel (Lags 0 & 1 — Zero Voxel Interpolation)

The 3D cube-to-cube diffusion overlap after lag time $\tau = s\,\Delta t$ with
diffusion length $b = \sqrt{4 D \tau}$ factorizes exactly along $(x, y, z)$:

$$K_{\text{cube}}(\Delta\mathbf{r}; \tau) = \prod_{d \in \{x,y,z\}} K_{1\text{D}}(d_d; b, W, L_d), \qquad d_d = \left|\operatorname{remainder}(\Delta r_d, L_d)\right| \in \left[0, \tfrac{L_d}{2}\right].$$

Define the tail-regularized second antiderivative of the 1D Gaussian kernel:

$$A(x, b) = \frac{b}{2}\left(\frac{e^{-u^2}}{\sqrt{\pi}} - u\,\operatorname{erfc}(u)\right), \qquad u = \frac{|x|}{b}, \qquad A(x, b) = 0 \text{ for } u > 9,$$

which satisfies $\partial_{xx} A(x, b) = \frac{1}{\sqrt{\pi} b} e^{-x^2/b^2} - \delta(x)$
in the sense of distributions. Convolving the 1D boxcar-triangle overlap
$W^{-2}\max(0, W - |x|)$ with the periodic heat kernel cancels the $\delta$
singularities identically, giving the exact periodic image sum:

$$K_{1\text{D}}(d; b, W, L) = \frac{1}{W^2} \sum_{m \in \mathbb{Z}} \Big[\max(0, W - |d + m L|) + A(|d + m L| + W, b) - 2 A(|d + m L|, b) + A(|d + m L| - W, b)\Big].$$

Images are terminated cleanly once $|d + m L| > W + 9 b$ (truncation error
$< 10^{-35} \ll \epsilon_{\text{mach}}$). Time averaging over $[t_n, t_{n+1})$
yields two exact real-space integrals:

- **Lag-0 integral** (predictor weight on $[0, 1]$):
  $$K_{\text{lag0}}(\mathbf{x}_i, \mathbf{x}_j) = \int_0^1 (1 - s)\, K_{\text{cube}}(\mathbf{x}_i - \mathbf{x}_j; s\,\Delta t)\,ds.$$
- **Lag-1 integral** (exact completed prior-step weight on $[0, 2]$):
  $$K_{\text{lag1}}(\mathbf{x}_i, \mathbf{x}_j) = \int_0^1 s\, K_{\text{cube}}(\mathbf{x}_i - \mathbf{x}_j; s\,\Delta t)\,ds + \int_1^2 (2 - s)\, K_{\text{cube}}(\mathbf{x}_i - \mathbf{x}_j; s\,\Delta t)\,ds.$$

On $s \in [0, 1]$, the short-lag time integral (removing the $t \to 0^+$
diffusive singularity) is evaluated with double-double Newton-refined
Gauss-Legendre nodes and weights across two geometry regimes:
- **Cube-in-box regime** ($W \le \min(L)/2$): unsplit smooth analytic map
  evaluated in 44-digit `Decimal` to 106-bit `(nodes_hi, nodes_lo)` precision
  (`u(t) = u_s * sinh(t)` with $u_s = \min(0.10\,W/b_{\max}, 0.10)$ for
  $20 \le n_{\text{in}} < 60$, and `u(t) = u_s * (cosh(t) - 1)` with
  $u_s = \min(0.12\,W/b_{\max}, 0.12)$ for $n_{\text{in}} \ge 60$, with
  quartic $v$-space fallback when $n_{\text{in}} < 20$ or $2 T > n_{\text{in}}$).
  Removing panel breaks eliminates the narrow-gap Panel-0 bottleneck across all
  separations $d \ge 0$ (self-contact, overlapping pairs, and narrow
  nonoverlapping gaps $|d - W| \ll W$: e.g., `< 1e-11` at $W = 0.5\,\mu\text{m}$,
  $d = 0.525\,\mu\text{m}$ with default `40 + 12 = 52` nodes, `~3e-16` at
  `(80, 24)`, and `< 2e-13` uniformly down to $W = 0.01\,\mu\text{m}$ at
  `(80, 24)`). For focal self-contact (`off_diagonal=False`) at extreme
  $b_{\max}/W > 60$ and $n_{\text{in}} < 60$, logarithmic-knee panels preserve
  `< 1e-12` self-contact error down to $W = 0.005\,\mu\text{m}$ at `(40, 12)`.
  `spec.estimated_short_lag_quadrature_tol` exposes an $O(1)$ Bernstein-strip
  margin estimate $\exp(-\pi n_{\text{in}} / T)$ (excluded from `spec.sha256`).
- **Wide-cube regime** ($W > \min(L)/2$ and $\ell \ge 0.25\,b_{\max}$,
  $\ell = \min(L) - W$): linear-in-$u$ panels ($b = b_{\max} u$, $s = u^2$,
  $ds = 2 u\,du$) with a four-node minimum on the near-polynomial $[0, u_0]$
  panel—for example, a $7/8\,\mu\text{m}$ cube in a $1\,\mu\text{m}$ box at
  $D = 1\,\mu\text{m}^2/\text{s}$ uses six nodes at $12\text{–}16\,\text{ms}$
  and five at $20\,\text{ms}$—freeing extra resolution for the transition panel
  $[u_0, u_{\text{mid}}]$ (with logarithmic-knee panels when
  $\ell < 0.25\,b_{\max}$).

Both high and low double-double words (`nodes[n_nodes, 3]` and
`nodes_lo[n_nodes, 3]`) are retained for all three columns `(b, w_lag0, w_lag1)`
across CPU and GPU (`build_gauss_legendre_nodes_dd`, passed as optional
`h_nodes_lo` to `cells_pcc_open` while preserving the `11` exported
`cells_pcc_*` C ABI symbols). To reduce FP64 table and summation roundoff and
eliminate host/device `exp`/`erfc` ULP divergence, the default
`short_lag_precision="double_double"` mode evaluates the short-lag
antiderivative $A(x, b)$, 1D periodic kernel $K_{1\text{D}}$, init-time
diagonal self-kernel `(self_k0_hi, self_k0_lo)`, and per-step short-lag debit
`(short_hi, short_lo)` in pure-arithmetic FMA-immune double-double precision
(using range-reduced polynomial `dd_exp_neg` and monotone adaptive-depth
Taylor / Laplace continued-fraction `antiderivative_1d_dd`, yielding bitwise
`0-ULP` CPU/GPU parity under both `--fmad=false` and `--fmad=true`). For
high-throughput multi-body runs where offers stay far from zero,
`short_lag_precision` also supports `"fp64"` (hardware `exp`/`erfc`/`erfcx`
with compensated node summation, `<= 1.5e-14 µM` vs DD on standard
$W = 2\,\mu\text{m}$ non-cancelling offers; extreme small-$W$ or cancelling
signed withdrawals can exhibit larger FP64 cancellation) and `"auto"` (Pass 1
hardware FP64 tracking `short_abs = \sum_j |q_j| (|K_0| + |K_1|)` in `SHARED`
mode with zero-host-sync per-body Pass-2 exact DD refinement whenever
`!(isfinite(offer) && isfinite(guard) && offer > guard)`, where
`guard = max(1e-10, 1e-12 * (b_max / W)^2) * max(1, |c_bg| + |old| + short_abs + |peer|)`,
routing straight to DD when `max(1e-10, 1e-12 * (b_max / W)^2) >= 0.1`),
recovering full hardware FP64 L4 throughput (`~2.05 s/sim-s` on
`M = 10 x 43`, `80 Hz`) while preserving exact near-zero DD sign decisions. The two short-lag words
`(short_hi, short_lo)` are kept separate—never collapsed prior to subtraction—
inside the 3-limb sign-preserving offer evaluator `td_peer_offer_rn`, passing
all `periodic_short_lag.py` threshold (`156/156`), margin (`240/240`), moving
(`96/96`), and default (`18/18`) checks (`510/510`) across `(40, 12)`,
`(80, 24)`, and `(160, 48)` quadrature orders, all `14/14` `periodic_cube.py`
modes (`352/352`), and all `51/51` `periodic_quadrature.py --series` cutoffs
under both `"double_double"` and `"auto"`.

Because $q^{(n)}$ is not yet known when `offer(pos^{(n)})` is called, the
short-lag term combines the exact lag-1 source at $\mathbf{x}^{(n-1)}$ with a
lag-0 predictor using $q^{(n-1)}$ placed at the present positions $\mathbf{x}^{(n)}$:

$$u_{\text{short}, i}^{(n)} = \sum_j \Big(K_{\text{lag0}}(\mathbf{x}_i^{(n)}, \mathbf{x}_j^{(n)}) + K_{\text{lag1}}(\mathbf{x}_i^{(n)}, \mathbf{x}_j^{(n-1)})\Big)\, q_j^{(n-1)}.$$

### 2.2 Orthonormal Real Trigonometric Spectral Propagator (Lags $\ge 2$)

Along each axis $d \in \{x, y, z\}$ with maximum harmonic $k_{d,\max} \ge 0$, we
construct $n_d = 2 k_{d,\max} + 1$ orthonormal real trigonometric basis functions
with spatial frequencies $f_k \in \{0, +1/L_d, \dots, +k_{d,\max}/L_d, -1/L_d, \dots, -k_{d,\max}/L_d\}$
and exact 1D cubic form factors:

$$\psi_{d,k}(r) = \operatorname{sinc}(W f_k) \sqrt{\frac{1 + \mathbf{1}_{f_k \neq 0}}{L_d}} \cdot \begin{cases} \cos(2\pi f_k r), & k \le k_{d,\max} \\ -\sin(2\pi f_k r), & k > k_{d,\max} \end{cases}, \qquad \operatorname{sinc}(z) = \frac{\sin(\pi z)}{\pi z}.$$

For each 3D mode $\mathbf{k} = (k_x, k_y, k_z)$ with dimensionless decay
$x_{\mathbf{k}} = 4\pi^2 D\Delta t (f_{x,k_x}^2 + f_{y,k_y}^2 + f_{z,k_z}^2)$:

$$\text{decay}_{\mathbf{k}} = e^{-x_{\mathbf{k}}}, \qquad \text{carry}_{\mathbf{k}} = \begin{cases} 1, & x_{\mathbf{k}} = 0 \\ \dfrac{1 - e^{-x_{\mathbf{k}}}}{x_{\mathbf{k}}}, & x_{\mathbf{k}} > 0 \end{cases}.$$

Two mode arrays track the exact end-of-step deficit spectrum $u_{\mathbf{k}}(t_n) = \text{delayed}_{\mathbf{k}}^{(n)} + \text{recent}_{\mathbf{k}}^{(n)}$:

1. **Offer:** $u_{\text{old}, i}^{(n)} = \sum_{\mathbf{k}} \psi_{\mathbf{k}}(\mathbf{x}_i^{(n)})\, \text{carry}_{\mathbf{k}}\, \text{delayed}_{\mathbf{k}}^{(n)}$.
2. **Take:**
   $$\text{delayed}_{\mathbf{k}}^{(n+1)} = \text{decay}_{\mathbf{k}} \cdot \big(\text{delayed}_{\mathbf{k}}^{(n)} + \mathbf{1}_{n > 0}\,\text{recent}_{\mathbf{k}}^{(n)}\big), \qquad \text{recent}_{\mathbf{k}}^{(n+1)} = \text{carry}_{\mathbf{k}} \sum_j \psi_{\mathbf{k}}(\mathbf{x}_j^{(n)})\, q_j^{(n)}.$$

By induction, a withdrawal at step $r$ reaches step $n = r + m$ ($m \ge 2$) with
exact space-time averaged amplitude $\text{carry}_{\mathbf{k}}^2\,\text{decay}_{\mathbf{k}}^{m-1}$,
matching the analytical double time integral identically.

Harmonic cutoffs default to the analytic lag-2 exponential bound
$f_{\max} = \sqrt{-\ln(\text{mode\_cutoff\_tol}) / (4\pi^2 D\Delta t)}$,
$k_{d,\max} = \lfloor L_d f_{\max} \rfloor$, and may also be overridden explicitly
via `harmonic_cutoff=(kx, ky, kz)`, isotropic `k_max`, or
`spatial_freq_cutoff_inv_um`.

---

## 3. Coupling Modes & Conservation Accounting

| Mode | Enum | Spectra | Short-Lag Term | Homogeneous Shift $u_{\text{shift}}$ | Conserved Mean Deficit ($k=0$ mode $/ \sqrt{V}$) |
|---|---|---:|---|---|---|
| `"shared"` | `SHARED = 0` | $M$ | Full $N \times N$ pairwise sum | $0$ | $\frac{1}{V}\sum_{r, j} q_{m,j}^{(r)}$ |
| `"focal_self"` | `FOCAL_SELF = 1` | $M \cdot N$ | Diagonal self $j = i$ only | $0$ | $\frac{1}{V}\sum_r q_{m,i}^{(r)}$ |
| `"focal_matched"` | `FOCAL_MATCHED = 2` | $M \cdot N$ | Diagonal self $j = i$ only | $\frac{I_{m,i} + \frac{1}{2} u_{m,i}^{\text{prior}}}{V}$ | $\frac{1}{V}\sum_r Q_{\text{ref}, m}^{(r)}$ |

In `FOCAL_MATCHED` mode, each body sees its own spatially resolved periodic wake
plus a spatially uniform peer depletion shift $u_{m,i}^{(r)} = Q_{\text{ref}, m}^{(r)} - q_{m,i}^{(r)}$,
where $Q_{\text{ref}, m}^{(r)}$ defaults to $\sum_j q_{m,j}^{(r)}$ (the chamber's
own total uptake) or may be supplied explicitly via `matched_totals`.

### Conservation & Fail-Closed Guards

- **Zero-frequency mass balance & intermediate chamber stock:** Because
  $\psi_{\mathbf{0}} = V^{-1/2}$ and $\text{decay}_{\mathbf{0}} = \text{carry}_{\mathbf{0}} = 1$,
  the $k = 0$ spectral mode (`delayed`, `recent`), cumulative uptake meter, and
  `FOCAL_MATCHED` peer accumulators all use FMA-immune 3-limb (~159-bit)
  compensated expansion arithmetic (`__dadd_rn`, `__dsub_rn`, `__dmul_rn`,
  `__fma_rn` on device), preserving exact precision across long horizons and
  severe signed cancellation. `audit_periodic_contact_conservation` uses exact
  rational `Fraction` / 80-digit `Decimal` arithmetic (including any
  `initial_spectrum` inventory) and enforces three independent checks:
  - **Internal mass meter:** $|\bar{u}_{\text{cum}} - \operatorname{fl}_{64}(\bar{u}_{\text{ref}})| \le \text{mass\_tol\_uM}$
    (default $10^{-14}\,\mu\text{M}$, comparing the single-binary64 meter
    readout against the exact rational reference rounded once to nearest-even
    binary64 with no export rounding relaxation).
  - **Exported single-binary64 zero mode:**
    $|u_{\mathbf{0}} / \sqrt{V} - \bar{u}_{\text{ref}}| \le \text{mass\_tol\_uM} + \text{export\_rel\_tol} \cdot \max(|\bar{u}_{\text{ref}}|, |u_{\mathbf{0}} / \sqrt{V}|)$
    with default $\text{export\_rel\_tol} = 2\varepsilon_{\text{FP64}} \approx 4.44 \times 10^{-16}$,
    budgeting single-binary64 coefficient spacing and $\sqrt{V}$ decoding
    separately from the internal mass check.
  - **Per-step chamber stock positivity:** Exact `Fraction` running prefix-sum
    check at initial state and every step $t = 0 \dots T - 1$ verifying
    $c_{\text{bg}} V - \sum_{r \le t} Q^{(r)} - u_{\mathbf{0}}^{(0)} \sqrt{V} > 0$,
    failing closed if chamber inventory ever drops $\le 0$ at an intermediate
    step even when a later signed return restores positive final inventory.
- **Positivity & finiteness:** `k_eval_offer` validates every offered
  concentration on device and fails closed (`PCC_ERR_NONPOSITIVE_OFFER = -20`)
  if any value is non-finite or $\le 0$.
- **Checkpointing:** `export_spectrum()` / `import_spectrum(modes)` performs an
  exact `0-ULP` round-trip of the FP64 mode array and resets short-lag ring
  buffers and sub-ULP compensation tails (continuing exact `0-ULP` on all
  non-zero spatial modes after a zero-withdrawal relaxation step, and to within
  sub-ULP rounding of the dropped $k = 0$ compensation word—or `0-ULP` when the
  checkpoint $k = 0$ mode is exact). `PeriodicCubeContactCpu.export_state()` /
  `import_state()` is the full-state bitwise checkpoint API, preserving sub-ULP
  compensation words and lag-1 buffers for guaranteed `0-ULP` mid-trajectory
  resumption across all modes. Both `PeriodicCubeContactCpu` and
  `PeriodicCubeContactGpu` align `solver.spec` with any constructor
  `short_lag_precision` override; `export_state()` records the effective
  `"short_lag_precision"` alongside `"spec_sha256"`, and
  `import_state(..., allow_precision_change=False)` rejects cross-precision
  restoration by default while permitting explicit opt-in migration
  (`allow_precision_change=True`) after verifying all physical and quadrature
  parameters still match.

---

## 4. Batched GPU Architecture & C ABI

All kernels in `kernels/periodic_cube_contact.cu` operate over batched tensors
of leading dimension $M$ (`positions[M, N, 3]`, `offer[M, N]`, `withdrawals[M, N]`)
with zero non-deterministic atomics in the numeric path:

| Kernel | Launch Geometry | Role |
|---|---|---|
| `k_cube_form_factors` | `128` threads/block over `M * N * max(nx, ny, nz)` | 1D periodic cube form factors `ax, ay, az` |
| `k_short_lag_shared` / `k_short_lag_shared_fp64` | 1 warp (`32` threads) per `(m, i)` | Deterministic warp-reduced pairwise lag 0+1 integral (DD / fast FP64) |
| `k_short_lag_focal` / `k_short_lag_focal_fp64` | `128` threads/block over `M * N` | Diagonal self lag 0+1 integral (DD / fast FP64) |
| `k_eval_offer` | `128` threads (4 warps) per `(m, i)` | Spectral contraction + short-lag + positivity guard |
| `k_update_matched_port` | 1 warp (`32` threads) per chamber `m` | Deterministic double-double chamber sum + matched shift |
| `k_take_shared` / `k_take_focal` | `256` threads/block over `n_spectra * n_modes` | Spectral damping/projection + 106-bit double-double mass accounting |
| `k_assemble_spectrum` / `k_init_cum_from_spectrum` | `256` / `128` threads/block | Spectrum export assembly & import initialization |

### C ABI & Device-Pointer Coupling

Exported symbols:

- `cells_pcc_open`, `cells_pcc_close`
- `cells_pcc_offer`, `cells_pcc_take`, `cells_pcc_step`
- `cells_pcc_offer_device`, `cells_pcc_take_device`
- `cells_pcc_get_spectrum`, `cells_pcc_set_spectrum`, `cells_pcc_get_deficit`, `cells_pcc_get_last_error`

`cells_pcc_offer_device` and `cells_pcc_take_device` accept raw GPU device pointers
(`d_pos`, `d_offer_out`, `d_q`, optional `d_matched_totals`), an optional caller
`cudaStream_t` (defaulting to the solver's dedicated stream), and a `sync` flag.
Passing `stream=session_stream, sync=False` couples directly to
`FusedCudaSession.step_device` in a single GPU stream with zero host-device
synchronization per exchange step, copying `d_pos` and `d_q` device-to-device into
internal history buffers to prevent caller buffer aliasing. Cross-stream calls
(including host readbacks, spectrum export/import, error queries, or `close()`)
automatically chain via an internal timing-disabled `cudaEvent_t` without adding
overhead on same-stream loops. During consecutive `sync=False` steps, the device
error flag (`d_err_flag`) remains sticky until explicitly observed (`sync=True`,
host `offer`, `last_error_flag()`, or `import_spectrum`), so a positivity failure
(`-20`) on step $k$ can never be overwritten by step $k + 1$.
