# GPU Batched Swimmer Execution & Deterministic Gate Admission

## 1. Scope and Governance

This document describes the lifting of the CPU-only admission gates needed for moving swimmers
on deterministic GPU FP64 execution (under `XLA_FLAGS="--xla_gpu_deterministic_ops=true"`,
matching D181, D335, and D482) and the accompanying neutral batched GPU swimmer window primitives:

1. **`LiveMotorSession`** (`src/cells/execution/live_session.py`):
   admits `execution.backend == "gpu"` when `XLA_FLAGS` unambiguously sets
   `--xla_gpu_deterministic_ops=true`, enables full CPU-parity `"auto"` live rotor control
   capabilities (`live_direction`, `live_resistance`, `live_drag`) on deterministic GPU, and adds
   a compile-once batched multi-step swimmer window executor (`BatchedSwimmerWindow`,
   `LiveMotorSession.advance_batched_gpu`).
2. **Buffered proton & passive reaction composition**
   (`src/cells/registry/buffered_proton_composition.py`):
   admits `execution.backend == "gpu"` under the same deterministic GPU flag guard and exposes
   JAX `jit`/`vmap`-compatible FP64 primitives for buffered H⁺ equilibrium, capacitive membrane
   voltage, warm-started Newton multi-shaft rotary loads, and secant `ChannelHeat`.
3. **Continuum field exchange**
   (`src/cells/operators/continuum_field_exchange.py`):
   admits `execution.backend == "gpu"` under the deterministic GPU flag guard while retaining
   existing fail-closed refusals for non-deterministic GPU flags, `rk4`, `projective`,
   `fine_windows`, and `energy_check` (X2), plus dynamic batched analytical and 3D grid sampling /
   conservative uptake helpers.
4. **Rotary transporter extensions** (`src/cells/kinds/transporter.py`):
   admits four rotor-axis extensions on `execution.backend == "gpu"` under the same unambiguous
   `--xla_gpu_deterministic_ops=true` guard (retaining all `execution.projective` refusals and
   all fail-closed `"cpu backend only"` / missing-flag refusals):
   - coupled rotors (`rotor_couplings`),
   - scheduled rotor direction, drag, and coupled resistance controls (`scheduled_direction`,
     `scheduled_drag`, `scheduled_resistance`),
   - `serial_loaded` rotary kinetics (`cells.cycle.ion_rotary_serial@1`), and
   - `rotor_proton` moving buffered proton rows under both version-1 proton buffering
     (`cells.kind.rapid_proton_buffer@1`) and general rapid binding closures
     (`cells.binding.rapid_binding@1`).
5. **Cell growth and moving-slot division**
   (`src/cells/operators/cell_growth.py`, `src/cells/operators/moving_slot_division.py`):
   admits `execution.backend == "gpu"` when `XLA_FLAGS` unambiguously sets
   `--xla_gpu_deterministic_ops=true` (both beside rotors and continuum fields and on rotor-free
   worlds, enforcing fail-closed `refuse_attached` across `check_definition`, `bind`, and
   `bind_check_steps`) while retaining all existing refusals (`rk4` beside rotors and on division,
   `energy_check` / X2, `projective`, `fine_windows`, floating capacitor components, sparse field
   solver, bad operator ordering, buffered mismatch carriers, dormant-slot junctions,
   non-electroneutral anchors, off-exchange-boundary events, template homology, and spherocylinder
   rod volume floors). In `moving_slot_division.apply_division_event`, all eight multiplicative
   zero-sum daughter splits (cell volume, membrane area, capacitance, channel units, immobile fixed
   charge, intracellular species, transporter cycle capacity, and continuous rotor count) use the
   FMA-immune binary64 `_exact_split(total, frac, xp=xp)` helper (`gpu_eft.barrier_mul` /
   `gpu_eft.barrier_sub`), and declared channel-unit baselines `u_m0` / `u_d0` are barriered with
   nested `gpu_eft.barrier_mul` calls, so neither CUDA/PTX nor x86_64 AVX2/FMA3 contraction can
   break zero-sum daughter conservation (`part_m + part_d == total`).

All D148 qualified/crossrev CPU worlds and `cell_growth@1` remain strictly 0-diff (CPU specs take
the exact same compiled rollouts and host checks as before), while `moving_slot_division@1`
(standing `landed`, outside crossrev) intentionally applies FMA-immune `_exact_split` and
`u_m0` / `u_d0` barriers on compiled JAX paths—eliminating 1-ULP x86_64 AVX2/FMA3 contraction on
asymmetric splits so compiled CPU-JAX, GPU-JAX, and NumPy agree bit-for-bit at division events.
Any GPU request missing `--xla_gpu_deterministic_ops=true`, or carrying conflicting/negated tokens,
fails closed before touching a device.

## 2. FMA-Immune Two-Word EFT Accumulators

Module: `src/cells/numerics/gpu_eft.py` (kept separate from
`compensated_sum.py` so existing CPU ledger jaxprs are untouched).

On CUDA/PTX and aggressive CPU codegen, XLA/LLVM may fuse multiply-adds (FMA) or algebraically
fold error-recovery differences `(s - a)` and `(t - total) - y`. `gpu_eft.py` wraps every
intermediate binary64 operation in `jax.lax.optimization_barrier` when executing under JAX (and
runs exact IEEE-754 binary64 arithmetic directly under NumPy):

- `two_sum(a, b)` and `two_diff(a, b)`: Knuth error-free transformations returning `(s, e)` with
  `s + e == a ± b` identically.
- `kahan_add(total, err, value)`: FMA-immune Kahan compensated addition preserving exact
  round-to-nearest-even compensation `err = (t - total) - y`.
- `two_word_add(hi, lo, value)` and `two_word_pair_add(a, b)`: renormalized double-double
  accumulators safe under arbitrary magnitude ordering and sign cancellation.
- `compensated_accumulate` and `LedgerAccumulatorState` / `accumulate_ledger_step`: sequential
  `jax.lax.scan` accumulation for state increments, two-word concentration exposure `(hi, lo)`,
  and heat/work/bath ledgers closing to `< 1e-13 pJ`.

## 3. Buffered Electrochemistry, Warm-Started Motor Newton, and Secant Heat

Module: `src/cells/registry/buffered_proton_composition.py`.

- **Buffered H⁺ equilibrium (`buffered_free_proton_single`, `buffered_proton_state`)**:
  cancellation-free closed-form monoprotic root of `h + B_tot * h / (h + K_d) = H_tot` across both
  `K_d + B_tot >= H_tot` and `K_d + B_tot < H_tot`, paired with pH and proton-motive drive.
- **Membrane capacitor voltage (`membrane_capacitor_voltage`)**:
  exact `Q = C * delta_psi` summing both bulk pool charge shifts and intracellular/signaling
  species valence charge (`unit_to_mM * sum_j z_j (c_j - c0_j)`) with FMA-immune EFT sums.
- **Warm-started multi-shaft motor-group solver (`MotorGroupSpec`, `solve_motor_group_newton`)**:
  solves the coupled load-velocity balance for any configurable shaft count `N >= 1` partitioned
  into `cw` reversed and `N - cw` forward shafts:
  `w_k(j) = (R_group @ j)_k = intermediate + ln(a * (hi - j_k) / (j_k - lo))`
  using a damped-Newton iteration (`0.95` strict interior barrier step) inside `jax.lax.while_loop`.
  Warm-starting `(j0, j1, cw_cache)` from the previous step converges to binary64 fixed point in
  1–2 iterations per step while maintaining exact algebraic identity between delivered mechanical
  shaft power and fluid viscous dissipation.
- **Secant `ChannelHeat` (`mean_log`, `secant_buffered_proton_potential`, `secant_channel_heat_step`)**:
  evaluates exact per-step chemical potential averages via 2-point Gauss-Legendre quadrature
  (`xi = 0.5 ± 1 / (2 sqrt(3))`) for the buffered H⁺ pool, exact logarithmic mean `mean_log`
  (with degree-5 Taylor branch for `|dc / c| < 1e-3`) for unbuffered pools and signaling species,
  and exact midpoint capacitor voltage `V_mid = V_start + 0.5 * v_scale * dQ_total`. Because the
  electrostatic energy is quadratic in `Q` and the ideal chemical terms integrate analytically,
  world energy closes to `< 1e-13 pJ` over long trajectories.

## 4. Batched GPU Swimmer Window Execution

Module: `src/cells/execution/live_session.py`.

`BatchedSwimmerWindow` compiles one `jax.jit(jax.vmap(...))` executable that advances `B`
swimmers across multi-issue windows entirely on device without Python per-tick dispatch:

- **Exact event-boundary sub-stepping**: within every uniform physical tick `[t, edge]`, an
  on-device `jax.lax.while_loop` steps to `next_t = min(edge, next_motor_mark, arc_end)`, hitting
  exact reorientation arc expirations, rotational-diffusion issue kicks, coincident discrete motor
  marks, and field exchange boundaries.
- **Discrete multi-shaft state & bundle disruption (`DiscreteMotorBundleState`)**: tracks 3D
  position/heading/tangent, per-shaft CW/CCW tokens, reorientation arcs, exponential per-shaft
  bundle disruption relaxation (`disrupt_tau_s`, `recover_tau_s`), and disruption-modulated
  reorientation angle gain.
- **Four neutral issue policies (`select_issue_command`, `PiecewiseChebyshevLookup`)**:
  1. `linear` (`0`): applies live proposed per-shaft switching rates.
  2. `direct` (`1`): holds baseline reference switching rates.
  3. `filtered` (`2`): applies caller-supplied per-issue command schedules.
  4. `lookup` (`3`): evaluates an on-device 16-knot piecewise degree-5 barycentric Chebyshev
     interpolant (3 log-concentration panels with weights `[0.5, -1, 1, -1, 1, -0.5]`) in log-odds
     space with exact knot hits and a constant-knot fast path.
- **Zero-recompile runtime field geometries (`WorldFieldParams`)**: analytical sigmoidal slopes,
  diffusing/drifting Gaussian bands, and 3D continuum concentration grids are passed as dynamic
  JAX array arguments so switching field geometry never retriggers XLA compilation
  (`compile_count == 1`).

## 5. Verification

Unit and hardware verification live in
`tests/unit/test_gpu_swimmer_gates.py`,
covering:
- FMA-immune EFT accuracy on adversarial sequences (CPU & GPU),
- buffered H⁺ root accuracy, capacitive voltage with signaling valence, warm-started Newton
  1–2 iteration convergence across configurable shaft counts, and `< 1e-13 pJ` secant energy
  closure,
- `PiecewiseChebyshevLookup` accuracy and `DiscreteMotorBundleState` exact event boundaries,
- all 4 issue policies and `compile_count == 1` across multiple dynamic `WorldFieldParams`
  geometries,
- fail-closed deterministic GPU refusals on all lifted gates (`LiveMotorSession`,
  `buffered_proton_composition`, `continuum_field_exchange@1`, all four `transporter.py`
  rotor extensions, `cell_growth@1`, and `moving_slot_division@1`) when
  `--xla_gpu_deterministic_ops=true` is missing or conflicting, plus FMA-immune `_exact_split`
  zero-sum conservation across adversarial fractions under NumPy and `jax.jit`, and
- real NVIDIA L4 GPU vs CPU parity (`pos_err < 1e-12`, `world_energy_closure_pJ < 1e-13`) plus
  end-to-end deterministic GPU `LiveMotorSession` + `continuum_field_exchange@1`, combined
  coupled-rotor + scheduled-control + `serial_loaded` + buffered-proton execution, and full
  5-operator growth + moving-slot division + buffered continuum + FR-89 + rotors offline
  `iter_windows(..., row_checks="device")` and online `LiveMotorSession` (`divide_cell`,
  `save_snapshot` / `load_snapshot`, `export_replay_spec`) parity and 2-run SHA-256 repeatability.
