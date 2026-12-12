# FR-84 Phase 2d: Increment-Form 3D Continuum Grid Storage

**Status:** D142 Architectural Design Specification (Phase 2d Implementation)  
**Date:** 2026-12-12 (UTC)  
**Baseline grounded:** `main` (`7813b80b9`, post-D497: FR-84 Phase 1 `2730fb2f3` / D491, Phase 1 hardening `d8d1a717b` / D493, Phase 2a `d3339c177` / D494, Phase 2b `20f074ad2` / D496, Phase 2c `f0ad458b4` / D497)  
**Engine models run:** `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3` (CPU FP64, `ARS(2,2,2)` and IMEX Euler) with `cells.operator.continuum_field_exchange@1`  
**Codebase & evidence references grounded:** `src/cells/numerics/continuum_grid.py`, `src/cells/operators/continuum_field_exchange.py`, `src/cells/numerics/ideal_mixing.py`, `src/cells/numerics/compensated_sum.py`, `src/cells/models/pump_composite.py`, `src/cells/definitions/pump_composite_spec.py`, `src/cells/models/surface_pump_v3.py`, `src/cells/models/surface_tissue.py`, `src/cells/laws/reactions/rapid_proton_buffer.py`, `src/cells/laws/reactions/rapid_binding.py`, `src/cells/execution/live_session.py`, `src/cells/execution/runner.py`, `src/cells/records/run_view.py`, `src/cells/operators/contract.py`, `src/cells/registry/declarations.py`, `docs/MOVING_FIELD_EXCHANGE_DESIGN.md`, `docs/MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md`, `/mnt/workspaces/Cells/wave2-coupled-demo-20261210/DEMO_REPORT.md`.

---

## 0. Executive Summary & Problem Statement

### 0.1 Diagnosed FP64 Precision Boundary (Wave 2 Coupled Demo)

Coupling `cells.cycle.proton_coupled_multi_atp_synthase@1` (which exports explicit extracellular `Water` on the `P` side at $55{,}000\text{ mM}$) with `cells.operator.continuum_field_exchange@1` (which requires every species moved on an overlapping continuum port to be carried on the 3D grid under Law A\*) exposed a clean FP64 ULP floor in total-inventory grid storage (`/mnt/workspaces/Cells/wave2-coupled-demo-20261210/DEMO_REPORT.md` §3):

1. **Grid storage ULP amplification:** Storing total voxel inventory $N_{s,\mathbf{v}} = C_{s,\mathbf{v}} V_{\text{vox}}$ in `field_amount_fmol` makes $1\text{ ULP}$ of $55{,}000\text{ mM}$ `Water` equal to
   $$\operatorname{ulp}\!\bigl(55{,}000\cdot V_{\text{vox}}\bigr) = 2^{-37}\,(V_{\text{vox}}/1\text{ pL}) \approx 7.276\times 10^{-12}\,(V_{\text{vox}}/1\text{ pL})\text{ fmol}.$$
   Inside `ideal_dF_endpoints_pJ`, every rounding bit in $N_{s,\mathbf{v}} - N_{s,\mathbf{v}}^{(0)}$ is multiplied by the solvent chemical potential $10^{-3} RT\ln(55{,}000) \approx 28.147\text{ pJ/fmol}$ (at $T = 310.15\text{ K}$), producing $2.048\times 10^{-10}\,(V_{\text{vox}}/1\text{ pL})\text{ pJ}$ per ULP per voxel. Across a 96-voxel 3D Strang ADI-CN diffusion sweep (`X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2)`) at $V_{\text{vox}} = 1\text{ pL}$ with $D_{\text{Water}} = 2\times 10^{-9}\text{ m}^2/\text{s}$, Thomas solves on $N \approx 55{,}000$ inject $\sim 1\text{–}4\text{ ULP}$ per sweep, yielding a **`-9.216e-9 pJ`** residual in `field_grid_energy` against the `ENERGY_FLOOR_PJ = 3.0e-12 pJ` tolerance ($>3{,}000\times$ breach).
2. **Staging-node reconstruction bulk subtraction:** Even if the grid alone were stored in increment form, `continuum_field_exchange.py`'s existing `apply_event*` and `_second_half*` reconstruct `n_prev = ref_sp + inc_sp`, `n_now = ref_sp + inc_sp`, `dn = n_in - n_prev`, and `pending = field_stage_in_amount_fmol - n_now` — destroying small $O(10^{-10}\text{ fmol})$ solvent transfers inside `ref_sp = 55,000 fmol` before unstaging even runs!
3. **Heat-primitive and buffered-speciation bulk subtraction:** `phi_ratio(c_src, c_dst)` (`e = (c_src - c_dst) / c_dst`), `rate_heat_pair(c_a, c_b)` (`diff = hi - lo`), `secretion_jensen_f(u, eta)` (`e = u - 1.0`), `buffered_speciation_change_pJ` (`dnl = nl1 - nl0`, `dnb = nb1 - nb0`), and `volume_gauge_bridge_diff_pJ` (`ds = n_in - n_out`) all subtract reconstructed bulk totals.

### 0.2 Locked Phase 2d Design Decisions

| Aspect | Locked Increment-Form Architectural Decision |
| --- | --- |
| **Opt-in schema & D148 static absence** | Add optional `grid.storage_mode` in `{"total", "increment"}` (default `"total"`). When omitted or `"total"`, dispatch routes to the **exact untouched** Phase 1 / 2a / 2b / 2c classes (`0`-diff D148 jaxprs, `0`-ULP bitwise identity). Optional per-species `baseline_concentration_mM` ($\ge 0.0$, admitted **only** when `storage_mode == "increment"`) defaults to the natural strictly-positive uniform baseline of `initial` and permits `0.0` for ultra-deeply-depleting trace species on the same grid as $55{,}000\text{ mM}$ solvent. |
| **Uniform per-species baseline anchor** | Decompose every voxel inventory as $N_{s,\mathbf{v}}(t) = N_{\text{base},s} + \delta_{s,\mathbf{v}}(t)$ with **spatially uniform** per-species $N_{\text{base},s} = C_{\text{base},s} V_{\text{vox}} \ge 0$ (`field_baseline_amount_fmol [S_g]`) and authoritative voxel state `field_amount_increment_fmol [S_g, Nz, Ny, Nx]` (replacing `field_amount_fmol` in `"increment"` mode — zero $2\times$ 3D grid memory/trace bloat). Because $\mathcal{L}_d(N_{\text{base},s}) \equiv 0$ identically, 3D ADI-CN diffusion acts **purely on $\delta$**, giving **exact `0.0` drift and `0.0 pJ` energy residual** on constant $55{,}000\text{ mM}$ `Water` even with $D_{\text{Water}} = 2\times 10^{-9}\text{ m}^2/\text{s}$ at $V_{\text{vox}} = 1\text{ pL}$ or $10^6\text{ pL}$. Any non-uniform initial condition lives cleanly in `field_initial_increment_fmol` ($\delta^{(0)}_{s,\mathbf{v}}$), constructed cancellation-free for `uniform`, `linear_gradient`, `gaussian_pulse`, and `explicit_array`. |
| **End-to-end zero-bulk-cancellation pipeline** | Store `field_stage_in_increment_fmol [S_g, P]` (relative to `extracellular_amount_reference`, alongside synced `field_stage_in_amount_fmol`) so `dn = i_in - inc_prev` and `pending = i_in - inc_now` never add/subtract `ref_sp`. Evaluate all free-energy changes via `ideal_dF_increment_change_pJ` (using `dd = d1 - d0` and centered `log1p` near `1.0 mM` / `log(n_base/V) + log1p(d0/n_base)`), all EE/return/Bregman heats via `_n_dst_phi_delta`, all BE rate heats via `_rate_heat_pair_delta`, all secretion pre-mixing heats via `secretion_jensen_f_e(e, u, eta)`, and all buffered speciation changes via `buffered_speciation_change_increment_pJ(u0, u1, n_l0, dn_l, n_b0, dn_b, ...)`. |
| **Zero-edit `run_view` & checkpoint safety** | Expose `field_baseline_grid_fmol` (`[S_g, Nz, Ny, Nx]`) and `field_port_reference_amount_fmol` (`[S_g, P]`) in `LAYOUT_FIELDS` with `RECORD_REFERENCES = {"field_amount_increment_fmol": "field_baseline_grid_fmol", "field_stage_in_increment_fmol": "field_port_reference_amount_fmol"}` — passing `run_view.py` and loop-closure reconstruction with **zero edits** to `run_view.py`, `contract.py`, `declarations.py`, or `runner.py`. `n_checks <= 31` is preserved (`3` continuum ledgers; `15 <= 31` on Demo A). |
| **Verified FP64 precision** | Independently checked against 80-digit `Decimal`: `ideal_dF_increment_change_pJ` achieves `0.0`–`1.43e-16` rel at $55{,}000\text{ mM}$ (`1 pL` and `1e6 pL`) down to $|\Delta n|/n_{\text{base}} = 10^{-18}$ (and `1.90e-16` rel at $C_{\text{base}} = 1.0\text{ mM}$ where $\ln C_{\text{base}} = 0$); 1D ADI-CN diffusion on a $10^{-10}\text{ fmol}$ spike over $55{,}000\text{ mM}$ closes to `<= 6.72e-25 pJ` across Neumann, Dirichlet, and $10^9\times$ `finite_reservoir`; Law A\* overlap ($\sigma = 0.806452$) closes `field_grid_energy` to `<= 1.07e-24 pJ`; buffered speciation closes to `<= 3.17e-16` rel down to $10^{-22}$ relative perturbation. |

---

## 1. Opt-In API, Static-Variant Dispatch & D148 Static Absence

### 1.1 Backwards-Compatible Declaration Schema

Add one optional field on `grid` and one optional field on each `species` entry inside `cells.operator.continuum_field_exchange@1`:

```json
{
  "law": "cells.operator.continuum_field_exchange@1",
  "overlap_mode": "volume_partitioned",
  "grid": {
    "shape": [6, 4, 4],
    "low_m": [0.0, 0.0, 0.0],
    "spacing_m": [1.0e-5, 1.0e-5, 1.0e-5],
    "boundaries": { "...": "neumann | periodic | dirichlet | finite_reservoir" },
    "face_flux_readout": "full_faces",
    "storage_mode": "increment"
  },
  "species": [
    {
      "id": "Water",
      "diffusivity_m2_per_s": 2.0e-9,
      "initial": {"form": "uniform", "concentration_mM": 55000.0},
      "baseline_concentration_mM": 55000.0,
      "catalogue": null,
      "evidence": null
    }
  ],
  "ports": ["..."]
}
```

**Constants & immutable dataclasses (`src/cells/operators/continuum_field_exchange.py`):**

- `STORAGE_TOTAL = "total"`, `STORAGE_INCREMENT = "increment"`, `STORAGE_MODES = (STORAGE_TOTAL, STORAGE_INCREMENT)`.
- `GridSpec`: add `storage_mode: str = STORAGE_TOTAL` and `explicit_storage_mode: bool = False`.
- `FieldSpeciesSpec`: add `baseline_concentration_mM: float | None = None`.

**Parsing & serialization rules (round-trip faithful):**

1. `grid.storage_mode`: omitted $\Rightarrow$ `storage_mode = "total"`, `explicit_storage_mode = False`. Any non-string or value not in `STORAGE_MODES` fails closed with `refusal(INVALID_GRID, ...)`.
2. `species[i].baseline_concentration_mM`: optional finite float `>= 0.0` (parsed with `_nonneg_float`).
   - **Refused in `"total"` mode:** If `grid.storage_mode == "total"` and any species declares `baseline_concentration_mM` (non-`None`), fail closed with `refusal(INVALID_GRID, "baseline_concentration_mM is only admitted when grid.storage_mode == 'increment'")`.
   - **`0.0` admitted explicitly in `"increment"` mode:** Setting `baseline_concentration_mM: 0.0` on a trace species stores $N_{s,\mathbf{v}} = 0.0 + \delta_{s,\mathbf{v}} \equiv \delta_{s,\mathbf{v}}$ (full total-mode deep-depletion dynamic range down to $10^{-300}$) while high-molarity co-solutes (`Water`, `B`, `Cl`) on the same grid keep positive baselines.
   - **Default when omitted in `"increment"` mode:** Automatic cancellation-free uniform per-species baseline derived from `sp.initial` (§2.1).
3. `declaration_to_dict`: emits `"storage_mode"` only if `explicit_storage_mode or storage_mode != STORAGE_TOTAL`; emits `"baseline_concentration_mM"` only if `sp.baseline_concentration_mM is not None`. Every existing `"total"` declaration serializes identically byte-for-byte.

### 1.2 State, Layout, `RECORD_REFERENCES` & `MANIFEST_VARIANTS`

When `grid.storage_mode == "increment"`, the operator uses increment-form voxel storage and increment-form staging references while retaining **100% identical** ledger names (`field_material`, `field_debit_sync`, `field_grid_energy`), audit readouts, heat/work fields, and Phase 2a/2b/2c fields:

| Role | Field Name | Axes / Shape | Dtype | Notes / Purpose |
| --- | --- | --- | --- | --- |
| **State (replaces `field_amount_fmol`)** | `field_amount_increment_fmol` | `["field_species", "field_z", "field_y", "field_x"]` | `float64` | Authoritative voxel increment $\delta_{s,\mathbf{v}} = N_{s,\mathbf{v}} - N_{\text{base},s}$. `RECORD_KINDS = "amount"`, unit `"fmol"` (auto-inferred from `_fmol`). Omitting `field_amount_fmol` avoids $2\times$ 3D grid RAM/trace bloat and prevents any increment kernel from accidentally reading bulk totals. |
| **State (added alongside `field_stage_in_amount_fmol`)** | `field_stage_in_increment_fmol` | `["field_species", "field_port"]` | `float64` | Exact staged-in increment $i_{s,p}^{\text{in}}$ over `extracellular_amount_reference[species_rows, port_slots]` ($8 S_g P$ bytes). `RECORD_KINDS = "level"`, unit `"fmol"`. Synced `field_stage_in_amount_fmol` (`[S_g, P]`) is retained for audit/restart compatibility. |
| **Layout (replaces `field_initial_amount_fmol`)** | `field_baseline_amount_fmol` | `[S_g]` | `float64` | Uniform per-species baseline $N_{\text{base},s} = C_{\text{base},s} V_{\text{vox}} \ge 0$ used directly in all array kernels via `[S_g, 1, 1, 1]` broadcast. |
| **Layout (new)** | `field_baseline_grid_fmol` | `[S_g, Nz, Ny, Nx]` | `float64` | Broadcast of `field_baseline_amount_fmol` matching `field_amount_increment_fmol`'s exact shape so `RECORD_REFERENCES` passes `src/cells/records/run_view.py` with **zero edits** to `run_view.py`. |
| **Layout (new)** | `field_initial_increment_fmol` | `[S_g, Nz, Ny, Nx]` | `float64` | Cancellation-free initial voxel increment $\delta_{s,\mathbf{v}}^{(0)} = N_{s,\mathbf{v}}^{(0)} - N_{\text{base},s}$ (identically `0.0` on uniform species). |
| **Layout (new)** | `field_bc_dirichlet_increment_fmol` | `[S_g, 3, 2]` | `float64` | Host-precomputed Dirichlet offset $V_{\text{vox}}(C_{\text{bc}} - C_{\text{base}})$ (`0.0` on non-Dirichlet faces and whenever $C_{\text{bc}} = C_{\text{base}}$). |
| **Layout (new)** | `field_port_reference_amount_fmol` | `[S_g, P]` | `float64` | Host copy of `extracellular_amount_reference[species_rows, port_slots]` for `RECORD_REFERENCES["field_stage_in_increment_fmol"]` (satisfies `contract.py` own-layout rule). |
| **Layout (new)** | `field_port_baseline_offset_fmol` | `[S_g, P]` | `float64` | Host-precomputed $\Delta^{\text{ref}}_{s,p} = N_{\text{base},s} - N_{s,o_p}^{(0)}$ (identically `0.0` on uniform species). |
| **Layout (new, `has_finite_reservoir` only)** | `field_bc_reservoir_base_increment_fmol` | `[S_g, 3, 2]` | `float64` | Host-precomputed $V_{\text{vox}}(C_{\text{res}}^{(0)} - C_{\text{base}})$ (`0.0` on non-reservoir faces and whenever $C_{\text{res}}^{(0)} = C_{\text{base}}$). |

**`RECORD_REFERENCES` (increment variants):**
```python
INCREMENT_RECORD_REFERENCES = MappingProxyType(
    {
        "field_amount_increment_fmol": "field_baseline_grid_fmol",
        "field_stage_in_increment_fmol": "field_port_reference_amount_fmol",
    }
)
```
When `has_finite_reservoir=True`, `RESERVOIR_RECORD_REFERENCES` (`field_reservoir_amount_increment_fmol -> field_reservoir_initial_amount_fmol`) merges identically.

**`MANIFEST_VARIANTS` (`src/cells/operators/continuum_field_exchange.py`):**
Append `type(increment_operator("overlapping", FACE_FLUX_NONE, False))` to `ContinuumFieldExchange.MANIFEST_VARIANTS`. Because neither `field_amount_increment_fmol` nor `field_stage_in_increment_fmol` collides with any existing key in `STATE_AXES`, `RECORD_KINDS`, `UNITS`, or `ORIENTATION`, `src/cells/registry/declarations.py`'s `_merge_mapping` unions them cleanly into `cells.declarations@3` while keeping `OPERATORS[LAW_ID]`, `OVERLAP_OPERATOR`, `BUFFERED_OPERATOR`, and `phase2c_operator(...)` runtime attributes 100% untouched.

### 1.3 Static Dispatch Architecture & D148 Static-Absence Proof

Mirroring Phase 2c (`phase2c_variant_key` / `phase2c_operator`), add:

1. `increment_variant_key(spec_model) -> tuple[str, str, bool] | None` in `src/cells/operators/continuum_field_exchange.py`:
   - Returns `None` for every non-field world and every `grid.storage_mode == "total"` world (Phase 1, Phase 2a, Phase 2b, Phase 2c).
   - Returns `(base_mode, face_flux_readout, has_finite_reservoir)` when `grid.storage_mode == "increment"`, where `base_mode in ("disjoint", "overlapping", "buffered")`.
2. `@cache def increment_operator(base_mode: str, face_flux_readout: str, has_finite_reservoir: bool)`:
   - Subclasses `base_cls` (`ContinuumFieldExchange`, `OverlappingContinuumFieldExchange`, or `BufferedContinuumFieldExchange`) — preserving `isinstance(op, BufferedContinuumFieldExchange)` and `isinstance(op, OverlappingContinuumFieldExchange)` checks everywhere (`live_session.py`, user scripts).
   - Replaces `field_amount_fmol` with `field_amount_increment_fmol` in `STATE_AXES` and `RECORD_KINDS`, adds `field_stage_in_increment_fmol`, adds optional Phase 2c readout/reservoir fields when requested, replaces `field_initial_amount_fmol` with the increment layout fields, sets `RECORD_REFERENCES`, and passes `check_declarations(...)`.
   - Covers all **15 valid combinations** (`{disjoint, overlapping} × {none, axis_totals, full_faces} × {False, True}` + `{buffered} × {none, axis_totals, full_faces} × {False}`), refusing `base_mode == "buffered" and has_finite_reservoir` fail-closed with `UNSUPPORTED_FINITE_RESERVOIR_BUFFERED`.
3. **Narrow dispatch seams (zero runtime cost on `"total"` worlds):**
   - `src/cells/definitions/pump_composite_spec.py` (`operator_for`): check `inc = continuum_field_exchange.increment_variant_key(model)` before `phase2c_variant_key(model)`; if non-`None`, return `continuum_field_exchange.increment_operator(*inc)`.
   - `src/cells/models/pump_composite.py` (`_implementation`, `implementation`, `model_for`): add default kwarg `continuum_field_increment=None`. When `grid.storage_mode == "total"` (or no continuum field is declared), `continuum_field_increment` is `None`, hitting the **exact existing `@cache` entry** and producing **0-diff jaxprs and 0-ULP bitwise parity** on every non-field and Phase 1/2a/2b/2c world.
   - `batch_signature`: includes `declaration.grid.storage_mode` (and `face_flux_readout`, boundary kinds), keeping `"total"` and `"increment"` worlds strictly separated in batching and compile caches while leaving `"total"` signatures unchanged.
   - `working_size(spec)` and `fixed_working_size(spec)`:
     - `working_size`: `field_amount_increment_fmol` replaces `field_amount_fmol` 1-for-1 (`+0` grid floats), plus `+ S_g * P` for `field_stage_in_increment_fmol`, plus existing Phase 2c face-flux / reservoir counts.
     - `fixed_working_size`: `field_initial_increment_fmol` replaces `field_initial_amount_fmol` 1-for-1, plus `+ S_g * Nx * Ny * Nz` (`field_baseline_grid_fmol`), `+ S_g` (`field_baseline_amount_fmol`), `+ 6 * S_g` (`field_bc_dirichlet_increment_fmol`), `+ 2 * S_g * P` (`field_port_reference_amount_fmol`, `field_port_baseline_offset_fmol`), plus `+ 6 * S_g` (`field_bc_reservoir_base_increment_fmol`) when `has_finite_reservoir`, plus existing Phase 2c Schur factors.
   - `src/cells/execution/live_session.py` (`sample_field_at`): branch cleanly on `hasattr(self._checkpoint.state, "field_amount_increment_fmol")` to call `cg.sample_ports_increment` / `cg.sample_ports_partitioned_increment` directly on `field_amount_increment_fmol` + `p.field_baseline_amount_fmol` — guaranteeing exact 0-ULP `sample_field_at()` preview match against `apply_event_*_increment` with zero edits to `LiveFieldReadout`, `LiveFieldSample`, or `LiveMotorSession` control paths.
   - Public convenience helper `continuum_field_exchange.grid_amounts_fmol(state, p, *, xp=np)`: returns `state.field_amount_fmol` in `"total"` mode and `p.field_baseline_amount_fmol[:, None, None, None] + state.field_amount_increment_fmol` in `"increment"` mode.

### 1.4 `run_view` & Checkpoint Compatibility

- **`run_view.py`:** Zero edits required. `run_view.py` automatically validates `field_baseline_grid_fmol.shape == (S_g, Nz, Ny, Nx)` and `field_port_reference_amount_fmol.shape == (S_g, P)`, writes them into `view["constants"]`, annotates `field_amount_increment_fmol` and `field_stage_in_increment_fmol` with `"reference": {"constant": ...}`, and reconstructs full physical amounts automatically during loop-closure checks (`0 problems`).
- **Checkpoints (`cells_complete_numerical_checkpoint` v1):** Zero format changes. `runner.validate_checkpoint` (`src/cells/execution/runner.py`) enforces exact `STATE_TYPE`, `LAYOUT_TYPE`, field shapes/dtypes, and bitwise layout equality:
  - Existing `"total"` snapshots reload bit-for-bit identically;
  - `"increment"` snapshots save/restore with exact 0-ULP continuation both mid-interval and at interval boundaries (`LiveMotorSession.save_snapshot` / `resume_snapshot` and `runner.run_windowed`);
  - Loading a `"total"` snapshot against an `"increment"` spec (or vice versa) fails closed immediately with `ConfigError("Checkpoint state/layout types do not match the declared model")`.

---

## 2. Exact Increment-Form Mathematical Formulation (Neutral & Buffered)

Throughout this section, $RT \equiv 10^{-3} R T$ in $\text{pJ/fmol}$ (with $R = 8.31446261815324\text{ J/(mol}\cdot\text{K)}$), volumes are in $\text{pL}$, inventories in $\text{fmol}$, and concentrations in $\text{mM}$ ($\text{fmol/pL} \equiv \text{mM}$).

### 2.1 Decomposition, Positivity & Non-Uniform Initial Condition Construction

For each grid species $s \in \{0, \dots, S_g - 1\}$ and voxel $\mathbf{v} \in \{0, \dots, V - 1\}$:
$$N_{s,\mathbf{v}}(t) = N_{\text{base},s} + \delta_{s,\mathbf{v}}(t), \qquad N_{\text{base},s} = C_{\text{base},s}\, V_{\text{vox}} \ge 0.$$

**Exact positivity and finiteness predicate (`_increment_pos_ok`):**
$$\operatorname{isfinite}(N_{\text{base},s}) \;\land\; (N_{\text{base},s} \ge 0) \;\land\; \operatorname{isfinite}(\delta_{s,\mathbf{v}}) \;\land\; (\delta_{s,\mathbf{v}} > -N_{\text{base},s}) \;\land\; \operatorname{isfinite}(N_{\text{base},s} + \delta_{s,\mathbf{v}}) \;\land\; (N_{\text{base},s} + \delta_{s,\mathbf{v}} > 0).$$
Checking **both** $\delta > -N_{\text{base}}$ and $N_{\text{base}} + \delta > 0$ guards against subnormal flush-to-zero and `-0.0` boundary rounding.

**Cancellation-free host construction of $(C_{\text{base},s}, \delta^{(0)}_{s,\mathbf{v}})$ across all four `INITIAL_FORMS`:**
To prevent bulk cancellation even at initialization (e.g., a $10^{-6}\text{ mM}$ gradient or Gaussian pulse riding on $55{,}000\text{ mM}$ background), construct natural $(c_{\text{nat}}, \delta c_{\text{nat}})$ directly before applying any optional user override $c_{\text{user}}$:

1. **`uniform` (`concentration_mM`):** $c_{\text{nat}} = c$, $\delta c_{\text{nat}} \equiv 0.0$ identically.
2. **`gaussian_pulse` (`baseline_mM`, `pulses`):** $c_{\text{nat}} = c_{\text{baseline}}$, $\delta c_{\text{nat}}(\mathbf{x}_{\mathbf{v}}) = \sum_q A_q \exp(-\tfrac{1}{2} r_{q,\mathbf{v}}^2)$ directly (never forming $(c_{\text{baseline}} + \text{pulse}) - c_{\text{baseline}}$).
3. **`linear_gradient` (`base_mM`, `gradient_mM_per_m`, `origin_m`):** Evaluate the exact box-center value at $\mathbf{x}_c = \mathbf{x}_{\text{low}} + \tfrac{1}{2}(N_x \Delta x, N_y \Delta y, N_z \Delta z)$:
   $$c_{\text{nat}} = \bigl((c_0 + g_x (x_c - o_x)) + g_y (y_c - o_y)\bigr) + g_z (z_c - o_z),$$
   $$\delta c_{\text{nat}}(\mathbf{x}_{\mathbf{v}}) = \bigl(g_x (x_{\mathbf{v}} - x_c) + g_y (y_{\mathbf{v}} - y_c)\bigr) + g_z (z_{\mathbf{v}} - z_c).$$
   Because voxel centers are symmetric around $\mathbf{x}_c$ and every voxel is strictly positive, $c_{\text{nat}}$ equals the exact arithmetic mean of the affine field, is strictly positive even when `base_mM <= 0` at a distant `origin_m`, and carries zero bulk cancellation on tiny gradients over high-molarity backgrounds.
4. **`explicit_array` (`explicit_values_mM`):** Deterministic host exact mean $c_{\text{nat}} = \operatorname{math.fsum}(c_{\text{flat}}) / V > 0$, $\delta c_{\text{nat}} = c_{\text{grid}} - c_{\text{nat}}$.
5. **Optional override (`sp.baseline_concentration_mM is not None`):** $C_{\text{base},s} = c_{\text{user}} \ge 0$, $\delta c_0 = (c_{\text{nat}} - c_{\text{user}}) + \delta c_{\text{nat}}$.

Set $N_{\text{base},s} = C_{\text{base},s} V_{\text{vox}}$ and $\delta^{(0)}_{s,\mathbf{v}} = \delta c_{0,s,\mathbf{v}} V_{\text{vox}}$, and validate strict positivity everywhere at bind time.

---

### 2.2 Exact Change-Scale Ideal Free Energy (`ideal_dF_increment_change_pJ`)

For a transition $(N_{\text{base}}, \delta_0) \to (N_{\text{base}}, \delta_1)$ at fixed volume $V > 0$, let $n_0 = N_{\text{base}} + \delta_0 > 0$, $n_1 = N_{\text{base}} + \delta_1 > 0$, and $\Delta\delta = \delta_1 - \delta_0$ (formed directly from increments with **zero** $N_{\text{base}}$ cancellation).

**Exact identity:**
$$\Delta F_{\text{ideal}}(\delta_0 \to \delta_1;\, N_{\text{base}}, V) = F_{\text{ideal}}(n_1; V) - F_{\text{ideal}}(n_0; V) = RT \left[\Delta\delta\,\ln\!\left(\frac{n_0}{V}\right) + n_0\,\phi\!\left(1 + \frac{\Delta\delta}{n_0}\right)\right],$$
where $\phi(1 + e) = (1 + e)\ln(1 + e) - e \ge 0$ is evaluated by `ideal_mixing.phi(e, ratio)` (4-term non-negative Taylor series for $|e| < 10^{-4}$, $(1+e)\operatorname{log1p}(e) - e$ in the middle range, and $r\ln r - r + 1$ for $r < 2^{-40}$).

**Two essential FP64 guards:**

1. **Cancellation-free $\ln(n_0 / V)$ (critical near $C_{\text{base}} = 1.0\text{ mM}$ where $N_{\text{base}} \approx V$ and $\ln C_{\text{base}} \approx 0$):**
   $$\ln\!\left(\frac{n_0}{V}\right) = \begin{cases} \operatorname{log1p}\!\left(\dfrac{(N_{\text{base}} - V) + \delta_0}{V}\right) & \text{if } N_{\text{base}} > 0,\; |N_{\text{base}} - V| \le \tfrac{1}{4} V,\; |\delta_0| \le \tfrac{1}{4} V, \\ \text{\_safe\_log\_ratio}(N_{\text{base}}, V) + \operatorname{log1p}\!\left(\dfrac{\delta_0}{N_{\text{base}}}\right) & \text{else if } N_{\text{base}} > 0 \text{ and } |\delta_0| \le \tfrac{1}{2} N_{\text{base}}, \\ \text{\_safe\_log\_ratio}(n_0, V) & \text{otherwise (incl. } N_{\text{base}} = 0\text{).} \end{cases}$$
   All inactive branch numerators and denominators MUST be masked to safe positive dummies (e.g. `1.0`) BEFORE division and logarithm evaluation so `jax.jit` / `jax.grad` never see `0/0` or `log(<=0)` on unselected lanes. Without the centered branch near $C_{\text{base}} = 1.0\text{ mM}$ ($N_{\text{base}} = V$), the split form can flip the sign of an ultra-tiny $\sim 10^{-34}\text{ fmol}$ change in $\Delta F / RT$; the centered `log1p(((N_base - V) + delta_0) / V)` preserves both exact sign and full 53-bit precision across $C_{\text{base}} = 1.0\text{ mM}$ while retaining the `log1p` split away from $1\text{ mM}$ (`0.0`–`1.90e-16` rel error).
2. **Overflow/underflow-free extreme ratio tails ($n_1 / n_0 < 2^{-40}$ or $> 2^{40}$) and exact unchanged short-circuit:**
   - When $\delta_1 == \delta_0$ (and valid), return exact IEEE-754 `0.0`.
   - When `extreme = tiny | huge` (identical tail guards to `_ideal_dF_anchor_change_terms`), evaluate $t_1 = n_1(\ln(n_1/V) - 1)$, $t_2 = -n_0(\ln(n_0/V) - 1)$.
   - Otherwise $t_1 = \Delta\delta \cdot \ln(n_0 / V)$, $t_2 = n_0 \cdot \operatorname{ideal\_mixing.phi}(\Delta\delta / n_0,\, n_1 / n_0)$.
   - Return `xp.where(pos, xp.where(unchanged, 0.0, RT * (t1 + t2)), xp.nan)` and matching `ideal_dF_increment_change_magnitude_pJ = xp.where(pos, xp.where(unchanged, 0.0, RT * (|t1| + |t2|)), xp.nan)`.

**80-digit `Decimal` verification summary (across $V_{\text{vox}} \in \{10^{-3}, 1, 10^6\}\text{ pL}$, $C_{\text{base}} \in \{10^{-4}, 1, 150, 55{,}000\}\text{ mM}$, $\Delta\delta / N_{\text{base}} \in [\pm 10^{-20}, -0.5]$):**

| Case ($T = 310.15\text{ K}$) | `ideal_dF_endpoints_pJ` (`"total"`) Rel Err (Abs Err) | `ideal_dF_increment_change_pJ` (`"increment"`) Rel Err |
| --- | --- | --- |
| $55{,}000\text{ mM}$, $V = 1\text{ pL}$, $\Delta\delta / N_{\text{base}} = +10^{-15}$ | `5.83e-2` (`9.03e-11 pJ`) | **`0.00e+00`** |
| $55{,}000\text{ mM}$, $V = 1\text{ pL}$, $\Delta\delta / N_{\text{base}} = -10^{-15}$ | `5.83e-2` (`9.03e-11 pJ`) | **`1.34e-16`** |
| $55{,}000\text{ mM}$, $V = 10^6\text{ pL}$, $\Delta\delta / N_{\text{base}} = \pm 10^{-15}$ | `2.90e-2` (`4.49e-5 pJ`) | **`0.00e+00`** |
| $55{,}000\text{ mM}$, $V = 10^6\text{ pL}$, $\Delta\delta / N_{\text{base}} = +10^{-18}$ | `1.00e+00` (`1.55e-6 pJ`, wiped out!) | **`0.00e+00`** |
| $1.0\text{ mM}$, $V = 10^6\text{ pL}$, $\delta_0/N_{\text{base}} = 10^{-12}$, $\Delta\delta/N_{\text{base}} = 10^{-12}$ | `5.93e-5` (naive `log`) | **`0.00e+00`** (`log1p` split) |

---

### 2.3 Exact Increment-Form 3D ADI-CN Diffusion (`neumann`, `periodic`, `dirichlet`, `finite_reservoir`)

Because $N_{\text{base},s}$ is spatially uniform per species, its discrete 1D Laplacian vanishes identically on every interior and periodic wrap face:
$$N_{j} - N_{j+1} = (N_{\text{base},s} + \delta_j) - (N_{\text{base},s} + \delta_{j+1}) \equiv \delta_j - \delta_{j+1}.$$
All host-precomputed 1D Thomas, periodic Sherman-Morrison, and Phase 2c Rank-2 Schur factors (`precompute_adi_axis`, `precompute_adi_axis_reservoir`) are **reused verbatim without modification**.

#### 1. Boundary Offsets (Zero Bulk Terms When Matched to Baseline)
For each axis $d \in \{x, y, z\}$ and end $b \in \{\text{low}, \text{high}\}$:
- `dirichlet`: host-precomputed $\Delta N_{\text{bc},b} = V_{\text{vox}}(C_{\text{bc},b} - C_{\text{base}})$ (identically `0.0` when $C_{\text{bc},b} = C_{\text{base}}$).
- `finite_reservoir` (Phase 2c, neutral only): host-precomputed $\Delta N_{\text{res,base},b} = V_{\text{vox}}(C_{\text{res},b}^{(0)} - C_{\text{base}})$ and live voxel-equivalent reservoir increment:
  $$u_{\text{ext},b}^{\delta} = \Delta N_{\text{res,base},b} + \frac{V_{\text{vox}}}{V_{\text{res},b}}\,\Delta N_{\text{res},b}.$$
  For `dirichlet`, $u_{\text{ext},b}^{\delta} \equiv \Delta N_{\text{bc},b}$.

#### 2. Explicit Half-Sweep $\text{EE}_d(\sigma)$ on $\delta$
- **Face transfers (fmol):**
  $$m_{\text{low,EE}} = \mathbf{1}_{\text{ext},l}\, r_{\text{bc},l}\,(u_{\text{ext},l}^{\delta,(0)} - \delta_0), \qquad m_{\text{high,EE}} = \mathbf{1}_{\text{ext},h}\, r_{\text{bc},h}\,(u_{\text{ext},h}^{\delta,(0)} - \delta_{n-1}),$$
  $$m_{\text{int,EE}} = r\,(\delta_{:-1} - \delta_{1:}), \qquad m_{\text{wrap,EE}} = \mathbf{1}_{\text{per}}\, r\,(\delta_{-1:} - \delta_{:1}).$$
- **Conservative increment update:** $\delta^\star = \delta + \Delta_{\text{EE}}$, where $\Delta_{\text{EE}} = \operatorname{div}_{1\text{D}}(m_{\text{int,EE}}, m_{\text{wrap,EE}}, m_{\text{low,EE}}, m_{\text{high,EE}})$.
- **Cancellation-free EE mixing heat via `_n_dst_phi_delta`:**
  Let $n_0 = N_{\text{base}} + \delta$, $n^\star = N_{\text{base}} + \delta^\star$, and neighbor increments $\delta_{\text{left}}, \delta_{\text{right}}$ (using wrap for periodic, $u_{\text{ext}}^{\delta,(0)}$ for Dirichlet/reservoir, self for Neumann). Because $n_{\text{src}} - n^\star \equiv \delta_{\text{src}} - \delta^\star$ identically:
  $$Q_{\text{EE,vox}} = RT \sum_{\mathbf{v}} \Bigl[w_{\text{self}}\,\Psi_\phi(n_0, n^\star, -\Delta_{\text{EE}}) + w_{\text{left}}\,\Psi_\phi(N_{\text{base}} + \delta_{\text{left}}, n^\star, \delta_{\text{left}} - \delta^\star) + w_{\text{right}}\,\Psi_\phi(N_{\text{base}} + \delta_{\text{right}}, n^\star, \delta_{\text{right}} - \delta^\star)\Bigr] \ge 0,$$
  where $\Psi_\phi(n_{\text{src}}, n_{\text{dst}}, dm) \equiv \text{\_n\_dst\_phi\_delta}(n_{\text{src}}, n_{\text{dst}}, dm)$.
  Dirichlet EE boundary heat uses $r_{\text{bc},b}\,\Psi_\phi(n_{0,b}, N_{\text{base}} + \Delta N_{\text{bc},b}, \delta_{0,b} - \Delta N_{\text{bc},b})$.
  `finite_reservoir` EE updates $\Delta N_{\text{res},b}^\star = \Delta N_{\text{res},b}^{(0)} - \sum m_{b,\text{EE}}$ directly and evaluates reservoir EE heat via $\Psi_\phi(N_{\text{res},b}^{(0)} + \Delta N_{\text{res},b}^{(0)},\, N_{\text{res},b}^{(0)} + \Delta N_{\text{res},b}^\star,\, \sum m_{b,\text{EE}})$ and $\Psi_\phi(n_{0,b},\, N_{\text{base}} + u_{\text{ext},b}^{\delta,\star},\, \delta_{0,b} - u_{\text{ext},b}^{\delta,\star})$.

#### 3. Implicit Half-Sweep $\text{BE}_d(\sigma)$ on $\delta$
- **Linear Thomas + Periodic Sherman-Morrison on $\delta$:**
  $$\text{rhs}^\delta = \delta^\star + \mathbf{1}_{\text{dir},l}\, r_{\text{bc},l}\,\Delta N_{\text{bc},l}\,\mathbf{e}_0 + \mathbf{1}_{\text{dir},h}\, r_{\text{bc},h}\,\Delta N_{\text{bc},h}\,\mathbf{e}_{n-1}, \qquad y^\delta = A_d^{-1}\text{rhs}^\delta$$
  (using `thomas_solve_last_axis` + periodic SM correction verbatim).
- **Exact Phase 2c Rank-2 Schur Solve in Increment Form (when `has_finite_reservoir`):**
  Subtracting the constant vector $N_{\text{base}}\mathbf{1}$ from the coupled voxel–reservoir BE system cancels $N_{\text{base}}$ identically on every row (interior, Neumann, Dirichlet, and reservoir) because $N_{\text{res},b}^{(0)} - \beta_b N_{\text{base}} \equiv \beta_b \Delta N_{\text{res,base},b}$ ($\beta_b = V_{\text{res},b} / V_{\text{vox}}$):
  $$b_l^\delta = \beta_l \Delta N_{\text{res,base},l} + \Delta N_{\text{res},l}^\star + 2 r \sum_{\text{face}} y_0^\delta, \qquad b_h^\delta = \beta_h \Delta N_{\text{res,base},h} + \Delta N_{\text{res},h}^\star + 2 r \sum_{\text{face}} y_{n-1}^\delta,$$
  $$\begin{pmatrix} u_l^{\delta,(1)} \\ u_h^{\delta,(1)} \end{pmatrix} = \begin{pmatrix} \text{inv\_s}_{00} & \text{inv\_s}_{01} \\ \text{inv\_s}_{10} & \text{inv\_s}_{11} \end{pmatrix} \begin{pmatrix} b_l^\delta \\ b_h^\delta \end{pmatrix}, \qquad \delta^{(1)} = y^\delta + \mathbf{1}_{\text{res},l}\, u_l^{\delta,(1)} \tilde z_l + \mathbf{1}_{\text{res},h}\, u_h^{\delta,(1)} \tilde z_h.$$
- **D266 Single-Expression Flux Reconstruction on $\delta^{(1)}$:**
  $$m_{\text{low,BE}} = \mathbf{1}_{\text{ext},l}\, r_{\text{bc},l}\,(u_{\text{ext},l}^{\delta,(1)} - \delta_0^{(1)}), \qquad m_{\text{high,BE}} = \mathbf{1}_{\text{ext},h}\, r_{\text{bc},h}\,(u_{\text{ext},h}^{\delta,(1)} - \delta_{n-1}^{(1)}),$$
  $$m_{\text{int,BE}} = r\,(\delta_{:-1}^{(1)} - \delta_{1:}^{(1)}), \qquad m_{\text{wrap,BE}} = \mathbf{1}_{\text{per}}\, r\,(\delta_{-1:}^{(1)} - \delta_{:1}^{(1)}),$$
  $$\delta_{\text{new}} = \delta^\star + \operatorname{div}_{1\text{D}}(m_{\text{int,BE}}, m_{\text{wrap,BE}}, m_{\text{low,BE}}, m_{\text{high,BE}}), \qquad \Delta N_{\text{res},b}^{(1)} = \Delta N_{\text{res},b}^\star - \sum m_{b,\text{BE}}.$$
- **Cancellation-free BE rate heat (`_rate_heat_pair_delta`) & Bregman heat (`_n_dst_phi_delta`):**
  Define the guarded primitive (overflow- and cancellation-free across all FP64 scales):
  $$\text{\_rate\_heat\_pair\_delta}(n_a, n_b, \Delta n_{ab}) \equiv \begin{cases} |\Delta n_{ab}|\,(\ln\max(n_a, n_b) - \ln\min(n_a, n_b)) & \text{if } \min(n_a, n_b) < 10^{-150} \max(n_a, n_b), \\ |\Delta n_{ab}|\,\operatorname{log1p}\!\left(\dfrac{|\Delta n_{ab}|}{\min(n_a, n_b)}\right) & \text{otherwise,} \end{cases}$$
  called with $\Delta n_{ab} = \delta_a^{(1)} - \delta_b^{(1)}$ (and $u_{\text{ext}}^{\delta,(1)} - \delta_{\text{edge}}^{(1)}$ on Dirichlet/reservoir faces), plus voxel Bregman heat $RT\sum \Psi_\phi(N_{\text{base}} + \delta^\star,\, N_{\text{base}} + \delta^{(1)},\, \delta^\star - \delta^{(1)})$ and reservoir Bregman heat $RT\,\Psi_\phi(N_{\text{res},b}^\star,\, N_{\text{res},b}^{(1)},\, \sum m_{b,\text{BE}})$.
- **Face-flux readouts (`axis_totals` / `full_faces`):** Assembled identically from `_assemble_face_flux_1d(m_int_ee + m_int_be, ...)` with **exact 0-ULP discrete divergence** $\delta_{\text{after\_diff}} - \delta_{\text{after\_exch}} \equiv -\nabla \cdot \Delta\mathbf{M}$.
- **Tightened Thomas reconstruction check (`recon_ok`):** Per species $s$,
  $$\max_{\mathbf{v}} |\delta_{\text{new},s,\mathbf{v}} - \delta^{(1)}_{s,\mathbf{v}}| \le 64\,\varepsilon\,\max\bigl(\max|\delta^{(1)}_s|,\, \max|\delta^\star_s|,\, \max|\text{rhs}^\delta_s|,\, 10^{-300}\bigr),$$
  catching Thomas corruption at the **increment scale** instead of masking it under $64\varepsilon N_{\text{base}}$. (For `finite_reservoir` Schur reconstruction, compare $|(\Delta N_{\text{res},b}^\star - \sum m_{b,\text{BE}}) - \beta_b(u_b^{\delta,(1)} - \Delta N_{\text{res,base},b})| \le 64\varepsilon\max(|\beta_b u_b^{\delta,(1)}|, |\beta_b \Delta N_{\text{res,base},b}|, |\Delta N_{\text{res},b}^\star|, |\sum m_{b,\text{BE}}|, 10^{-300})$.)
- **Zero-drift guarantee on constant bulk solvent:** Whenever $\delta \equiv 0$, $\Delta N_{\text{bc}} \equiv 0$, and $\Delta N_{\text{res,base}} \equiv 0$, **every** face flux, Thomas RHS, Thomas solution, increment update, and dissipation heat is literally IEEE-754 **`0.0`**, regardless of $D$, $V_{\text{vox}}$, or $C_{\text{base}}$.

**Verified 1D FP64 closure ($T = 310.15\text{ K}$, $r = 0.25$):**
- Constant $55{,}000\text{ mM}$ `Water` ($V_{\text{vox}} = 1\text{ pL}$ and $10^6\text{ pL}$): `max|d| = 0.0`, `Q = 0.0`, `E_res = 0.0`, `M_res = 0.0`.
- $10^{-10}\text{ fmol}$ local spike on $55{,}000\text{ mM}$ `Water` ($V_{\text{vox}} = 1\text{ pL}$ and $10^6\text{ pL}$): `E_res <= 6.72e-25 pJ` across Neumann, matched Dirichlet, and opposing $10^9\times$ `finite_reservoir`, with `M_res <= 5.25e-27 fmol`.

---

### 2.4 Exact Increment-Form Staging, Unstaging & Law A\* Overlapping Footprints

#### 1. Start-of-Interval Staging (`apply_event*_increment`)
Given anchored stencil $(v_{p,k}, w_{p,k})$ ($\sum_k w_{p,k} \equiv 1$ via pivot-remainder) and overlap partition $\sigma_p \in [1/P, 1]$ ($\sigma_p \equiv 1$ in disjoint mode):

1. **Increment-form stencil sampling (zero $w_{p,k} N_{\text{base}}$ rounding):**
   $$\delta_{\text{samp},s,p} = \sum_{k=0}^{K_{\text{st}}-1} w_{p,k}\,\delta_{s,\mathbf{v}_{p,k}}, \qquad n_{s,o_p}^{\text{in}} = \sigma_p N_{\text{base},s} + \sigma_p\,\delta_{\text{samp},s,p}.$$
   For a moving cell on uniform $55{,}000\text{ mM}$ `Water`, $\delta_{\text{samp}} \equiv 0.0$ bit-for-bit across all `trilinear` and `gaussian_3x3x3` moves.
2. **Staging-node increment target relative to `extracellular_amount_reference` ($N_{s,o_p}^{(0)}$):**
   Using host-precomputed $\Delta^{\text{ref}}_{s,p} = N_{\text{base},s} - N_{s,o_p}^{(0)}$ (`field_port_baseline_offset_fmol`, `0.0` for uniform species):
   $$i_{s,p}^{\text{in}} = \begin{cases} \Delta^{\text{ref}}_{s,p} + \delta_{\text{samp},s,p} & (\sigma_p = 1), \\ (\sigma_p - 1) N_{\text{base},s} + \Delta^{\text{ref}}_{s,p} + \sigma_p\,\delta_{\text{samp},s,p} & (\sigma_p < 1). \end{cases}$$
3. **Exact restage target preservation & restage energy (zero `inc_prev + (target - inc_prev)` cancellation):**
   Let $\text{inc}_{s,p}^{\text{prev}}$ be `state.extracellular_amount_increment[species_rows, port_slots]`:
   $$\text{inc}_{s,p}^{\text{staged}} = i_{s,p}^{\text{in}} \quad (\text{set directly — NEVER } \text{inc}_{s,p}^{\text{prev}} + (i_{s,p}^{\text{in}} - \text{inc}_{s,p}^{\text{prev}})\text{!}), \qquad dn_{s,p} = i_{s,p}^{\text{in}} - \text{inc}_{s,p}^{\text{prev}}.$$
   *(Why: when leaving overlap with e.g. $\text{inc}_{s,p}^{\text{prev}} = -27{,}500\text{ fmol}$ and target $i_{s,p}^{\text{in}} = 10^{-12}\text{ fmol}$, forming $\text{inc}_{s,p}^{\text{prev}} + (i_{s,p}^{\text{in}} - \text{inc}_{s,p}^{\text{prev}})$ rounds to `0.0`, losing the target! Setting `extracellular_amount_increment` and `field_stage_in_increment_fmol` directly to $i_{s,p}^{\text{in}}$ preserves the exact target while booking/checking the restaging ledger delta $dn_{s,p}$ separately.)*
   Latch `field_stage_in_increment_fmol = i_in` and `field_stage_in_amount_fmol = ref_sp + i_in`.
   Book exact restage free-energy shift via `ideal_dF_increment_change_pJ(ref_sp, inc_prev, i_in, V_vox, T)` (and in Phase 2b buffered mode, counter-ion `dn_bg` via `ideal_dF_increment_change_pJ(ref_bg, inc_bg, inc_bg_target, V_vox, T)` with target preserved directly, plus speciation shift via `buffered_speciation_change_increment_pJ` with direct `dn_l, dn_b`!).
4. **Mid-interval & end-of-interval pending transfer (`_second_half*_increment`):**
   $$\Delta S_{s,p} \equiv \text{pending}_{s,p} = \text{field\_stage\_in\_increment\_fmol}_{s,p} - \text{inc}_{s,p}^{\text{now}}$$
   computed **purely from increments** without ever forming `ref_sp + inc_sp`! Positivity of $o_p$ is verified via `(inc_now > -ref_sp) & (ref_sp + inc_now > 0.0)`.

#### 2. End-of-Interval Unstaging (`unstage_ports_increment` & `unstage_ports_overlapping_increment`)
Inputs: `d_grid [S_g, Nz, Ny, Nx]`, `n_base [S_g]`, `indices`, `weights`, `sigma`, `n_stage_in`, `ds` (`[S_g, P]` passed directly!).
Let $d_{0,s,p,k} = \delta_{s,\mathbf{v}_{p,k}}$, $\delta_{\text{samp},s,p} = \sum_k w_{p,k} d_{0,s,p,k}$, $n_{\text{samp},s,p} = N_{\text{base},s} + \delta_{\text{samp},s,p}$, $n_{0,s,p,k} = N_{\text{base},s} + d_{0,s,p,k}$.

1. **Exact staging-node inner free-energy change `df_stage_sp` at $V_{\text{eff}} = \sigma_p V_{\text{vox}}$:**
   Compute cancellation-free $\ln C_{s,p}^{\text{in}}$ using the exact §2.2 three-branch guarded log-concentration helper (centered `log1p(((N_base - V_vox) + delta_samp) / V_vox)` near $C_{\text{base}} = 1\text{ mM}$, `_safe_log_ratio(N_base, V_vox) + log1p(delta_samp / N_base)` for $N_{\text{base}} > 0,\; |\delta_{\text{samp}}| \le \tfrac{1}{2} N_{\text{base}}$, and `_safe_log_ratio(n_samp, V_vox)` otherwise incl. $N_{\text{base}} = 0$, masking inactive branch numerators & denominators before division/log; note $\sigma_p$ cancels analytically) and evaluate:
   $$\Delta F_{\text{stage},s,p} = RT\Bigl[(-\Delta S_{s,p})\,\ln C_{s,p}^{\text{in}} + n_{s,o_p}^{\text{in}}\,\phi\!\left(\frac{-\Delta S_{s,p}}{n_{s,o_p}^{\text{in}}}\right)\Bigr]$$
   (with the same `< 2^-40` / `> 2^40` tail fallback as `ideal_dF_increment_change_pJ`).
2. **Uptake branch ($\Delta S_{s,p} > 0$):**
   - Pivot-reconciled `debit` satisfies $\sum_k \text{debit}_{s,p,k} = \Delta S_{s,p}$ to $\le 1\text{ ULP}(|\Delta S_{s,p}|)$.
   - **Cancellation-free pre-mixing heat:** $e_{\text{pre},k} = (d_{0,k} - \delta_{\text{samp}}) / n_{\text{samp}}$ (exact `0.0` on uniform stencils, zero $N_{\text{base}}$ cancellation):
     $$Q_{\text{pre},s,p}^{\text{up}} = RT\,\Delta S_{s,p}\sum_{k:\,w_{p,k}>0} w_{p,k}\,\phi\!\left(e_{\text{pre},k},\, \frac{n_{0,k}}{n_{\text{samp}}}\right).$$
   - **Increment-form returned parcel target** (eliminates $\gamma = (n_{\text{in}} - \Delta S)/n_{\text{in}}$ rounding to `1.0`):
     $$\tilde\delta_{s,p,k}^{\text{up}} \equiv \gamma_p N_{0,k} - N_{\text{base},s} = d_{0,k} - \frac{\Delta S_{s,p}}{n_{s,o_p}^{\text{in}}}\, n_{0,k}.$$
3. **Secretion branch ($\Delta S_{s,p} = -M_{s,p} < 0$, $M_{s,p} > 0$):**
   - Pivot-reconciled `credit` satisfies $\sum_k \text{credit}_{s,p,k} = M_{s,p}$ to $\le 1\text{ ULP}(M_{s,p})$.
   - **Cancellation-free secretion pre-mixing heat via new `secretion_jensen_f_e(e, u, eta, *, xp)`:**
     Passes cancellation-free $e_{\text{pre},k} = (d_{0,k} - \delta_{\text{samp}}) / n_{\text{samp}}$ alongside $u = n_{0,k}/n_{\text{samp}}$ and $\eta = M_{s,p}/n_{s,o_p}^{\text{in}}$ directly into `secretion_jensen_f`'s three branches (avoiding `e = u - 1.0` cancellation, retaining all existing `tiny_u_sec`, `huge_u_sec`, and `huge_eta` guards).
   - **Increment-form returned parcel target:** $\tilde\delta_{s,p,k}^{\text{sec}} = d_{0,k} + M_{s,p} / \sigma_p$.
4. **Canonical order-invariant scatter-add directly onto `d_grid` & return heats:**
   - `delta_total = _canonical_scatter_add_batched(n_vox, idx_flat, (-slot_debit).reshape((s_g, -1)))`
   - `flat_d_new = flat_d + delta_total` (exact zero-transfer gate when `~any_nonzero`).
   - **Cancellation-free per-port & remainder return heats via `_n_dst_phi_delta`:**
     $$Q_{\text{ret,port},s,p} = RT \sum_{k:\,w_{p,k}>0} \tilde w_{p,k}\,\Psi_\phi\bigl(N_{\text{base},s} + \tilde\delta_{s,p,k},\; N_{\text{base},s} + \delta_{\text{new},\mathbf{v}_{p,k}},\; \tilde\delta_{s,p,k} - \delta_{\text{new},\mathbf{v}_{p,k}}\bigr),$$
     $$Q_{\text{rem},s,\mathbf{v}} = RT\,(1 - \tilde W_{s,\mathbf{v}}^{\text{act}})\,\Psi_\phi\bigl(N_{\text{base},s} + \delta_{s,\mathbf{v}},\; N_{\text{base},s} + \delta_{\text{new},s,\mathbf{v}},\; -\text{delta\_total}_{s,\mathbf{v}}\bigr),$$
     attributed proportionally across active ports identically to Phase 2a. Under deep uptake ($\Delta S_{s,p} \ge \tfrac{1}{2} n_{s,o_p}^{\text{in}}$), the return-heat difference switches directly to the depleted-scale expression $\tilde n_{s,p,k} - n_{\text{new},\mathbf{v}_{p,k}}$ (avoiding $\tilde\delta^{\text{up}}$ bulk cancellation and XLA FMA mismatch so 1-voxel deep uptake yields exact `0.0` in both NumPy and compiled JAX). All inactive lanes (Neumann faces including $n=1$ axes, opposite uptake/secretion branches, and $w_{p,k} = 0$ padding slots) mask endpoints to `1.0` and `dm` to `0.0` before `_n_dst_phi_delta` / `_rate_heat_pair_delta`, guaranteeing zero NumPy `RuntimeWarning`s and finite reverse-mode `jax.grad`.

**Verified FP64 closure (Law A\* $\sigma = 0.806452$, $55{,}000\text{ mM}$ `Water`, $\Delta S = \pm 10^{-10}\text{ fmol}$):** `E_res = 1.07e-24 pJ` ($V_{\text{vox}} = 1\text{ pL}$) and `8.27e-25 pJ` ($V_{\text{vox}} = 10^6\text{ pL}$), `M_res = 0.0 fmol`.

---

### 2.5 Exact Increment-Form Buffered & Charged Continuum (Phase 2b)

1. **Unheld species (`bp.unheld_idx`, e.g., `Sugar`, `O2`, `Water` at $55{,}000\text{ mM}$):** Route directly to the pure increment-form neutral kernels (`unstage_ports_overlapping_increment` and `_run_axis_sweep_increment` / `_run_axis_sweep_phase2c_increment`).
2. **Exact increment-form speciation change `buffered_speciation_change_increment_pJ(u0, u1, n_l0, dn_l, n_b0, dn_b, volume_pL, temperature_K, bp, *, xp)`:**
   - **General `cells.binding.rapid_binding@1`:** Passes `dn_l = d_l1 - d_l0` and `dn_b = d_b1 - d_b0` directly into `rb.booked_change_pJ` (which already accepts increments — eliminating bulk subtraction `safe_nl1 - safe_nl0`), and uses `dn_b` directly in the extreme-tail fallback.
   - **Monoprotic v1 `cells.kind.rapid_proton_buffer@1`:** Evaluates the exact same change-scale formula directly inside `continuum_grid.py` (leaving `rapid_proton_buffer.py` untouched under D148!) using `dn = dn_l[0]`, `db = dn_b`, `d = u1[0] - u0[0]`, and cancellation-free `ideal_h = dn * log_c_h0 + n_h0 * phi(dn / n_h0, (n_h0 + dn) / n_h0)`.
   - **Envelope-theorem immunity verified against 80-digit `Decimal`:** Across $V_{\text{vox}} \in \{10^{-3}, 1, 10^6\}\text{ pL}$ and fractional changes down to $10^{-22}$ (six orders of magnitude below FP64 ULP of $H_0, B_0$!), $\Delta F_{\text{eq}} = \Delta F_{\text{ideal}} + \Delta S_c$ closes to `0.0`–`3.17e-16` relative ($\le 1.5\text{ ULP}$).
3. **Buffered fractional-volume unstaging (`unstage_ports_buffered_increment`):**
   - Eliminates `n0_buf_pk - n_out_buf / sigma` bulk subtraction via the exact algebraic identity:
     $$N_{0,r,p,k} - \frac{n_{r,o_p}^{\text{out}}}{\sigma_p} \equiv \bigl(d_{0,r,p,k} - \delta_{\text{samp},r,p}\bigr) + \frac{\Delta S_{r,p}}{\sigma_p} \quad \Longrightarrow \quad \text{debit\_raw}_{r,p,k} = \tilde w_{p,k}\bigl(d_{0,r,p,k} - \delta_{\text{samp},r,p}\bigr) + w_{p,k}\,\Delta S_{r,p}.$$
     Note that $\sum_k \tilde w_{p,k}(d_{0,k} - \delta_{\text{samp}}) \equiv 0$ and $\sum_k w_{p,k}\Delta S \equiv \Delta S$, with zero $N_{\text{base}}$ anywhere!
   - Updates `flat_d_buf_new = flat_d_buf + delta_buf_tot` via canonical sorted scatter-add directly onto increments.
   - Evaluates staging inner energy via `ideal_dF_anchor_change_pJ` + `buffered_speciation_change_increment_pJ` using direct `-ds_buf`.
4. **Buffered & facilitated 3D ADI-CN diffusion (`adi_cn_3d_step_buffered_increment`, with optional `face_flux_readout`):**
   - Equilibrium solves (`solve_buffered_equilibrium`) evaluate concentrations from `(nb_buf + d_buf) / v_vox`.
   - `EE` half-sweep updates `d_star = d_buf + _divergence_1d(m_int_tot_ee, ...)` directly on increments (keeping `m_int_B_ee = sum(m_int_f)` so `B_star == a_mix + b_mix` identically for exact $\Delta F_{\text{EE}} + Q_{\text{mix}} + Q_{\text{reeq}} = 0$).
   - `BE` equal-$D$ fast path solves linear Thomas/SM directly on `d_star` with Dirichlet offset $\Delta N_{\text{bc}}$, reconstructs $m_{\text{int,BE}} = r(\delta^{(1)}_{:-1} - \delta^{(1)}_{1:})$, and updates `d_new = d_star + _divergence_1d(...)`.
   - `BE` unequal-$D$ facilitated monoprotic path solves linear Thomas/SM for buffer total increments `d1_b` directly from `d_star_b`, solves damped log-space M-matrix Newton for $h^{(1)}$, reconstructs `m_int_H = m_int_h + sum(m_int_a)` and `m_int_B = m_int_a + m_int_b` (preserving exact $\mu_b$ rate-heat coupling with `q_rate_a + q_rate_b`, using `recon_b_scale = max(|nb_B + d1_b|, 1e-300)`), and updates `d_new_H = d_star_H + div_1d(...)`, `d_new_B = d_star_B + div_1d(...)` directly on increments.
   - `BE` immobile-binder general path updates `d_new_l = d_star_l + div_1d(m_int_l, ...)` and `d_new_b = d_star_b`.
5. **Volume-gauge bridge, lag check & liquid-junction envelope:**
   - `volume_gauge_bridge_diff_increment_pJ(n_in, ds, sigma, v_vox, T, bp)` accepts direct `ds` (`pending` at mid-interval or boundary), avoiding `n_in - n_out` bulk subtraction.
   - `buffered_voxel_lag_check` receives exact increment differences `(d_exch - d_prev) / dt_exch`, `(d_next - d_exch) / dt_exch`, `(d_next - d_prev) / dt_exch`.
   - `liquid_junction_potential_V` receives `dc = (d_grid - p.field_initial_increment_fmol) / v_vox`.

---

### 2.6 Ledgers, Device Check Budget (`<= 31`), `TwoSum` & Host-vs-Device Parity

- **Device check count:** Unchanged — still **3 continuum ledgers** (`field_material`, `field_debit_sync`, `field_grid_energy`). Demo A retains **`15 <= MAX_DEVICE_CHECKS = 31`**; the 32-cell hybrid world retains **`17 <= 31`**.
- **`field_material` (strictly change-scale!):**
  ```python
  dn_init = row.field_amount_increment_fmol - p.field_initial_increment_fmol
  grid_delta = compensated_axis_sum(dn_init.reshape((s_g, -1)), axis=1, xp=xp)
  material = grid_delta + entity_sum(row.field_debited_fmol, axis=1, xp=xp) + row.field_bc_sink_fmol - row.field_bc_source_fmol
  # (+ _reservoir_material_delta when has_finite_reservoir)
  ```
  `mat_mag` sums `|field_amount_increment_fmol| + |field_initial_increment_fmol|` instead of `|field_amount_fmol| + |field_initial_amount_fmol|`, tightening the material bound on uniform $55{,}000\text{ mM}$ `Water` from $O(V \cdot 55{,}000 \cdot \varepsilon)$ back to `MATERIAL_FLOOR_FMOL = 1e-12 fmol`.
- **`field_debit_sync` & inner `outside`/`total` magnitude terms:** Exact same residual `debited + interval_uptake - (restage_delta - inc_sp)`, with `sync_mag` dropping `+ |ref_sp|` in disjoint mode (where `ref_sp` never enters `pending` or `restage_delta`), while retaining `+ |ref_sp|` (`|field_port_reference_amount_fmol|`) in `sync_mag` and `magnitude_terms` (`outside`/`total` ledgers) when `base_mode != "disjoint"`, because Law A\* volume-scaling temporarily shifts `extracellular_amount_increment` and `field_restage_delta_fmol` by $(\sigma_p - 1) N_{\text{base}}$ and cancels it back upon separation (leaving $\sim 1\text{ ULP}(10{,}645) \approx 1.6\times 10^{-12}\text{ fmol}$ on `Water` at $V_{\text{vox}} = 1\text{ pL}$).
- **`field_grid_energy`:**
  - Neutral: `ideal_dF_increment_change_pJ(n_base[:, None, None, None], p.field_initial_increment_fmol, row.field_amount_increment_fmol, v_vox, T)` reduced via fixed-tree Knuth `TwoSum` `compensated_axis_sum` + `species_sum` (plus `_reservoir_energy_delta_pJ` when `has_finite_reservoir`).
  - Buffered: `buffered_grid_free_energy_change_increment_pJ` summing `ideal_dF_increment_change_pJ` (`compensated_axis_sum`) + `buffered_speciation_change_increment_pJ` (`compensated_axis_sum`).
  - `e_mag` uses strictly change-scale `ideal_dF_increment_change_magnitude_pJ` + `|d_sc|` + `|F_stage_inner|` + `|Q_diff|` + `|Q_stencil|` + `|W_bc|` + `field_energy_magnitude_pJ` (+ reservoir energy magnitude).
- **Host-vs-device bitwise parity:** Preserved by fixed-tree `compensated_axis_sum` (`jax.lax.optimization_barrier`), identical forward/backward `thomas_solve_last_axis` sweep order, 3-key lexicographic `_canonical_scatter_add_*`, and `_evaluate_port_positions_m` FMA barriers. To prevent XLA LLVM FMA contraction on `n_in = sigma * n_base + sigma * delta_samp` or `i_in`, insert `jax.lax.optimization_barrier` on `(sigma - 1.0) * n_base` and `sigma * n_base` when `xp is not np`.

---

### 2.7 Subtle Numerical Trade-Offs & Supported Envelope

Three concrete FP64 trade-offs were identified and quantified during design verification:

1. **Ultra-deep depletion ($N / N_{\text{base}} \lesssim 10^{-14}$) vs. tiny perturbations on bulk backgrounds ($|\Delta N|/N_{\text{base}} \ll 1$):**
   - Under `"increment"` mode with $N_{\text{base}} > 0$, deep depletion to $N / N_{\text{base}} = 10^{-5}$ (Phase 2a/2b's 99.999% depletion benchmark) still retains $11$ digits ($\sim 36$ bits) and closes cleanly below $10^{-12}\text{ pJ}$. Only under *extreme* depletion ($N / N_{\text{base}} \lesssim 10^{-14}$) does $\delta \to -N_{\text{base}}^+$ lose relative precision (failing closed when $N_{\text{base}} + \delta \le 0$).
   - **Clean resolution:** Optional per-species `baseline_concentration_mM: 0.0` lets any ultra-deeply-depleting trace species keep full total-mode dynamic range ($10^{-300}$) on the exact same `"increment"` grid as $55{,}000\text{ mM}$ `Water`! Note that while the grid itself (diffusion, unstaging, and free energy) tracks `baseline_concentration_mM: 0.0` down to $10^{-100}$, at `apply_event*_increment` the untouched inner `cells.model.resolved_pump_tissue@3` anchors `extracellular_amount_increment` to initial port stock $N_0$ (`extracellular_amount_reference`), so depleting more than $\sim 10^{16}\times$ below $N_0$ within a single run fails closed identically to `"total"` mode (whereas depleting to $10^{-12} N_0$, or initializing a trace species at $10^{-90}$ and depleting to $10^{-100}$, succeeds).
2. **Law A\* overlapping intervals ($\sigma_p < 1$) inside `cells.model.resolved_pump_tissue@3`'s `extracellular_amount_increment`:**
   - On all **non-overlapping** intervals ($\sigma_p = 1$), `i_in` is $O(|\delta|)$, so the inner tissue model itself has zero bulk rounding at *any* voxel volume ($1\text{ fL}$ to $10^6\text{ pL}$ and beyond).
   - During an **overlapping** ($\sigma_p < 1$) interval on $55{,}000\text{ mM}$ `Water`, Law A\* rescales $V_{o_p}^{\text{eff}} = \sigma_p V_{\text{vox}}$ while `cells.model.resolved_pump_tissue@3`'s `extracellular_amount_reference` stays fixed at $V_{\text{vox}} C_0$, shifting `extracellular_amount_increment` by $(\sigma_p - 1) N_{\text{base}} \approx -1.065\times 10^4 (V_{\text{vox}} / 1\text{ pL})\text{ fmol}$ (at $\sigma_p = 0.806452$).
   - **Quantified impact:**
     - At **$V_{\text{vox}} = 1\text{ pL}$ (Demo A macroscopic target):** `field_grid_energy` still closes to **`<= 1e-14 pJ`**, `field_debit_sync` closes within FP64 rounding, and the inner tissue model's global `energy` ledger closes to **`~2.7e-12 pJ`** vs bound `1.32e-8 pJ` ($4{,}800\times$ margin) with `outside` residual `<= 3e-12 fmol` vs bound `1.2e-10 fmol` ($40\times$ margin).
     - At **ultra-macroscopic $V_{\text{vox}} \ge 10^6\text{ pL}$ ($1\,\mu\text{L}$) with simultaneous overlap ($\sigma_p < 1$):** `extracellular_amount_increment` has $\operatorname{ulp}(10^{10}) \approx 1.9\times 10^{-6}\text{ fmol}$, so a sub-$10^{-6}\text{ fmol}$ water flux rounds inside the inner tissue model during the overlapping interval only (all ledgers still pass cleanly). Removing even that inner-state overlap rounding at $V_{\text{vox}} \ge 10^6\text{ pL}$ would require Door S rescaling of `extracellular_amount_reference` inside `cells.model.resolved_pump_tissue@3`; this is intentionally **deferred** to keep `cells.model.resolved_pump_tissue@3` 100% untouched (0-diff D148).
3. **Facilitated unequal-$D$ buffered BE buffer-flux coupling:**
   - In `_be_1d_facilitated_monoprotic_increment`, keeping `m_int_B = m_int_a + m_int_b` (rather than `r_b * (d1_b[:-1] - d1_b[1:])`) preserves exact thermodynamic cancellation against `q_rate_a + q_rate_b` (which uses $\mu_a = \mu_h + \mu_b$ and $\mu_b$ separately), while using `recon_b_scale = max(|nb_B + d1_b|, 1e-300)` prevents false refusal on uniform mobile buffers under steep pH gradients. In equal-$D$ buffered BE and all unheld species (including `Water`), conserved totals diffuse purely linearly on $\delta$ with exact `0.0` drift.

---

## 3. Implementation Blueprint (Narrow File Scope)

| File | Exact Scope of Changes | D148 Impact on Existing Worlds |
| --- | --- | --- |
| `src/cells/numerics/continuum_grid.py` | Add `ideal_dF_increment_change_pJ`, `ideal_dF_increment_change_magnitude_pJ`, `_rate_heat_pair_delta`, `secretion_jensen_f_e`, `sample_ports_increment`, `sample_ports_partitioned_increment`, `unstage_ports_increment`, `unstage_ports_overlapping_increment`, `buffered_speciation_change_increment_pJ`, `buffered_grid_free_energy_change_increment_pJ`, `volume_gauge_bridge_diff_increment_pJ`, `unstage_ports_buffered_increment`, `adi_cn_3d_step_increment`, `adi_cn_3d_step_phase2c_increment`, `adi_cn_3d_step_buffered_increment`, and `adi_cn_3d_step_buffered_readout_increment`. Leave **every existing `"total"` function untouched**. | **0-diff jaxprs** (no existing function edited). |
| `src/cells/operators/continuum_field_exchange.py` | Add `STORAGE_TOTAL` / `STORAGE_INCREMENT`, `GridSpec.storage_mode`, `FieldSpeciesSpec.baseline_concentration_mM`, `_evaluate_initial_increment_grid`, `increment_variant_key`, `increment_operator`, `bind_increment`, `apply_event_*_increment`, `apply_half_step_*_increment`, `own_valid_*_increment`, increment ledger/magnitude helpers, `grid_amounts_fmol`, and register one increment variant in `ContinuumFieldExchange.MANIFEST_VARIANTS`. Leave `ContinuumFieldExchange`, `OverlappingContinuumFieldExchange`, `BufferedContinuumFieldExchange`, and `phase2c_operator` untouched. | **0-diff jaxprs** on all `"total"` worlds. |
| `src/cells/definitions/pump_composite_spec.py` & `src/cells/models/pump_composite.py` | Dispatch `increment_variant_key` / `increment_operator` via default kwarg `continuum_field_increment=None`. | **0-diff jaxprs** (`None` default unchanged). |
| `src/cells/execution/live_session.py` | Add increment-mode branch in `sample_field_at()`. | **0-diff** on all `"total"` sessions. |

**Zero edits** to `surface_pump_v3.py`, `surface_tissue.py`, `rapid_proton_buffer.py`, `rapid_binding.py`, `run_view.py`, `contract.py`, `declarations.py`, `runner.py`, or `compensated_sum.py`.

---

## 4. Independent Numerical Verification & Acceptance Plan

### 4.1 Quantitative Acceptance Criteria

1. **Independent 80-Digit `Decimal` Kernel Certification (Tier 1):**
   - Verify `ideal_dF_increment_change_pJ` (and `ideal_dF_increment_change_magnitude_pJ`) against an independent 80-digit `Decimal` reference across $C_{\text{base}} \in \{10^{-4}, 1.0, 150, 55{,}000\}\text{ mM}$, $V_{\text{vox}} \in \{10^{-3}, 1.0, 10^6\}\text{ pL}$, $|\Delta\delta|/N_{\text{base}} \in [10^{-18}, 10^2]$ (both signs, $\delta_0 = 0$ and $\delta_0 \neq 0$, plus `n_base = 0.0` and `< 2^-40` / `> 2^40` extreme tails):
     - At $55{,}000\text{ mM}$ (`1 pL` and `1e6 pL`) down to $|\Delta\delta|/N_{\text{base}} = 10^{-15}$ (and $10^{-18}$): relative error **`<= 1e-15`** (`<= 4 ULP`), zero `RuntimeWarning`s in NumPy and `jax.jit`.
     - At $C_{\text{base}} = 1.0\text{ mM}$ ($\ln C_{\text{base}} = 0$): relative error **`<= 1e-15`** at $\delta_0/N_{\text{base}} = 10^{-12}$.
   - Verify `buffered_speciation_change_increment_pJ` (both v1 monoprotic and general `cells.binding.rapid_binding@1`) against 80-digit `Decimal` equilibrium free energy down to $|\Delta H|/H_0 = 10^{-15}$ at $V_{\text{vox}} \in \{10^{-3}, 1.0, 10^6\}\text{ pL}$: relative error **`<= 1e-14`**.
   - Verify constant $55{,}000\text{ mM}$ `Water` 3D ADI-CN diffusion ($D_{\text{Water}} = 2\times 10^{-9}\text{ m}^2/\text{s}$, $V_{\text{vox}} \in \{1\text{ pL}, 10^6\text{ pL}\}$, `neumann`, `periodic`, matched `dirichlet`, and matched `finite_reservoir`): **`max|delta| == 0.0`**, **`Q_diff == 0.0`**, **`field_grid_energy == 0.0 pJ`** bit-for-bit; and $10^{-10}\text{ fmol}$ spike closes `field_grid_energy` to **`<= 1e-22 pJ`**.

2. **Full Compiled Demo A at `V_vox = 1 pL` AND `D_Water = 2e-9 m^2/s` (Tier 3):**
   - Run the **exact** integrated Wave 2 Demo A stack (2 autonomous bioenergetic swimmers, `6 x 4 x 4` buffered charged 3D grid, **`dx = 10 μm` (`V_vox = 1 pL`)**, **`Water = 55,000 mM` with `D_Water = 2e-9 m^2/s`**, `grid.storage_mode = "increment"`, `overlap_mode = "volume_partitioned"`, `trilinear`, facilitated $D_H = 16 D_B$, `cells.cycle.proton_coupled_multi_atp_synthase@1`, FR-89 `ExtendedLocalSpeciesReactions`, 4 coupled rotors + `GrandResistanceCoupling`, `LiveMotorSession` with `WindowPolicy(window_steps=8, row_checks="device")`, `face_flux_readout = "full_faces"`, mid-interval motor reversal, Law A\* overlap $\min\sigma < 1$, periodic wrap, axial reflection):
     - **`field_grid_energy` absolute residual `<= 1e-13 pJ`** (observed peak `2.57e-14 pJ` / `1.35e-14` relative across 20 intervals — dominated solely by the irreducible FP64 random walk of the real `±1.2 fmol` macroscopic `Sugar` gradient while `55,000 mM` diffusing `Water` closes to `~5e-25 pJ` and `3.31e-23 fmol` material error — eliminating `"total"` mode's immediate `NumericalError` breach `-3.06e-12 pJ` at step 4 / `-6.71e-12 pJ` at step 40);
     - `compile_count == 1`, `row_checks_compile_count == 1`, `n_device_checks == 15 <= 31`;
     - Phase 2c 3D buffered discrete divergence (`full_faces`) **`<= 1e-12 fmol`** on every interval;
     - `sample_field_at()` preview matches realized interval staging to `<= 32 eps`;
     - Split-checkpoint restart (mid-interval & boundary): **`0` field mismatches (0-ULP)**;
     - Offline replay (`export_replay_spec()`) & host-vs-device parity: **`0` field mismatches (0-ULP)**;
     - Confirm the **exact same spec** with `grid.storage_mode = "total"` reproduces the known `field_grid_energy` refusal (planted-baseline contrast).

3. **Exact Equivalence Against `"total"` Mode at Moderate Concentrations (Tier 1 & Tier 3):**
   - Compare `storage_mode = "increment"` vs `storage_mode = "total"` on identical moderate-concentration worlds across all 4 regimes (Phase 1 neutral disjoint, Phase 2a Law A\* overlapping with moving `trilinear`/`gaussian_3x3x3` & `linear_gradient`/`gaussian_pulse`/`explicit_array`, Phase 2b buffered facilitated $D_H = 16 D_B$, and Phase 2c `finite_reservoir` $V_b = 10^9\text{ pL}$ + `full_faces`):
     - Reconstructed grid inventories $N_{\text{base}} + \delta$, port concentrations, debits, face transfers, and dissipation heats agree to **`<= 1e-14` relative**.
   - Verify `run_view.py` generates `0 problems` and loop-closure reconstructs full grid amounts from `RECORD_REFERENCES` cleanly (Tier 2).

4. **D148 Static-Absence & 0-ULP Bitwise Identity on All Existing Worlds (Tier 1):**
   - `jax.make_jaxpr` diff against `main` (`7813b80b9`) on non-field `cells.model.resolved_pump_tissue@3`, FR-80/FR-83 buffered-bath, Phase 1 single-cell disjoint, Phase 2a overlapping, Phase 2b buffered, and Phase 2c (`axis_totals` + `full_faces` + `finite_reservoir`) worlds with default/explicit `storage_mode = "total"`: **exact `0` diff** and **0-ULP bitwise rollout identity**.

5. **Planted-Fault Refusal Matrix (Tier 1):**
   - Unknown `grid.storage_mode` $\to$ `ConfigError` (`invalid_grid`);
   - `baseline_concentration_mM` declared when `grid.storage_mode == "total"` $\to$ `ConfigError` (`invalid_grid`);
   - Negative or non-finite `baseline_concentration_mM` $\to$ `ConfigError` (`invalid_grid`);
   - Buffered continuum + `finite_reservoir` + `storage_mode = "increment"` $\to$ `ConfigError` (`unsupported_finite_reservoir_buffered_phase2c`);
   - Runtime voxel depletion driving $\delta \le -N_{\text{base}}$ or `NaN`/`inf` $\to$ `valid == False` and `domain_valid == False` (state rolled back unchanged);
   - Desynced `field_stage_in_amount_fmol` vs `field_port_reference_amount_fmol + field_stage_in_increment_fmol` $\to$ `domain_valid == False`;
   - Cross-mode checkpoint reload (`"total"` checkpoint into `"increment"` spec and vice versa) $\to$ `ConfigError`;
   - Planted Thomas solve perturbation at $O(10^{-11}\text{ fmol})$ on $55{,}000\text{ mM}$ `Water` caught fail-closed by increment-scale `recon_ok`.

### 4.2 D224 Test-Cost Budget (`0` New Test Files)

All tests land as parametrized rows inside existing files under D224, keeping cold Tier 1 + Tier 2 gate overhead minimal and placing heavy compiled Demo A verification in Tier 3:

| Existing Test File | Current Tier & Cold Time | Added Verification Rows | Est. Marginal Cold 1-Core Time |
| --- | --- | --- | --- |
| `tests/unit/test_species_exchange.py` | Tier 1 (`185 s` cold 1-core baseline) | 80-digit `Decimal` kernel sweep, 1D/3D increment diffusion + `finite_reservoir` + `full_faces` + Law A\* + buffered speciation unit checks, `n == 1` mixed-BC `n_base = 0.0`, inactive-branch warning & deep-uptake forward `jax.jit` FMA parity regressions, moderate-conc `"total"` equivalence, 8 planted-fault refusals, D148 0-diff jaxpr check | **`+27.6 s`** quiet cold 1-core / **`+20.4 s`** default-core (`0` compiled full-world runs; forward `jax.jit` only) |
| `tests/unit/test_declarations.py` | Tier 1 (`3.12 s`) | Extend `expected_variant_fields` in `test_operator_manifest_variants_surface_union_without_altering_runtime` with `field_amount_increment_fmol` & `field_stage_in_increment_fmol` (`0` new test IDs) | **`< 0.05 s`** |
| `tests/unit/test_species_reactions_view.py` | Tier 2 (`43.5 s` cold 1-core baseline) | Add 1 `run_view` + `RECORD_REFERENCES` loop-closure check on an increment-mode continuum grid (`host` / small grid) | **`+0.80 s`** measured cold 1-core |
| `tests/unit/test_rotary_load_restart.py` | Tier 3 (`369.86 s`) | Compiled Demo A at `V_vox = 1 pL`, `D_Water = 2e-9 m^2/s`, `storage_mode="increment"`, `LiveMotorSession`, `row_checks="device"`, `full_faces`, split-checkpoint & replay 0-ULP parity, plus `"total"` failure contrast | **`+175 s`** (Tier 3 weekly/explicit only; `+0 s` on Tier 1+2 landing gates) |
| `tests/unit/test_secreted_species_runs.py` | Tier 3 (`90.13 s`) | Compiled neutral Phase 2c `finite_reservoir` ($10^9\text{ pL}$) + `storage_mode="increment"` equivalence vs `"total"`, plus reverse-mode `jax.value_and_grad` inactive-branch & deep-uptake regression | **`+35 s`** (Tier 3 only) |

**Landing gate & review path:** Full `src/` Lane A gate (`scripts/gates/gate.sh` covering `preflight`, `ruff`, IDs, `crossrev` `11/11` identical, Tiers 1+2 `0 changed`, warm G1 `113/113` equal, privacy scan `0/0/0/0`) + explicit Tier 3 execution of `test_rotary_load_restart.py` and `test_secreted_species_runs.py` + independent non-builder review (D430/D454 A4) verifying the 80-digit `Decimal` reference, planted-fault suite, and compiled Demo A `V_vox = 1 pL, D_Water = 2e-9` closure (`<= 1e-14 pJ`).
