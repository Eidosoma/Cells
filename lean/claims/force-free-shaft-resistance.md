<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Eliminating a force-free body preserves positive shaft resistance and power

The shaft Schur complement of a symmetric positive-definite resistance is positive definite. At the force-free body velocity, the full body-and-shaft power equals the power computed from the effective shaft resistance for every shaft speed.

## Assumptions

- The real resistance is symmetric positive definite in conjugate force and velocity units. The body is free of applied force and torque.
- This mechanical reduction is instantaneous. The engine comparison runs the public CPU resistance coupling used by LiveMotorSession.
- The proof assumes a supplied resistance matrix. It does not check the geometric approximation used to construct one.

## Lean proof

**Proved**

- [CellsProofs.Transport.GrandResistance.body_posDef](../CellsProofs/Transport/GrandResistance.lean#L25)
- [CellsProofs.Transport.GrandResistance.zero_body_force](../CellsProofs/Transport/GrandResistance.lean#L33)
- [CellsProofs.Transport.GrandResistance.force_free_power](../CellsProofs/Transport/GrandResistance.lean#L38)
- [CellsProofs.Transport.GrandResistance.effective_posDef](../CellsProofs/Transport/GrandResistance.lean#L47)

Proof sources [Imported Mathlib Schur-complement quadratic identity specialized to the force-free velocity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/SchurComplement.lean#L458) · [Imported Mathlib Hermitian Schur-complement equivalence](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/SchurComplement.lean#L480)

## Numerical comparison

**Checked.** One- and two-shaft public couplings recovered the independently prescribed effective matrix and body velocity, including mixed SI scales. The largest relative power difference across ten observations was below 4.45 × 10⁻¹⁶. Indefinite matrices with positive diagonal were refused.

**Engine**

[Equilibrated body and shaft solve](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/execution/live_session.py#L195) · [Public grand resistance coupling](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/execution/live_session.py#L434) · [Schur power identity](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Transport/GrandResistance.lean) · [Constrained helix measurements](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/data/grand_resistance.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/grand_resistance.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr88-force-free-resistance)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** Mechanical power at prescribed shaft speeds with the same body free of external forces and torques. A constrained helix provides measurements of individual resistance coefficients.

The primary experiment measures constrained helix coefficients. A same-preparation free-body power comparison remains open.

**Unit** N·m/s for power, mN/Hz for thrust slope, mN·m/Hz for torque slope

### rodenborn2013_helix_coefficients

A rigid model helix in viscous silicone oil at low Reynolds number. Fig. 7A–C, imposed rotation and separate towing. [Rodenborn et al. (2013)](https://doi.org/10.1073/pnas.1219831110)

- **Evidence role** descriptive

Fig. 7 gives uncertainties on the individual coefficient slopes. It supplies no error interval for freely translating body-and-shaft power.

For the illustrated helix the thrust/frequency slope is 242.6 ± 5.5 mN/Hz and the shaft-corrected torque/frequency slope is 11.2 ± 0.4 mN·m/Hz. The second cross coefficient follows from an assumed reciprocity relation. Power for a force-free helix–body pair was unmeasured. [Dataset manifest](../checks/data/grand_resistance.json) · [Comparison verdict](../PROGRESS.md#fr88-force-free-resistance)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
