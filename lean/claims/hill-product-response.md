<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Bounds, sensitivity and separability of a Hill-product transfer factor

At positive concentrations, a finite product of activating and inhibiting Hill reads lies in (0, 1]. Each log-coordinate derivative is the slope of that read alone. A fixed background and two independently varied inputs obey the four-corner product identity.

## Assumptions

- All active reads use positive half-saturations and positive real Hill exponents. Positive free concentrations use the same mM scale as the half-saturations.
- The sensitivities hold with the other log coordinates fixed. If multiple reads share a physical species, changing that species varies each of its reads.
- A zero-concentration read is evaluated by the power-form extension. A physical channel-opening comparison additionally assumes a constant scale and separable calcium and IP₃ responses within each preparation.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.HillProduct.positive_concentration](../CellsProofs/Chemistry/HillProduct.lean#L55)
- [CellsProofs.Chemistry.HillProduct.zero_concentration](../CellsProofs/Chemistry/HillProduct.lean#L75)
- [CellsProofs.Chemistry.HillProduct.zero_activation_product](../CellsProofs/Chemistry/HillProduct.lean#L80)
- [CellsProofs.Chemistry.HillProduct.logResponse_nonpos](../CellsProofs/Chemistry/HillProduct.lean#L86)
- [CellsProofs.Chemistry.HillProduct.scalar_bounds](../CellsProofs/Chemistry/HillProduct.lean#L89)
- [CellsProofs.Chemistry.HillProduct.product_eq](../CellsProofs/Chemistry/HillProduct.lean#L93)
- [CellsProofs.Chemistry.HillProduct.product_bounds](../CellsProofs/Chemistry/HillProduct.lean#L97)
- [CellsProofs.Chemistry.HillProduct.read_sensitivity](../CellsProofs/Chemistry/HillProduct.lean#L114)
- [CellsProofs.Chemistry.HillProduct.product_sensitivity](../CellsProofs/Chemistry/HillProduct.lean#L123)
- [CellsProofs.Chemistry.HillProduct.slope_bounds](../CellsProofs/Chemistry/HillProduct.lean#L135)
- [CellsProofs.Chemistry.HillProduct.four_corners](../CellsProofs/Chemistry/HillProduct.lean#L152)

Direct proof subject `cells.transfer_factor.hill_product_factor@1`

Proof sources [Mathlib real powers imported for the positive concentration and zero specializations](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Pow/Real.lean#L46) · [Mathlib Real.exp_sum imported for the finite response](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L214) · [Mathlib bounds on finite products imported for the unit interval](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Ring/Finset.lean#L51-L61) · [Pinned grn-lean monotone and antitone Hill proofs, specialized in the optional check](https://github.com/marpaia/grn-lean/blob/070ba8da6a09bdc4b0550396c61611668768bc0b/GRN/Dynamics/Sensor.lean#L30-L69) · [Cells optional specialization for a fixed background](../checks/hill/Response.lean)

Uses [A regulated channel approaches its held-dose plateau without overshoot](regulated-state-response.md)

## Numerical comparison

**Checked.** Seven mixed-read compiled controls matched the independent 90-digit power form for the value, log value and per-read slopes, including fractional exponents, zero, saturation, underflow and padding. Positive finite-coordinate automatic derivatives matched. Three isolated zero reads returned 0, 1 and 1. At both experimental grids the compiled tissue host gave a ratio of gains within 4 × 10⁻¹⁶ of one.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.transfer_factor.hill_product_factor@1`

[Log product, factor and log sensitivities](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/laws/reactions/hill_product_factor.py#L51) · [Host reads each concentration from amounts and volume](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/src/cells/kinds/species_condition.py#L265) · [Resolved tissue and routed concentration fixture](https://github.com/Eidosoma/Cells/blob/8bf7217a4b8740a871254177c89c5d2042b50342/tests/unit/test_species_condition_kind.py#L126) · [Finite-product and four-corner proofs](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/CellsProofs/Chemistry/HillProduct.lean) · [Two channel-opening comparisons](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/data/hill_product_interaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/checks/hill/product.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f0b7267b386d2f952adc7636d236f838960065f1/lean/PROGRESS.md#hill-product-response)

[Tested engine 8bf7217a4b87](https://github.com/Eidosoma/Cells/commit/8bf7217a4b8740a871254177c89c5d2042b50342) · [Evidence checkpoint f0b7267b386d](https://github.com/Eidosoma/Cells/commit/f0b7267b386d2f952adc7636d236f838960065f1)

## Biological evidence

**Mixed.** Steady channel open probability across two IP₃ levels at each of two calcium levels, read as within-preparation fold changes.

- [Within a preparation, a fixed IP₃ factor multiplies the calcium response of total channel open probability.](../WET_LAB_EVIDENCE.md#pair-ip3-calcium-separable-opening) · Challenged by both studies

Two independent channel preparations showed larger IP₃ gains at the higher calcium level. The published central values depart from the fixed-product prediction for the whole open probability. The engine law explicitly assumes independent reads.

**Unit** open probability (fraction); concentrations in µM

### kaftan1997_ip3_ca_grid

Canine cerebellar channels in bilayers, 0.2 and 2 µM IP₃ at 0.10 and 0.30 µM free calcium. Fig. 2 markers, with nominal calcium levels from Fig. 1A–B [Kaftan, Ehrlich and Watras (1997)](https://doi.org/10.1085/jgp.110.5.529)

- **Evidence role** descriptive
- **Observed** 0.026 open probability (fraction); concentrations in µM
- **Predicted** 0.00405 open probability (fraction); concentrations in µM

Approximate marker means and SEM, five experiments per IP₃ series. The paper describes a correction for between-channel maximum opening. The four observations have no reported joint covariance.

The measured IP₃ gain rose from about 1.69 to 10.83. The three-corner prediction for the last open probability was 0.00405 against about 0.026. [Dataset manifest](../checks/data/hill_product_interaction.json) · [Comparison verdict](../PROGRESS.md#hill-product-response)

### vais2012_ip3_ca_grid

Rat type-3 channel nuclear patches, 2.0 and approximately 5.2 µM cytoplasmic calcium. Approximate probability means were 0.44/0.67 and 0.26/0.73. Fig. 1C, 3 and 10 µM IP₃ series at 70 nM luminal calcium [Vais et al. (2012)](https://doi.org/10.1085/jgp.201210804)

- **Evidence role** descriptive
- **Observed** 0.73 open probability (fraction); concentrations in µM
- **Predicted** 0.39590909090909093 open probability (fraction); concentrations in µM

SEM and 44/130/7/17 analyzed current traces. The 130-trace SEM is obscured. The higher calcium level is a shared graph coordinate. A formal interval on the gain ratio is unavailable.

The measured IP₃ gain rose from about 1.52 to 2.81. The three-corner prediction was about 0.40 against 0.73. [Dataset manifest](../checks/data/hill_product_interaction.json) · [Comparison verdict](../PROGRESS.md#hill-product-response)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
