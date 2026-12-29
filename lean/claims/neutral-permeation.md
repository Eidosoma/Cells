<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Passive neutral solute follows its concentration gradient

For a neutral solute the inward constant-field flux is the route scale times outside minus inside concentration at any voltage. With a positive scale it is inward exactly when concentration is higher outside. In a closed pair the gradient changes at rate −k times the gradient, where k is the scale times the sum of the reciprocal compartment volumes.

For donor volume fraction w, donor drop d and receiver rise a, balanced changes within ε of both readings exist exactly when |(d + a)w − a| ≤ ε. For a finite series of positive changes, one fixed volume fraction works throughout exactly when |dᵢaⱼ − dⱼaᵢ| ≤ ε(dᵢ + aᵢ + dⱼ + aⱼ) for every pair of rows.

## Assumptions

- Valence is zero. The route scale is area × permeability × opening divided by mol/fmol. Concentrations are in mM and flux is in fmol/s.
- The relaxation identity applies to two well-mixed compartments at fixed positive volumes in pL, with this route as the sole transfer of the solute.
- The volume test concerns balance alone. Starting concentrations are fixed. Each change in mM can be corrected independently by at most ε and must remain nonnegative. A series is nonempty. Treating measurements as synchronous bulk readings is conditional, and a shared calibration or baseline error requires its own model.

## Lean proof

**Proved**

- [CellsProofs.Transport.Neutral.flux_eq_fick](../CellsProofs/Transport/NeutralPermeation.lean#L14)
- [CellsProofs.Transport.Neutral.inward_iff](../CellsProofs/Transport/NeutralPermeation.lean#L18)
- [CellsProofs.Transport.Neutral.closed_pair_gradient_rate](../CellsProofs/Transport/NeutralPermeation.lean#L23)
- [CellsProofs.Transport.FiniteBathReadout.volume_weight](../CellsProofs/Transport/FiniteBathReadout.lean#L19)
- [CellsProofs.Transport.FiniteBathReadout.fits_iff](../CellsProofs/Transport/FiniteBathReadout.lean#L32)
- [CellsProofs.Transport.FiniteBathReadout.known_volumes](../CellsProofs/Transport/FiniteBathReadout.lean#L49)
- [CellsProofs.Transport.FiniteBathReadout.pair_bound](../CellsProofs/Transport/FiniteBathReadout.lean#L68)
- [CellsProofs.Transport.FiniteBathReadout.common_fraction_iff](../CellsProofs/Transport/FiniteBathReadout.lean#L85)

Direct proof subject `cells.route.passive_neutral_permeation@1`

Proof sources [Mathlib division by a positive quantity, used in the local balance proof](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1072) · [Mathlib finite extrema, imported to prove a common volume fraction exists](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Max.lean#L507-L516)

Uses [At equal voltage, junction flux follows the concentration gradient](junction-concentration-gradient.md)

## Numerical comparison

**Checked.** [D587](../PROGRESS.md#d587-caffeine) matched the direction in both caffeine records and passed reversed-gradient and equal-concentration controls. Exact fractions reproduce the conditional 0.10 mM minimum allowance for the insert. A change to one receiver value in an exactly balanced synthetic record breaks closure without flipping the signs.

Five compiled cases agreed with the independent flux within 7.11 × 10⁻¹⁵ fmol/s. In the closed tissue pair at 20 ms, the largest relative error in final compartment amount was 1.70 × 10⁻⁴ against a 5 × 10⁻⁴ tolerance.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.route.passive_neutral_permeation@1`

[Neutral route](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/laws/routes/passive_permeation.py#L43) · [Constant-field kernel](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/laws/electrochemistry.py#L40) · [Inward booking](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/kinds/passive_routes.py#L759) · [Full-opening rate bound](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/kinds/passive_routes.py#L1157) · [Independent closed-form solution](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/validation/passive/passive_reference.py#L66) · [Tissue fixture and tolerance](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/tests/unit/test_passive_routes_kind.py#L57-L92) · [Neutral flux and relaxation](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Transport/NeutralPermeation.lean) · [Two-bath consistency proof](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Transport/FiniteBathReadout.lean) · [Caffeine records and assumptions](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/checks/data/caffeine_transfer.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/checks/neutral_permeation.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/PROGRESS.md#d587-caffeine)

[Tested engine ce90af69134c](https://github.com/Eidosoma/Cells/commit/ce90af69134c9de80bc114d75465702b1187961b) · [Evidence checkpoint 27114ec26f63](https://github.com/Eidosoma/Cells/commit/27114ec26f63737aa625fd270522d819b55b19cf)

**Engine** `resolved_pump_tissue@3`, `passive_neutral_permeation@1`

[Neutral route](https://github.com/Eidosoma/Cells/blob/f130a109ad8861ce114f0f6fea3ece524465e80f/src/cells/laws/routes/passive_permeation.py#L43) · [Constant-field kernel](https://github.com/Eidosoma/Cells/blob/f130a109ad8861ce114f0f6fea3ece524465e80f/src/cells/laws/electrochemistry.py#L32) · [Inward booking](https://github.com/Eidosoma/Cells/blob/f130a109ad8861ce114f0f6fea3ece524465e80f/src/cells/kinds/passive_routes.py#L355) · [Full-opening rate bound](https://github.com/Eidosoma/Cells/blob/f130a109ad8861ce114f0f6fea3ece524465e80f/src/cells/kinds/passive_routes.py#L553) · [Independent closed-form solution](https://github.com/Eidosoma/Cells/blob/f130a109ad8861ce114f0f6fea3ece524465e80f/validation/passive/passive_reference.py#L66) · [Tissue fixture and tolerance](https://github.com/Eidosoma/Cells/blob/f130a109ad8861ce114f0f6fea3ece524465e80f/tests/unit/test_passive_routes_kind.py#L64) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b6c7108c22c4c3ea3366672932f3d49ca8b8a3c8/lean/checks/neutral_permeation.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b6c7108c22c4c3ea3366672932f3d49ca8b8a3c8/lean/PROGRESS.md#19-november-2026--passive-neutral-permeation)

[Tested engine f130a109ad88](https://github.com/Eidosoma/Cells/commit/f130a109ad8861ce114f0f6fea3ece524465e80f) · [Evidence checkpoint b6c7108c22c4](https://github.com/Eidosoma/Cells/commit/b6c7108c22c4c3ea3366672932f3d49ca8b8a3c8)

## Biological evidence

**Open.** Direction from donor and receiver concentrations, and the signed passive rate at known gradient, area and permeability.

- [Starting with caffeine on the donor side and none in the receiver, passive transfer lowers the donor concentration and raises the receiver concentration.](../WET_LAB_EVIDENCE.md#pair-caffeine-two-sided-direction) · Supported by both studies

Two independent preparations show caffeine moving down the starting concentration gradient. Both sampled locally and alternately. Quantitative permeability and full recovery remain open. Urea flux was measured over time in liposomes of three lipid compositions. Comparing a Cells rate requires the gradient, area and permeability for the same preparation. [Lande et al., Fig. 3](https://doi.org/10.1085/jgp.106.1.67)

**Unit** mM and fmol/s

### nisisako2012_caffeine_droplets@1

Two aqueous droplets at pH 7.4 separated by a lipid bilayer. UV absorbance measured alternately inside each droplet. Microfluidic passive permeability assay using arrayed droplet interface membranes, p. 90, Fig. 5 and text. Portonovo’s UCLA dissertation, Fig. 6-9, reproduces the same record. [Nisisako, Portonovo & Schmidt (2012)](https://escholarship.org/content/qt8sr1v0w3/qt8sr1v0w3.pdf#page=98)

- **Evidence role** descriptive

One illustrated record, no pointwise uncertainty or end volumes. Neither interpolation nor bulk uniformity is measured. Initial volumes are approximate. The later article and its supplement are not independent repeats.

At 394 s the donor was near 4.1 mM from 10. Receiver readings near 379 and 417 s were about 4.25 mM from zero. Assuming fixed 5.9 and 4.8 nL volumes and a 4.5 mM ceiling on both bulk values gives an apparent deficit of at least 10.85 pmol. The ceiling is hypothetical. [Dataset manifest](../checks/data/caffeine_transfer.json) · [Comparison verdict](../PROGRESS.md#d587-caffeine)

### frison2026_caffeine_insert@1

An artificial membrane insert separates two aqueous compartments. Interleaved proton NMR of 1 mm slices centred 9 mm above and below the membrane, calibrated against TMSP. Spectra at 20 min intervals. Methods p. 16400 and Fig. 5a–c p. 16404. Donor circles in the top part of b and filled receiver circles in c. [Frison et al. (2026)](https://doi.org/10.1021/acs.analchem.6c01297)

- **Evidence role** descriptive

Graph readings of one illustrated series. No pointwise errors. Timing differences, calibration, mixing, initial concentration errors and changes of volume are not bounded. The initial receiver volume was measured by subtraction but its value is not stated in the cited method. The 600 µL fill precedes removal of excess liquid.

From 10.7 and 0 mM, local readings near 24 h were about 8.4 and 1.3 mM. Fig. 5c places the receiver near 0.4 mM at 6 h despite 1 mM in the prose. The four rounded rows require at least 0.10 mM allowance for fixed-volume balance under the stated assumptions. [Dataset manifest](../checks/data/caffeine_transfer.json) · [Comparison verdict](../PROGRESS.md#d587-caffeine)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
