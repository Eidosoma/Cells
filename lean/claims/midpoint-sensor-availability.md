<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Channel availability after the first half of a constant supply

In a 1 pL cell, a constant source of 4ks fmol/s acting for 1/16 s gives the same Hill activation as a cell preloaded to (1 + k/4)s mM. The factor is (4 + k)/(8 + k). Omitting the dose lowers it by k/[2(8 + k)]. A relative error ε in the dose can change availability by at most ε/2 in absolute terms.

## Assumptions

- The starting free concentration and the half-saturation are both s mM with s > 0. The source multiplier k is nonnegative. Volume is fixed and no other process changes this sensor before the read.
- The instantaneous activation is enabled with exponent one and no basal fraction. Both doses are nonnegative and their absolute difference is at most ε times the larger dose.
- For the transport comparison only, the paired cells have identical ionic states and leak parameters. The proof makes no assumption of linearity between availability and net potassium transfer.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.SupplyRead.gate_eq](../CellsProofs/Chemistry/SupplyRead.lean#L19)
- [CellsProofs.Chemistry.SupplyRead.midpoint](../CellsProofs/Chemistry/SupplyRead.lean#L29)
- [CellsProofs.Chemistry.SupplyRead.dose_error](../CellsProofs/Chemistry/SupplyRead.lean#L45)

Direct proof subject `cells.operator.species_regulated_availability@1`

Proof sources [Mathlib Real.rpow_one imported for unit Hill exponent](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Pow/Real.lean#L126) · [Mathlib Real.exp_log imported at positive half-saturation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Local specialization of the supply and Hill proofs](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/CellsProofs/Chemistry/SupplyRead.lean#L29)

Uses [Signed contributions to a receptor team score](collective-team-score.md) · [Bounds, sensitivity and separability of a Hill-product transfer factor](hill-product-response.md)

## Numerical comparison

**Checked.** On D575 all eight direct reads, final doses and potassium changes matched. At the smallest normal binary64 scale the two readers gave 0.60 to two decimal places, one binary64 step apart. Within each backend the dose and preload produced the same gate value and potassium transfer. On D571 the compiled path read 0.50 and moved 16.52% less potassium.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.channel.kleak_always_open@1`

**Operators** `cells.operator.local_species_reactions@1`, `cells.operator.species_regulated_availability@1`

[Scheduled source](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/validation/tissue/species_reactions_fixtures.py#L77) · [Source and species controls](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/validation/tissue/species_reactions_fixtures.py#L123) · [Hill coupling](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/validation/tissue/regulated_availability_fixtures.py#L124) · [Model binding](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/tests/unit/test_species_reactions_halfstep.py#L60) · [First-half stages](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L7749) · [Source extent](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L7851) · [Midpoint control view](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/models/pump_composite.py#L2181) · [Control and transport order](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/models/pump_composite.py#L2258) · [Free sensor amount](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_regulated_availability.py#L1377) · [Hill read](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/laws/reactions/hill_factors.py#L41) · [K leak](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/laws/channels/kleak_always_open.py#L13) · [Parsed run](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/runner.py#L487) · [Accepted checkpoint](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/runner.py#L456) · [Signed addition at the normal boundary](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/operators/species_reactions.py#L2908) · [Source quadrature](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/SensorPrecision.lean) · [Activation factor](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/HillProduct.lean) · [Midpoint and error bound](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Chemistry/SupplyRead.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-sensor)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.channel.kleak_always_open@1`

**Operators** `cells.operator.local_species_reactions@1`, `cells.operator.species_regulated_availability@1`

[Scheduled source](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/validation/tissue/species_reactions_fixtures.py#L77) · [Source and species controls](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/validation/tissue/species_reactions_fixtures.py#L123) · [Hill coupling](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/validation/tissue/regulated_availability_fixtures.py#L124) · [Model binding](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/tests/unit/test_species_reactions_halfstep.py#L60) · [First-half stages](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/operators/species_reactions.py#L6930) · [Source extent](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/operators/species_reactions.py#L6998) · [Midpoint control view](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/models/pump_composite.py#L2180) · [Control and transport order](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/models/pump_composite.py#L2257) · [Free sensor amount](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/operators/species_regulated_availability.py#L1367) · [Hill read](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/laws/reactions/hill_factors.py#L41) · [K leak](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/laws/channels/kleak_always_open.py#L13) · [Parsed run](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/runner.py#L487) · [Accepted checkpoint](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/runner.py#L456) · [Source quadrature](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/CellsProofs/Chemistry/SensorPrecision.lean) · [Activation factor](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/CellsProofs/Chemistry/HillProduct.lean) · [Midpoint and error bound](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/CellsProofs/Chemistry/SupplyRead.lean) · [Route construction](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/checks/saturable_reaction.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/checks/quad_fold.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6/lean/PROGRESS.md#d571-supply-read)

[Tested engine 3af0852879bf](https://github.com/Eidosoma/Cells/commit/3af0852879bfddae621f31d27abb507f07dfbea6) · [Evidence checkpoint 6cca2a7dfa0c](https://github.com/Eidosoma/Cells/commit/6cca2a7dfa0c5acdf45ede91ba79462dac43f6d6)

## Biological evidence

**Open.** Measure the free concentration immediately before a channel read and compare availability at matched concentrations reached by supply and by preloading. The binary64 threshold is a numerical control.

**Unit** fractional channel availability

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
