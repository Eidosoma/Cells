<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Finite field exchange conserves stock and releases the ideal mixing heat

At one neutral port the summed voxel change equals the stage change. The stage free-energy change minus the field free-energy change equals nonnegative mixing heat for finite uptake and secretion. A uniform field releases positive return-mixing heat when the stage changes and a voxel has fractional weight.

Subtracting one 53-bit debit from a positive stock cannot produce a positive remainder below the last spacing before that stock. At the halfway point the nearest-even debit leaves zero or twice the target according to significand parity. Separately, the affine passive ARS step preserves a strictly positive bath floor under the two step bounds.

For a stock S and positive target R below half of S, a single word can return R exactly if and only if S − R is representable. That debit is unique. For a representable target anywhere in [0,S], rounding the ideal debit and then subtracting it recovers the target exactly when the debit fits.

## Assumptions

- One finite staging volume equals one voxel volume. The species has positive stock throughout, a common ideal-solution standard state and positive absolute temperature. Energies in the proof are divided by the positive RT conversion in pJ/fmol.
- Weights on distinct footprint voxels lie in [0, 1] and sum to one. The stage begins at the weighted mean a. Uptake scales each drawn stock by b/a for 0 < b ≤ a. Secretion adds b − a ≥ 0 to each drawn stock. A pivot receives the remainder of the single transfer.
- The identity concerns one exchange boundary with fixed weights. The separate diffusion step, boundary reservoirs and changes in footprint geometry between boundaries have their own accounting.
- The debit result uses integer ticks. Stock is m × 2ᵏ with 2⁵² < m ≤ 2⁵³, k a natural number. A word has at most 53 significant bits. Rounding is to a nearest word, with even ties in the prescribed debit. Exponent limits and loss of low bits are excluded.
- The passive example uses N equal shares of one voxel, a 1 pL cell per share and one fixed positive bath. Both initial concentrations are at least the bath value. The two membranes use the same dimensionless coefficient a per step, with 0 ≤ Na ≤ 1 and 0 ≤ 2a ≤ 1. The ARS coefficients satisfy (1−δ)γ = ½. The floor concerns exact staged transport before return.
- The general gap test assumes S and S/2 are representable on the same binary grid. Either nearest tie rule is allowed. This tests the arithmetic before separate operator guards.

## Lean proof

**Proved**

- [CellsProofs.Tissue.ContinuumFieldExchange.material_balance](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L40)
- [CellsProofs.Tissue.ContinuumFieldExchange.pivot_remainder](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L46)
- [CellsProofs.Tissue.ContinuumFieldExchange.uptake_debit](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L51)
- [CellsProofs.Tissue.ContinuumFieldExchange.secretion_credit](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L57)
- [CellsProofs.Tissue.ContinuumFieldExchange.blend_pos](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L61)
- [CellsProofs.Tissue.ContinuumFieldExchange.energy_balance](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L96)
- [CellsProofs.Tissue.ContinuumFieldExchange.uptake_stage](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L127)
- [CellsProofs.Tissue.ContinuumFieldExchange.uptake_heat_nonneg](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L133)
- [CellsProofs.Tissue.ContinuumFieldExchange.secretion_stage](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L143)
- [CellsProofs.Tissue.ContinuumFieldExchange.secretion_relative_le](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L148)
- [CellsProofs.Tissue.ContinuumFieldExchange.secretion_heat_nonneg](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L164)
- [CellsProofs.Tissue.ContinuumFieldExchange.zero_exchange](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L170)
- [CellsProofs.Tissue.ContinuumFieldExchange.single_voxel_heat](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L175)
- [CellsProofs.Tissue.ContinuumFieldExchange.uniform_split_heat_pos](../CellsProofs/Tissue/ContinuumFieldExchange.lean#L181)
- [CellsProofs.Tissue.FieldDepletion.consecutive](../CellsProofs/Tissue/FieldDepletion.lean#L20)
- [CellsProofs.Tissue.FieldDepletion.single_debit_obstruction](../CellsProofs/Tissue/FieldDepletion.lean#L39)
- [CellsProofs.Tissue.FieldDepletion.debit_nearest](../CellsProofs/Tissue/FieldDepletion.lean#L59)
- [CellsProofs.Tissue.FieldDepletion.off_midpoint](../CellsProofs/Tissue/FieldDepletion.lean#L78)
- [CellsProofs.Tissue.FieldDepletion.midpoint](../CellsProofs/Tissue/FieldDepletion.lean#L88)
- [CellsProofs.Tissue.FieldDepletion.ars_average](../CellsProofs/Tissue/FieldDepletion.lean#L189)
- [CellsProofs.Tissue.FieldDepletion.passive_floor](../CellsProofs/Tissue/FieldDepletion.lean#L212)
- [CellsProofs.Tissue.RoundedReturns.exact_gap](../CellsProofs/Tissue/RoundedReturns.lean#L23)
- [CellsProofs.Tissue.RoundedReturns.unique_debit](../CellsProofs/Tissue/RoundedReturns.lean#L45)
- [CellsProofs.Tissue.RoundedReturns.reachable](../CellsProofs/Tissue/RoundedReturns.lean#L62)
- [CellsProofs.Tissue.RoundedReturns.round_trip](../CellsProofs/Tissue/RoundedReturns.lean#L73)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib klFun and its convexity, imported for the secretion contraction](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L49) · [Mathlib klFun_nonneg, imported to bound return-mixing heat](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L145) · [Mathlib strictConvexOn_mul_log, specialized to positive heat at a fractional weight](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/NegMulLog.lean#L122) · [Cells 53-bit word model, imported for the local debit spacing proof](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/lean/CellsProofs/Chemistry/GardCache.lean#L17-L33) · [Mathlib monotonicity of natural powers, imported to compare exponent grids](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L432) · [Cells explicit ARS tableau, specialized locally to the two-membrane exchange](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/surface_imex.py#L64-L66) · [Cells nearest-word rule, imported](../CellsProofs/Chemistry/GardCache.lean#L49) · [Sterbenz subtraction on the integer grid and one-debit criterion, proved locally](../CellsProofs/Tissue/RoundedReturns.lean#L23-L84)

## Numerical comparison

**Checked.** [On D606](../PROGRESS.md#d606-field), the nearest-voxel kernel and the operator recovered 9/9 supplied endpoints with correct energy. In nine moving histories the runner, NumPy and compiled CPU JAX all matched the sum of the final port amounts rounded once. The historical single-debit boundary rule agrees in 3/9 cases.

[D596](../PROGRESS.md#d596-field) removed the CPU disagreement in these cases. All 24 grouping results followed the specified rounding order. Only eight recovered the sum of the final port amounts. For eight endpoints of three ticks each, every path stored 16 ticks instead of 24. Exact material recovery remains open even when each debit is representable.

In the [D589 return](../PROGRESS.md#d589-pairing) only 5/24 stored amounts matched the sum of the eight endpoints. Seven of eight reference sets admit an exact grouping of debits. The nine-tick target remains unreachable with a single net debit. [Grouping proof](overlapping-field-exchange.md#lean-proof)

In the [D588 eight-port comparison](../PROGRESS.md#d588-returns), each debit is exact. A nine-tick endpoint cannot be recovered by a single net debit from 2⁵⁶ ticks. The zero-buffer calculation left eight ticks. The 32-tick cases expose a separate accumulation error.

[D586](../PROGRESS.md#d586-field-returns) reproduced three of nine exact targets and all nine rounded results. All three single-port passive histories followed the rounded rule on both CPU backends. A positive final amount of 1.475 × 10⁻¹⁷ fmol led to refusal and full rollback in the isolated return. Both the refusal and an accepted excess are reachable without editing a checkpoint.

Only three of nine prescribed depletion targets were reached exactly on D552. All nine matched the independent float64 calculation, reproducing the earlier result below.

Seven ordinary cases pass. The originally nonfinite stage energy is finite on the landed engine and agrees with a 70-digit reference in all nine depletion controls. All nine follow the independently rounded debit and public rollback contract. Three recover the exact target with zero heat, five refuse and keep the full input state, and one odd-significand midpoint stores twice the requested endpoint. The exact-endpoint check remains failed. Those prescribed inputs alone did not establish reachability.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.route.passive_neutral_permeation@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Single-port return](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L2269) · [Canonical scatter](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L2575-L2626) · [Neutral total](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L3124-L3158) · [Buffered total](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L4320-L4351) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L7717-L7765) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L8532-L8567) · [Single-port half-step](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/operators/continuum_field_exchange.py#L3118) · [Shared half-step](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/operators/continuum_field_exchange.py#L3366) · [Neutral transport](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/laws/routes/passive_permeation.py#L43) · [Explicit ARS coefficients](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/surface_imex.py#L64-L66) · [Window runner](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/execution/windows.py#L613) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/tests/unit/test_species_exchange.py#L300) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/tests/unit/test_species_exchange.py#L1402) · [Two-word withdrawal-first return](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L2630-L2761) · [Debit spacing and summation order](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/FieldDepletion.lean#L20-L141) · [Word and TwoSum assumptions](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Passive step lower bound](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/FieldDepletion.lean#L189-L225) · [Kernel and sorted reference](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/field_depletion.py#L50-L162) · [Public histories](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/field_depletion.py#L263-L391) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/buffered_field_mixing.py#L99) · [Rounding in integer ticks](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/field_depletion.py#L525-L578) · [Debits and grouping controls](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/field_depletion.py#L583-L696) · [Single-debit reachability](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Representability of grouped debits](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/DebitPairing.lean) · [Two-word return assumptions](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/SplitReturns.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-field) · [Endpoint and rollback verdict](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/field_depletion.py#L913-L931) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-field)

[Tested engine 1e8646121953](https://github.com/Eidosoma/Cells/commit/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Endpoint energy](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L189) · [Single-port return](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L2269) · [Public half-step](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/operators/continuum_field_exchange.py#L3118) · [Host fixture](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/tests/unit/test_species_exchange.py#L300) · [Two-word withdrawal-first return](https://github.com/Eidosoma/Cells/blob/1e8646121953a2eb1f7d1b7c62b48598cec0b284/src/cells/numerics/continuum_grid.py#L2630-L2761) · [Finite-port identity](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Two-word return assumptions](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/CellsProofs/Tissue/SplitReturns.lean) · [Replay commands](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/docs/CPU_REPLAYS.md#d606-field) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/checks/continuum_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/5c66fba13793665b792522affa842b5e8f117af3/lean/PROGRESS.md#d606-field)

[Tested engine 1e8646121953](https://github.com/Eidosoma/Cells/commit/1e8646121953a2eb1f7d1b7c62b48598cec0b284) · [Evidence checkpoint 5c66fba13793](https://github.com/Eidosoma/Cells/commit/5c66fba13793665b792522affa842b5e8f117af3)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.route.passive_neutral_permeation@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Single-port return](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2269) · [Canonical scatter](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2513-L2564) · [Neutral total](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2871-L2885) · [Buffered total](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L4026-L4038) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L7349-L7364) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L8107-L8119) · [Single-port half-step](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/operators/continuum_field_exchange.py#L3118) · [Shared half-step](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/operators/continuum_field_exchange.py#L3366) · [Neutral transport](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/laws/routes/passive_permeation.py#L43) · [Explicit ARS coefficients](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/surface_imex.py#L64-L66) · [Window runner](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/execution/windows.py#L613) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/tests/unit/test_species_exchange.py#L300) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/tests/unit/test_species_exchange.py#L2726) · [Debit spacing and summation order](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/FieldDepletion.lean#L20-L141) · [Word and TwoSum assumptions](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Passive step lower bound](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/FieldDepletion.lean#L189-L225) · [Kernel and sorted reference](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L50-L153) · [Public histories](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L254-L381) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/buffered_field_mixing.py#L98) · [Rounding in integer ticks](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L512-L566) · [Debits and grouping controls](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L570-L683) · [Single-debit reachability](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Representability of grouped debits](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/DebitPairing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d596-field)

[Tested engine cf1e3122a4c7](https://github.com/Eidosoma/Cells/commit/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Canonical scatter](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L2513-L2551) · [Neutral total](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L2868-L2877) · [Buffered total](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L4021-L4030) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L7345-L7356) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L8102-L8111) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_species_exchange.py#L2726) · [Common tick and rounding assumptions](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Single-debit reachability, signed sum and eight-share proof](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Spacing between adjacent words](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/FieldDepletion.lean#L20) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/buffered_field_mixing.py#L98) · [Endpoint and zero-buffer reference](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L49) · [Prefix calculation in integer ticks](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L528) · [Pairing and balanced-tree controls](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L578) · [Representability of an exact grouping](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/DebitPairing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/PROGRESS.md#d589-pairing)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint d95b0226168a](https://github.com/Eidosoma/Cells/commit/d95b0226168aee78f73514e8b53a79ceb3c238ed)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Canonical scatter](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L2513-L2551) · [Neutral total](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L2868-L2877) · [Buffered total](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L4021-L4030) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L7345-L7356) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L8102-L8111) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/tests/unit/test_species_exchange.py#L2726) · [Common tick and rounding assumptions](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Single-debit reachability, signed sum and eight-share proof](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Spacing between adjacent words](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Tissue/FieldDepletion.lean#L20) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/buffered_field_mixing.py#L98) · [Endpoint and zero-buffer reference](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py#L48) · [Prefix calculation in integer ticks](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py#L524) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/PROGRESS.md#d588-returns)

[Tested engine 2eeba261f991](https://github.com/Eidosoma/Cells/commit/2eeba261f99186a700566d57694b5276d7f62651) · [Evidence checkpoint acabd40feae8](https://github.com/Eidosoma/Cells/commit/acabd40feae87e6e1682ab7050dabde7c91e7f7c)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.route.passive_neutral_permeation@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Single-port return](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2269) · [Canonical scatter](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2513-L2551) · [Neutral total](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2868-L2877) · [Buffered total](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L4021-L4030) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L7345-L7356) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L8102-L8111) · [Single-port half-step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L3118) · [Shared half-step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L3366) · [Neutral transport](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/laws/routes/passive_permeation.py#L43) · [Explicit ARS coefficients](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/surface_imex.py#L64-L66) · [Window runner](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/execution/windows.py#L613) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/tests/unit/test_species_exchange.py#L300) · [Debit spacing and summation order](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/FieldDepletion.lean#L20-L141) · [Two-word alternative](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/FieldDepletion.lean#L147-L173) · [Word and TwoSum assumptions](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Passive step lower bound](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/FieldDepletion.lean#L189-L225) · [Kernel and sorted reference](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/field_depletion.py#L43) · [Public histories](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/field_depletion.py#L309) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/PROGRESS.md#d586-field-returns)

[Tested engine 8a1c1eb217c6](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) · [Evidence checkpoint 9d25100236f2](https://github.com/Eidosoma/Cells/commit/9d25100236f2fce1a8d733637252485e7bbf9bf0)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Endpoint energy](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L189) · [Single-port return](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2269) · [Public half-step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L3118) · [Host fixture](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/tests/unit/test_species_exchange.py#L300) · [Finite-port identity](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/continuum_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/PROGRESS.md#d586-field-returns)

[Tested engine 8a1c1eb217c6](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) · [Evidence checkpoint 9d25100236f2](https://github.com/Eidosoma/Cells/commit/9d25100236f2fce1a8d733637252485e7bbf9bf0)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Endpoint energy](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L189) · [Single-port return](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L2269) · [Public half-step](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L3118) · [Host fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L300) · [Finite-port identity](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/continuum_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.model.resolved_pump_tissue@3`

**Operators** `cells.operator.continuum_field_exchange@1`

[Positive amounts, finite-debit kernel and pivot updates](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/src/cells/numerics/continuum_grid.py#L850) · [Stable relative-entropy kernels](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/src/cells/numerics/continuum_grid.py#L107) · [Port boundary admission and rollback](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/src/cells/operators/continuum_field_exchange.py#L1438) · [Parsed port fixture for the prescribed-endpoint controls](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/tests/unit/test_species_exchange.py#L300) · [Existing finite-amplitude and zero-transfer test](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/tests/unit/test_species_exchange.py#L757) · [Compiled composite moving-port and ledger controls](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/tests/unit/test_exchange_current_area_runs.py#L306) · [Theorem 3 and its uniform-field clause](https://github.com/Eidosoma/Cells/blob/8cd57e352b263754abc5ebe2b27cf44c184d3263/docs/MOVING_FIELD_EXCHANGE_DESIGN.md#L190) · [Finite-port proof](https://github.com/Eidosoma/Cells/blob/ce1cd856717c298fec3e65a44cc417f8520996e1/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/ce1cd856717c298fec3e65a44cc417f8520996e1/lean/checks/continuum_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/ce1cd856717c298fec3e65a44cc417f8520996e1/lean/PROGRESS.md#fr84-finite-exchange)

[Tested engine 8cd57e352b26](https://github.com/Eidosoma/Cells/commit/8cd57e352b263754abc5ebe2b27cf44c184d3263) · [Evidence checkpoint ce1cd856717c](https://github.com/Eidosoma/Cells/commit/ce1cd856717c298fec3e65a44cc417f8520996e1)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Finite endpoint-energy change](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L181) · [Finite port debit](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L1953) · [Admission and rollback](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L2492) · [Prescribed endpoint fixture](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_species_exchange.py#L300) · [Depletion and nonfinite controls](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_species_exchange.py#L1402) · [Finite-port identity](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/continuum_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#d502-total-depletion)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

## Biological evidence

**Not assessable.** Solute lost by a finite donor and gained over the entire surrounding concentration field in the same exchange, with an independent mixing-heat readout. A narrower question concerns the concentration remaining in the donor after a finite period of dialysis.

- [The loss from one neutral donor equals the gain integrated over the surrounding finite field during an exchange.](../WET_LAB_EVIDENCE.md#pair-finite-donor-field-recovery) · Comparison unresolved
- [At the stated end of each dialysis observation, the reported concentration in a finite donor remains positive and below its starting value.](../WET_LAB_EVIDENCE.md#pair-dialysis-residual) · Supported by both studies

Two laboratories imaged localized outward release. The measurements leave total donor-to-field recovery and event heat unresolved. In two dialysis controls the final reported mean or plotted concentration inside the bag is positive and below the start. The final inventories and low-end quantitation limits remain unresolved.

**Unit** fmol per event, mM or mg/mL for concentration, pJ for heat

### chabanon2017_osmotic_episode@1

A giant vesicle contained a fluorescent glucose analogue under hypotonic stress. The line scan and images follow a single pore and its outward dye plume. Fig. 4B uses a different movie. [Chabanon et al. (2017), Fig. 4C–D and Movie S7](https://doi.org/10.1016/j.bpj.2017.03.018)

- **Evidence role** descriptive

Frames are about 83 ms apart. Absolute lumen loss and a calibrated three-dimensional bath integral are unavailable.

The movie resolves release near one opening. It supplies timing and direction for a finite donor. [Dataset manifest](../checks/data/vesicle_pore_cargo.json) · [Comparison verdict](../PROGRESS.md#fr84-finite-exchange)

### kursula2026_bubble_oxygen_field@1

A shrinking oxygen bubble was imaged together with the liquid oxygen field around it. Figs. 5 and 7 show the local field and radial profiles. Fig. 8 integrates the detected dissolved mass. [Kursula et al. (2026), Figs. 3–8](https://doi.org/10.1007/s12650-026-01115-7)

- **Evidence role** descriptive

The initial bubble diameter was 223 ± 4 µm (SD, n = 3). Liquid concentration uncertainty was about 2 mg/L and the detection limit about 3.5 mg/L.

Gas inventory is inferred from geometry. The estimated liquid mass uses spatial symmetry and a concentration cutoff. Heat was unmeasured. [Dataset manifest](../checks/data/continuum_field_release.json) · [Comparison verdict](../PROGRESS.md#fr84-finite-exchange)

### tian2022_copper_dialysis@1

The nominal 100 mM donor fell to roughly 5 mM after 23 h. The bath reading was also near 5 mM. Both sides were assayed against an optical calibration at 800 nm. §2.2 and Fig. 1A, measured squares for the two compartments. [Tian et al. (2022)](https://doi.org/10.3389/fphys.2022.838001)

- **Evidence role** descriptive

Two replicates per membrane and flow setting. The plotted setting, point errors, final bag volume and low-end quantitation limit are unclear. The graph does not resolve equality.

The measured residual is positive at figure resolution. At fixed volumes, complete mixing would give 100/21 mM. This ionic tracer and the absence of a closed sorption and sampling budget limit transfer to neutral field exchange. [Dataset manifest](../checks/data/continuum_field_release.json) · [Comparison verdict](../PROGRESS.md#d586-dialysis)

### song2026_tannic_dialysis@1

The calibrated concentration in the bag fell from 1.93 ± 0.03 to 0.02 ± 0.01 mg/mL after 24 h. The recovery measurements for the protein complexes belong to other samples. §§2.2, 2.5 and 3.5, protein-free tannic acid control. [Song et al. (2026)](https://doi.org/10.3390/foods15214004)

- **Evidence role** descriptive

Three independent control preparations. The paper uses mean ± SD. No final bag volume or numerical low-end quantitation limit was verified.

This is a small positive reported mean. Removal is calculated from concentration. Water changes and the missing control bath inventory prevent a closed two-compartment comparison. [Dataset manifest](../checks/data/continuum_field_release.json) · [Comparison verdict](../PROGRESS.md#d586-dialysis)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
