<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Overlapping ports preserve positive stocks and share at most one voxel volume

Each neutral port draws the same fraction of its sampled stock and contact volume. The allocation preserves its sampled concentration and cannot overdraw a voxel. With a uniform concentration and enough volume at each touched voxel, every mesh gives the same amount for the same physical box. After simultaneous uptake and secretion the voxel stocks stay positive, their summed change equals the total stage change, and renaming ports leaves the exact result unchanged.

At one fmol no single rounded debit recovers a remainder of three ticks of 2⁻⁵⁵ fmol. Accumulating separate staged and final words in a two-word sum recovers it under the tick budget. In other examples, summing debit words first and posting them one at a time to the stock give different amounts or different admission decisions.

For any finite list of ports with untouched reserve r, staged shares sᵢ and endpoints fᵢ, all orders that immediately credit each debited share stay in budget exactly when r + ∑ max(sᵢ, fᵢ) < 2¹⁰⁶ ticks. In budget the two-word result is exact. Removing all shares before crediting any needs only the endpoint budgets. A paired order can lose a tick even when both endpoints fit.

For one word starting at zero, separate bounds of 2⁵³ ticks on the total positive and total negative magnitudes suffice for exact accumulation in any sequential order. The final stock must also fit. Beyond that budget even eight exact changes with an exact representable total can lose a quarter of the remainder, without ties. For two words starting at the stock S, all posting orders give the exact sum if withdrawals total at most S and S plus deposits is below 2¹⁰⁶ ticks.

For exact signed debits, if their total fits in one word, some grouping into pairs makes every addition exact. For a positive target below half stock, a one-word grouping can recover the target exactly if and only if the total debit fits.

When an endpoint difference needs two words, TwoSum can retain its rounding error. For each port the negative parts together withdraw at most its staged amount, and the positive parts together credit at most its final amount. Posting nonpositive words first recovers the exact final pair whenever both endpoint stocks fit the two-word budget.

## Assumptions

- A finite nonempty grid has equal positive voxel volumes. Each port’s nonnegative geometric weights sum to one over distinct voxels. The weights stay fixed over the exchange.
- For a physical box each weight is the intersection volume divided by contact volume, including periodic images. The proof takes these weights as inputs. The positive ratio ρ is contact volume divided by voxel volume. The original one-voxel case has ρ = 1.
- Total demand at a voxel is the sum of ρ times geometric weight over ports. Each port divides its requested amounts and volume by the largest demand where its weight is positive, with a minimum divisor of one. Initial voxel stocks and stage endpoints are positive.
- A port taking up solute scales its drawn stock in proportion to its endpoint. A secreting port adds a uniform concentration increment to its allocated volume. The identities use exact real arithmetic.
- The separate arithmetic examples use a common binary tick and 53-bit words. The two summation examples prescribe nearest-even ties. The three-tick impossibility allows any single-word debit and a nearest-word final subtraction.
- The two-word calculation starts from a normalized stock with nonnegative reserve and nonnegative shares. Each signed posting is a representable word on a common tick grid. TwoSum recovers the exact rounding error and words round to nearest with sufficient exponent range. The sufficient stock budget is [0, 2¹⁰⁶) ticks. The crossing example uses two ties-to-even. The staged-share alternative retains separate endpoints.
- The signed posting control assumes each change fits a word on the common grid and keeps both stock words until the end. Its eight-port example splits 1 fmol equally, with 2⁻⁵⁶ fmol per tick. The one-word counterexample uses the sorted sequential reduction from zero.
- For regrouping, the stock and its half are representable. Each signed debit is a representable word on a common tick grid. At each step any two current terms may be combined. Nearest rounding and sufficient exponent range are assumed. A fixed sequential or balanced order has no such guarantee.
- The [subtraction control](../docs/EXAMPLES.md#split-returns) uses one voxel. Both shares of each port are representable on the common grid. It posts each word separately to a normalized pair. The intermediate stock may reach zero. This bound does not address spatial allocation, heat or runtime acceptance.

## Lean proof

**Proved**

- [CellsProofs.Tissue.OverlappingFieldExchange.one_le_divisor](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L29)
- [CellsProofs.Tissue.OverlappingFieldExchange.share_nonneg](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L45)
- [CellsProofs.Tissue.OverlappingFieldExchange.allocated_le](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L49)
- [CellsProofs.Tissue.OverlappingFieldExchange.divisor_eq_one_of_no_overload](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L65)
- [CellsProofs.Tissue.OverlappingFieldExchange.sample_concentration](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L73)
- [CellsProofs.Tissue.OverlappingFieldExchange.share_reindex](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L84)
- [CellsProofs.Tissue.OverlappingFieldExchange.returned_pos](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L95)
- [CellsProofs.Tissue.OverlappingFieldExchange.shared_voxel_pos](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L105)
- [CellsProofs.Tissue.OverlappingFieldExchange.return_change](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L110)
- [CellsProofs.Tissue.OverlappingFieldExchange.return_reindex](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L116)
- [CellsProofs.Tissue.OverlappingFieldExchange.material_balance](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L122)
- [CellsProofs.Tissue.OverlappingFieldExchange.uptake_endpoint](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L134)
- [CellsProofs.Tissue.OverlappingFieldExchange.secretion_endpoint](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L139)
- [CellsProofs.Tissue.OverlappingFieldExchange.endpointStock_pos](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L153)
- [CellsProofs.Tissue.OverlappingFieldExchange.exchange_conserves](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L160)
- [CellsProofs.Tissue.OverlappingFieldExchange.nearest_two_shares](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L174)
- [CellsProofs.Tissue.OverlappingFieldExchange.shared_two_endpoints](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L181)
- [CellsProofs.Tissue.BoxContact.lower_face_floor](../CellsProofs/Tissue/BoxContact.lean#L20)
- [CellsProofs.Tissue.BoxContact.load_of_intersections](../CellsProofs/Tissue/BoxContact.lean#L34)
- [CellsProofs.Tissue.BoxContact.scale_pos](../CellsProofs/Tissue/BoxContact.lean#L52)
- [CellsProofs.Tissue.BoxContact.capacity](../CellsProofs/Tissue/BoxContact.lean#L56)
- [CellsProofs.Tissue.BoxContact.staged_amount](../CellsProofs/Tissue/BoxContact.lean#L61)
- [CellsProofs.Tissue.BoxContact.allocated_volume](../CellsProofs/Tissue/BoxContact.lean#L67)
- [CellsProofs.Tissue.BoxContact.concentration](../CellsProofs/Tissue/BoxContact.lean#L73)
- [CellsProofs.Tissue.BoxContact.uniform_contact](../CellsProofs/Tissue/BoxContact.lean#L79)
- [CellsProofs.Tissue.BoxContact.secretion_credit](../CellsProofs/Tissue/BoxContact.lean#L89)
- [CellsProofs.Tissue.BoxContact.finalStock_pos](../CellsProofs/Tissue/BoxContact.lean#L102)
- [CellsProofs.Tissue.BoxContact.exchange_conserves](../CellsProofs/Tissue/BoxContact.lean#L111)
- [CellsProofs.Tissue.FieldDepletion.shared_three_ticks](../CellsProofs/Tissue/FieldDepletion.lean#L99)
- [CellsProofs.Tissue.FieldDepletion.shared_impossible](../CellsProofs/Tissue/FieldDepletion.lean#L108)
- [CellsProofs.Tissue.FieldDepletion.two_scatter_orders](../CellsProofs/Tissue/FieldDepletion.lean#L117)
- [CellsProofs.Tissue.FieldDepletion.four_scatter_orders](../CellsProofs/Tissue/FieldDepletion.lean#L127)
- [CellsProofs.Tissue.FieldDepletion.pair_recovery](../CellsProofs/Tissue/FieldDepletion.lean#L147)
- [CellsProofs.Tissue.FieldDepletion.three_ticks_recovered](../CellsProofs/Tissue/FieldDepletion.lean#L162)
- [CellsProofs.Tissue.PortReturns.paired_admissible](../CellsProofs/Tissue/PortReturns.lean#L59)
- [CellsProofs.Tissue.PortReturns.paired_recovery](../CellsProofs/Tissue/PortReturns.lean#L76)
- [CellsProofs.Tissue.PortReturns.all_orders_iff](../CellsProofs/Tissue/PortReturns.lean#L117)
- [CellsProofs.Tissue.PortReturns.depletion_recovery](../CellsProofs/Tissue/PortReturns.lean#L142)
- [CellsProofs.Tissue.PortReturns.independent_orders](../CellsProofs/Tissue/PortReturns.lean#L181)
- [CellsProofs.Tissue.PortReturns.separated_recovery](../CellsProofs/Tissue/PortReturns.lean#L192)
- [CellsProofs.Tissue.PortReturns.recovered_stock](../CellsProofs/Tissue/PortReturns.lean#L199)
- [CellsProofs.Tissue.PortReturns.crossing_budget](../CellsProofs/Tissue/PortReturns.lean#L233)
- [CellsProofs.Tissue.PortReturns.paired_tick_loss](../CellsProofs/Tissue/PortReturns.lean#L253)
- [CellsProofs.Tissue.RoundedReturns.any_order](../CellsProofs/Tissue/RoundedReturns.lean#L118)
- [CellsProofs.Tissue.RoundedReturns.reduction_iff](../CellsProofs/Tissue/RoundedReturns.lean#L130)
- [CellsProofs.Tissue.RoundedReturns.eight_shares](../CellsProofs/Tissue/RoundedReturns.lean#L162)
- [CellsProofs.Tissue.RoundedReturns.compensated](../CellsProofs/Tissue/RoundedReturns.lean#L222)
- [CellsProofs.Tissue.RoundedReturns.eight_recovered](../CellsProofs/Tissue/RoundedReturns.lean#L234)
- [CellsProofs.Tissue.DebitPairing.pair_exists](../CellsProofs/Tissue/DebitPairing.lean#L114)
- [CellsProofs.Tissue.DebitPairing.plan](../CellsProofs/Tissue/DebitPairing.lean#L130)
- [CellsProofs.Tissue.DebitPairing.post](../CellsProofs/Tissue/DebitPairing.lean#L170)
- [CellsProofs.Tissue.DebitPairing.return_iff](../CellsProofs/Tissue/DebitPairing.lean#L184)
- [CellsProofs.Tissue.SplitReturns.split_balance](../CellsProofs/Tissue/SplitReturns.lean#L25)
- [CellsProofs.Tissue.SplitReturns.split_words](../CellsProofs/Tissue/SplitReturns.lean#L54)
- [CellsProofs.Tissue.SplitReturns.balance](../CellsProofs/Tissue/SplitReturns.lean#L65)
- [CellsProofs.Tissue.SplitReturns.words](../CellsProofs/Tissue/SplitReturns.lean#L76)
- [CellsProofs.Tissue.SplitReturns.any_order](../CellsProofs/Tissue/SplitReturns.lean#L109)
- [CellsProofs.Tissue.SplitReturns.recovery](../CellsProofs/Tissue/SplitReturns.lean#L121)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib finite supremum bounds imported to bound every port allocation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L721) · [Mathlib Equiv.sum_comp imported to reindex finite port sums](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L658) · [Local port balance and proportional-uptake specialization](../CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Mathlib Finset.sum_div specialized to the total intersection volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Field.lean#L22) · [Mathlib Finset.mul_sum specialized to the volume-scaled sample](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L51) · [Mathlib Int.floor_eq_iff specialized to the lower face of a box](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Floor/Ring.lean#L69) · [Cells exact fold on an integer grid, imported for separate staged and final words](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/lean/CellsProofs/Chemistry/GardCache.lean#L142) · [Ogita, Rump and Oishi, Theorem 3.4. The two-word alternative assumes the TwoSum interface](https://doi.org/10.1137/030601818) · [Lean filter_append_perm, imported for the order attaining the maximum](https://github.com/leanprover/lean4/blob/6caaee842e9495688c1567e78c0e68dbb96942aa/src/Init/Data/List/Perm.lean#L207) · [Mathlib permutation invariance of a list sum, imported in the local budget proof](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Cells consecutive-word spacing, imported to exclude ties](../CellsProofs/Tissue/FieldDepletion.lean#L20) · [One-word signed budget, counterexample and two-word stock control, proved locally](../CellsProofs/Tissue/RoundedReturns.lean#L87-L240) · [Mathlib multiset decomposition, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Multiset/ZeroCons.lean#L182) · [Mathlib divisibility and scaling of multiset sums, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Multiset.lean#L43-L56) · [Cells uniqueness of the final debit, imported](../CellsProofs/Tissue/RoundedReturns.lean#L45) · [Exact binary pairing for signed debits, proved locally](../CellsProofs/Tissue/DebitPairing.lean) · [Mathlib List.single_le_sum, imported for the endpoint budgets](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/List.lean#L165-L168) · [Mathlib List.Perm.sum_eq, imported for reordered postings](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/List/Basic.lean#L242) · [Cells two-word signed accumulation, imported](../CellsProofs/Tissue/RoundedReturns.lean#L222) · [Endpoint subtraction and withdrawal-first recovery, proved locally](https://github.com/Eidosoma/Cells/blob/27b26b0aec1513b4db1a3c1e822df9dc818a0b72/lean/CellsProofs/Tissue/SplitReturns.lean)

Uses [Finite field exchange conserves stock and releases the ideal mixing heat](continuum-field-exchange.md)

## Numerical comparison

**Failed.** [D596](../PROGRESS.md#d596-field) matched the rounded reference in all 184 kernel rows and nine moving histories. Eight-port debits recovered the exact amount in 32/80 cases and the grouping check in 8/24. All 24 refusals in the two- and four-port kernels restored the stock. A separate two-word subtraction control recovered 22/22 stocks per CPU mode when withdrawals came first.

[D589](../PROGRESS.md#d589-pairing) matched 15/24 sequential predictions and 5/24 exact stocks. Eight identical three-tick endpoints gave 15 or 16 ticks against 24. A [different grouping](../docs/EXAMPLES.md#debit-pairing) recovers all 24 ticks. The two-word control repeated all 4,889 predictions per CPU backend.

The [D591 subtraction control](../PROGRESS.md#d591-split-returns) retained both words of each change. Posting withdrawals first recovered 22/22 stocks per CPU mode. Reversing the order recovered 21/22 and dropping the subtraction errors recovered 17/22. This isolated arithmetic leaves the scatter failure in place.

The [D588 eight-port check](../PROGRESS.md#d588-returns) matched 56/80 sorted zero-buffer predictions and 26/80 exact endpoints. Even when each debit and its exact sum fit, sequential addition can leave 24 ticks instead of 32. In a separate control, the two-word primitive applied directly to the stock recovered all 4,888 exact-input orders on each CPU backend. The four quarter-share debits lost their one-tick endpoints before accumulation.

In isolation the [D587 two-word primitive](../PROGRESS.md#d587-recovery) matched 15,782/15,782 posting orders on each CPU backend, including the predicted one-tick loss. All 15,601 independent two-pass orders recovered the exact stock. This control bypasses the live one-word return.

[D586](../PROGRESS.md#d586-field-returns) matched the sorted debit sum starting at zero in 64/80 kernel cases. All 16 differences occurred on compiled CPU JAX. With four positive slots totaling 1.05818 × 10⁻¹⁶ fmol after passive transport, NumPy stored 2⁻⁵³ fmol while compiled CPU refused and rolled back on the same input. The public runner refused the final interval. The paired histories matched the reference on both backends in 1/3 cases and the four-port histories in 0/3. The earlier three-tick and buffered controls repeated unchanged.

The exact endpoint of 3 × 2⁻⁵⁵ fmol remains unreachable in the D552 shared-voxel control. Both port orders refused and restored the initial stock on both CPU backends. The buffered control also refused. Order and rollback checks passed. Separately, D552 cleared the six sampling errors below. All 16 box events and 80 allocation and return checks passed.

On D540 all 80 allocation and return checks passed using the NumPy geometry. When the field event computed the geometry, six of eight compiled CPU JAX events accepted incorrect samples. Adjacent 2 µm cubes on a periodic 2 µm grid both sampled 2 mM instead of 1 and 2 mM. All eight NumPy events passed. The exact proof assumes correct voxel weights.

Within each backend, changing port order preserved the decision, grid and named debits. For mixed exchange NumPy returned 0.95 fmol and compiled CPU JAX returned one ULP more. Each backend obtained 1 + 2⁻⁵² for the three-port allocation in every permutation. In the two-port depletion control, the summed debit rounds to the initial stock. Both orders refuse and roll back despite the positive exact endpoint of 3 × 2⁻⁵⁵ fmol. The port-order check passes and exact endpoint recovery fails. On Wave 2, the buffered kernel also returned the original grid and zero debits for this exact positive endpoint in both backends and orders. All four trials at sixteen times that endpoint succeeded.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.route.passive_neutral_permeation@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Single-port return](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2269) · [Canonical scatter](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2513-L2564) · [Neutral total](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L2871-L2885) · [Buffered total](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L4026-L4038) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L7349-L7364) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/continuum_grid.py#L8107-L8119) · [Single-port half-step](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/operators/continuum_field_exchange.py#L3118) · [Shared half-step](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/operators/continuum_field_exchange.py#L3366) · [Neutral transport](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/laws/routes/passive_permeation.py#L43) · [Explicit ARS coefficients](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/surface_imex.py#L64-L66) · [Window runner](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/execution/windows.py#L613) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/tests/unit/test_species_exchange.py#L300) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/tests/unit/test_species_exchange.py#L2726) · [Debit spacing and summation order](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/FieldDepletion.lean#L20-L141) · [Word and TwoSum assumptions](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Passive step lower bound](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/FieldDepletion.lean#L189-L225) · [Kernel and sorted reference](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L50-L153) · [Public histories](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L254-L381) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/buffered_field_mixing.py#L98) · [Rounding in integer ticks](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L512-L566) · [Debits and grouping controls](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L570-L683) · [Single-debit reachability](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Representability of grouped debits](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/DebitPairing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d596-field)

[Tested engine cf1e3122a4c7](https://github.com/Eidosoma/Cells/commit/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine**

[NumPy residual and compensated addition](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/compensated_sum.py#L56-L70) · [TwoSum and pair_add](https://github.com/Eidosoma/Cells/blob/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a/src/cells/numerics/compensated_sum.py#L113-L138) · [Staged and final shares](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/PortReturns.lean#L19-L30) · [Signed posting budgets](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/RoundedReturns.lean#L208-L240) · [Two-word stock arithmetic](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Chemistry/GardCache.lean#L22-L146) · [Withdrawal-first recovery](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/CellsProofs/Tissue/SplitReturns.lean) · [Single-voxel controls](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L748-L868) · [Order and input loss controls](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L686-L745) · [Arithmetic trace](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py#L439-L456) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b5b8a9b7c25fef1a478ace73a8dee92c4831554f/lean/PROGRESS.md#d596-field)

[Tested engine cf1e3122a4c7](https://github.com/Eidosoma/Cells/commit/cf1e3122a4c7ef73dcde57cfcec44ff408839f2a) · [Evidence checkpoint b5b8a9b7c25f](https://github.com/Eidosoma/Cells/commit/b5b8a9b7c25fef1a478ace73a8dee92c4831554f)

**Engine**

[NumPy residual and compensated addition](https://github.com/Eidosoma/Cells/blob/ade52d638607669530408355dfb4a07a3f0d5420/src/cells/numerics/compensated_sum.py#L56-L70) · [TwoSum and pair_add](https://github.com/Eidosoma/Cells/blob/ade52d638607669530408355dfb4a07a3f0d5420/src/cells/numerics/compensated_sum.py#L113-L138) · [Staged and final shares](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/CellsProofs/Tissue/PortReturns.lean#L19-L30) · [Signed posting budgets](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/CellsProofs/Tissue/RoundedReturns.lean#L207-L240) · [Two-word stock arithmetic](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/CellsProofs/Chemistry/GardCache.lean#L22-L146) · [Withdrawal-first recovery](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/CellsProofs/Tissue/SplitReturns.lean) · [Single-voxel controls](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/checks/field_depletion.py#L748-L868) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/01350993b1d9f4da774311f88206b5df3d131d27/lean/PROGRESS.md#d591-split-returns)

[Tested engine ade52d638607](https://github.com/Eidosoma/Cells/commit/ade52d638607669530408355dfb4a07a3f0d5420) · [Evidence checkpoint 01350993b1d9](https://github.com/Eidosoma/Cells/commit/01350993b1d9f4da774311f88206b5df3d131d27)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Canonical scatter](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L2513-L2551) · [Neutral total](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L2868-L2877) · [Buffered total](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L4021-L4030) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L7345-L7356) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/continuum_grid.py#L8102-L8111) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_species_exchange.py#L2726) · [Common tick and rounding assumptions](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Single-debit reachability, signed sum and eight-share proof](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Spacing between adjacent words](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/FieldDepletion.lean#L20) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/buffered_field_mixing.py#L98) · [Endpoint and zero-buffer reference](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L49) · [Prefix calculation in integer ticks](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L528) · [Pairing and balanced-tree controls](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L578) · [Representability of an exact grouping](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/DebitPairing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/PROGRESS.md#d589-pairing)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint d95b0226168a](https://github.com/Eidosoma/Cells/commit/d95b0226168aee78f73514e8b53a79ceb3c238ed)

**Engine**

[NumPy residual and compensated addition](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/compensated_sum.py#L56-L70) · [TwoSum and pair_add](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/numerics/compensated_sum.py#L113-L138) · [Signed budget and two-word control](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Tissue/RoundedReturns.lean#L207-L240) · [Exact two-word fold](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/CellsProofs/Chemistry/GardCache.lean#L142) · [Control inputs and orders](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py#L684) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d95b0226168aee78f73514e8b53a79ceb3c238ed/lean/PROGRESS.md#d589-pairing)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint d95b0226168a](https://github.com/Eidosoma/Cells/commit/d95b0226168aee78f73514e8b53a79ceb3c238ed)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Canonical scatter](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L2513-L2551) · [Neutral total](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L2868-L2877) · [Buffered total](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L4021-L4030) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L7345-L7356) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/continuum_grid.py#L8102-L8111) · [Buffer fixture](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/tests/unit/test_species_exchange.py#L2726) · [Common tick and rounding assumptions](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Single-debit reachability, signed sum and eight-share proof](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Tissue/RoundedReturns.lean#L23-L206) · [Spacing between adjacent words](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Tissue/FieldDepletion.lean#L20) · [Buffered inputs](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/buffered_field_mixing.py#L98) · [Endpoint and zero-buffer reference](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py#L48) · [Prefix calculation in integer ticks](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py#L524) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/PROGRESS.md#d588-returns)

[Tested engine 2eeba261f991](https://github.com/Eidosoma/Cells/commit/2eeba261f99186a700566d57694b5276d7f62651) · [Evidence checkpoint acabd40feae8](https://github.com/Eidosoma/Cells/commit/acabd40feae87e6e1682ab7050dabde7c91e7f7c)

**Engine**

[NumPy residual and compensated addition](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/compensated_sum.py#L56-L70) · [TwoSum and pair_add](https://github.com/Eidosoma/Cells/blob/2eeba261f99186a700566d57694b5276d7f62651/src/cells/numerics/compensated_sum.py#L113-L138) · [Signed budget and two-word control](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Tissue/RoundedReturns.lean#L207-L240) · [Exact two-word fold](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/CellsProofs/Chemistry/GardCache.lean#L142) · [Control inputs and orders](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py#L581) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/acabd40feae87e6e1682ab7050dabde7c91e7f7c/lean/PROGRESS.md#d588-returns)

[Tested engine 2eeba261f991](https://github.com/Eidosoma/Cells/commit/2eeba261f99186a700566d57694b5276d7f62651) · [Evidence checkpoint acabd40feae8](https://github.com/Eidosoma/Cells/commit/acabd40feae87e6e1682ab7050dabde7c91e7f7c)

**Engine**

[NumPy residual and compensated addition](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/numerics/compensated_sum.py#L56-L70) · [TwoSum and pair_add](https://github.com/Eidosoma/Cells/blob/ce90af69134c9de80bc114d75465702b1187961b/src/cells/numerics/compensated_sum.py#L113-L138) · [Two-word arithmetic](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Chemistry/GardCache.lean) · [Single-debit spacing](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Tissue/FieldDepletion.lean) · [Prefixes and the one-tick example](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/CellsProofs/Tissue/PortReturns.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/27114ec26f63737aa625fd270522d819b55b19cf/lean/PROGRESS.md#d587-recovery)

[Tested engine ce90af69134c](https://github.com/Eidosoma/Cells/commit/ce90af69134c9de80bc114d75465702b1187961b) · [Evidence checkpoint 27114ec26f63](https://github.com/Eidosoma/Cells/commit/27114ec26f63737aa625fd270522d819b55b19cf)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.route.passive_neutral_permeation@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Single-port return](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2269) · [Canonical scatter](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2513-L2551) · [Neutral total](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2868-L2877) · [Buffered total](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L4021-L4030) · [Neutral increment](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L7345-L7356) · [Buffered increment](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L8102-L8111) · [Single-port half-step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L3118) · [Shared half-step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L3366) · [Neutral transport](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/laws/routes/passive_permeation.py#L43) · [Explicit ARS coefficients](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/surface_imex.py#L64-L66) · [Window runner](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/execution/windows.py#L613) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/tests/unit/test_species_exchange.py#L300) · [Debit spacing and summation order](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/FieldDepletion.lean#L20-L141) · [Two-word alternative](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/FieldDepletion.lean#L147-L173) · [Word and TwoSum assumptions](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Chemistry/GardCache.lean#L17-L36) · [Passive step lower bound](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/FieldDepletion.lean#L189-L225) · [Kernel and sorted reference](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/field_depletion.py#L43) · [Public histories](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/field_depletion.py#L309) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/field_depletion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/PROGRESS.md#d586-field-returns)

[Tested engine 8a1c1eb217c6](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) · [Evidence checkpoint 9d25100236f2](https://github.com/Eidosoma/Cells/commit/9d25100236f2fce1a8d733637252485e7bbf9bf0)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Simultaneous allocation](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2606) · [Shared return](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L2657) · [Public overlap step](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L3366) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/tests/unit/test_species_exchange.py#L300) · [Exact shared-voxel return and positivity](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/overlapping_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/PROGRESS.md#d586-field-returns)

[Tested engine 8a1c1eb217c6](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) · [Evidence checkpoint 9d25100236f2](https://github.com/Eidosoma/Cells/commit/9d25100236f2fce1a8d733637252485e7bbf9bf0)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Buffer equilibrium](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L3069) · [Speciation divergence](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L3138) · [Buffered return](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/numerics/continuum_grid.py#L3822) · [Buffered operator](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/src/cells/operators/continuum_field_exchange.py#L4927) · [Buffered fixture](https://github.com/Eidosoma/Cells/blob/8a1c1eb217c6f027c6742c6245bf76dde93b32bd/tests/unit/test_species_exchange.py#L2726) · [Equilibrated mixing proof](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/CellsProofs/Tissue/BufferedFieldMixing.lean) · [Declared synthetic cases and measurements](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/data/buffered_field_mixing.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/checks/buffered_field_mixing.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9d25100236f2fce1a8d733637252485e7bbf9bf0/lean/PROGRESS.md#d586-field-returns)

[Tested engine 8a1c1eb217c6](https://github.com/Eidosoma/Cells/commit/8a1c1eb217c6f027c6742c6245bf76dde93b32bd) · [Evidence checkpoint 9d25100236f2](https://github.com/Eidosoma/Cells/commit/9d25100236f2fce1a8d733637252485e7bbf9bf0)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Merge repeated voxel indices](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L1988) · [Box intersections](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L2013) · [Allocation](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L2606) · [Total return](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L2657) · [Increment return](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L7064) · [Field event with total storage](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L3141) · [Field event with increment storage](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L6650) · [Two-port fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L5824) · [Stencil and refusal controls](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L5961) · [Competing boxes](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L6634) · [Translation and mesh controls](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L6927) · [Physical volume and lower-face proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/BoxContact.lean) · [Shared allocation and material balance](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/box_contact.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Simultaneous allocation](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L2606) · [Shared return](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L2657) · [Public overlap step](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L3366) · [Moving field fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L300) · [Exact shared-voxel return and positivity](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/overlapping_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Buffer equilibrium](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L3069) · [Speciation divergence](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L3138) · [Buffered return](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/numerics/continuum_grid.py#L3822) · [Buffered operator](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/continuum_field_exchange.py#L4927) · [Buffered fixture](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_exchange.py#L2726) · [Equilibrated mixing proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Tissue/BufferedFieldMixing.lean) · [Declared synthetic cases and measurements](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/buffered_field_mixing.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/buffered_field_mixing.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Physical volume and box span](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/operators/continuum_field_exchange.py#L534) · [Box intersections and voxel indices](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/numerics/continuum_grid.py#L1952) · [Volume-weighted allocation and total-storage return](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/numerics/continuum_grid.py#L2466) · [Increment sampling and return](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/numerics/continuum_grid.py#L6902) · [Field event with total storage](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/operators/continuum_field_exchange.py#L3133) · [Field event with increment storage](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/src/cells/operators/continuum_field_exchange.py#L6619) · [Two-port fixture](https://github.com/Eidosoma/Cells/blob/2f2c701acdf99239e70880a91f75c8ef619127bb/tests/unit/test_species_exchange.py#L5824) · [Physical volume and lower-face proofs](https://github.com/Eidosoma/Cells/blob/aa9684996a999e5102e58be3dcb0ec7709ae4ab8/lean/CellsProofs/Tissue/BoxContact.lean) · [Shared allocation and material balance](https://github.com/Eidosoma/Cells/blob/aa9684996a999e5102e58be3dcb0ec7709ae4ab8/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/aa9684996a999e5102e58be3dcb0ec7709ae4ab8/lean/checks/box_contact.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/aa9684996a999e5102e58be3dcb0ec7709ae4ab8/lean/PROGRESS.md#d540-box-contact)

[Tested engine 2f2c701acdf9](https://github.com/Eidosoma/Cells/commit/2f2c701acdf99239e70880a91f75c8ef619127bb) · [Evidence checkpoint aa9684996a99](https://github.com/Eidosoma/Cells/commit/aa9684996a999e5102e58be3dcb0ec7709ae4ab8)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Simultaneous allocation](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L2210) · [Canonical grid return](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/numerics/continuum_grid.py#L2246) · [Public overlap operator and rollback](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/src/cells/operators/continuum_field_exchange.py#L2688) · [Moving field host fixture](https://github.com/Eidosoma/Cells/blob/f4996e40fa39f083cf7c1632dd6acda6863bd80c/tests/unit/test_species_exchange.py#L300) · [Exact shared-voxel return and positivity](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/checks/overlapping_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/277fe42e51906c81938ea02c54d57fc6f320b7a6/lean/PROGRESS.md#d502-total-depletion)

[Tested engine f4996e40fa39](https://github.com/Eidosoma/Cells/commit/f4996e40fa39f083cf7c1632dd6acda6863bd80c) · [Evidence checkpoint 277fe42e5190](https://github.com/Eidosoma/Cells/commit/277fe42e51906c81938ea02c54d57fc6f320b7a6)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.continuum_field_exchange@1`

[Equilibration of buffered species](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L2625) · [Speciation divergence](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L2707) · [Buffered field return and per-port heat](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L3367) · [Rounded debits and positivity check](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/numerics/continuum_grid.py#L3516) · [Buffered composite operator](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/src/cells/operators/continuum_field_exchange.py#L4004) · [Public field fixture](https://github.com/Eidosoma/Cells/blob/a890f25777e975331012a699cb2eb6eea0a8cdc1/tests/unit/test_species_exchange.py#L2714) · [Equilibrated mixing proof](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/CellsProofs/Tissue/BufferedFieldMixing.lean) · [Declared synthetic cases and measurements](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/checks/data/buffered_field_mixing.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/checks/buffered_field_mixing.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/128f532d1fd52132bca9266b76b7927db9bb806f/lean/PROGRESS.md#fr84-buffered-field-mixing)

[Tested engine a890f25777e9](https://github.com/Eidosoma/Cells/commit/a890f25777e975331012a699cb2eb6eea0a8cdc1) · [Evidence checkpoint 128f532d1fd5](https://github.com/Eidosoma/Cells/commit/128f532d1fd52132bca9266b76b7927db9bb806f)

**Reference calculation**

[Exact partition, material balance and positivity](https://github.com/Eidosoma/Cells/blob/611dbc848828ac93f05691c6bfcfefd08f5a3796/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/611dbc848828ac93f05691c6bfcfefd08f5a3796/lean/checks/overlapping_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/611dbc848828ac93f05691c6bfcfefd08f5a3796/lean/PROGRESS.md#fr84-overlapping-partition)

[Evidence checkpoint 611dbc848828](https://github.com/Eidosoma/Cells/commit/611dbc848828ac93f05691c6bfcfefd08f5a3796)

## Biological evidence

**Not assessable.** Separately measured changes of each donor’s stock and the independently measured gain integrated over the common field in the same interval.

- [The sum of two donors’ stock changes can be recovered from an independent measurement of the same shared field over one interval, after accounting for other sources and sinks.](../WET_LAB_EVIDENCE.md#pair-overlapping-donors-field-budget) · Comparison unresolved

Overlapping roots yield a directly measured oxygen field, and a separate droplet experiment tracks the sizes of two donors. The measured quantities do not determine their individual contributions to a complete common field.

**Unit** Amount per donor and over the receiving volume, in consistent molar units

### koop_jakobsen2021_root_oxygen_overlap@1

Oxygen released by roots of Elymus athericus enters waterlogged sediment. Fig. 2 identifies overlapping oxygenated zones. Fig. 4 follows the aggregate response to light and dark. [Koop-Jakobsen, Meier and Mueller (2021), Fig. 2, LM2 and LM3](https://doi.org/10.3389/fpls.2021.669751)

- **Evidence role** descriptive

Two of four low-marsh preparations are identified as overlapping. Planar images resolve about five pixels per millimetre. There are no separate donor flux estimates for the overlap.

A calibrated spatial map detects the common oxygen field. Each contributing root’s inventory change and the full field gain remain unresolved. [Dataset manifest](../checks/data/overlapping_field_exchange.json) · [Comparison verdict](../PROGRESS.md#fr84-overlapping-partition)

### paul_dhar2022_evaporating_pair@1

A 6 µL pendant and a 4 µL sessile water droplet evaporate simultaneously in air. Paul’s thesis chapter 5, Figs. 5.2 and 5.4 and Table 5.2, details the paper’s optical records and inferred humidity. [Paul and Dhar (2022), paired evaporation series](https://doi.org/10.1115/1.4055674)

- **Evidence role** descriptive

Three runs per condition. The authors report deviations within 5% of the mean. The change in liquid volume depends on the geometry inferred from images.

Both donor histories were observed. Local vapor humidity came from the evaporation-rate model, leaving the receiving field without an independent inventory. [Dataset manifest](../checks/data/overlapping_field_exchange.json) · [Comparison verdict](../PROGRESS.md#fr84-overlapping-partition)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
