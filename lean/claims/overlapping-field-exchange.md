<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Overlapping ports preserve positive stocks and share at most one voxel volume

Each neutral port draws the same fraction of its sampled stock and contact volume. The allocation preserves its sampled concentration and cannot overdraw a voxel. With a uniform concentration and enough volume at each touched voxel, every mesh gives the same amount for the same physical box. After simultaneous uptake and secretion the voxel stocks stay positive, their summed change equals the total stage change, and renaming ports leaves the exact result unchanged.

## Assumptions

- A finite nonempty grid has equal positive voxel volumes. Each port’s nonnegative geometric weights sum to one over distinct voxels. The weights stay fixed over the exchange.
- For a physical box each weight is the intersection volume divided by contact volume, including periodic images. The proof takes these weights as inputs. The positive ratio ρ is contact volume divided by voxel volume. The original one-voxel case has ρ = 1.
- Total demand at a voxel is the sum of ρ times geometric weight over ports. Each port divides its requested amounts and volume by the largest demand where its weight is positive, with a minimum divisor of one. Initial voxel stocks and stage endpoints are positive.
- A port taking up solute scales its drawn stock in proportion to its endpoint. A secreting port adds a uniform concentration increment to its allocated volume. The identities use exact real arithmetic.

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

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib finite supremum bounds imported to bound every port allocation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L721) · [Mathlib Equiv.sum_comp imported to reindex finite port sums](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L658) · [Local port balance and proportional-uptake specialization](../CellsProofs/Tissue/ContinuumFieldExchange.lean) · [Mathlib Finset.sum_div specialized to the total intersection volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Field.lean#L22) · [Mathlib Finset.mul_sum specialized to the volume-scaled sample](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L51) · [Mathlib Int.floor_eq_iff specialized to the lower face of a box](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Floor/Ring.lean#L69)

Uses [Finite field exchange conserves stock and releases the ideal mixing heat](continuum-field-exchange.md)

## Numerical comparison

**Failed.** The exact endpoint of 3 × 2⁻⁵⁵ fmol remains unreachable in the D552 shared-voxel control. Both port orders refused and restored the initial stock on both CPU backends. The buffered control also refused. Order and rollback checks passed. Separately, D552 cleared the six sampling errors below. All 16 box events and 80 allocation and return checks passed.

On D540 all 80 allocation and return checks passed using the NumPy geometry. When the field event computed the geometry, six of eight compiled CPU JAX events accepted incorrect samples. Adjacent 2 µm cubes on a periodic 2 µm grid both sampled 2 mM instead of 1 and 2 mM. All eight NumPy events passed. The exact proof assumes correct voxel weights.

Within each backend, changing port order preserved the decision, grid and named debits. For mixed exchange NumPy returned 0.95 fmol and compiled CPU JAX returned one ULP more. Each backend obtained 1 + 2⁻⁵² for the three-port allocation in every permutation. In the two-port depletion control, the summed debit rounds to the initial stock. Both orders refuse and roll back despite the positive exact endpoint of 3 × 2⁻⁵⁵ fmol. The port-order check passes and exact endpoint recovery fails. On Wave 2, the buffered kernel also returned the original grid and zero debits for this exact positive endpoint in both backends and orders. All four trials at sixteen times that endpoint succeeded.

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
