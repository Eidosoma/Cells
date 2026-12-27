<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Symmetry, memory and matched offers in periodic cube contacts

Each retained sine and cosine pair depends only on displacement. The finite three-dimensional response is symmetric and invariant under a common translation or integer phase wraps. For lag m ≥ 2, an impulse contributes the input and output averaging factors times decay raised to m−1. With local concentration c, volume V, accumulated peer withdrawal I and last peer increment p, a matched offer is positive exactly when 2I + p < 2cV. In a 3/2 µm³ box, two histories with the same rounded I and the same p can require opposite decisions. Holding the local history fixed, additional earlier and last-interval peer withdrawals a and b lower the next offer by (a + 3b/2)/V. For a stationary cube, the two short lags have combined time weight 1 up to one step and 2 − t from one to two steps. The integral of each exponential mode and a bound on their weighted tail give a separate test of the sign near zero.

## Assumptions

- Source and reader use equal real form factors on each axis. Each matched sine and cosine group has one modal weight, including the common decay.
- The timestep and diffusivity give a nonnegative modal exponent. At zero, the averaging factor is one. The first two lags have a separate short-range calculation.
- The delayed-mode recurrence concerns the retained frequencies. The two short lags use the periodic heat kernel separately.
- V > 0 in µm³, c in µM, I and p in zmol. The predictor adds p/2 to I. The boundary example has zero local uptake, c = 7505999378950827/2⁵⁴ and two prescribed totals 1/4 − k·2⁻⁵⁵ and 1/4 + 2⁻⁵⁴.
- The impossibility result assumes both midpoint ties bracketing 1/2 round to 1/2. At fixed c and V the predicate sees only this leading word and p. No assumption about rounding other values is needed.
- Compare nonnegative additional peer withdrawals at a fixed local state, including zero as an endpoint. The order comparison needs no absolute value for the local response. The numerical example with residual 2δ − h assumes that the short response plus 1/8 equals the chosen background in a unit box.
- For the stationary cube use the Gaussian overlap at early times, with its stated one-axis error bound, and the nonnegative squared sinc weights with bounded total mass at later times. The split time z is in (0,1] in units of a timestep. The omitted-mode bound uses exponents x ≥ 1.
- In the unit-box replay only the older history is truncated to its mean. The positive margin for the four offers assumes a short-lag debit of at most 0.414074208424125355 µM. The rational enclosure of that debit is a numerical check. The formal statements do not certify floating-point quadrature.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PeriodicContact.difference](../CellsProofs/Tissue/PeriodicContact.lean#L22)
- [CellsProofs.Tissue.PeriodicContact.translate](../CellsProofs/Tissue/PeriodicContact.lean#L26)
- [CellsProofs.Tissue.PeriodicContact.symmetric](../CellsProofs/Tissue/PeriodicContact.lean#L37)
- [CellsProofs.Tissue.PeriodicContact.shift_kernel](../CellsProofs/Tissue/PeriodicContact.lean#L45)
- [CellsProofs.Tissue.PeriodicContact.weights](../CellsProofs/Tissue/PeriodicContact.lean#L56)
- [CellsProofs.Tissue.PeriodicContact.recent_only](../CellsProofs/Tissue/PeriodicContact.lean#L75)
- [CellsProofs.Tissue.PeriodicContact.delay](../CellsProofs/Tissue/PeriodicContact.lean#L78)
- [CellsProofs.Tissue.PeriodicContact.readout](../CellsProofs/Tissue/PeriodicContact.lean#L88)
- [CellsProofs.Tissue.PeriodicContact.peer_offer_pos](../CellsProofs/Tissue/PeriodicContact.lean#L394)
- [CellsProofs.Tissue.PeriodicContact.peer_offer_boundary](../CellsProofs/Tissue/PeriodicContact.lean#L437)
- [CellsProofs.Tissue.PeriodicContact.peer_head_alias](../CellsProofs/Tissue/PeriodicContact.lean#L453)
- [CellsProofs.Tissue.PeriodicContact.peer_debit](../CellsProofs/Tissue/PeriodicContact.lean#L402)
- [CellsProofs.Tissue.PeriodicContact.peer_order](../CellsProofs/Tissue/PeriodicContact.lean#L409)
- [CellsProofs.Tissue.PeriodicContact.zero_peer_accepts](../CellsProofs/Tissue/PeriodicContact.lean#L418)
- [CellsProofs.Tissue.PeriodicContact.zero_peer_example](../CellsProofs/Tissue/PeriodicContact.lean#L428)
- [CellsProofs.Tissue.PeriodicShortLag.late_zero](../CellsProofs/Tissue/PeriodicShortLag.lean#L29)
- [CellsProofs.Tissue.PeriodicShortLag.late_nonzero](../CellsProofs/Tissue/PeriodicShortLag.lean#L46)
- [CellsProofs.Tissue.PeriodicShortLag.late_bound](../CellsProofs/Tissue/PeriodicShortLag.lean#L71)
- [CellsProofs.Tissue.PeriodicShortLag.tail_bound](../CellsProofs/Tissue/PeriodicShortLag.lean#L86)
- [CellsProofs.Tissue.PeriodicShortLag.early_linear](../CellsProofs/Tissue/PeriodicShortLag.lean#L103)
- [CellsProofs.Tissue.PeriodicShortLag.early_bound](../CellsProofs/Tissue/PeriodicShortLag.lean#L123)
- [CellsProofs.Tissue.PeriodicShortLag.nominal_margin](../CellsProofs/Tissue/PeriodicShortLag.lean#L162)

Proof sources [Imported Mathlib Real.cos_sub to contract each sine and cosine pair](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L560) · [Imported Mathlib Real.cos_add_int_mul_two_pi for periodicity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Basic.lean#L345) · [Imported Mathlib Real.add_one_le_exp for the averaging bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L641) · [Local delayed-mode recurrence](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L68) · [Imported Mathlib div_lt_iff₀ to clear a positive volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1080) · [Local matched predictor, sign test and indistinguishable rounded inputs](https://github.com/Eidosoma/Cells/blob/9344fe8c23099e8ea5eed26fbbf461288845c7b6/lean/CellsProofs/Tissue/PeriodicContact.lean#L391) · [Local proof of order for the matched predictor](https://github.com/Eidosoma/Cells/blob/9de69668764d3cceffbc686200bc545eb2b1ecd2/lean/CellsProofs/Tissue/PeriodicContact.lean#L409) · [Imported Mathlib div_nonneg for the additional debit per volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L831) · [Local stationary integrals and sufficient margin for the unit box](https://github.com/Eidosoma/Cells/blob/280a8b90ed9d8d7c3efbfe970b27bb516c81d071/lean/CellsProofs/Tissue/PeriodicShortLag.lean#L24) · [Imported Mathlib intervalIntegral.integral_eq_sub_of_hasDerivAt for both integrals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Imported Mathlib Summable.tsum_le_tsum for the omitted tail](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Algebra/InfiniteSum/Order.lean#L146) · [Numerical bounds from Mathlib Real.pi_gt_d20 and Real.pi_lt_d20](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Pi/Bounds.lean#L190-L206)

## Numerical comparison

**Failed.** On D573 the stationary test matched 14/18 signs. Both controls passed at every order. The default 40/12 nodes missed all four near-zero signs, while 80/24 and 160/48 recovered them. D573 passed 6/6 order series with local uptake and matched 10/18 peer-only signs. On D571 and D567 four ordinary histories passed, with maximum error 1.85 × 10⁻¹³ µM across 40 offers. Both also matched 10/18 peer-only signs.

**Engine**

[Time quadrature](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L891) · [Short-range input](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1315) · [CPU offer](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1410) · [Short-lag definition](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md#L67) · [Short-lag integral and tail bounds](https://github.com/Eidosoma/Cells/blob/280a8b90ed9d8d7c3efbfe970b27bb516c81d071/lean/CellsProofs/Tissue/PeriodicShortLag.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/280a8b90ed9d8d7c3efbfe970b27bb516c81d071/lean/checks/periodic_short_lag.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/280a8b90ed9d8d7c3efbfe970b27bb516c81d071/lean/PROGRESS.md#d573-short-lag)

[Tested engine 8664dff1a06f](https://github.com/Eidosoma/Cells/commit/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) · [Evidence checkpoint 280a8b90ed9d](https://github.com/Eidosoma/Cells/commit/280a8b90ed9d8d7c3efbfe970b27bb516c81d071)

**Engine**

[Retained modes](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L931) · [Short lags](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1090) · [CPU offer](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1380) · [Matched shift and sign check](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1406) · [Accumulated peer amounts](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1457) · [Full restart](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/periodic_contact.py#L1622) · [Retained modes and inventory identities](https://github.com/Eidosoma/Cells/blob/9de69668764d3cceffbc686200bc545eb2b1ecd2/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9de69668764d3cceffbc686200bc545eb2b1ecd2/lean/checks/periodic_cube.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9de69668764d3cceffbc686200bc545eb2b1ecd2/lean/PROGRESS.md#d573-peer-order)

[Tested engine 8664dff1a06f](https://github.com/Eidosoma/Cells/commit/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) · [Evidence checkpoint 9de69668764d](https://github.com/Eidosoma/Cells/commit/9de69668764d3cceffbc686200bc545eb2b1ecd2)

**Engine**

[Retained modes](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L931) · [Short lags](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L1090) · [CPU offer](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L1380) · [Matched shift and sign check](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L1406) · [Accumulated peer amounts](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L1457) · [Full restart](https://github.com/Eidosoma/Cells/blob/3af0852879bfddae621f31d27abb507f07dfbea6/src/cells/execution/cuda_fused/periodic_contact.py#L1622) · [Retained modes and inventory identities](https://github.com/Eidosoma/Cells/blob/50e5adfe50b52f5a5a7f4c61baa6be4b0cce9d83/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/50e5adfe50b52f5a5a7f4c61baa6be4b0cce9d83/lean/checks/periodic_cube.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/50e5adfe50b52f5a5a7f4c61baa6be4b0cce9d83/lean/PROGRESS.md#d571-periodic-response)

[Tested engine 3af0852879bf](https://github.com/Eidosoma/Cells/commit/3af0852879bfddae621f31d27abb507f07dfbea6) · [Evidence checkpoint 50e5adfe50b5](https://github.com/Eidosoma/Cells/commit/50e5adfe50b52f5a5a7f4c61baa6be4b0cce9d83)

**Engine**

[Mode tables](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L609) · [Short lag kernels](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L768) · [Moving offer](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1050) · [Withdrawal](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1092) · [Full restart](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/periodic_contact.py#L1274) · [Retained modes and inventory identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/periodic_cube.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-periodic-response)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

## Biological evidence

**Open.** Measure the concentration averaged over a moving contact after a known localized change, with positions, diffusivity and boundary conditions recorded independently.

**Unit** µM, µm and s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
