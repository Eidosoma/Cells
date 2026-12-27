<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Symmetry, memory and matched offers in periodic cube contacts

Each retained sine and cosine pair depends only on displacement. The finite three-dimensional response is symmetric and invariant under a common translation or integer phase wraps. For lag m ≥ 2, an impulse contributes the input and output averaging factors times decay raised to m−1. With local concentration c, volume V, accumulated peer withdrawal I and last peer increment p, a matched offer is positive exactly when 2I + p < 2cV. In a 3/2 µm³ box, two histories with the same rounded I and the same p can require opposite decisions. Holding the local history fixed, additional earlier and last-interval peer withdrawals a and b lower the next offer by (a + 3b/2)/V. For a stationary cube, the two short lags have combined time weight 1 up to one step and 2 − t from one to two steps. The integral of each exponential mode and a bound on their weighted tail give a separate test of the sign near zero. For a stationary offer with nonnegative debits, exact subtraction preserves the strict decision at every integer cutoff precisely when the estimated and mathematical debits have the same floor in tick units. Testing the two adjacent cutoffs suffices. On the specified grid, subtracting the high debit word first and comparing the remaining concentration to the low word last preserves the decision when the split estimate has the correct floor.

## Assumptions

- Source and reader use equal real form factors on each axis. Each matched sine and cosine group has one modal weight, including the common decay.
- The timestep and diffusivity give a nonnegative modal exponent. At zero, the averaging factor is one. The first two lags have a separate short-range calculation.
- The delayed-mode recurrence concerns the retained frequencies. The two short lags use the periodic heat kernel separately.
- V > 0 in µm³, c in µM, I and p in zmol. The predictor adds p/2 to I. The boundary example has zero local uptake, c = 7505999378950827/2⁵⁴ and two prescribed totals 1/4 − k·2⁻⁵⁵ and 1/4 + 2⁻⁵⁴.
- The impossibility result assumes both midpoint ties bracketing 1/2 round to 1/2. At fixed c and V the predicate sees only this leading word and p. No assumption about rounding other values is needed.
- Compare nonnegative additional peer withdrawals at a fixed local state, including zero as an endpoint. The order comparison needs no absolute value for the local response. The numerical example with residual 2δ − h assumes that the short response plus 1/8 equals the chosen background in a unit box.
- For the stationary cube use the Gaussian overlap at early times, with its stated one-axis error bound, and the nonnegative squared sinc weights with bounded total mass at later times. The split time z is in (0,1] in units of a timestep. The omitted-mode bound uses exponents x ≥ 1.
- In the unit-box replay only the older history is truncated to its mean. The positive margin for the four offers assumes a short-lag debit of at most 0.414074208424125355 µM. The rational enclosure of that debit is a numerical check. The formal statements do not certify floating-point quadrature.
- The cube width is 7/8 of the period for the squared sinc mass bound. Numerical enclosures supply the debit intervals at 16 and 20 ms. One tick is 2⁻⁵⁶ µM. The proof treats the input words as exact numbers and does not establish rounding behavior of the compiled kernel.
- For the split comparison, measure in ticks. The background is a multiple of eight, the old local history is 2⁵³ − 8 and peer withdrawal is 0 to 7. The high word is a multiple of four within 2³⁷ of the cutoff. Each subtraction preserves exact signed integers i and 4i for |i| ≤ 2⁵³.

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
- [CellsProofs.Tissue.PeriodicShortLag.late_zero](../CellsProofs/Tissue/PeriodicShortLag.lean#L32)
- [CellsProofs.Tissue.PeriodicShortLag.late_nonzero](../CellsProofs/Tissue/PeriodicShortLag.lean#L68)
- [CellsProofs.Tissue.PeriodicShortLag.late_bound](../CellsProofs/Tissue/PeriodicShortLag.lean#L93)
- [CellsProofs.Tissue.PeriodicShortLag.tail_bound](../CellsProofs/Tissue/PeriodicShortLag.lean#L108)
- [CellsProofs.Tissue.PeriodicShortLag.early_linear](../CellsProofs/Tissue/PeriodicShortLag.lean#L205)
- [CellsProofs.Tissue.PeriodicShortLag.early_bound](../CellsProofs/Tissue/PeriodicShortLag.lean#L225)
- [CellsProofs.Tissue.PeriodicShortLag.nominal_margin](../CellsProofs/Tissue/PeriodicShortLag.lean#L264)
- [CellsProofs.Tissue.PeriodicOffer.subtract_short](../CellsProofs/Tissue/PeriodicOffer.lean#L21)
- [CellsProofs.Tissue.PeriodicOffer.debit_below_cut](../CellsProofs/Tissue/PeriodicOffer.lean#L27)
- [CellsProofs.Tissue.PeriodicOffer.accept_iff](../CellsProofs/Tissue/PeriodicOffer.lean#L37)
- [CellsProofs.Tissue.PeriodicOffer.refuse_iff](../CellsProofs/Tissue/PeriodicOffer.lean#L48)
- [CellsProofs.Tissue.PeriodicOffer.refine_iff](../CellsProofs/Tissue/PeriodicOffer.lean#L62)
- [CellsProofs.Tissue.PeriodicOffer.consistent](../CellsProofs/Tissue/PeriodicOffer.lean#L68)
- [CellsProofs.Tissue.PeriodicOffer.debit_interval](../CellsProofs/Tissue/PeriodicOffer.lean#L79)
- [CellsProofs.Tissue.PeriodicOffer.margin](../CellsProofs/Tissue/PeriodicOffer.lean#L87)
- [CellsProofs.Tissue.PeriodicOffer.residual_bound](../CellsProofs/Tissue/PeriodicOffer.lean#L97)
- [CellsProofs.Tissue.PeriodicOffer.eventual_verdict](../CellsProofs/Tissue/PeriodicOffer.lean#L106)
- [CellsProofs.Tissue.PeriodicOffer.certified_sign](../CellsProofs/Tissue/PeriodicOffer.lean#L119)
- [CellsProofs.Tissue.PeriodicOffer.integer_cut](../CellsProofs/Tissue/PeriodicOffer.lean#L127)
- [CellsProofs.Tissue.PeriodicOffer.unit_ticks](../CellsProofs/Tissue/PeriodicOffer.lean#L145)
- [CellsProofs.Tissue.PeriodicOffer.stationary_cut](../CellsProofs/Tissue/PeriodicOffer.lean#L154)
- [CellsProofs.Tissue.PeriodicOffer.rounded_cut](../CellsProofs/Tissue/PeriodicOffer.lean#L166)
- [CellsProofs.Tissue.PeriodicOffer.common_refusal](../CellsProofs/Tissue/PeriodicOffer.lean#L174)
- [CellsProofs.Tissue.PeriodicOffer.nearest_word](../CellsProofs/Tissue/PeriodicOffer.lean#L188)
- [CellsProofs.Tissue.PeriodicOffer.nearest_sign](../CellsProofs/Tissue/PeriodicOffer.lean#L205)
- [CellsProofs.Tissue.PeriodicOffer.adjacent_tests](../CellsProofs/Tissue/PeriodicOffer.lean#L216)
- [CellsProofs.Tissue.PeriodicOffer.same_floor](../CellsProofs/Tissue/PeriodicOffer.lean#L234)
- [CellsProofs.Tissue.PeriodicOffer.coarse_word](../CellsProofs/Tissue/PeriodicOffer.lean#L243)
- [CellsProofs.Tissue.PeriodicOffer.sixteen_ms](../CellsProofs/Tissue/PeriodicOffer.lean#L252)
- [CellsProofs.Tissue.PeriodicOffer.sixteen_split](../CellsProofs/Tissue/PeriodicOffer.lean#L280)
- [CellsProofs.Tissue.PeriodicShortLag.late_antitone](../CellsProofs/Tissue/PeriodicShortLag.lean#L50)
- [CellsProofs.Tissue.PeriodicShortLag.axis_nonneg](../CellsProofs/Tissue/PeriodicShortLag.lean#L128)
- [CellsProofs.Tissue.PeriodicShortLag.axis_scale](../CellsProofs/Tissue/PeriodicShortLag.lean#L133)
- [CellsProofs.Tissue.PeriodicShortLag.positive_mode](../CellsProofs/Tissue/PeriodicShortLag.lean#L140)
- [CellsProofs.Tissue.PeriodicShortLag.axis_mass](../CellsProofs/Tissue/PeriodicShortLag.lean#L150)
- [CellsProofs.Tissue.PeriodicShortLag.cube_mass](../CellsProofs/Tissue/PeriodicShortLag.lean#L180)
- [CellsProofs.Tissue.PeriodicShortLag.cube_tail](../CellsProofs/Tissue/PeriodicShortLag.lean#L192)
- [CellsProofs.Tissue.PeriodicOffer.remaining_exact](../CellsProofs/Tissue/PeriodicOffer.lean#L305)
- [CellsProofs.Tissue.PeriodicOffer.split_decision](../CellsProofs/Tissue/PeriodicOffer.lean#L332)

Proof sources [Imported Mathlib Real.cos_sub to contract each sine and cosine pair](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Trigonometric.lean#L560) · [Imported Mathlib Real.cos_add_int_mul_two_pi for periodicity](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Basic.lean#L345) · [Imported Mathlib Real.add_one_le_exp for the averaging bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L641) · [Local delayed-mode recurrence](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Tissue/PeriodicContact.lean#L68) · [Imported Mathlib div_lt_iff₀ to clear a positive volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1080) · [Local matched predictor, sign test and indistinguishable rounded inputs](https://github.com/Eidosoma/Cells/blob/9344fe8c23099e8ea5eed26fbbf461288845c7b6/lean/CellsProofs/Tissue/PeriodicContact.lean#L391) · [Local proof of order for the matched predictor](https://github.com/Eidosoma/Cells/blob/9de69668764d3cceffbc686200bc545eb2b1ecd2/lean/CellsProofs/Tissue/PeriodicContact.lean#L409) · [Imported Mathlib div_nonneg for the additional debit per volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L831) · [Local stationary integrals and sufficient margin for the unit box](https://github.com/Eidosoma/Cells/blob/280a8b90ed9d8d7c3efbfe970b27bb516c81d071/lean/CellsProofs/Tissue/PeriodicShortLag.lean#L24) · [Imported Mathlib intervalIntegral.integral_eq_sub_of_hasDerivAt for both integrals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Imported Mathlib Summable.tsum_le_tsum for the omitted tail](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Algebra/InfiniteSum/Order.lean#L146) · [Imported Mathlib Real.pi_gt_d20 and Real.pi_lt_d20](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Pi/Bounds.lean#L190-L206) · [Local proof of the strict offer decision and its refinement rule](https://github.com/Eidosoma/Cells/blob/795fe4cf180ff318a8c7985afff79668fd5ccf4b/lean/CellsProofs/Tissue/PeriodicOffer.lean#L37) · [Local proof for adjacent cutoffs, including the 16 ms split debit](https://github.com/Eidosoma/Cells/blob/795fe4cf180ff318a8c7985afff79668fd5ccf4b/lean/CellsProofs/Tissue/PeriodicOffer.lean#L216) · [Local coefficient and tail estimates for the 7/8 cube](https://github.com/Eidosoma/Cells/blob/795fe4cf180ff318a8c7985afff79668fd5ccf4b/lean/CellsProofs/Tissue/PeriodicShortLag.lean#L123) · [Imported Mathlib tendsto_order for eventual decisions](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Order/Basic.lean#L115) · [Imported Mathlib abs_le for the residual interval](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Group/Abs.lean#L60) · [Imported Mathlib Nat.floor_lt and Nat.floor_le for the decision cutoffs](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Floor/Semiring.lean#L38-L47) · [Imported Mathlib intervalIntegral.integral_mono_on for late modes](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/Basic.lean#L1169) · [Imported Mathlib summable_of_sum_range_le for one axis](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Algebra/InfiniteSum/Real.lean#L85) · [Imported Mathlib Summable.mul_of_nonneg for the cube](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Normed/Ring/InfiniteSum.lean#L30) · [Imported Mathlib Summable.tsum_mul_tsum for the cube mass](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Algebra/InfiniteSum/Ring.lean#L164) · [Local proof of the subtraction order on the tick grid](https://github.com/Eidosoma/Cells/blob/7195abd3ba02d569e2b6a18bb7ec3aa120426d71/lean/CellsProofs/Tissue/PeriodicOffer.lean#L305) · [Imported Mathlib Int.cast_sub for the scaled integer identities](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Int/Cast/Basic.lean#L112)

## Numerical comparison

**Failed.** D575 matched all 18 peer-only signs and all six ordered series. For 12–24 ms the CPU matched exact subtraction of its own inputs in 156/156 cases. Against the independently bounded integral it matched 117/156. All 78 wider controls passed. Among the 78 near-zero cases there were 10 false accepts and 29 false refusals. At 11 of 13 step lengths no single binary64 debit can resolve both neighbors. The separate two-word check passed 52/52 at each of the three finer resolutions.

**Engine**

[Time quadrature](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1208) · [Short-range input](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1639) · [CPU offer](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1704) · [Short-lag definition](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md#L67) · [Peer offer arithmetic](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L632) · [Analytic bounds](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Tissue/PeriodicShortLag.lean) · [Sign proof](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Tissue/PeriodicOffer.lean) · [Binary128 image check](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/periodic_images.cpp) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/periodic_short_lag.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-contact)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Retained modes](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1248) · [Short lags](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1407) · [CPU offer](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1704) · [Matched shift and sign check](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1732) · [Accumulated peer amounts](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1796) · [Full restart](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1994) · [Peer offer arithmetic](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L632) · [Retained modes and inventory identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/periodic_cube.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-contact)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Time quadrature](https://github.com/Eidosoma/Cells/blob/dc9997be79be83daa9498752fe14c52b7769c393/src/cells/execution/cuda_fused/periodic_contact.py#L891) · [Short-range input](https://github.com/Eidosoma/Cells/blob/dc9997be79be83daa9498752fe14c52b7769c393/src/cells/execution/cuda_fused/periodic_contact.py#L1315) · [CPU offer](https://github.com/Eidosoma/Cells/blob/dc9997be79be83daa9498752fe14c52b7769c393/src/cells/execution/cuda_fused/periodic_contact.py#L1410) · [Short-lag definition](https://github.com/Eidosoma/Cells/blob/dc9997be79be83daa9498752fe14c52b7769c393/docs/PERIODIC_CUBE_CONTACT_GPU_DESIGN.md#L67) · [Analytic bounds](https://github.com/Eidosoma/Cells/blob/21221603f5b1b4290ac466e5e58d5eb59658cdb2/lean/CellsProofs/Tissue/PeriodicShortLag.lean) · [Sign proof](https://github.com/Eidosoma/Cells/blob/21221603f5b1b4290ac466e5e58d5eb59658cdb2/lean/CellsProofs/Tissue/PeriodicOffer.lean) · [Binary128 image check](https://github.com/Eidosoma/Cells/blob/21221603f5b1b4290ac466e5e58d5eb59658cdb2/lean/checks/periodic_images.cpp) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/21221603f5b1b4290ac466e5e58d5eb59658cdb2/lean/checks/periodic_short_lag.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/21221603f5b1b4290ac466e5e58d5eb59658cdb2/lean/PROGRESS.md#d574-adjacent-offers)

[Tested engine dc9997be79be](https://github.com/Eidosoma/Cells/commit/dc9997be79be83daa9498752fe14c52b7769c393) · [Evidence checkpoint 21221603f5b1](https://github.com/Eidosoma/Cells/commit/21221603f5b1b4290ac466e5e58d5eb59658cdb2)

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
