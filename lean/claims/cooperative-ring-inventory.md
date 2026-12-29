<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Ring inventory across binding, release and reattachment

Each of four reversible reactions preserves the number of ring sites, the total number of subunits and the ligand and phosphate balances including the ports. Restoring the three site counts requires equal net attachment and release and makes net binding equal total hydrolysis. The ring can return to its starting counts while consuming ligand.

## Assumptions

- Count signed extents in common quanta. A vacant site, an unbound subunit and a bound subunit are mutually exclusive states. A move requires its donor and any needed cofactors.
- Hydrolysis produces free product, phosphate and a proton, with or without releasing the subunit. Count transfers through fixed-concentration ports as well as changes to finite pools.
- For a coupled clockwise ring the occupancy guard forbids attachment to an empty ring and removal of the last subunit. The support check concerns subunit count, distinct from bound ligand count.
- Testing a capacity against molecule counts would require simultaneous calibrated subunit and bound counts from the same motor, with one binding site per subunit.

## Lean proof

**Proved**

- [CellsProofs.Transport.CooperativeRing.successive](../CellsProofs/Transport/CooperativeRing.lean#L47)
- [CellsProofs.Transport.CooperativeRing.undo](../CellsProofs/Transport/CooperativeRing.lean#L51)
- [CellsProofs.Transport.CooperativeRing.conserved](../CellsProofs/Transport/CooperativeRing.lean#L56)
- [CellsProofs.Transport.CooperativeRing.returns_iff](../CellsProofs/Transport/CooperativeRing.lean#L73)
- [CellsProofs.Transport.CooperativeRing.net_conversion](../CellsProofs/Transport/CooperativeRing.lean#L78)
- [CellsProofs.Transport.CooperativeRing.fits_iff](../CellsProofs/Transport/CooperativeRing.lean#L88)
- [CellsProofs.Transport.CooperativeRing.occupancy_gate](../CellsProofs/Transport/CooperativeRing.lean#L99)

Proof sources [Cells proves the four signed stoichiometries locally and extends its earlier one-copy site balance](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/lean/CellsProofs/Chemistry/DiscreteJump.lean#L18-L26) · [Imported integer addition structure for the signed counts](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Group/Int/Defs.lean#L33-L38)

Uses [Copy conservation within each connected group of sites](jump-copy-inventory.md)

## Numerical comparison

**Checked.** [D585 on CPU](../PROGRESS.md#d585-ring) reproduced the complete D582 output byte for byte, including the channel counts, rejected offers and two closed paths.

On the [D582 CPU reference](../PROGRESS.md#d582-ring) all 40 channels fired and reversed. All 15 channels with rejection sampling also rejected a controlled offer without changing any inventory or extent. Each of the two paths used one ligand and one water and restored every ring count. All five shafts refused fractional sites and excessive support, and the ten depletion checks disabled their channels.

**Engine**

[Four reversible ring pairs](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L2791-L2808) · [Secant reservoir](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L2738-L2761) · [Cooperative log difference](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4683-L4711) · [Site quantization](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4714-L4751) · [Proposal rates and occupancy guards](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4784-L4872) · [Site, cofactor and port updates](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4875-L5148) · [Five-shaft test fixture](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/tests/unit/test_cuda_fused_backend.py#L2508) · [Cooperative ring identities](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Transport/CooperativeRing.lean) · [Factorial site energy](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Acceptance probability](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Transport/SwitchRing.lean) · [Base fixture](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/checks/discrete_jump.py#L164) · [Motor fluorescence observations](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/checks/data/cooperative_ring.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/checks/cooperative_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/PROGRESS.md#d585-ring)

[Tested engine 3c8e93528dd3](https://github.com/Eidosoma/Cells/commit/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8) · [Evidence checkpoint e6bf53fe0135](https://github.com/Eidosoma/Cells/commit/e6bf53fe0135af40d3cb2256de8cc063f2420e9d)

**Engine**

[Four reversible ring pairs](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L2791-L2808) · [Secant reservoir](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L2738-L2761) · [Cooperative log difference](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4683-L4711) · [Site quantization](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4714-L4751) · [Proposal rates and occupancy guards](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4784-L4872) · [Site, cofactor and port updates](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4875-L5148) · [Five-shaft test fixture](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/tests/unit/test_cuda_fused_backend.py#L2508) · [Cooperative ring identities](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Transport/CooperativeRing.lean) · [Factorial site energy](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Acceptance probability](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Transport/SwitchRing.lean) · [Base fixture](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/discrete_jump.py#L164) · [Motor fluorescence observations](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/data/cooperative_ring.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/cooperative_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/PROGRESS.md#d582-ring)

[Tested engine 0815fdf1be98](https://github.com/Eidosoma/Cells/commit/0815fdf1be98d3fd8181507137f39f4a3a282dde) · [Evidence checkpoint df807b665654](https://github.com/Eidosoma/Cells/commit/df807b6656545446adad638bfcd318d0472910fb)

## Biological evidence

**Open.** Count vacant, unbound and occupied sites alongside free subunits, ligand and product through the same binding and hydrolysis sequence.

- [Motor-local tagged CheY is detectable during clockwise rotation of individual E. coli motors.](../WET_LAB_EVIDENCE.md#pair-motor-cw-chey) · Supported by both studies
- [The mean FliM signal is higher in counterclockwise than clockwise locked E. coli motors.](../WET_LAB_EVIDENCE.md#pair-motor-flim-groups) · Supported by both studies

Two labs observed motor-local CheY during clockwise rotation. In two separately calibrated FliM series the ratio of counterclockwise to clockwise group means was about 1.29. No experiment resolved a complete single-event balance. Tao’s two panels are distinct readouts within one study.

**Unit** estimated molecules per motor

### fukuoka2014_cw_chey@1

The authors inferred 13 ± 7 motor-bound CheY molecules at clockwise (CW) rotation. Binding or loss accompanied a switch within about 100 ms. Abstract, simultaneous motor fluorescence and direction. See also the authors’ calibration in Methods in Molecular Biology, §3.5, DOI 10.1007/978-1-4939-6927-2_17. [Fukuoka et al. (2014)](https://doi.org/10.1126/scisignal.2004963)

- **Evidence role** descriptive

The public abstract reports ±7 without identifying the statistic or sample count.

A separate FliM fluorescence calibration assumes 34 ± 2 subunits. The optical readout does not resolve the phosphate on each molecule. [Dataset manifest](../checks/data/cooperative_ring.json) · [Comparison verdict](../PROGRESS.md#d582-ring-observations)

### tao2023_cw_chey@1

The motor signal during CW intervals rose from about 21 to about 45 inferred molecules across the cellular fluorescence range. The first CW interval longer than five frames supplied frames two through four. Fig. 3A–B and the motor CheY intensity analysis. [Tao et al. (2023)](https://doi.org/10.1128/mbio.00189-23)

- **Evidence role** descriptive

Fig. 3B shows SEM. Per-bin sample sizes were not verified. The separate bias curve in panel A does not measure binding affinity.

The authors used a separate 34-FliG standard. The panel measures neither free local CheY concentration nor the total site count on that same motor. [Dataset manifest](../checks/data/cooperative_ring.json) · [Comparison verdict](../PROGRESS.md#d582-ring-observations)

### lele2012_flim_direction@1

The counterclockwise (CCW) group had a higher mean FliM signal than the CW group. The fitted means correspond to 43.7 and 34 copies. Fig. 1B, motor brightness distributions. [Lele et al. (2012)](https://doi.org/10.1073/pnas.1212327109)

- **Evidence role** descriptive

Gaussian SDs were 22.9 and 12 for 63 CCW and 57 CW motors. The CW mean of 34 sets the scale.

The ratio of fitted means is about 1.29. Both groups lacked CheY and the CW group carried a FliG mutation. These are separate motors. [Dataset manifest](../checks/data/cooperative_ring.json) · [Comparison verdict](../PROGRESS.md#d582-ring-observations)

### tao2023_flim_direction@1

FliM copy estimates averaged 58 in the CCW group and 45 in the CW group on a separate FliG scale. Fig. 2A–C, separate locked groups and calibrant. [Tao et al. (2023)](https://doi.org/10.1128/mbio.00189-23)

- **Evidence role** descriptive

Gaussian SDs were 11 copies in both groups, with 92 CCW and 82 CW cells. The 66-cell calibrant assumes 34 FliG.

The ratio of fitted means is about 1.29. These locked populations differ from the CW intervals in Fig. 3 and from the adjacent frames in Fig. S3. [Dataset manifest](../checks/data/cooperative_ring.json) · [Comparison verdict](../PROGRESS.md#d582-ring-observations)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
