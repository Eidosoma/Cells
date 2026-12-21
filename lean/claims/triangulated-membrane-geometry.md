<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Vertex areas and oriented volume of a triangulated membrane

The three Voronoi contributions sum to the face area. Blending with the obtuse-triangle rule preserves this sum even when the transition regions overlap. Accumulating the three corners once gives the total area over vertices. Translating a mesh preserves the centered signed volume, and multiplying lengths by r multiplies that volume by r³.

## Assumptions

- Use nondegenerate Euclidean triangles. The square of twice the face area equals the product of two squared incident edge lengths minus the square of their dot product. All active corners map into the active vertices.
- Volume uses a nonempty vertex set, the mean of those vertices and a sum of oriented triple products divided by six. Enclosed volume requires a closed surface with consistent orientation. The area identity alone gives no lower bound on individual vertex areas.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TriangulatedMembrane.voronoi_partition](../CellsProofs/Tissue/TriangulatedMembrane.lean#L17)
- [CellsProofs.Tissue.TriangulatedMembrane.mixed_partition](../CellsProofs/Tissue/TriangulatedMembrane.lean#L33)
- [CellsProofs.Tissue.TriangulatedMembrane.scatter_total](../CellsProofs/Tissue/TriangulatedMembrane.lean#L47)
- [CellsProofs.Tissue.TriangulatedMembrane.area_total](../CellsProofs/Tissue/TriangulatedMembrane.lean#L55)
- [CellsProofs.Tissue.TriangulatedMembrane.centered](../CellsProofs/Tissue/TriangulatedMembrane.lean#L96)
- [CellsProofs.Tissue.TriangulatedMembrane.volume_similarity](../CellsProofs/Tissue/TriangulatedMembrane.lean#L107)

Proof sources [Local partition and volume algebra using Mathlib Finset.sum_comm for the vertex sum](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Sigma.lean#L117)

## Numerical comparison

**Checked.** On D534, all 24 evaluations of four meshes passed across NumPy and compiled CPU JAX. Sixteen faces enter the area blend on the twofold axial stretch. In reduced units the largest area error was below 5.69 × 10⁻¹⁴ against face sums and Heron areas. Signed volumes matched determinants about the origin within 1.14 × 10⁻¹³.

**Engine** `cells.model.triangulated_membrane_mechanics@1`

[Face geometry](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L132) · [Mixed areas](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L200) · [Area blend](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L213) · [Vertex accumulation](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L228) · [Angle deficit](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L276) · [Centered volume](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L288) · [Energy terms](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L318) · [Sphere mesh](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/helfrich_benchmarks.py#L39) · [Torus mesh](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/helfrich_benchmarks.py#L116) · [Elongated sphere](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L842) · [Closed topology](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L918) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/TriangulatedMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-membrane)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.triangulated_membrane_mechanics@1`

[Face geometry](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L128) · [Mixed areas](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L196) · [Vertex accumulation](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L224) · [Angle deficit](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L272) · [Centered volume](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L282) · [Energy terms](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L314) · [Sphere mesh](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/helfrich_benchmarks.py#L39) · [Torus mesh](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/helfrich_benchmarks.py#L116) · [Elongated sphere](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L842) · [Closed topology](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L918) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/TriangulatedMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d526-geometry)

[Tested engine b5b0aed5f0ee](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

## Biological evidence

**Open.** Membrane area and enclosed volume from the same closed vesicle with independent geometry controls.

[Christ et al., Table 1](https://doi.org/10.1039/D0SM00790K) inferred area and volume from the same axially symmetric contour. Frames 1a and 1c gave 390 ± 30 and 380 ± 30 µm² with 490 ± 60 and 460 ± 50 µm³. The estimates reflect two pixels of contour uncertainty. All six frames reanalyze one active vesicle from [Litschel et al.](https://doi.org/10.1002/anie.201808750). The paired estimates share their optical geometry and cannot independently check the area or volume algorithm.

**Unit** µm² and µm³

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
