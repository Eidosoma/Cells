<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Total angle deficit and the bending term on closed meshes

Summing the vertex angle deficits gives 2π times the Euler characteristic. Each local quadratic bending term is nonnegative. With zero spontaneous curvature, scaling area by r² and twice-mean curvature by 1/r preserves that term.

## Assumptions

- Each Euclidean face has angle sum π. The closed triangulation counts each edge twice, so 3F = 2E. The total deficit is a topological quantity. Using it for Gaussian energy also requires uniform Gaussian modulus.
- Vertex area and bending modulus are nonnegative. Dilation takes r > 0 with fixed modulus. Inverse scaling of twice-mean curvature is an input. This sign bound applies only to bending and leaves pressure work and Gaussian energy unconstrained.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TriangulatedMembrane.gauss_bonnet](../CellsProofs/Tissue/TriangulatedMembrane.lean#L62)
- [CellsProofs.Tissue.TriangulatedMembrane.bend_nonneg](../CellsProofs/Tissue/TriangulatedMembrane.lean#L75)
- [CellsProofs.Tissue.TriangulatedMembrane.bend_dilation](../CellsProofs/Tissue/TriangulatedMembrane.lean#L79)

Proof sources [Mathlib Euclidean triangle angle sum as a reference assumption. The mesh identity and bending results are proved locally without importing this module](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Geometry/Euclidean/Triangle.lean#L285)

Uses [Vertex areas and oriented volume of a triangulated membrane](triangulated-membrane-geometry.md)

## Numerical comparison

**Checked.** On D534 the angle deficits in 24 evaluations summed to 4π on spherical meshes and zero on the torus within 6.13 × 10⁻¹⁴ radians. At unit modulus and zero spontaneous curvature, bending stayed positive and changed by less than 1.43 × 10⁻¹⁴ in reduced units under translation and doubling.

**Engine** `cells.model.triangulated_membrane_mechanics@1`

[Face geometry](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L132) · [Mixed areas](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L200) · [Area blend](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L213) · [Vertex accumulation](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L228) · [Angle deficit](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L276) · [Centered volume](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L288) · [Energy terms](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/laws/mechanics/membrane_surface.py#L318) · [Sphere mesh](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/helfrich_benchmarks.py#L39) · [Torus mesh](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/helfrich_benchmarks.py#L116) · [Elongated sphere](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L842) · [Closed topology](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L918) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/TriangulatedMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-membrane)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.triangulated_membrane_mechanics@1`

[Face geometry](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L128) · [Mixed areas](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L196) · [Vertex accumulation](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L224) · [Angle deficit](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L272) · [Centered volume](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L282) · [Energy terms](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/laws/mechanics/membrane_surface.py#L314) · [Sphere mesh](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/helfrich_benchmarks.py#L39) · [Torus mesh](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/helfrich_benchmarks.py#L116) · [Elongated sphere](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L842) · [Closed topology](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L918) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/TriangulatedMembrane.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d526-geometry)

[Tested engine b5b0aed5f0ee](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

## Biological evidence

**Open.** Bending energy measured independently of shape before and after dilation at fixed topology and zero spontaneous curvature.

[Adkins et al., Fig. 1H and Fig. S5](https://doi.org/10.1073/pnas.2427024122) used a fluctuation-based modulus of 11,000 ± 1,000 kBT and gravity to predict closed colloidal membrane shapes. The reported mean normalized squared contour error was 0.015. The [closed-vesicle images](https://doi.org/10.5061/dryad.g4f4qrg03) provide a physical analogue. The experiment compared shapes of rod-based colloids. A direct test of lipid bending energy under dilation remains open.

**Unit** radians and kBT

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
