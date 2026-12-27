<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# An unforced periodic field keeps its mean as shorter patterns fade faster

The end coefficient of a retained mode follows the corresponding heat equation exactly in real arithmetic. At fixed diffusivity the time to a given relative amplitude scales as pitch squared. The uniform coefficient stays constant. The sum of squared nonuniform coefficients decays at least as fast as its slowest allowed squared amplitude.

## Assumptions

- The periodic box has a finite orthonormal real Fourier basis. The magnitude f of the spatial frequency is in cycles/µm. Each axis contributes 4π²D fᵢ² to the rate in s⁻¹. D is constant, positive and in µm²/s.
- At an interval boundary add delayed and recent coefficients. During the quiet steps there are no new withdrawals or outstanding peer shifts. The modal equation is u′ = −4π²D f²u with a continuous solution on the interval. No bound on omitted modes or short-lag offers follows.
- Strict contraction requires positive elapsed time and some nonzero initial amplitude away from frequency zero. The decay bound uses a lower bound on the magnitudes of the included frequencies.
- For the observational comparison the image magnitude is proportional to the mode amplitude. Compare the same fraction of each signal within one preparation at nonzero spatial frequencies and nonzero initial amplitudes.

## Lean proof

**Proved**

- [CellsProofs.Tissue.PeriodicDiffusion.quiet_coeff](../CellsProofs/Tissue/PeriodicDiffusion.lean#L30)
- [CellsProofs.Tissue.PeriodicDiffusion.quiet_restart](../CellsProofs/Tissue/PeriodicDiffusion.lean#L44)
- [CellsProofs.Tissue.PeriodicDiffusion.uniform](../CellsProofs/Tissue/PeriodicDiffusion.lean#L52)
- [CellsProofs.Tissue.PeriodicDiffusion.evolves](../CellsProofs/Tissue/PeriodicDiffusion.lean#L57)
- [CellsProofs.Tissue.PeriodicDiffusion.samples_solution](../CellsProofs/Tissue/PeriodicDiffusion.lean#L67)
- [CellsProofs.Tissue.PeriodicDiffusion.amplitude_decay](../CellsProofs/Tissue/PeriodicDiffusion.lean#L93)
- [CellsProofs.Tissue.PeriodicDiffusion.harmonic](../CellsProofs/Tissue/PeriodicDiffusion.lean#L101)
- [CellsProofs.Tissue.PeriodicDiffusion.same_fraction_iff](../CellsProofs/Tissue/PeriodicDiffusion.lean#L109)
- [CellsProofs.Tissue.PeriodicDiffusion.pitch_scaling](../CellsProofs/Tissue/PeriodicDiffusion.lean#L116)
- [CellsProofs.Tissue.PeriodicDiffusion.double_frequency](../CellsProofs/Tissue/PeriodicDiffusion.lean#L122)
- [CellsProofs.Tissue.PeriodicDiffusion.damping](../CellsProofs/Tissue/PeriodicDiffusion.lean#L129)
- [CellsProofs.Tissue.PeriodicDiffusion.squares](../CellsProofs/Tissue/PeriodicDiffusion.lean#L144)
- [CellsProofs.Tissue.PeriodicDiffusion.three_axes](../CellsProofs/Tissue/PeriodicDiffusion.lean#L172)
- [CellsProofs.Tissue.PeriodicDiffusion.spectral_gap](../CellsProofs/Tissue/PeriodicDiffusion.lean#L182)

Proof sources [Local specialization of the quiet contact step](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/CellsProofs/Tissue/PeriodicContact.lean#L142) · [Imported Mathlib derivative of an exponential](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Imported Mathlib mean value theorem for the integrating factor](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/MeanValue.lean#L118) · [Imported Mathlib exponential of a natural multiple](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L221) · [Imported Mathlib injectivity of the real exponential](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L311) · [Imported Mathlib square root of a product](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Real/Sqrt.lean#L302) · [Imported Mathlib equality of ordered finite sums via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L454) · [Local bounds on nonuniform coefficients](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/CellsProofs/Tissue/PeriodicDiffusion.lean#L144)

Uses [Symmetry, memory and matched offers in periodic cube contacts](periodic-cube-response.md)

## Numerical comparison

**Checked.** D575 passed 96/96 CPU intervals with an unequal-sided box, four initial spectra and three contact modes. The largest relative coefficient error was 4.45 × 10⁻¹⁵ against an independent 65-digit exponential calculation. The mean stayed bitwise constant before and after both kinds of restart. A full checkpoint also reproduced every spectrum and offer bit for bit. The worst difference in the normalized harmonic test was 5.30 × 10⁻¹⁶ relative. This covers quiet evolution only.

**Engine**

[Mode frequencies and weights](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1248) · [CPU state update](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1759) · [End spectrum](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1903) · [Spectrum import](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1934) · [Full checkpoint](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/periodic_contact.py#L1968) · [Unforced recurrence and bounds](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Tissue/PeriodicDiffusion.lean) · [Underlying contact step](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/periodic_diffusion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-contact)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Mode frequencies and weights](https://github.com/Eidosoma/Cells/blob/84f14f523832854e682a12e02c50e5a7229e5789/src/cells/execution/cuda_fused/periodic_contact.py#L931) · [CPU state update](https://github.com/Eidosoma/Cells/blob/84f14f523832854e682a12e02c50e5a7229e5789/src/cells/execution/cuda_fused/periodic_contact.py#L1427) · [End spectrum](https://github.com/Eidosoma/Cells/blob/84f14f523832854e682a12e02c50e5a7229e5789/src/cells/execution/cuda_fused/periodic_contact.py#L1543) · [Spectrum import](https://github.com/Eidosoma/Cells/blob/84f14f523832854e682a12e02c50e5a7229e5789/src/cells/execution/cuda_fused/periodic_contact.py#L1570) · [Full checkpoint](https://github.com/Eidosoma/Cells/blob/84f14f523832854e682a12e02c50e5a7229e5789/src/cells/execution/cuda_fused/periodic_contact.py#L1600) · [Unforced recurrence and bounds](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/CellsProofs/Tissue/PeriodicDiffusion.lean) · [Underlying contact step](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/CellsProofs/Tissue/PeriodicContact.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/checks/periodic_diffusion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/PROGRESS.md#d572-periodic-diffusion)

[Tested engine 84f14f523832](https://github.com/Eidosoma/Cells/commit/84f14f523832854e682a12e02c50e5a7229e5789) · [Evidence checkpoint e09024677b98](https://github.com/Eidosoma/Cells/commit/e09024677b98cfbf09c2fe2be372ee8adda5b9a9)

**Reference calculation**

[Equal-fraction and pitch scaling](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/CellsProofs/Tissue/PeriodicDiffusion.lean#L109) · [Published modulation readings](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/checks/data/periodic_profiles.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/checks/periodic_diffusion.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e09024677b98cfbf09c2fe2be372ee8adda5b9a9/lean/PROGRESS.md#pattern-pitch)

[Evidence checkpoint e09024677b98](https://github.com/Eidosoma/Cells/commit/e09024677b98cfbf09c2fe2be372ee8adda5b9a9)

## Biological evidence

**Open.** Within-sample decay time at a stated fraction of initial Fourier amplitude and spacing, with a separate mean trace for conservation.

- [In simple liquids, the time to the same fraction of the initial modulation scales approximately as the square of pattern spacing within a sample.](../WET_LAB_EVIDENCE.md#pair-spatial-pattern-decay) · Supported by both studies

Two independent solution experiments support the relative decay time. Neither measured the uniform coefficient throughout the decay.

**Unit** s

### geiger2020_dextran_comb@1

A 32-line bleach produced two spatial harmonics in one solution of fluorescent 2 MDa dextran (2 mg/mL) in 50:50 glycerol and water. The Fourier peak magnitude falls to about half at 3.6–3.8 s for the fundamental and 0.9–1.0 s for twice its frequency. Fig. 3A–C, p. 744, blue observations and Eq. 14. [Geiger et al. (2020)](https://doi.org/10.1016/j.bpj.2020.07.013)

- **Evidence role** descriptive

Approximate graphical crossings, about four frames per second. The quoted 3.70 ± 0.02 µm²/s is a joint fit with fit SD. It assumes the quadratic frequency law.

The fundamental alone predicts 0.90–0.95 s. Compare the blue points directly. Fig. 5 in hyaluronic acid has nonexponential relaxation, outside this simple-solvent check. [Dataset manifest](../checks/data/periodic_profiles.json) · [Comparison verdict](../PROGRESS.md#pattern-pitch)

### davoust1982_albumin_fringes@1

Fluorescent albumin in 15:85 water and glycerol by weight at room temperature. The reported 51 µm fringe gives an exponential decay time of 98.7 s. The second harmonic here is temporal demodulation at a single spatial pitch. Experimental results p. 1236, Figs. 5 and 6 p. 1237. [Davoust, Devaux and Léger (1982)](https://doi.org/10.1002/j.1460-2075.1982.tb00018.x)

- **Evidence role** descriptive

The anchor is a single-trace fit. The other pitch squares and times are read from markers with horizontal and vertical bars. No bar definition or n verified.

At pitch squares near 220, 680 and 1670 µm² the anchor predicts 8.35, 25.8 and 63.4 s. The graph shows about 9, 25 and 64 s. The overall regression and its derived diffusivity were excluded. [Dataset manifest](../checks/data/periodic_profiles.json) · [Comparison verdict](../PROGRESS.md#pattern-pitch)

### van_blaaderen1992_silica_fringes@1

Long-time tracer self-diffusion of hard-sphere colloids in cyclohexane at 24.1% volume fraction. For the printed 21.7 and 36.6 µm fringes the graph gives decay times of about 18–19 s and 51 s. Fringe spacing list p. 4597 and Fig. 4 p. 4598. [van Blaaderen et al. (1992)](https://doi.org/10.1063/1.462795)

- **Evidence role** descriptive

Marker reads. The longer-pitch vertical bar spans roughly ±7 s. No error convention, replicate count or point-specific temperature verified.

The shorter pitch predicts 51–54 s at the longer one. This is a separate colloidal comparison. The lock-in signal removes the mean. [Dataset manifest](../checks/data/periodic_profiles.json) · [Comparison verdict](../PROGRESS.md#pattern-pitch)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
