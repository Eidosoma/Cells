# Respiratory quinol:oxygen terminal oxidase (`cells.machine.quinol_oxidase@1`)

**In one sentence:** A runnable membrane terminal oxidase complex coupling four-electron oxygen reduction by quinols to configurable proton pumping across conserved cell and vesicle models.

## In plain words

Respiratory quinol:oxygen terminal oxidases sit in bacterial and mitochondrial membranes and couple
the four-electron reduction of molecular oxygen by two membrane quinols to a branch-specific integer
number of protons moved from the negative N side to the positive P side: eight protons per oxygen
for proton-pumping cytochrome $bo_3$, four for non-pumping electrogenic cytochrome $bd$, and zero
for electroneutral alternative oxidase. This declared machine binds the engine's reversible Frame-B
quinol-oxidase cycle law to the transporter [population](../../GLOSSARY.md#population) host on a
membrane [patch](../../GLOSSARY.md#patch), with optional rapid proton buffering. Four cited
structural and biochemical preparations supply integer stoichiometries only while kinetic parameters
stay explicit. All quinone moiety, material, charge, and energy
[ledgers](../../GLOSSARY.md#ledger) close on the shared [inventory](../../GLOSSARY.md#inventory). It
omits single-electron intermediates, reactive oxygen side reactions, proton slip, channel diffusion
limits, default menaquinol potentials, calibrated kinetics, polypeptide assembly, and
three-dimensional placement.

## Seen from each field

- **Biology:** respiratory quinol:$\text{O}_2$ terminal oxidases (EC 7.1.1.3 / 7.1.1.7 / 1.10.3.11,
  `GO:0098803`; `GO:0009319` for cytochrome $bo_3$) spanning *Escherichia coli* cytochrome $bo_3$
  ($2\,\text{H}^+/e^-$), *Escherichia coli* cytochrome $bd$-I and *Mycobacterium tuberculosis*
  cytochrome $bd$ ($1\,\text{H}^+/e^-$), and *Trypanosoma brucei* alternative oxidase
  ($0\,\text{H}^+/e^-$).
- **Chemistry:** reversible four-electron oxidation of two neutral quinols ($\text{QH}_2$) by one
  dioxygen ($\text{O}_2$) to two quinones ($\text{Q}$) and two implicit unit-activity waters with
  zero net scalar protons, conserving the quinone moiety ($\text{Q} + \text{QH}_2$) and charge.
- **Physics:** a reversible electrogenic ($q = +n_H$) or electroneutral ($n_H = 0$, $q = 0$) redox
  cycle obeying exact local detailed balance, zero-parameter thermodynamic stall potential, stall
  $\Delta\text{pH}$, and stall quinone ratio, with non-negative entropy production.
- **Computing:** a runnable `MachineDeclaration` binding four active engine pieces to
  `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with zero traced
  JAX kernel changes and zero O2 infrastructure edits.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Molecular machine, representation `aggregate_cycle` (runnable) |
| ID | `cells.machine.quinol_oxidase@1`; definitions write `cells.machine.quinol_oxidase@1` |
| Models | `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` |
| Host | `cells.kind.transporter@1` on `membrane_patch` (`N`: `cytoplasm_or_matrix` and `P`: `periplasm_or_intermembrane_space`) |
| Biological identity | Quinol:O2 respiratory terminal oxidase (cytochrome bo3 / cytochrome bd / alternative oxidase) (EC 7.1.1.3 / 7.1.1.7 / 1.10.3.11, `GO:0098803 (respiratory chain complex; GO:0009319 for cytochrome bo3)`) |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Piece | Kind | Role | Required | Summary |
| --- | --- | --- | --- | --- |
| `cells.cycle.quinol_oxygen_proton_cycle@1` | `law` | `primary_respiratory_cycle` | yes | Reversible Frame-B quinol:O2 terminal oxidase cycle law coupling four-electron O2 reduction (2 QH2 + O2 -> 2 Q + 2 H2O) to declared integer n_H in [0, 12] proton translocation N -> P with affinity share 4, O2 saturation, and exact local detailed balance (landed D488). |
| `cells.kind.transporter@1` | `kind` | `membrane_cycle_host` | yes | Membrane cycle kind hosting transporter populations, thermodynamic affinities, one-way records, trapezoid heat booking, and conserved material, charge, and energy ledgers. |
| `cells.binding.rapid_binding@1` | `law` | `proton_and_ligand_speciation_read` | no | General multi-ligand rapid binding stage read resolving free proton concentration, speciation free energy, and closure derivatives for material_term across all n_H in [0, 12]. |
| `cells.kind.rapid_proton_buffer@1` | `kind` | `proton_buffer_composition` | no | Rapid monoprotic proton buffer host kind supporting stage-read buffering on buffered compartments (general rapid_binding read for all n_H, and direct monoprotic rapid_proton_buffer read for electroneutral n_H=0 AOX). |

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

- **Models explicitly:** `integer_proton_o2_stoichiometry`, `electrogenic_and_electroneutral_respiratory_branches`, `four_electron_affinity_sharing`, `oxygen_michaelis_saturation_and_quinone_pool_fraction`, `exact_local_detailed_balance`, `zero_parameter_thermodynamic_stall_potential_delta_ph_and_quinone_ratio`, `strongly_exergonic_one_sided_monomial_domain`, `conserved_quinone_moiety_charge_and_energy_ledgers`.
- **Explicitly omits:** `single_electron_semiquinone_and_heme_intermediates`, `reactive_oxygen_and_peroxide_side_reactions`, `uncoupled_proton_slip`, `intramembrane_o2_channel_diffusion_limitation`, `menaquinol_specific_standard_potentials_in_default_set`, `enzyme_specific_calibrated_kinetics`, `subunit_assembly_from_polypeptides`, `3d_spatial_placement_within_membrane`.

<!-- /generated -->

In its `aggregate_cycle` representation (`cells.cycle.quinol_oxygen_proton_cycle@1`), each forward
cycle per $\text{O}_2$ reduced oxidizes two neutral quinols at N and translocates an integer number
$n_H \in \{0, \dots, 12\}$ of protons (charge $q = +n_H$) from N to P against the proton-motive
force:

$$2\,\text{QH}_2(N) + \text{O}_2(N) + n_H\,\text{H}^+(N) \rightleftharpoons 2\,\text{Q}(N) + n_H\,\text{H}^+(P) \quad (+\,2\,\text{H}_2\text{O}\text{ implicit at unit activity}).$$

All dimensionless standard chemical potentials $\mu_s^\circ(c_0) / (R T)$ (stored as
`standard_mu_RT` at standard concentration $c_0$ in mM, where $\mu_s^\circ$ is in J/mol) come from
the species registry (`cells.potential_set.beard2005@1` ubiquinol/$\text{O}_2$ potentials by
default, overridable via `potentials`). With dimensionless membrane voltage
$\psi = F V_m / (R T)$ ($V_m = \phi_N - \phi_P$ in V, Faraday constant $F$ in C/mol, gas constant
$R$ in J/(mol·K), temperature $T$ in K) and concentrations in mM, the dimensionless
[cycle free energy](../../GLOSSARY.md#cycle-free-energy) $X = \Delta G / (R T)$ is

$$X = X_{\text{redox}} + n_H\ln\frac{[\text{H}^+]_P}{[\text{H}^+]_N} - n_H\psi, \qquad
X_{\text{redox}} = \frac{2\mu_{\text{Q}}^\circ - 2\mu_{\text{QH}_2}^\circ - \mu_{\text{O}_2}^\circ}{RT} + \ln c_0 + 2\ln\frac{[\text{Q}]_N}{[\text{QH}_2]_N} - \ln[\text{O}_2]_N.$$

Setting $X = 0$ fixes three zero-parameter thermodynamic stall observables:

- For electrogenic branches ($n_H > 0$, such as cytochrome $bo_3$ at $n_H = 8$ and cytochrome $bd$
  at $n_H = 4$), the zero-flux stall membrane potential $V_{\text{stall}}$ (V) and stall proton
  gradient $\Delta\text{pH}_{\text{stall}} = \text{pH}_N - \text{pH}_P = \log_{10}([\text{H}^+]_P / [\text{H}^+]_N)$ are

$$V_{\text{stall}} = \frac{RT}{n_H F}\!\left(X_{\text{redox}} + n_H\ln\frac{[\text{H}^+]_P}{[\text{H}^+]_N}\right), \qquad
\Delta\text{pH}_{\text{stall}} = \frac{n_H\psi - X_{\text{redox}}}{n_H\ln 10}.$$

- For every $n_H \in \{0, \dots, 12\}$—including electroneutral alternative oxidase ($n_H = 0$,
  where $V_{\text{stall}}$ and $\Delta\text{pH}_{\text{stall}}$ are undefined and refused
  fail-closed)—the zero-flux quinone/quinol equilibrium ratio is

$$\left(\frac{[\text{Q}]_N}{[\text{QH}_2]_N}\right)_{\text{stall}} = \exp\!\left[\frac{1}{2}\!\left(\frac{2\mu_{\text{QH}_2}^\circ - 2\mu_{\text{Q}}^\circ + \mu_{\text{O}_2}^\circ}{RT} - \ln c_0 + \ln[\text{O}_2]_N + n_H\ln\frac{[\text{H}^+]_N}{[\text{H}^+]_P} + n_H\psi\right)\right].$$

- **Regimes, detailed balance, and domain:** $X < 0$ ($V_m > V_{\text{stall}}$ for $n_H > 0$, or
  $[\text{Q}]_N/[\text{QH}_2]_N$ below stall) drives forward respiration ($J > 0$, hyperpolarizing
  the membrane for $n_H > 0$ and strictly electroneutral $\Delta V_m = 0$ for $n_H = 0$); $X = 0$
  gives exact stall ($J = 0$); $X > 0$ drives reverse electron flow ($J < 0$). Local detailed
  balance $J^+ / J^- = e^{-X}$ and non-negative [heat](../../GLOSSARY.md#heat) $-RT\,J\,X \ge 0$
  hold across the one-sided monomial domain $X \le 80$ (admitting strongly exergonic $X < -100$
  respiration) with exact $1\text{ M} \leftrightarrow 1\text{ mM}$ standard-state invariance and
  closed [ledgers](../../GLOSSARY.md#ledger).

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** aggregate Frame-B respiratory quinol:O2 terminal oxidase declaration binding cited integer proton-to-O2 stoichiometries (cytochrome bo3, cytochrome bd, alternative oxidase) to a reversible four-electron detailed-balance cycle law
- **Place:** docs/O2_DECLARED_MACHINES_DESIGN.md; docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.3
- **Licence of the numbers:** stoichiometry_only: only integer (n_QH2, n_O2, n_H) stoichiometries are taken from cited biochemical and structural studies; kinetic parameters (k_O2_M, rate_constant, abundance) are declared user/model inputs and standard chemical potentials come from species_registry (BEARD_2005 ubiquinol/O2 by default)
- **Departures:** aggregate four-electron reversible cycle flux without explicit single-electron semiquinone, heme, CuB, or diiron catalytic intermediates; tight integer coupling of n_H protons per O2 (0..12) with no uncoupled proton slip, peroxide, or reactive oxygen side reactions; default BEARD_2005 potentials represent ubiquinol/ubiquinone rather than menaquinol/menaquinone (explicit `potentials` override required for menaquinol); O2 saturation and quinol-fraction prefactor with affinity share 4 is a synthetic detailed-balance form, not enzyme-specific calibrated kinetics or intramembrane channel diffusion
- **Work:** Puustinen A, Finel M, Haltia T, Gennis RB and Wikstrom M (1991). Properties of the two terminal oxidases of Escherichia coli. doi:10.1021/bi00230a019
- **Work:** Li J, Han L, Vallese F, Ding Z, Choi SK, Hong S, Luo Y, Liu B, Chan CK, Tajkhorshid E, Zhu J, Clarke O, Zhang K and Gennis R (2021). Cryo-EM structures of Escherichia coli cytochrome bo3 reveal bound phospholipids and ubiquinone-8 in a dynamic substrate binding site (PDB:7N9Z). doi:10.1073/pnas.2106750118
- **Work:** Safarian S, Hahn A, Mills DJ, Radloff M, Eisinger ML, Nikolaev A, Meier-Credo J, Melin F, Miyoshi H, Gennis RB, Sakamoto J, Langer JD, Hellwig P, Kuhlbrandt W and Michel H (2019). Active site rearrangement and structural divergence in prokaryotic respiratory oxidases (PDB:6RKO). doi:10.1126/science.aay0967
- **Work:** Safarian S, Opel-Reading HK, Wu D, Mehdipour AR, Hards K, Harold LK, Radloff M, Stewart I, Welsch S, Hummer G, Cook GM, Krause KL and Michel H (2021). The cryo-EM structure of the bd oxidase from M. tuberculosis reveals a unique structural framework and enables rational drug design to combat TB (PDB:7NKZ). doi:10.1038/s41467-021-25537-z
- **Work:** Shiba T, Kido Y, Sakamoto K, Inaoka DK, Tsuge C, Tatsumi R, Takahashi G, Balogun EO, Nara T, Aoki T, Honma T, Tanaka A, Inoue M, Matsuoka S, Saimoto H, Moore AL, Harada S and Kita K (2013). Structure of the trypanosome cyanide-insensitive alternative oxidase (PDB:3VV9). doi:10.1073/pnas.1218386110
- **Work:** Beard DA (2005). A biophysical model of the mitochondrial respiratory system and oxidative phosphorylation. doi:10.1371/journal.pcbi.0010036
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

- **Subunit architecture:** `alternative_oxidase`: Monotopic homodimeric non-heme diiron carboxylate quinol oxidase (Trypanosoma brucei AOX [PDB:3VV9], four-helix bundle diiron active site; non-electrogenic 0 H+/e- = 0 H+/O2); `cytochrome_bd_oxidase`: Non-pumping electrogenic cytochrome bd-type quinol oxidase with vectorial Q-loop charge separation (CydA/CydB/CydX/CydH in Escherichia coli [PDB:6RKO] and CydA/CydB in Mycobacterium tuberculosis [PDB:7NKZ], carrying hemes b558, b595, and d; 1 H+/e- = 4 H+/O2); `heme_copper_bo3_oxidase`: Four-subunit proton-pumping heme-copper ubiquinol oxidase (CyoA/CyoB/CyoC/CyoD in Escherichia coli [PDB:7N9Z], carrying low-spin heme b, high-spin heme o3-CuB binuclear center, and proton-conducting D- and K-channels; 2 H+/e- = 8 H+/O2)

| Preparation | Organism (Taxon) | Compartment | c-ring | Stoichiometry | Parameter status | Citation |
| --- | --- | --- | --- | --- | --- | --- |
| `ecoli_cytochrome_bo3` | Escherichia coli (`562`) | `inner_membrane` | — | `n_H=8, n_O2=1, n_QH2=2` | `stoichiometry_only` | Puustinen A, Finel M, Haltia T, Gennis RB, Wikstrom M (1991) Biochemistry 30(16):3936-3942; structure PDB:7N9Z Li J et al. (2021) PNAS 118(34):e2106750118 (`doi:10.1021/bi00230a019`) |
| `ecoli_cytochrome_bd1` | Escherichia coli (`562`) | `inner_membrane` | — | `n_H=4, n_O2=1, n_QH2=2` | `stoichiometry_only` | Puustinen A, Finel M, Haltia T, Gennis RB, Wikstrom M (1991) Biochemistry 30(16):3936-3942; structure PDB:6RKO Safarian S et al. (2019) Science 366(6461):100-104 (`doi:10.1021/bi00230a019`) |
| `mtb_cytochrome_bd` | Mycobacterium tuberculosis (`1773`) | `plasma_membrane` | — | `n_H=4, n_O2=1, n_QH2=2` | `stoichiometry_only` | Safarian S, Opel-Reading HK, Wu D, Mehdipour AR, Hards K, Harold LK, Radloff M, Stewart I, Welsch S, Hummer G, Cook GM, Krause KL, Michel H (2021) Nat Commun 12:5236 (structure PDB:7NKZ) (`doi:10.1038/s41467-021-25537-z`) |
| `tbrucei_alternative_oxidase` | Trypanosoma brucei (`5691`) | `mitochondrial_inner_membrane` | — | `n_O2=1, n_QH2=2` | `stoichiometry_only` | Shiba T, Kido Y, Sakamoto K, Inaoka DK, Tsuge C, Tatsumi R, Takahashi G, Balogun EO, Nara T, Aoki T, Honma T, Tanaka A, Inoue M, Matsuoka S, Saimoto H, Moore AL, Harada S, Kita K (2013) PNAS 110(12):4580-4585 (structure PDB:3VV9) (`doi:10.1073/pnas.1218386110`) |

<!-- /generated -->

- ***Escherichia coli* cytochrome $bo_3$ (`primary`):** Puustinen et al. (1991) *Biochemistry*
  30(16):3936–3942 ($2\,\text{H}^+/e^- = 8\,\text{H}^+/\text{O}_2$ proton-pumping heme-copper
  ubiquinol oxidase) and Li et al. (2021) *PNAS* 118(34):e2106750118 (`PDB:7N9Z`, four-subunit
  cryo-EM structure in MSP nanodisc) (`stoichiometry_only`; kinetic prefactors remain user inputs).
- ***Escherichia coli* cytochrome $bd$-I (`primary`):** Puustinen et al. (1991) *Biochemistry*
  30(16):3936–3942 ($1\,\text{H}^+/e^- = 4\,\text{H}^+/\text{O}_2$ non-pumping Q-loop oxidase)
  and Safarian et al. (2019) *Science* 366(6461):100–104 (`PDB:6RKO`, CydA/CydB/CydX/CydH cryo-EM
  structure) (`stoichiometry_only`).
- ***Mycobacterium tuberculosis* cytochrome $bd$ (`primary`):** Safarian et al. (2021) *Nature
  Communications* 12:5236 (`PDB:7NKZ`, actinobacterial menaquinol oxidase with Q-loop disulfide and
  MK-9 site; $1\,\text{H}^+/e^- = 4\,\text{H}^+/\text{O}_2$) (`stoichiometry_only`; default
  `BEARD_2005` potentials are for ubiquinol and can be overridden via `potentials` for menaquinol).
- ***Trypanosoma brucei* alternative oxidase (`primary`):** Shiba et al. (2013) *PNAS*
  110(12):4580–4585 (`PDB:3VV9`, homodimeric diiron carboxylate active site; non-electrogenic
  $0\,\text{H}^+/e^- = 0\,\text{H}^+/\text{O}_2$, with `"n_H"` omitted from the positive-integer
  stoichiometry map) (`stoichiometry_only`).
- **Default standard potentials and detailed balance (`relayed`):** Beard (2005) *PLoS Comput Biol*
  1(4):e36 via `cells.potential_set.beard2005@1` ($\Delta G^\circ = -310.94\text{ kJ/mol}$ per
  $\text{O}_2$ for ubiquinol oxidation) and Seifert (2012) §9.4.5, relayed from
  [the quinol-oxidase cycle law](../laws/cycle.quinol_oxygen_proton_cycle@1.md).

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_quinol_oxidase_machine.py`](../../../../tests/unit/test_quinol_oxidase_machine.py).

<!-- /generated -->

Verified by unit and compiled-world tests checking machine registry lookup, companion manifest
(`cells.machines_manifest@1`) and standing validation with unchanged existing manifests, all four
`stoichiometry_only` biological preparations (`bo3` `n_H=8`, `bd1` `n_H=4`, `mtb_bd` `n_H=4` with
menaquinol potential override, `AOX` `n_H=0`) plus custom `n_H` in `0..12`, fail-closed refusals
(including electroneutral `n_H=0` stall-potential and stall-$\Delta\text{pH}$ refusals and
`mode='rapid_proton_buffer'` refusal for `n_H > 0`), exact analytical stall identities and
$1\text{ M} \leftrightarrow 1\text{ mM}$ standard-state invariance, default-pH agreement between
helpers and vesicle builder, optional proton buffering (`cells.binding.rapid_binding@1` and
`cells.kind.rapid_proton_buffer@1`), and compiled conserved simulations on `cells.model.resolved_pump_tissue@3`
(forward respiration, exact stall, reverse regime, `row_checks='device'`, quinone moiety
conservation, and bitwise checkpoint restart) and `cells.model.resolved_pump_composite@1`
(electroneutral `AOX` with $\Delta V_m = 0$).

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Aggregate Frame-B respiratory quinol:O2 terminal oxidase machine declaration binding cells.cycle.quinol_oxygen_proton_cycle@1 (landed D488), cells.kind.transporter@1, and optional rapid proton buffering (cells.binding.rapid_binding@1 for all n_H in 0..12 and cells.kind.rapid_proton_buffer@1 for electroneutral n_H=0) on cells.model.resolved_pump_tissue@3 and cells.model.resolved_pump_composite@1 with 4 stoichiometry_only biological reference preparations (Escherichia coli cytochrome bo3 n_H=8, Escherichia coli cytochrome bd-I n_H=4, Mycobacterium tuberculosis cytochrome bd n_H=4, Trypanosoma brucei alternative oxidase n_H=0), conserved quinone moiety/material/charge/energy ledgers, and exact zero-parameter thermodynamic stall potential, stall delta-pH, stall quinone ratio, forward/reverse respiration, and electroneutral AOX checks on CPU (default vesicle builder emits backend='cpu' with BEARD_2005 ubiquinol/O2 potentials, overridable via potentials for menaquinol); leaves out single-electron semiquinone/heme intermediates, reactive oxygen and peroxide side reactions, uncoupled proton slip, intramembrane O2 channel diffusion limitation, menaquinol-specific default potentials, enzyme-specific calibrated kinetics, polypeptide assembly, and 3D membrane placement; no pre-registered biological comparison yet.
- **Source:** [`docs/O2_DECLARED_MACHINES_DESIGN.md#standing-record`](../../../O2_DECLARED_MACHINES_DESIGN.md#standing-record)

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/machines/quinol_oxidase.py`](../../../../src/cells/machines/quinol_oxidase.py) (`cells.machines.quinol_oxidase`).
- Runnable builders: `build_transporter`, `cells.machines.quinol_oxidase.build_quinol_oxidase_transporter`; `build_world_definition`, `cells.machines.quinol_oxidase.build_quinol_oxidase_vesicle_definition`.
- Runs on `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` via `cells.kind.transporter@1`.
- Manifest entry: (machine, `cells.machine.quinol_oxidase@1`), from `python -m cells declarations --out FILE --machines-out MACHINES_FILE` ([the format](../../DECLARATIONS_FORMAT.md#machines-manifest-cellsmachines_manifest1)).

<!-- /generated -->

Further reading: [the O2 declared machines design](../../../O2_DECLARED_MACHINES_DESIGN.md),
[the stoichiometric bioenergetic cycles design](../../../STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md),
and [the quinol-oxidase cycle law](../laws/cycle.quinol_oxygen_proton_cycle@1.md).
