# Proton-coupled ATP synthase (`cells.machine.atp_synthase@1`)

**In one sentence:** A runnable membrane ATP synthase complex that couples integer proton flow to reversible ATP synthesis and hydrolysis across conserved cell and vesicle models.

## In plain words

F-type rotary ATP synthases sit across bioenergetic membranes and couple proton translocation down
the electrochemical proton gradient to reversible synthesis of ATP from ADP and inorganic
phosphate, reversing into proton-pumping ATP hydrolysis when the gradient falls below the
thermodynamic stall point. This declared machine binds the engine's reversible Frame-B cycle laws
to the transporter [population](../../GLOSSARY.md#population) host on a membrane
[patch](../../GLOSSARY.md#patch), attaching four cited structural reference preparations whose
integer ring stoichiometries are marked strictly as stoichiometry-only while kinetic prefactors
stay explicit model parameters. All material, charge, and free-energy
[ledgers](../../GLOSSARY.md#ledger) close on the shared [inventory](../../GLOSSARY.md#inventory).
It omits rotor shaft inertia, uncoupled proton slip, explicit mechanical torque-angle states,
polypeptide assembly, enzyme-specific elementary kinetics, and three-dimensional membrane placement.

## Seen from each field

- **Biology:** reversible F0F1 proton-transporting ATP synthase (EC 7.1.2.2, `GO:0045259`) with
  cited structural c-ring stoichiometries for yeast, bacterial PS3, bovine mitochondrial, and
  spinach chloroplast enzymes.
- **Chemistry:** base-form synthesis of $n_{\text{ATP}}$ $\text{ATP}^{4-}$ and $n_{\text{ATP}}$
  $\text{H}_2\text{O}$ from $n_{\text{ATP}}$ $\text{ADP}^{3-}$ and $n_{\text{ATP}}$
  $\text{HPO}_4^{2-}$ coupled to $n_H$ translocated protons, conserving charge and atoms.
- **Physics:** an electrogenic reversible cycle with exact local detailed balance, zero-parameter
  thermodynamic stall potential and stall pH difference, and non-negative entropy production.
- **Computing:** a runnable `MachineDeclaration` binding registered engine laws and kinds to
  `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with zero
  traced JAX kernel changes.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Molecular machine, representation `aggregate_cycle` (runnable) |
| ID | `cells.machine.atp_synthase@1`; definitions write `cells.machine.atp_synthase@1` |
| Models | `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` |
| Host | `cells.kind.transporter@1` on `membrane_patch` (`N`: `catalytic_matrix_or_cytoplasm` and `P`: `proton_reservoir_or_ims_or_periplasm`) |
| Biological identity | F-type H+-transporting ATP synthase (F0F1) (EC 7.1.2.2, `GO:0045259`) |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Piece | Kind | Role | Required | Summary |
| --- | --- | --- | --- | --- |
| `cells.cycle.proton_coupled_multi_atp_synthase@1` | `law` | `primary_catalytic_cycle` | yes | Reversible Frame-B multi-ATP proton-coupled rotary synthesis/hydrolysis cycle law with explicit stoichiometric water and parameterized affinity share. |
| `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1` | `law` | `single_atp_catalytic_cycle` | no | Configurable single-ATP integer n_H:1 proton-coupled ATP synthase cycle law with implicit unit-activity water. |
| `cells.cycle.proton_coupled_atp_synthesis_cycle@1` | `law` | `paused_mito_aggregate_cycle` | no | Fixed n_A=3 mitochondrial Frame-B ATP synthesis cycle law (Beard 2005/2006; mitochondria validation lane paused under D268). |
| `cells.binding.rapid_binding@1` | `law` | `proton_and_ligand_speciation_read` | no | General multi-ligand rapid binding stage read resolving free base-form concentrations for proton and divalent-cation speciation. |
| `cells.kind.transporter@1` | `kind` | `membrane_cycle_host` | yes | Membrane cycle kind hosting transporter populations, thermodynamic affinities, one-way records, and conserved material, charge, and energy ledgers. |
| `cells.kind.rapid_proton_buffer@1` | `kind` | `proton_buffer_composition` | no | Rapid monoprotic proton buffer stage read maintaining equilibrium free H+ and speciation free energy on buffered compartments. |

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

- **Models explicitly:** `integer_proton_atp_stoichiometry`, `electrogenic_membrane_potential_coupling`, `reversible_synthesis_and_hydrolysis`, `exact_local_detailed_balance`, `explicit_stoichiometric_water_accounting`, `substrate_michaelis_saturation`, `thermodynamic_stall_equilibrium`, `conserved_material_charge_energy_ledgers`.
- **Explicitly omits:** `rotor_shaft_inertia`, `uncoupled_proton_slip`, `explicit_mechanical_torque_angle_state`, `subunit_assembly_from_polypeptides`, `enzyme_specific_elementary_kinetics`, `3d_spatial_placement_within_membrane`.

<!-- /generated -->

In its primary `aggregate_cycle` representation (`cells.cycle.proton_coupled_multi_atp_synthase@1`),
one forward full-turn cycle translocates $n_H$ protons from the P side to the N side while
synthesizing $n_{\text{ATP}}$ ATP at N and releasing $n_{\text{ATP}}$ neutral water equivalents at P:

$$n_{\text{ATP}}\,\text{ADP}^{3-}(N) + n_{\text{ATP}}\,\text{HPO}_4^{2-}(N) + n_H\,\text{H}^+(P) \rightleftharpoons n_{\text{ATP}}\,\text{ATP}^{4-}(N) + (n_H - n_{\text{ATP}})\,\text{H}^+(N) + n_{\text{ATP}}\,\text{H}_2\text{O}(P).$$

All standard chemical potentials $\mu_s^\circ(c_0)$ (in $RT$ units at standard concentration $c_0$
in mM) come from the species registry. With dimensionless membrane voltage $\psi = F V_m / (R T)$
($V_m = \phi_N - \phi_P$ in V, Faraday constant $F$ in C/mol, gas constant $R$ in J/(mol·K),
temperature $T$ in K), the dimensionless [cycle free energy](../../GLOSSARY.md#cycle-free-energy)
$X = \Delta G / (R T)$ is

$$X = n_{\text{ATP}}\!\left(\frac{\Delta\mu^\circ_{\text{rxn}}(c_0)}{RT} + \ln\frac{([\text{ATP}^{4-}]_N/c_0)([\text{H}_2\text{O}]_P/c_0)}{([\text{ADP}^{3-}]_N/c_0)([\text{HPO}_4^{2-}]_N/c_0)([\text{H}^+]_N/c_0)}\right) + n_H\ln\frac{[\text{H}^+]_N}{[\text{H}^+]_P} + n_H\psi.$$

Setting $X = 0$ defines the zero-flux thermodynamic stall potential $V_{\text{stall}}$ (V) and
zero-flux proton gradient $\Delta\text{pH}_{\text{stall}} = \text{pH}_N - \text{pH}_P = \log_{10}([\text{H}^+]_P / [\text{H}^+]_N)$
with zero free kinetic parameters:

$$V_{\text{stall}} = -\frac{RT}{n_H F}\!\left(X_{\text{rxn}} + n_H\ln\frac{[\text{H}^+]_N}{[\text{H}^+]_P}\right), \qquad \Delta\text{pH}_{\text{stall}} = \frac{X_{\text{rxn}} + n_H\psi}{n_H\ln 10}.$$

- **Reversibility:** $V_m < V_{\text{stall}}$ ($X < 0$) drives net ATP synthesis ($J > 0$),
  $V_m = V_{\text{stall}}$ ($X = 0$) gives exact stall ($J = 0$), and $V_m > V_{\text{stall}}$
  ($X > 0$) drives proton-pumping ATP hydrolysis ($J < 0$), with non-negative heat $-RT\,J\,X \ge 0$.
- **Standard-state invariance:** shifting every species' standard potential consistently across
  $c_0 = 1000\text{ mM}$ ($1\text{ M}$) and $c_0 = 1\text{ mM}$ leaves $X$, $V_{\text{stall}}$,
  $\Delta\text{pH}_{\text{stall}}$, fluxes, and [ledgers](../../GLOSSARY.md#ledger) invariant.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** aggregate Frame-B proton-coupled F0F1 ATP synthase declaration binding structural c-ring integer stoichiometries to reversible detailed-balance cycle laws
- **Place:** docs/O2_DECLARED_MACHINES_DESIGN.md; docs/MOLECULAR_MACHINES_DESIGN.md §4-5; docs/MULTI_ATP_SYNTHASE_DESIGN.md §3
- **Licence of the numbers:** stoichiometry_only: only integer c-ring and catalytic stoichiometries are taken from cited structural/experimental papers; kinetic prefactors are declared user/model parameters and standard potentials come from species_registry
- **Departures:** aggregate reversible cycle flux without explicit mechanical rotor angle or shaft inertia; ideal c/3 tight integer coupling with no uncoupled proton slip mode; fitted ATP turnover zeros do not directly count transported protons; kinetic prefactors are general detailed-balance forms, not calibrated enzyme elementary rate constants
- **Work:** Petersen J, Forster K, Turina P and Graber P (2012). Comparison of the H+/ATP ratios of the H+-ATP synthases from yeast and from chloroplast. doi:10.1073/pnas.1202799109
- **Work:** Dautant A, Velours J and Giraud MF (2010). Crystal structure of the Mg.ADP-inhibited state of the yeast F1c10-ATP synthase (PDB:2XOK). doi:10.1074/jbc.M110.124529
- **Work:** Soga N, Kimura K, Kinosita K Jr, Yoshida M and Suzuki T (2017). Perfect chemomechanical coupling of FoF1-ATP synthase. doi:10.1073/pnas.1700801114
- **Work:** Guo H, Suzuki T and Rubinstein JL (2019). Structure of a bacterial ATP synthase (PDB:6N2Y). doi:10.7554/eLife.43128
- **Work:** Watt IN, Montgomery MG, Runswick MJ, Leslie AGW and Walker JE (2010). Bioenergetic cost of making an adenosine triphosphate molecule in animal mitochondria (PDB:2XND). doi:10.1073/pnas.1011099107
- **Work:** Steigmiller S, Turina P and Graber P (2008). The thermodynamic H+/ATP ratios of the H+-ATPsynthases from chloroplasts and Escherichia coli. doi:10.1073/pnas.0708356105
- **Work:** Vollmar M, Schlieper D, Winn M, Buchner C and Groth G (2009). Structure of the c14 rotor ring of the proton translocating chloroplast ATP synthase (PDB:2W5J). doi:10.1074/jbc.M109.006916

- **Subunit architecture:** `f0_membrane_sector`: c_n proton-translocating rotor ring + a proton-channel stator + peripheral stator stalk (bacterial b_2 delta; chloroplast bb' delta; mitochondrial single b with accessory stalk subunits); `f1_catalytic_sector`: alpha_3 beta_3 catalytic crown + central rotor shaft (bacterial/chloroplast gamma epsilon; mitochondrial gamma delta epsilon)

| Preparation | Organism (Taxon) | Compartment | c-ring | Stoichiometry | Parameter status | Citation |
| --- | --- | --- | --- | --- | --- | --- |
| `yeast_mito_c10` | Saccharomyces cerevisiae (`4932`) | `mitochondrial_inner_membrane` | 10 | `n_ATP=3, n_H=10` | `stoichiometry_only` | Petersen J, Forster K, Turina P, Graber P (2012) PNAS 109(28):11150-11155; structure PDB:2XOK Dautant A, Velours J, Giraud MF (2010) JBC 285(38):29502-29510 (`doi:10.1073/pnas.1202799109`) |
| `bacillus_ps3_c10` | Bacillus sp. PS3 (`2334`) | `plasma_membrane` | 10 | `n_ATP=3, n_H=10` | `stoichiometry_only` | Soga N, Kimura K, Kinosita K Jr, Yoshida M, Suzuki T (2017) PNAS 114(19):4960-4965; structure PDB:6N2Y Guo H, Suzuki T, Rubinstein JL (2019) eLife 8:e43128 (`doi:10.1073/pnas.1700801114`) |
| `bovine_mito_c8` | Bos taurus (`9913`) | `mitochondrial_inner_membrane` | 8 | `n_ATP=3, n_H=8` | `stoichiometry_only` | Watt IN, Montgomery MG, Runswick MJ, Leslie AGW, Walker JE (2010) PNAS 107(39):16823-16827 (structure PDB:2XND) (`doi:10.1073/pnas.1011099107`) |
| `spinach_chloroplast_c14` | Spinacia oleracea (`3562`) | `chloroplast_thylakoid_membrane` | 14 | `n_ATP=3, n_H=14` | `stoichiometry_only` | Steigmiller S, Turina P, Graber P (2008) PNAS 105(10):3745-3750; structure PDB:2W5J Vollmar M, Schlieper D, Winn M, Buchner C, Groth G (2009) JBC 284(27):18228-18235 (`doi:10.1073/pnas.0708356105`) |

<!-- /generated -->

- **Yeast mitochondrial $c_{10}$ (`relayed`):** Petersen et al. (2012) PNAS 109(28):11150–11155
  and `PDB:2XOK` (Dautant et al. 2010), relayed from
  [the molecular machines design](../../../MOLECULAR_MACHINES_DESIGN.md) and
  [the mitochondria design](../../../MITOCHONDRIA_DESIGN.md) (`stoichiometry_only`; ideal $c/3$
  assumes tight coupling, and fitted ATP turnover zeros do not count transported protons).
- **Bacillus sp. PS3 $c_{10}$ (`relayed`):** Soga et al. (2017) PNAS 114(19):4960–4965 and
  `PDB:6N2Y` (Guo, Suzuki, and Rubinstein 2019), relayed for the structural $10:3$ gear ratio
  and stall-shift benchmark (`stoichiometry_only`; bacterial $b_2\delta$/$\gamma\varepsilon$).
- **Bovine mitochondrial $c_8$ (`relayed`):** Watt et al. (2010) PNAS 107(39):16823–16827
  (`PDB:2XND`), relayed from [the molecular machines design](../../../MOLECULAR_MACHINES_DESIGN.md)
  (`stoichiometry_only`; mitochondrial single-$b$ peripheral stalk and $\gamma\delta\varepsilon$
  shaft).
- **Spinach chloroplast $c_{14}$ (`relayed`):** Steigmiller et al. (2008) PNAS 105(10):3745–3750
  and `PDB:2W5J` (Vollmar et al. 2009), relayed from
  [the molecular machines design](../../../MOLECULAR_MACHINES_DESIGN.md) (`stoichiometry_only`;
  chloroplast $bb'\delta$/$\gamma\varepsilon$).

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_atp_synthase_machine.py`](../../../../tests/unit/test_atp_synthase_machine.py).

<!-- /generated -->

Verified by unit and compiled-world tests checking machine registry lookup, all four
`stoichiometry_only` biological reference preparations, fail-closed builder refusals, exact
analytical `thermodynamic_stall_potential_V` and `thermodynamic_stall_delta_ph` identities
(including the Petersen 2012 and Soga 2017 gear stall shifts and $1\text{ M} \leftrightarrow 1\text{ mM}$
standard-state invariance), single-source standing propagation across the companion manifest and
library page, and compiled conserved simulations on `cells.model.resolved_pump_tissue@3` (synthesis,
exact stall, hydrolysis reversal, device row checks, and bitwise checkpoint restart) and
`cells.model.resolved_pump_composite@1` (with `cells.kind.rapid_proton_buffer@1`, held unit-activity
water, and finite water).

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Aggregate Frame-B proton-coupled F0F1 ATP synthase machine declaration binding cells.cycle.proton_coupled_multi_atp_synthase@1 and cells.cycle.proton_coupled_atp_synthase_stoichiometric@1 on cells.model.resolved_pump_tissue@3 and cells.model.resolved_pump_composite@1 via cells.kind.transporter@1 with 4 stoichiometry_only biological reference preparations (yeast c10, Bacillus PS3 c10, bovine c8, spinach chloroplast c14), conserved material/charge/energy ledgers, and exact thermodynamic stall and reversal checks on CPU; leaves out rotor shaft inertia, uncoupled proton slip, explicit mechanical torque/angle state, subunit assembly from polypeptides, enzyme-specific elementary kinetics, and 3D membrane placement; no pre-registered biological comparison yet.
- **Source:** [`docs/O2_DECLARED_MACHINES_DESIGN.md#standing-record`](../../../O2_DECLARED_MACHINES_DESIGN.md#standing-record)

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/machines/atp_synthase.py`](../../../../src/cells/machines/atp_synthase.py) (`cells.machines.atp_synthase`).
- Runnable builders: `build_transporter`, `cells.machines.atp_synthase.build_atp_synthase_transporter`; `build_world_definition`, `cells.machines.atp_synthase.build_atp_synthase_vesicle_definition`.
- Runs on `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` via `cells.kind.transporter@1`.
- Manifest entry: (machine, `cells.machine.atp_synthase@1`), from `python -m cells declarations --out FILE --machines-out MACHINES_FILE` ([the format](../../DECLARATIONS_FORMAT.md#machines-manifest-cellsmachines_manifest1)).

<!-- /generated -->

Further reading: [the O2 declared machines design](../../../O2_DECLARED_MACHINES_DESIGN.md),
[the multi-ATP synthase design](../../../MULTI_ATP_SYNTHASE_DESIGN.md), and
[the molecular machines design](../../../MOLECULAR_MACHINES_DESIGN.md).
