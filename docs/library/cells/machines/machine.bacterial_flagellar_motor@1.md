# Bacterial flagellar rotary motor (`cells.machine.bacterial_flagellar_motor@1`)

**In one sentence:** A runnable membrane rotary motor that couples electrogenic proton or sodium flow to overdamped shaft rotation, external load torque, and reversible ion pumping across conserved models.

## In plain words

Bacterial flagellar motors sit in the cytoplasmic membrane and couple inward proton or sodium
translocation down the electrochemical gradient to rotation of an overdamped shaft against viscous
drag and external torque, stalling at a zero-parameter thermodynamic torque and back-driving ions
outward when opposing external torque exceeds stall. This declared machine binds the engine's
reversible monomial and two-step serial rotary cycle laws to the transporter
[population](../../GLOSSARY.md#population) host and rotor axis on a membrane
[patch](../../GLOSSARY.md#patch), with optional rapid proton buffering on proton-driven motors. Four
cited structural and single-stator preparations supply driving-ion identity and symmetry gear counts
only, leaving kinetic and drag parameters explicit. All material, charge, energy, and rotor
[ledgers](../../GLOSSARY.md#ledger) close on the shared [inventory](../../GLOSSARY.md#inventory). It
omits rotor inertia, uncoupled slip, stochastic jumps, torque ripple, stator remodeling, chemotaxis
switching kinetics, three-dimensional filament hydrodynamics, and polypeptide assembly.

## Seen from each field

- **Biology:** ion-driven bacterial flagellar rotary motor (`GO:0120100`, TCDB 1.A.30) with cited
  structural C-ring and stator references for *Salmonella enterica* (C34, $\text{H}^+$),
  *Campylobacter jejuni* (C38, $\text{H}^+$), *Vibrio alginolyticus* (C34, $\text{Na}^+$), and the
  *Escherichia coli* single-stator 26-step $\text{Na}^+$ chimera.
- **Chemistry:** electrogenic translocation of one ion ($\text{H}^+$ or $\text{Na}^+$) from the
  periplasmic/extracellular P face to the cytoplasmic N face per mechanical step, conserving matter
  and charge across finite or held compartments and optional proton buffers.
- **Physics:** an overdamped rotary motor obeying exact local detailed balance under viscous drag
  and signed external torque, with zero-parameter stall torque and stall voltage, scheduled sense
  reversal, and non-negative kinetic plus viscous dissipation.
- **Computing:** a runnable `MachineDeclaration` binding five active engine pieces to
  `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with zero traced
  JAX kernel changes and zero O2 infrastructure edits.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Molecular machine, representation `overdamped_ion_rotary_motor` (runnable) |
| ID | `cells.machine.bacterial_flagellar_motor@1`; definitions write `cells.machine.bacterial_flagellar_motor@1` |
| Models | `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` |
| Host | `cells.kind.transporter@1` on `membrane_patch` (`N`: `cytoplasm` and `P`: `periplasm_or_extracellular`) |
| Biological identity | Bacterial flagellar rotary motor (MotAB/PomAB stator + FliG/FliM/FliN C-ring) (EC none; non-enzymatic motor (TCDB 1.A.30), `GO:0120100`) |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Piece | Kind | Role | Required | Summary |
| --- | --- | --- | --- | --- |
| `cells.cycle.ion_rotary_step@1` | `law` | `primary_rotary_step_law` | yes | Reversible monomial ion-coupled overdamped rotary step law coupling one ion transfer from P to N to one fixed rotor step with exact local detailed balance (qualified under rotary-load-v3, D463). |
| `cells.cycle.ion_rotary_serial@1` | `law` | `serial_rotary_motor_law` | no | Two-step serial reversible loaded ion-coupled rotary motor law with intermediate-state free energy, N-side non-competitive inhibition, state-dependent effective load/drive shares, and exact local detailed balance (landed D481). |
| `cells.kind.transporter@1` | `kind` | `membrane_cycle_host` | yes | Membrane cycle kind hosting rotary transporter populations, overdamped rotor axes, external torque and rotational-sense schedules, one-way records, and conserved material, charge, energy, rotor_energy, and rotor_turns ledgers. |
| `cells.binding.rapid_binding@1` | `law` | `proton_and_ligand_speciation_read` | no | General multi-ligand rapid binding stage read resolving free proton concentration and speciation free energy on buffered H+-driven motor compartments. |
| `cells.kind.rapid_proton_buffer@1` | `kind` | `proton_buffer_composition` | no | Rapid monoprotic proton buffer host kind maintaining equilibrium free H+ and speciation free energy when proton_buffer is enabled on H+-driven motors. |

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

- **Models explicitly:** `tight_ion_to_step_coupling`, `electrogenic_h_or_na_driving`, `overdamped_viscous_drag_and_external_load_torque`, `exact_local_detailed_balance`, `zero_parameter_thermodynamic_stall_torque_and_potential`, `reversible_back_driven_ion_pumping`, `scheduled_rotational_sense_reversal`, `conserved_material_charge_energy_and_rotor_ledgers`.
- **Explicitly omits:** `rotor_inertia`, `uncoupled_ion_slip`, `stochastic_single_stator_stepping`, `angle_dependent_torque_ripple`, `load_dependent_stator_recruitment_and_remodeling`, `chemotaxis_chey_p_switching_kinetics`, `3d_flagellar_filament_hydrodynamics`, `subunit_assembly_from_polypeptides`.

<!-- /generated -->

Each forward cycle transfers one driving ion of valence $z$ (charge $q = -z$ moved from N to P) from
the periplasmic/extracellular P side to the cytoplasmic N side and advances the coupled rotor shaft
in motor coordinates by step angle $\Theta = 2\pi / c$ rad ($c$ = `steps_per_turn`):

$$\text{ion}^{z+}(P) \rightleftharpoons \text{ion}^{z+}(N), \qquad \Delta\theta_{\text{motor}} = \Theta = \frac{2\pi}{c}.$$

With free concentrations $c_N, c_P$ (mM), dimensionless membrane voltage
$\psi = F V_m / (R T)$ ($V_m = \phi_N - \phi_P$ in V, Faraday constant $F$ in C/mol, gas constant
$R$ in J/(mol·K), temperature $T$ in K), scheduled physical gear/sense $\gamma_{\text{dir}} \in \{+1, -1\}$,
viscous drag $\gamma$ (pN·nm·s/rad), and signed physical external torque $\tau_x$ (pN·nm), the
electrochemical affinity $x$ and mechanical load work per forward step $w$ (both in $k_B T$, with
$k_B T = 1.380649 \times 10^{-2}\,T$ pN·nm) combine into the loaded
[cycle free energy](../../GLOSSARY.md#cycle-free-energy) $X = x + w$:

$$x = \ln\frac{c_N}{c_P} - q\psi = \ln\frac{c_N}{c_P} + z\psi, \qquad w = \frac{\Theta(\gamma\omega_{\text{motor}} - \gamma_{\text{dir}}\tau_x)}{k_B T}, \qquad \omega_{\text{phys}} = \gamma_{\text{dir}}\omega_{\text{motor}}.$$

Both bound rotary laws (`cells.cycle.ion_rotary_step@1` and `cells.cycle.ion_rotary_serial@1`)
satisfy exact local detailed balance $J^+ / J^- = e^{-X}$. Setting $X = 0$ at $\omega = 0$ fixes the
zero-flux external stall torque $\tau_{x,\text{stall}}$ (pN·nm) and zero-flux stall potential
$V_{\text{stall}}$ (V) with zero free kinetic parameters:

$$\tau_{x,\text{stall}} = \gamma_{\text{dir}}\frac{c}{2\pi}k_B T\left(\ln\frac{c_N}{c_P} + z\psi\right), \qquad V_{\text{stall}} = \frac{RT}{z F}\left(\ln\frac{c_P}{c_N} + \frac{2\pi}{c\,k_B T}\gamma_{\text{dir}}\tau_x\right).$$

- **Torque sign and stall balance:** in overdamped balance $\gamma\omega_{\text{phys}} = \tau_u + \tau_x$,
  applying $\tau_x = \tau_{x,\text{stall}}$ holds $J = 0$ and $\omega_{\text{phys}} = 0$, while the
  motor's own counterbalancing stall torque readout is
  $\tau_{u,\text{stall}} = -\tau_{x,\text{stall}} = \gamma_{\text{dir}}\frac{c}{2\pi}k_B T(-x)$.
- **Reversibility and pumping:** at $\tau_x = 0$ an inward gradient ($x < 0$) drives forward ion
  influx ($J > 0$) and rotation in the $\gamma_{\text{dir}}$ sense; opposing external torque past
  stall ($\gamma_{\text{dir}}\tau_x < \gamma_{\text{dir}}\tau_{x,\text{stall}}$) reverses the cycle
  ($J < 0$) so external mechanical work pumps ions back against their electrochemical gradient, with
  total dissipation $-RT\,J\,X + N_r\gamma\omega^2 \ge 0$ closing all
  [ledgers](../../GLOSSARY.md#ledger).

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** overdamped ion-driven bacterial flagellar rotary motor declaration binding structural C-ring/stepping symmetry and driving-ion identity to reversible local-detailed-balance rotary laws on the transporter rotor axis
- **Place:** docs/O2_DECLARED_MACHINES_DESIGN.md; docs/ROTARY_LOAD_DESIGN.md §3; docs/COUPLED_ROTARY_LOAD_DESIGN.md §3; docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md §3
- **Licence of the numbers:** stoichiometry_only: only structural C-ring symmetry or single-stator stepping symmetry (steps_per_turn) and driving-ion identity (H+ or Na+) are taken from cited structural and biophysical studies; all kinetic shares, intermediate energies, inhibition constants, viscous drags, and rate capacities are declared user/model parameters
- **Departures:** aggregate population-mean overdamped rotary dynamics without rotor inertia, thermal angle noise, or discrete stochastic single-stator jumps; effective tight 1-ion-per-step coupling with declared steps_per_turn symmetry gear; real multi-stator motors engage multiple stator units in parallel (scaling effective ions per revolution with active stator occupancy) and may exhibit ion slip; omits angle-dependent torque ripple, load-dependent stator recruitment/remodeling, CheY-P chemotaxis switching kinetics, and 3D flagellar filament hydrodynamics
- **Work:** Johnson S, Deme JC, Furlong EJ, Caesar JJE, Chevance FFV, Hughes KT and Lea SM (2024). Structural basis of directional switching by the bacterial flagellum (PDB:8UOX). doi:10.1038/s41564-024-01630-z
- **Work:** Johnson S, Furlong EJ, Deme JC, Nord AL, Caesar JJE, Chevance FFV, Berry RM, Hughes KT and Lea SM (2021). Molecular structure of the intact bacterial flagellar basal body (PDB:7NVG). doi:10.1038/s41564-021-00895-y
- **Work:** Deme JC, Johnson S, Vickery O, Aron A, Monkhouse H, Griffiths T, Hennell James R, Berks BC, Coulton JW, Stansfeld PJ and Lea SM (2020). Structures of the stator complex that drives rotation of the bacterial flagellum (Bacillus subtilis PDB:6YSL). doi:10.1038/s41564-020-0788-8
- **Work:** Santiveri M, Roa-Eguiara A, Kuhne C, Wadhwa N, Hu H, Berg HC, Erhardt M and Taylor NMI (2020). Structure and Function of Stator Units of the Bacterial Flagellar Motor (PDB:6YKM). doi:10.1016/j.cell.2020.08.016
- **Work:** Drobnic T, Cohen EJ, Calcraft T, Alzheimer M, Froschauer K, Svensson S, Hoffmann WH, Singh N, Garg SG, Henderson LD, Umrekar TR, Nans A, Ribardo D, Pedaci F, Nord AL, Hochberg GKA, Hendrixson DR, Sharma CM, Rosenthal PB and Beeby M (2025). In situ structure of a bacterial flagellar motor at subnanometre resolution reveals adaptations for increased torque. doi:10.1038/s41564-025-02012-9
- **Work:** Nishikino T, Takekawa N, Kishikawa J, Hirose M, Kojima S, Homma M, Kato T and Imada K (2025). Structural insight into sodium ion pathway in the bacterial flagellar stator from marine Vibrio (PDB:8ZYV). doi:10.1073/pnas.2415713122
- **Work:** Carroll BL, Nishikino T, Guo W, Zhu S, Kojima S, Homma M and Liu J (2020). The flagellar motor of Vibrio alginolyticus undergoes major structural remodeling during rotational switching. doi:10.7554/eLife.61446
- **Work:** Sowa Y, Rowe AD, Leake MC, Yakushi T, Homma M, Ishijima A and Berry RM (2005). Direct observation of steps in rotation of the bacterial flagellar motor. doi:10.1038/nature04003
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

- **Subunit architecture:** `rotor_switch_complex`: Transmembrane MS-ring (FliF, 34-fold in Salmonella basal body PDB:7NVG) coupled to cytoplasmic C-ring switch complex (FliG/FliM/FliN, 34-fold in Salmonella PDB:8UOX and Vibrio alginolyticus cryo-ET, 38-fold in Campylobacter jejuni cryo-ET; Gram-positive Bacillus subtilis replaces FliN with FliY) driving the axial rod, hook, and flagellar filament; `stator_complex`: Pentameric-dimeric ion-conducting stator units anchored to peptidoglycan (H+-driven MotA_5 MotB_2 in enteric, epsilon-proteobacterial, and Gram-positive bacteria such as Salmonella enterica, Escherichia coli, Campylobacter jejuni [PDB:6YKM], and Bacillus subtilis [PDB:6YSL]; Na+-driven PomA_5 PomB_2 in marine Vibrio alginolyticus [PDB:8ZYV]); multiple stator units (~10-12 in enteric bacteria, 17 in C. jejuni) dynamically engage the C-ring in parallel

| Preparation | Organism (Taxon) | Compartment | c-ring | Stoichiometry | Parameter status | Citation |
| --- | --- | --- | --- | --- | --- | --- |
| `salmonella_c34_h_motor` | Salmonella enterica (`28901`) | `inner_membrane` | 34 | `n_H=1, steps_per_turn=34` | `stoichiometry_only` | Johnson S, Deme JC, Furlong EJ, Caesar JJE, Chevance FFV, Hughes KT, Lea SM (2024) Nat Microbiol 9(5):1282-1292 (C34 C-ring PDB:8UOX); basal body PDB:7NVG Johnson S et al. (2021) Nat Microbiol 6(6):712-721 (`doi:10.1038/s41564-024-01630-z`) |
| `campylobacter_c38_h_motor` | Campylobacter jejuni (`197`) | `inner_membrane` | 38 | `n_H=1, steps_per_turn=38` | `stoichiometry_only` | Santiveri M, Roa-Eguiara A, Kuhne C, Wadhwa N, Hu H, Berg HC, Erhardt M, Taylor NMI (2020) Cell 183(1):244-257.e16 (MotA5MotB2 stator PDB:6YKM); in situ C38 C-ring cryo-ET Drobnic T et al. (2025) Nat Microbiol 10(7):1723-1740 (`doi:10.1016/j.cell.2020.08.016`) |
| `vibrio_c34_na_motor` | Vibrio alginolyticus (`663`) | `inner_membrane` | 34 | `n_Na=1, steps_per_turn=34` | `stoichiometry_only` | Nishikino T, Takekawa N, Kishikawa J, Hirose M, Kojima S, Homma M, Kato T, Imada K (2025) PNAS 122(1):e2415713122 (PomA5PomB2 Na+ stator PDB:8ZYV); C34 C-ring cryo-ET Carroll BL et al. (2020) eLife 9:e61446 (`doi:10.1073/pnas.2415713122`) |
| `ecoli_single_stator_step26` | Escherichia coli (`562`) | `inner_membrane` | — | `n_Na=1, steps_per_turn=26` | `stoichiometry_only` | Sowa Y, Rowe AD, Leake MC, Yakushi T, Homma M, Ishijima A, Berry RM (2005) Nature 437(7060):916-919 (`doi:10.1038/nature04003`) |

<!-- /generated -->

- ***Salmonella enterica* C34 $\text{H}^+$ motor (`primary`):** Johnson et al. (2024) *Nature
  Microbiology* 9(5):1282–1292 (`PDB:8UOX`, 34-fold C-ring) and Johnson et al. (2021) *Nature
  Microbiology* 6(6):712–721 (`PDB:7NVG`, 34-fold MS-ring basal body) (`stoichiometry_only`;
  `steps_per_turn=34` is a structural symmetry gear, not a multi-stator protons-per-revolution
  measurement).
- ***Campylobacter jejuni* C38 $\text{H}^+$ motor (`primary`):** Santiveri et al. (2020) *Cell*
  183(1):244–257.e16 (`PDB:6YKM`, $\text{MotA}_5\text{MotB}_2$ stator) and Drobnic et al. (2025)
  *Nature Microbiology* 10(7):1723–1740 (in situ C38 C-ring accommodating 17 stator complexes)
  (`stoichiometry_only`).
- ***Vibrio alginolyticus* C34 $\text{Na}^+$ motor (`primary`):** Nishikino et al. (2025) *PNAS*
  122(1):e2415713122 (`PDB:8ZYV`, $\text{PomA}_5\text{PomB}_2$ $\text{Na}^+$ stator) and Carroll et
  al. (2020) *eLife* 9:e61446 (34-fold C-ring symmetry in CCW and CW states) (`stoichiometry_only`).
- ***Escherichia coli* single-stator 26-step $\text{Na}^+$ chimera (`primary`):** Sowa et al. (2005)
  *Nature* 437(7060):916–919 (direct observation of 26 steps per revolution in a chimeric
  *Vibrio alginolyticus*-derived `PomA`/`PotB` $\text{Na}^+$-driven single-stator motor;
  `c_ring_subunits` is left unset to distinguish single-stator stepping periodicity from native
  34-fold enteric C-ring symmetry) (`stoichiometry_only`).

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_bacterial_flagellar_motor_machine.py`](../../../../tests/unit/test_bacterial_flagellar_motor_machine.py).

<!-- /generated -->

Verified by unit and compiled-world tests checking machine registry lookup, 2-machine companion
manifest (`cells.machines_manifest@1`) export with unchanged existing manifests, all four
`stoichiometry_only` reference preparations across both `cells.cycle.ion_rotary_step@1` and
`cells.cycle.ion_rotary_serial@1`, both $\text{H}^+$ (unbuffered and buffered via
`cells.binding.rapid_binding@1` and `cells.kind.rapid_proton_buffer@1`) and $\text{Na}^+$ driving,
fail-closed refusals (conflicting preparations, law-incompatible parameters, invalid valence or
direction or shares, underflowed or overflowed capacity products, and extreme log-sum stall limits),
exact analytical stall torque and stall potential inverses across directions and gears, and compiled
conserved simulations on `cells.model.resolved_pump_tissue@3` (forward driving, exact stall,
mechanical-work-driven reverse ion pumping, `row_checks='device'`, and bitwise checkpoint restart)
and `cells.model.resolved_pump_composite@1`.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Overdamped ion-driven bacterial flagellar rotary motor machine declaration binding cells.cycle.ion_rotary_step@1 (qualified rotary-load-v3 D463), cells.cycle.ion_rotary_serial@1 (landed D481, D550), and optional rapid proton buffering (cells.binding.rapid_binding@1 / cells.kind.rapid_proton_buffer@1) on cells.model.resolved_pump_tissue@3 and cells.model.resolved_pump_composite@1 via cells.kind.transporter@1 with 4 stoichiometry_only biological reference preparations (Salmonella enterica C34 H+, Campylobacter jejuni C38 H+, Vibrio alginolyticus C34 Na+, Escherichia coli single-stator 26-step Na+ chimera), conserved material/charge/energy/rotor_energy/rotor_turns ledgers, and exact thermodynamic stall torque, stall potential, rotational-sense reversal, and back-driven ion pumping checks on CPU (D547; default vesicle builder emits backend='cpu'); under D550 its bound rotary laws, transporter rotor extensions, and buffered proton closures also admit backend='gpu' FP64 strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (refused without flag and beside execution.projective); leaves out rotor inertia, uncoupled ion slip, stochastic single-stator stepping, angle-dependent torque ripple, load-dependent stator recruitment/remodeling, chemotaxis switching kinetics, 3D flagellar filament hydrodynamics, and polypeptide assembly; no pre-registered biological comparison yet.
- **Source:** [`docs/O2_DECLARED_MACHINES_DESIGN.md#standing-record`](../../../O2_DECLARED_MACHINES_DESIGN.md#standing-record)
- **Scoped records:**
  - `landed` ([`docs/DECISIONS.md` (D547)](../../../DECISIONS.md#d547-23-dec-external-review-wave-a1-36fc5593a-f3d118f22--box-contact-geometrymemory-hardening-2nd-o2-machine-bacterial_flagellar_motor1-and-o2-validationatomic-publish-landed)): 2nd O2 declared runnable molecular machine binding cells.cycle.ion_rotary_step@1, cells.cycle.ion_rotary_serial@1, cells.kind.transporter@1, and optional rapid proton buffering with 4 stoichiometry_only preparations landed on CPU (default vesicle builder emits backend='cpu') with 2-round independent audit and full Lane B stack gate.
  - `landed` ([`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)): Bound rotary laws (ion_rotary_step@1, ion_rotary_serial@1), transporter@1 rotor extensions (coupled rotors, scheduled direction/drag/resistance controls, serial_loaded, buffered proton rows), and rapid proton buffer closures admitted on backend='gpu' FP64 strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (refused without flag and beside execution.projective; live NVIDIA L4 GPU < 1e-12 parity vs CPU).

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/machines/bacterial_flagellar_motor.py`](../../../../src/cells/machines/bacterial_flagellar_motor.py) (`cells.machines.bacterial_flagellar_motor`).
- Runnable builders: `build_transporter`, `cells.machines.bacterial_flagellar_motor.build_motor_transporter`; `build_world_definition`, `cells.machines.bacterial_flagellar_motor.build_motor_vesicle_definition`.
- Runs on `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` via `cells.kind.transporter@1`.
- Manifest entry: (machine, `cells.machine.bacterial_flagellar_motor@1`), from `python -m cells declarations --out FILE --machines-out MACHINES_FILE` ([the format](../../DECLARATIONS_FORMAT.md#machines-manifest-cellsmachines_manifest1)).

<!-- /generated -->

Further reading: [the O2 declared machines design](../../../O2_DECLARED_MACHINES_DESIGN.md),
[the rotary load design](../../../ROTARY_LOAD_DESIGN.md),
[the coupled rotary load design](../../../COUPLED_ROTARY_LOAD_DESIGN.md), and
[the scheduled rotor controls design](../../../SCHEDULED_ROTOR_CONTROLS_DESIGN.md).
