# Two-step serial ion-driven rotary motor (`cells.cycle.ion_rotary_serial@1`)

**In one sentence:** One ion crosses a membrane through a reversible two-step cycle that turns a loaded rotor by one step, saturating smoothly across drive, load and N-side inhibition.

## In plain words

Ion-driven rotary motors in membranes couple an electrochemical transit step in series with a
load-bearing mechanical step through an intermediate state. Unlike a single-barrier step with fixed
load and voltage shares, this two-step serial law lets a [population](../../GLOSSARY.md#population)
slow smoothly toward a plateau under rising drive or drag, back-drive ions when an opposing torque
exceeds stall, and respond to non-competitive inhibition on the N side. Its rotor may run against
scalar drag or join a coupled viscous resistance matrix with neighbouring rotors, while exact local
detailed balance holds at every drive, load, intermediate energy and inhibition constant. It takes
no organism's measured numbers: every parameter is declared by the population, and it leaves out
uncoupled slip, rotor inertia, thermal noise and angle-dependent torques.

## Seen from each field

- **Biology:** a tightly coupled, saturable ion-driven rotary motor with N-side product inhibition
  and nonlinear load–velocity curvature.
- **Chemistry:** a reversible two-step serial cycle through an intermediate state of free energy $E$
  with non-competitive N-side inhibition, holding local detailed balance at the loaded affinity.
- **Physics:** an overdamped loaded rotary transition whose effective load and drive shares emerge
  from state occupancies under either scalar drag or a coupled symmetric positive-definite viscous
  resistance matrix.
- **Computing:** data only: a `serial_loaded` `CycleForm` with a `Rotation`, solved by the
  transporter kind's scalar or coupled Newton rotor solver and reading free base-form
  concentrations through `cells.binding.rapid_binding@1`.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.ion_rotary_serial@1`; definitions write `cells.cycle.ion_rotary_serial@1` |
| Runs in | `cells.kind.transporter@1`, its host, in `cells.model.resolved_pump_tissue@3`. Definitions of `cells.model.resolved_pump_composite@1` and `cells.model.resolved_pump_tissue@3` can declare it |
| Provenance | `cited`: taken from a cited source |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Role | What | Unit | Which way is positive |
| --- | --- | --- | --- |
| Reads | `cells.binding.rapid_binding@1`, current at each inner stage | | |
| Changes | `ion@P`: -1 per cycle | | inward-positive, per forward cycle |
| Changes | `ion@N`: 1 per cycle | | inward-positive, per forward cycle |

Energy role: not yet extracted; the law template has no energy role yet.

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

| Declared | Value | Unit |
| --- | --- | --- |
| Stage term | `stage_term` |  |
| Material term | `material_term` |  |
| Fuel kinds | none |  |

<!-- /generated -->

A [population](../../GLOSSARY.md#population) on one [patch](../../GLOSSARY.md#patch) binds an ion
in base form (reading `cells.binding.rapid_binding@1`), declares its attempt capacity $k$ (fmol
cycles/s), integer steps per turn $c \ge 1$, intermediate-state free energy $E$
(`intermediate_energy_kT`, dimensionless in $k_B T$), and N-side non-competitive inhibitory
dissociation constant $K_I > 0$ (`inhibition_k_mM`, mM), and turns one rotor entry of $N_r$
identical rotors (step angle $\Theta = 2\pi/c$ rad). With
[availability](../../GLOSSARY.md#availability) $v \in [0, 1]$, free ion concentrations $c_N, c_P$
(mM), dimensionless voltage $\psi = F(\phi_N - \phi_P)/RT$, charge $q$ moved from N to P per
forward cycle (minus the ion's valence), electrochemical drive $d = -x = \ln(c_P / c_N) + q\psi$,
and load work per forward step $w$ (in $k_B T$):

$$k_{\text{eff}} = \frac{k v}{1 + c_N / K_I}, \qquad u = e^{(d - E)/2}, \qquad r = e^{w - E}, \qquad D = u + \frac{1}{u} + 1 + r,$$

$$J^+ = k_{\text{eff}} \frac{u}{D}, \qquad J^- = J^+ e^{x + w}, \qquad J = J^+ - J^-, \qquad X = x + w.$$

For an uncoupled rotor with drag $\gamma$ (pN·nm·s/rad) and outside torque $\tau_x$ (pN·nm),
$w = \Theta(\gamma\omega - \tau_x) / (k_B T)$ with $\omega = \Theta (N_A 10^{-15} / N_r) J$. When
the rotor joins a coupled group with symmetric positive-definite viscous resistance matrix $R$, the
kind solves the coupled force balance $R\boldsymbol{\omega} = \boldsymbol{\tau}_u + \boldsymbol{\tau}_x$
over active shafts in the group (Schur elimination of free shafts, then fixed-length damped Newton).

- **State-dependent shares and derivatives:** evaluated in shifted log space to avoid overflow, the
  effective load share $\lambda_{\text{eff}} = r / D \in (0, 1)$ and effective drive share
  $\zeta_{\text{eff}} = \frac{1}{2} - (u - u^{-1})/(2D) \in (0, 1)$ give strictly positive
  $-\partial J / \partial w = \lambda_{\text{eff}} J^+ + (1 - \lambda_{\text{eff}}) J^-$ and exact
  implicit stage and material slopes (including N-side inhibition and cross-shaft coupling).
- **What is booked:** the moved ion at both ends in the [inventory](../../GLOSSARY.md#inventory);
  the population's [heat](../../GLOSSARY.md#heat) $-RT\,J\,X \ge 0$; its work on the rotor
  $RT\,J\,w$; the rotor's Cholesky-mode drag dissipation (non-negative per rotor and summing to
  $10^{-9} N_r \boldsymbol{\omega}^T R \boldsymbol{\omega}$ over each coupled group) and external
  torque work in the rotor [ledger](../../GLOSSARY.md#ledger); and each rotor's angle against its
  booked cycles.
- **Detailed balance:** $J^+/J^- = e^{-X}$ identically for every $(d, w, E, K_I)$.
- **Domain:** CPU FP64 fine-engine execution or deterministic GPU FP64 when `XLA_FLAGS`
  unambiguously sets `--xla_gpu_deterministic_ops=true` (D550; refused on GPU without the flag and
  beside `execution.projective`); positive finite concentrations; the sums of parts
  $x_{\text{parts}} + w_{\text{parts}}$, $w_{\text{parts}} + |E|$, $x_{\text{parts}} + |E|$, and
  $|\ln k| + |\ln v| + \ln(1 + c_N / K_I) + |X|$ each at most 60 (with voltage parts counted at
  both node potentials); and a root that passes the kind's residual check. Any state outside it is
  refused, never clipped.
- **Step rules:** declares both `stage_term` and `material_term`, incorporating both scalar and
  coupled viscous-load implicit sensitivities and rapid-binding closures.
- **Left out:** uncoupled ion slip, non-integer ion-to-step ratios, rotor inertia and thermal
  noise, angle-dependent torques, and organism-specific kinetic constants.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** local detailed balance for a two-step serial reversible molecular motor under mechanical load, combining an ion-transit transition with a load-bearing mechanical step through an intermediate state of free energy E and non-competitive N-side inhibitory binding
- **Place:** §9.4.2 (eqs. 234, 235) and §9.4.5 (eq. 244), read in arXiv 1205.4176v1
- **Licence of the numbers:** no number is taken: every parameter (steps_per_turn, intermediate_energy_kT, inhibition_k_mM, capacity) is declared by the population
- **Departures:** the rates are a population's mean one-way fluxes, not single-motor stochastic jumps; tight coupling of one ion per mechanical step; slip is another law's mode; mechanical work per forward step is supplied by the rotor axis (scalar or coupled SPD viscous resistance matrix and scheduled external torque)
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

**Cited for its form, no number taken.** Seifert's review (§9.4.2, eqs. 234 and 235; §9.4.5,
eq. 244), read in arXiv 1205.4176v1, establishes local detailed balance for a loaded molecular
motor's transition, leaving the kinetic scheme's parametrization free. The two-step serial cycle
with intermediate-state energy $E$ and non-competitive N-side inhibition is derived in
[the coupled rotary-load design note](../../../COUPLED_ROTARY_LOAD_DESIGN.md) (§3). Departures
from the review: mean one-way fluxes of a population rather than single-motor stochastic jumps,
tight one-ion-per-step coupling, and mechanical step work supplied by the rotor axis (scalar drag
or a coupled symmetric positive-definite viscous resistance matrix and scheduled external torque).

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_coupled_rotors_and_serial_loaded_motor_match_reference_and_close_ledgers`.

<!-- /generated -->

Verified against independent SciPy `brentq` root solves (to `1e-9` absolute) across cruise, doubled
drag, signed back-driving under opposing torque, and multi-pH electrochemical drives; a 5-shaft
coupled symmetric positive-definite viscous resistance benchmark checking unforced cruise,
selective opposing torque back-driving shaft 0 and slowing unforced neighbours, exact one-way
fluxes, and motor plus external power equalling fluid dissipation to `1e-12`; finite-difference
parity of coupled voltage and concentration derivatives (including N-side inhibition); a mixed
coupled group (turned, free, locked and disabled rotors) under non-negative trapezoid heat;
fail-closed refusals, planted group-ledger corruption, and static-absence checks on uncoupled and
rotorless worlds. Compiled end-to-end runs with buffered protons, step-halving and bitwise
checkpoint restart live in `tests/unit/test_rotary_load_free_rotors.py`, and deterministic GPU
admission plus live NVIDIA L4 GPU `< 1e-12` parity against CPU in
`tests/unit/test_gpu_swimmer_gates.py` (D550).

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Landed on CPU (D481) and deterministic GPU FP64 when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (D550; refused without flag and beside execution.projective) with independent non-builder reviews (60-digit Decimal audit < 1e-13, local detailed balance across ARGUMENT_BOUND=60, joint SPD viscous rotor loads, buffered and trapezoid-heat composition, live L4 GPU < 1e-12 parity vs CPU); outside rotary-load-v3 and not yet tested in a registered comparison protocol.
- **Source:** [`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)
- **Scoped records:**
  - `landed` ([`docs/DECISIONS.md` (D481)](../../../DECISIONS.md#d481-fr-78-joint-spd-viscous-rotor-loads-and-cellscycleion_rotary_serial1-landed-1fdcbf083)): FR-78 joint SPD viscous rotor loads and ion_rotary_serial@1 landed on CPU with 4-round independent non-builder review (60-digit Decimal audit < 1e-13, local detailed balance across ARGUMENT_BOUND=60, buffered and trapezoid-heat composition).
  - `landed` ([`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)): Deterministic GPU FP64 admission lifted for serial_loaded kinetics, coupled rotors, scheduled direction/drag/resistance controls, and buffered proton rows strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (refused without flag and beside execution.projective; live NVIDIA L4 GPU < 1e-12 parity vs CPU).

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/ion_rotary_serial.py`](../../../../src/cells/laws/cycles/ion_rotary_serial.py) (`cells.laws.cycles.ion_rotary_serial`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.ion_rotary_serial@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.ion_rotary_serial@1`.

<!-- /generated -->
