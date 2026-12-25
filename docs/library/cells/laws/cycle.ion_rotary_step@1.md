# One ion's crossing that turns a rotor by one step (`cells.cycle.ion_rotary_step@1`)

**In one sentence:** Each time one ion crosses the membrane down its gradient, a rotor turns by one fixed step, and the work the rotor's load takes slows the crossing.

## In plain words

Rotary motors in membranes, such as the bacterial flagellar motor and the rotor of ATP synthase,
turn because ions cross the membrane through them. This law couples one ion's crossing to one step
of a rotor that the cycle kind holds beside the [population](../../GLOSSARY.md#population). The
rotor's load is its drag and any torque an outside agent applies, and the work it takes from each
step lowers the free energy the crossing can spend. So a heavy load slows the crossing, a strong
enough torque stalls it, and a stronger one drives the ions back. The forward and backward rates
keep detailed balance with that work included, whatever the two declared shares. It claims no
machine's numbers: not a real motor's step, rates or ion count, and it leaves out slip, the
rotor's inertia and thermal motion, and torques that depend on the angle.

## Seen from each field

- **Biology:** the ion-driven step of a rotary motor, tightly coupled: one ion, one step.
- **Chemistry:** a transport cycle whose affinity gains the mechanical work done on the load, so
  its reaction quotient balances at the loaded free energy.
- **Physics:** local detailed balance for a transition under a load, with an overdamped rotor whose
  drag and applied torque set the load's work per step.
- **Computing:** data only: a monomial form with a rotation, which the cycle kind's rotor axis
  loads and solves at each stage, its shares and steps per turn a population's parameters.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Law, interface `cells.cycle_law@1` ([its fields](../../DECLARATIONS_FORMAT.md#cycle-laws)) |
| ID | `cells.cycle.ion_rotary_step@1`; definitions write `cells.cycle.ion_rotary_step@1` |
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
and declares its capacity $k$ (fmol cycles/s), its steps per turn $c$ (an integer), a load share
$\lambda$ and a voltage share $\zeta$ (each in [0, 1], no default), and turns exactly one rotor
entry of $N_r$ rotors with drag $\gamma$ (pN·nm·s/rad). With $v$ its
[availability](../../GLOSSARY.md#availability), $c^\circ = 1$ mM, $\psi = F(\phi_N - \phi_P)/RT$,
$q$ the charge one cycle moves from N to P (minus the ion's valence) and $\tau_x$ the outside torque
(pN·nm), each forward cycle moves one ion from P to N and steps the rotor by $\Theta = 2\pi/c$:

$$J^+ = k v \frac{c_P}{c^\circ} e^{\zeta q \psi} e^{-\lambda w}, \qquad J^- = J^+ e^{X}, \qquad J = J^+ - J^-, \qquad X = x + w, \qquad x = \ln\frac{c_N}{c_P} - q\psi,$$

$$w = \frac{\Theta(\gamma\omega - \tau_x)}{k_B T}, \qquad \omega = \Theta\,\frac{N_A 10^{-15}}{N_r} J .$$

- **The loop:** with drag, the speed $\omega$ and the rate are one equation, solved at each stage by
  the kind (a bracketed root, then Newton steps); without drag $w$ is the torque's alone. The kind's
  slopes of $J$ are taken at the solved load, each divided by the loop's $f' \ge 1$.
- **What is booked:** the ion at both ends in the [inventory](../../GLOSSARY.md#inventory); the
  population's [heat](../../GLOSSARY.md#heat) $-RT\,J\,X \ge 0$; its work on the rotor $RT\,J\,w$,
  which the rotor's drag heat and the outside agent's work balance in the rotor's own
  [ledger](../../GLOSSARY.md#ledger); and the rotor's angle, held to the booked cycles in a second.
- **Detailed balance:** $J^+/J^- = e^{-X}$ for every $\lambda$ and $\zeta$: the shares are
  kinetics, which thermodynamics does not fix.
- **Domain:** each exponential's argument at most 60 in the absolute sum of its parts, the
  voltage's counted at both node potentials, which holds $|x|$, $|w|$ and $|X|$ within 60 on both
  sides; and a root that meets the kind's check. A state outside it is refused, never clipped.
- **Step rules:** its charge slope at both ends and its material rate, each at the loaded state.
- **Left out:** slip, a non-integer ratio of ions to steps, the rotor's inertia and thermal
  motion, a torque that depends on the angle, and any machine's measured numbers.

## Sources

<!-- generated: provenance -->

Provenance: `cited` (taken from a cited source).

- **Source, as declared:** local detailed balance for a molecular motor's transition under a load: the ratio of its forward and backward rates is the exponential of minus its free energy change less the mechanical work done on it, and the ratio alone is fixed, leaving one kinetic parameter per transition
- **Place:** §9.4.2 (eqs. 234, 235: the mechanical work f d and the first law of a motor's step) and §9.4.5 (eq. 244, and the remark after eq. 242 on the free parameter), read in arXiv 1205.4176v1
- **Licence of the numbers:** no number is taken: the law's only constants are the population's declared values
- **Departures:** the rates are a population's mean one-way fluxes, not a single motor's stochastic transitions; one ion per step and tight coupling, as FR-62 asks; slip is another law's mode; the mechanical work is the rotary step's, Θ (γω − τ_x), from the rotor's drag and external torque, in place of the review's f d; the free kinetic parameter is split into the load share λ and the voltage share ζ, each declared by a population
- **Work:** Seifert U (2012). Stochastic thermodynamics, fluctuation theorems and molecular machines. doi:10.1088/0034-4885/75/12/126001

<!-- /generated -->

**Cited for its form, no number taken.** Seifert's review (§9.4.2, eqs. 234 and 235; §9.4.5,
eq. 244 and the remark after eq. 242), read in arXiv 1205.4176v1: a motor's transition under a load
keeps the ratio of its forward and backward rates at the exponential of minus its free energy change
less the work done on the load, and only that ratio is fixed. The law's departures: mean one-way
fluxes of a population, not one motor's stochastic steps; the rotary step's work in place of a
force times a distance; and the free kinetic parameter split into the two declared shares.

## How it is checked

<!-- generated: tests -->

Declared test: [`tests/unit/test_cycle_kind.py`](../../../../tests/unit/test_cycle_kind.py), `test_the_rotary_step_holds_detailed_balance_under_its_load_and_each_plant_misses_it`.

<!-- /generated -->

The kind's own evaluation is compared with the loop's root in 50-digit decimals, solved from the
law as written by bisection: five populations with drags from none to heavy, both orientations, a
charged and a neutral ion, at ten random states and torques. Its rates, the speed, the loaded free
energy, the heat, the rotor's powers and the slopes over $f'$ are held to 2e-13 of the one-way scale
(the slopes to 1e-12), and its domain at its bound's edges. Six planted errors are each caught:
the reverse rate without its load, the heat at the unloaded free energy, slopes not divided by
$f'$, a short solve, no argument bound, and the voltage's parts counted as their
difference. Compiled runs and restarts are in `tests/unit/test_rotary_load_runs.py`, `test_rotary_load_free_rotors.py`
and `test_rotary_load_restart.py`.

## Status

<!-- generated: status -->

- **Status:** `qualified`
- **Scope:** Qualified under rotary-load-v3 (16,740/16,740 entries, 22/22 plants, code-blind checker PASS) strictly within its registered generic overdamped-rotor CPU scope (tight 1-ion-per-step coupling without slip or inertia); D550 additionally landed deterministic GPU FP64 admission for coupled-rotor, scheduled-control, and buffered-proton transporter extensions strictly under unambiguous --xla_gpu_deterministic_ops=true (outside rotary-load-v3's registered CPU scope; refused without flag and beside execution.projective); does NOT validate a complete E. coli flagellar motor or any biological motor's measured parameters; failed rotary-load-v1 (D439) and rotary-load-v2 (D459) stay on record.
- **Source:** [`docs/DECISIONS.md` (D463)](../../../DECISIONS.md#d463-rotary-load-v3-fr-61-fr-62-passed-registered-judgement--independent-code-blind-check-rotary-load-v3-registered-2026-12-02-at-20ac6c5a0)
- **Scoped records:**
  - `qualified` ([`docs/DECISIONS.md` (D463)](../../../DECISIONS.md#d463-rotary-load-v3-fr-61-fr-62-passed-registered-judgement--independent-code-blind-check-rotary-load-v3-registered-2026-12-02-at-20ac6c5a0)): rotary-load-v3 passed all 16,740 entries and 22/22 plants with code-blind checker sign-off within its registered generic-rotor CPU scope.
  - `landed` ([`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)): Deterministic GPU FP64 admission lifted for coupled-rotor, scheduled-control, and buffered-proton transporter extensions strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (outside rotary-load-v3's registered CPU scope; refused without flag and beside execution.projective).
  - `judged_negative` ([`docs/DECISIONS.md` (D459)](../../../DECISIONS.md#d459-rotary-load-v2-registered-judgement--independent-checker-audit--fr-61--fail-fr-62--fail-solely-on-p-h00625-x2-step-1-root-solve-residual-4950-honest-runs-pass-2222-plants-caught--correlated-28-digit-c0-finding)): rotary-load-v2 failed solely on Arm 3 P h=0.0625 X2 step-1 root-solve residual (49/50 honest runs passed); kept permanently on record.
  - `judged_negative` ([`docs/DECISIONS.md` (D439)](../../../DECISIONS.md#d439-rotary-load-v1s-registered-judgement-fr-61-and-fr-62-fail-on-arm-3s-line-arms-4-5-and-6-pass)): rotary-load-v1 failed on Arm 3 reverse C3.1 closure gap (Arms 4-6 passed); kept permanently on record.

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/laws/cycles/ion_rotary_step.py`](../../../../src/cells/laws/cycles/ion_rotary_step.py) (`cells.laws.cycles.ion_rotary_step`).
- Runs in `cells.kind.transporter@1`.
- Manifest entry: (law, `cells.cycle.ion_rotary_step@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.cycle.ion_rotary_step@1`.

<!-- /generated -->
