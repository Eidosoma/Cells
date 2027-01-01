# Pressure, storage and two-layer transport on a liquid network

FR-67 v1 supplies two direct CPU kernels. The pressure solve uses the
existing Cells sparse Cholesky solver. The caller supplies conductances,
compliance, loads and exchange parameters. This scope excludes structural
remodeling, organism-specific chemistry, accelerator execution and world
adapters. The kernels have no separate registry IDs.

## Flow and storage

In cells.models.tube_network, Edge.tube uses the circular Hagen–Poiseuille
law from [FR-67](FEATURE_REQUESTS.md#fr-67--pressure-driven-flow-on-a-network-of-compliant-tubes).
Enter SI tube length, radius and dynamic viscosity. Conductance is
$10^{15}\pi r^4/(8\mu L)$ pL/(Pa s). Edge also accepts a positive
conductance directly. This assumes laminar fully developed flow with no
fluid inertia. Each oriented edge carries signed $Q=g(P_i-P_j)$ and
dissipates $Q^2/g$. For incidence $B$ positive at tails, liquid rates are
$u=s-BQ$. Each imposed pressure owns its actual port inflow. Do not also
prescribe an injection or a wall there. A component with no anchor must
have zero net injection and takes a zero gauge at its first node.

Network.steady sets every storage rate to zero. Network.step solves for
the same pressures with each wall satisfying

$$P=a+P_{ext}+(V_0-(R_0+R_1)/2)/C+(\eta+h/(2C))u.$$

Here $R$ is rest volume, $V_1=V_0+hu$, $C>0$ is compliance in pL/Pa,
$\eta\ge0$ is resistance to volume change in Pa s/pL and $a$ is an inward
active pressure. Loads, conductances and compliance are fixed per step.
Eliminating $u$ adds a positive diagonal to the Kirchhoff matrix. Parallel
links add. A constant pressure shift per component reduces cancellation.
The solve uses cells.numerics.sparse_cholesky with the NumPy backend.
It checks each original pressure pin and each pressure drop in both
pressure and flow units. A second check uses the unshifted loads to
enclose the final volume before accepting a wall step.

For each free row write $w_i=1/(\eta_i+h/(2C_i))$ on walls and zero
on rigid rows. At the computed pressures form the original wall rate
$t_i=w_i(p_i-p_{0,i})$ and residual $r_i=s_i-\sum_j g_{ij}(p_i-p_j)-t_i$
using rational arithmetic on the supplied binary64 values. A rigid
row has $t_i=0$. Within a component let $P$ and $N$ sum the positive
and negative parts of the free-row residuals, both as magnitudes.
The exact wall rate lies in $[t_i-N,t_i+P]$. To see this, sum the
pressure error equations over rows with positive error. Internal
edges cancel and all cut terms are nonnegative, bounding each positive
rate correction by $P$. Negating the equations gives the other bound.
The entire volume interval must be positive. Both rate bounds must
agree with the reported rate within $10^{-10}\max(1,|u_i|)$ in pL/s.
If $\eta_i=0$, a pressure perturbation $\delta p$ changes the wall
rate by $2C_i\,\delta p/h$. There is no positive lower bound on the
rounding error. A representable pressure can be exact. Unresolved
steps are refused.

One closed case permits a sharper bound. With one wall, no pressure
port and zero injection at every node of its component, summing the
node balances fixes the wall rate at zero. The exact pressure is the
wall load throughout that component and all internal flows vanish.
The check uses the singleton rate interval [0, 0] only when every
reported pressure there matches the correctly rounded load and every
reported volume rate is zero. Other components keep their own checks.

Each section has one liquid owner. The edges on either side report its
two fluxes independently. Restart from returned volumes, final rests and
the same parameters and port schedule. Changing compliance discontinuously
requires separate work accounting outside this model.

With elastic energy $E=(V-R)^2/(2C)$ and midpoint elastic pressure $p_e$,
the per-step ledger in fJ (one Pa pL) is

$$h P\cdot s-h(a+P_{ext})\cdot u-p_e\cdot\Delta R
=\Delta\sum E+h\sum Q^2/g+h\sum\eta u^2.$$

Each work term is signed. No energetic price is assigned to chemical
transfers. Implicit midpoint has no monotone-decay guarantee at arbitrary
step sizes. Require positive volumes and inspect refinement independently.
The kernel refuses a wall if doubling its compliance overflows. When a
squared displacement or discharge underflows or overflows before division,
the kernel evaluates the quadratic term as a rational number and rounds
the quotient to binary64.

## Carriage and reactions

In [FR-57](../validation/liquid_routing/spec/SPEC.md), the flow between
fixed-volume holders is prescribed. The separate collector can grow.
FR-67 computes pressure-driven flow and changes the volume of compliant
nodes during a step. Its explicit transfer step uses the donor concentration
and runs separately from FR-57's fixed-volume propagator.

**Check units before reusing an input.** Both use pL and seconds.
Multiply an FR-57 amount in fmol by 1,000 for amol here. Multiply an
FR-57 concentration in mM by 1,000 for µM here.

Call cells.models.tube_transport.carry on the **old** volumes and amounts
with the same h and returned flow.discharge and flow.source. Supply a
finite positive volume even at each mixed junction. No massless mixing
law is implied. Mobile concentrations are amount/volume, in µM for amol
and pL. A layered owner has halves of volume $V/2$. Core and rim receive
3/4 and 1/4 of each signed flow by upwinding, including ports. The directed
core-to-rim rate $u/4$ leaves each half with $u/2$ and uses its own donor.
Axial solute conductance splits equally across the two faces. Symmetric
radial solute exchange has its own conductance. Both debit gross outward
rates. A mixed chamber serves both layers from its one concentration.

A reaction receives read-only old amounts and concentrations. A Transfer
applies one signed rate in amol/s to two local Pool keys, including
stationary pools with fixed reference volumes. Opposed currents use two
columns. This small interface supports 1:1 exchange or conversion only.
Supply rates in consistent molecular units. For a subsequent local
partition stage, redistribute debits the provisional stocks independently.
Inspect external receipts and conversion columns when comparing totals by
species. Optional replace_local books each advective withdrawal to a sink
and replaces the receiving volume at its own former concentration.
In this control, faces record signed withdrawals plus diffusion. The
replacement inputs and outputs are separate. Diffusion still acts.

The explicit donor stage rejects gross withdrawals above the declared
fraction (default 0.90) of old amounts, even if credits would cover them.
Outgoing mobile volumes including diffusive conductances have the same
guard, including at zero concentration. No time subdivision or repairs.
Signed flows, withdrawals and stock debits use binary64 arithmetic even
for NumPy integer inputs. The cap applies to the sum of the
individual withdrawals before credits. A close comparison uses the
exact sum and exact product of the cap and stock. The displayed ratio
can round to the cap. Settle each pool with one accurate sum over its
initial amount and every signed packet so a small remainder survives
even when the rounded gross total equals the old stock. Near complete
withdrawal, packet rounding can dominate a concentration computed from
two very small remainders. Keep a positive reserve when concentration
accuracy matters.
Reaction laws must guard their own auxiliary variables and stiffness.
First-order upwind introduces spreading even with zero physical diffusion.

### Carrying an amount through many steps

By default the new amount in each pool is rounded to binary64 once per
stage. The same transfer can round differently at its two ends. For example,
two chambers initially holding 1 amol each in 3 pL gain a total of
2⁻⁵³ amol per step while 1/8 pL/s moves between them for 4,096 steps of
2⁻¹² s. Reversing the flow cancels the drift at the end of this example.
Check intermediate states too.

For a longer history that needs an exact sum of the **accepted packets**,
pass `exact_settlement=True` to every `carry` and `redistribute` call.
Initial integer stocks (including NumPy integers), binary64 stocks and
fractions retain their values. Pass the returned amounts directly to the
next stage. Each amount in amol is then a Python `fractions.Fraction`.
Save its integer numerator and denominator for a restart. Converting
it to a float discards the remainder.
The gross debit guard uses the unrounded old amount. Concentration is
rounded after division by the represented volume. The reaction hook still
receives read-only binary64 views of old amounts and concentrations.

This option costs additional host arithmetic. Volumes, transfer packets
and reported flux totals remain binary64. Rounding a small liquid change
away, forming a nearly empty donor or summing already rounded port totals
can still limit accuracy. Use the default reserve for the example below.

## Fill a chamber and account for its solute

Run this Python example in the [Cells environment](../README.md#get-started).
A 2.5 Pa reservoir feeds a 4 pL mixed node. A tube of conductance
0.5 pL/(Pa s) connects it to an 8 pL compliant chamber. The inlet
replenishes the mixed node at 1 µM. A local reaction transfers one
eighth of the chamber's initial core X per second to a stationary Y pool.

```python
from math import isclose

from cells.models.tube_network import Edge, Network, Wall
from cells.models.tube_transport import Pool, Transfer, carry

h = 1.0
net = Network(2, (Edge(0, 1, conductance=0.5),))
wall = Wall(volume=8.0, rest=8.0, compliance=1.0)
step = net.step(h, {1: wall}, pressure={0: 2.5})

feed = Pool(0, "mixed", "X")
core = Pool(1, "core", "X")
rim = Pool(1, "rim", "X")
held = Pool(1, "fixed", "Y")
initial = {feed: 4.0, core: 4.0, rim: 4.0, held: 2.0}


def convert(amount, concentration) -> list[Transfer]:
    return [Transfer(core, held, 0.125 * amount[core])]


result = carry(
    net,
    h,
    volume=(4.0, wall.volume),
    layered=(False, True),
    species=("X",),
    amount=initial,
    stationary={held: 2.0},
    discharge=step.flow.discharge,
    source=step.flow.source,
    inlet={(0, "X"): 1.0},
    reaction=convert,
)
assert isclose(step.flow.discharge[0], 1.0, rel_tol=1e-12)
assert isclose(step.volume[1], 9.0, rel_tol=1e-12)
assert result.volume[1] == step.volume[1]
assert isclose(result.amount[core], 4.0, rel_tol=1e-12)
assert isclose(result.amount[rim], 4.5, rel_tol=1e-12)
assert isclose(result.amount[held], 2.5, rel_tol=1e-12)
assert isclose(sum(result.amount.values()), 15.0, rel_tol=1e-12)
assert isclose(step.liquid_heat, 2.0, rel_tol=1e-12)
assert isclose(step.stored_end, 0.5, rel_tol=1e-12)
assert abs(step.residual) < 1e-12
```

The chamber gains 1 pL. Its midpoint pressure of 0.5 Pa leaves a 2 Pa
drop across the tube. Of the 2.5 fJ supplied at the port, 2 fJ become
liquid heat and 0.5 fJ are stored in the wall.

The four pools start with 14 amol. The port adds 1 amol and the
reaction moves 0.5 amol within the chamber. The core and rim both
end at 4.5 pL but contain 4 and 4.5 amol of X respectively. The Y
pool holds 2.5 amol in its own fixed 2 pL reference volume.

For the next step, carry forward `result.amount` and `result.volume`,
update the wall's volume and use its previous target as the new rest
volume. Check that the liquid and solute steps agree on the volume
before accepting either. Keep the default withdrawal limit for this
example. The [near-empty check](../lean/PROGRESS.md#fr67-conditioning)
shows why an accurate amount balance can still give poor concentration
accuracy when the last liquid is nearly exhausted.

## Reproduce the checks

Run `python -m pytest -q tests/unit/test_tube_network.py` from the checkout.
The small host tests build no worlds. They include an exact bridge flow,
parallel edges, gauges, a relaxation clock check, ledger and restart,
branch receipts and malformed inputs. The reversal check uses a unit ring
and a rectangular pulse. Over each half stroke of 1/8 s the two donor
fractions are 3/4 and 1/4 per step. Return preserves centroid and adds
$p(1-p)/(2N)$ variance on N cells for each fraction p. The test requires
the profile error to decrease as the grid is refined.

The [independent Lean comparisons](../lean/docs/CPU_REPLAYS.md#checking-tube-flow-and-storage)
exercise the host directly. In particular, `tube_bench.py sealed` checks
the unchanged volume, wall pressure, rate and liquid heat in the static
case. The pressure-port, two-wall, injection and depletion controls
distinguish that case from a general storage step. These checks test
the discrete equations. A measurement of pressure or concentration
alone cannot establish a complete energy or solute balance.
