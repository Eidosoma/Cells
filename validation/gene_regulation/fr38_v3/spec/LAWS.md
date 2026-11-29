# The laws (read these, not code)

Every input is in `inputs.json` (SPEC.md gives the same values in tables). Read only the sheet sections
named here, and do not follow links out of them. Where a sheet section also holds measured or derived
values, the equations quoted here govern.

## 0. The sheet

Read `docs/TEMPLATED_POLYMERISATION_LAWS.md` in the Cells repository, at this folder's revision.

**Sections to read:**
- §0 to §2: the conventions, the rows, pools and forms, the moieties and the moves;
- §3.1, §3.2 and §3.4: the potentials, the reduction, and each move's ΔG;
- §4.1 to §4.4, §4.7 and §4.8: initiation, elongation's stages, release, degradation, the equations
  of motion and the identities;
- §9.1 to §9.8 (amendment R): the hold, the release law, the machine options, p, free energy and
  heat, the domain, the equations of motion and identities, and the cohort;
- §9.12 (erratum A), readings 5 to 7 and 9; §9.14 (erratum C);
- §9.16 (amendment S): the producer across replacement, items 1 to 9;
- §9.17.2 to §9.17.4 and §9.17.6 (amendment T): the export law, the per-producer identity across
  export, the label, and the refusals;
- §9.18 (erratum E), §9.19 (erratum F), §9.20.1 option (a) and §9.20.3 (amendment G), §9.21 (erratum H);
- §9.22 (erratum I) and **§9.23 (erratum J), which governs where it differs from any earlier text.**

**Sections not to read:** §3.3's sources table; §4.5, §4.6 and §5 to §8 (this comparison has no
recharging, translation, regulator or arm A1); §9.9 to §9.11, §9.13, §9.15, §9.17.1, §9.17.5,
§9.17.7, §9.17.8, §9.20.2; and any document those sections link to.

**Notes on the sheet:**
- **Potentials in RT units.** Every μ° here is μ°/RT at the standard concentration c° = 1000 mM. For a
  row s at a place of volume V (pL) holding n_s fmol, c_s = n_s / V mM and
  μ̃_s = μ°_s + ln(c_s / c°), so μ̃ is the chemical potential over RT.
- **A chain's residue potential** is its product row's declared potential divided by its length,
  formed in doubles: μ°_res = fl(μ°_R / L). It sets transcription's affinity, the residues in
  transit's standard term and the hold's.
- **The cited standard free energies** of routes are declarations, checked against the potentials
  within a rounding band. No rate or booking reads them. Every rate and booking reads the potentials of
  `inputs.json`.
- **No recharging, translation or regulator.** N, M, Pi and the other rows are moved only by the
  routes declared in `inputs.json`.

## 1. The gene unit, quoted

Per chain ρ at cell c, with pool q, L residues in m stages of r = L/m residues, speed v (nt/s):

    J^I   = k_I c_T F_q                       c_T = T × COPY_FMOL / V_c (mM), T the template copies
    J_j   = κ C_j φ,   κ = v / r              φ = [c_N / (K_N + c_N)] × (1 − e^(x_tx))
    x_tx  = μ°_res + 2 μ̃_Pi − μ̃_N             per residue, at cell c
    dC_1/dt = J^I − J_1,   dC_j/dt = J_(j−1) − J_j   (j = 2 … m)
    S = Σ_j J_j,  Q = J_m (completions, into the hold),  W = r Σ_j (j − 1) C_j

- Each stage exit draws r N and releases 2r Pi at c: dN/dt gains −r S, and dPi/dt gains +2r S.
- **The hold** (§9.2): dH/dt = Q − Q^d − Q^s, with Q^d = p H / τ into the durable row R and
  Q^s = (1 − p) H / τ into the short-lived row R_s, both at c.
- **The machine** (§9.3): with `returned`, dF_q/dt = −J^I + Q; with `held`, dF_q/dt = −J^I + Q^d + Q^s,
  and the engaged machines are Σ_j C_j + H. With `held`, F_q(0) = M_q − H(0).
- **Counts in copies** (pools, template copies, the hold's start) convert as copies × COPY_FMOL, with
  COPY_FMOL the double of `inputs.json` (§0 of SPEC.md).

## 2. The loss routes

A loss route r acts on one fate row f at one place q (a degradation at a cell, an outside degradation
at a node), with declared first-order rate k_r and its own monomer m_r (M, or M2 in family D):

    J_r = k_r n_f,q (1 − e^(y_r)),   y_r = μ°_(m_r) + ln(c_(m_r),q / c°) − μ°_res − ln(c_f,q / c°) / L

- y_r is §4.4's per-residue affinity, (L μ̃_m − μ̃_f) / L, at place q, with route r's own monomer.
- **Its one-way parts** (erratum I, item 1): the forward part k_r n_f,q and the re-synthesis
  k_r n_f,q e^(y_r). Their difference is J_r.
- **It returns L monomers of m_r at its own place q** per molecule of its net move: dn_(m_r),q/dt gains
  +L J_r.
- **Several routes on one row** (family D's R): each is its own J_r, with its own monomer and affinity.
  The row loses Σ_r J_r.
- **A row with no route** (family D's R_s) loses nothing. A route at rate 0 (`D rate0`) moves nothing
  and books nothing.

## 3. The export (§9.17.2, erratum H)

Export e moves fate row f (here always R) from cell c across its patch into the finite node o:

    J_E = k_E n_f,c φ_E (1 − e^(x_E)),   x_E = μ̃_f,o − μ̃_f,c + a_e,   a_e = Σ_k ν_k μ̃_k,c
    φ_E = Π over the consumed coupling rows k of c_k / (K_k + c_k)

- **The coupling** ν is declared per export: rows of the cell that the move consumes (ν < 0) and
  releases (ν > 0) per molecule of the net J_E. f's standard term cancels between the two places.
  - The NTP coupling (family A's `exp_a`): {N: −1, M: +1, Pi: +2}, saturating in N.
  - The weak coupling (family A's `exp_b` and family C's `exp`): {Z: −1, Zp: +1}, saturating in Z. Z and
    Zp are rows of the cell that no other route names.
- **The coupling rows move at c:** dn_k,c/dt gains ν_k J_E.
- **Its one-way parts** (erratum H, item 3 (a)): the forward part J⁺ = k_E n_f,c φ_E, from c to o, and
  the backward part J⁻ = J⁺ e^(x_E), from o to c. So J⁻ = k_E φ_E e^(a_e) (V_c / V_o) n_f,o, first order
  in the node's amount.
- **The rows:** dn_f,c/dt gains −J_E, and dn_f,o/dt gains +J_E.
- **Its domain** (§9.17.2): x_E ≤ −1 at an export in use. §10 states the registration's bound.

## 4. The membership classes at every place (erratum J)

The label owner follows every one-way part: a forward move leaves at its source's shares, and an
arrival enters at the label in force for its source. So for every class X of fate row f, with
X_q its amount at place q and s_X,q = X_q / n_f,q its share:

    at a cell c:  dX_c/dt = in_X,c − K_c X_c − Σ_(e from c) k_E φ_E X_c + Σ_(e from c) J⁻_e s_X,o(e)
    at a node o:  dX_o/dt = in_X,o − K_o X_o + Σ_(e into o) [ k_E φ_E X_c(e) − J⁻_e s_X,o ]

- K_q = Σ_(r at q) k_r is the summed declared gross rate of f's loss routes at q (0 where it has none).
- **The inflows** in_X,q, by class:

| Class (label) | Its members | in_X,q |
| --- | --- | --- |
| `pool0` | present at t = 0 | 0 |
| `resyn`, the species' label in force, the base | re-synthesised by any loss route at any place, or supplied with a newcomer's rows (§5) | Σ_(r at q) k_r n_f,q e^(y_r); the supply at an event. The label in force is the species' own arrival label, from its own schedule, one per species at every place; no chain's producer schedule applies to it (the builder's B4) |
| `<cell>-g<g>-<chain>-<w>` | released by generation g of the chain during window w | Q_f while g lives and t is in w, at g's cell |
| `<cell>-g<g>-<chain>` | released by generation g outside every window | Q_f while g lives and t is in no window, at g's cell |

- **A release takes its chain's own source label,** into either fate row: the chain's derived schedule, or
  a hand-written one declared on its durable row, whose labels the short-lived row shares (the builder's
  R02). The species' label in force applies only to re-synthesis and to supplied rows. Every registered
  chain has a schedule (each is a derived producer, and `Pa1`'s `tx_a` has its hand-written one), so the
  engine's fallback for a chain with none, the row's label in force, does not arise here.
- A release joins the label in force **at the start of its step:** a window [t1, t2) holds the releases
  of every step that starts in it. Every window bound is on every rung's step grid, so the exact law
  switches at t1 and t2.
- **Initial shares:** `pool0` 1.0 at every cell and finite node, for R and R_s. A held bath holds no shares:
  the engine refuses initial shares there, since a held bath's composition is held (the builder's B5).
- **The sum** P_q + B_q + Σ C_q = n_f,q holds at every place and time.
- **R_s is never exported.** Its classes live at its cell only; at a node every class of R_s but
  `pool0` is exactly zero and `pool0` stays at its start.

## 5. The replacement (§9.16; erratum E; erratum J, item 5)

Family A replaces cell_0's occupant at t_e = 6000 s by a newcomer from template `T_a`.
- **A row at t_e is the state before the event,** which acts at the start of the step leaving t_e.
- **At the event,** at cell_0 only:
  - every row is replaced by the template's start (`inputs.json`, `templates.T_a.starts`). The removed
    amounts are recorded per row (`replaced_removed_<row>@cell_0`) and the supplied ones
    (`replaced_supplied_<row>@cell_0`);
  - every stage complex of `tx_a` is set to zero; its counters gain the chains removed Σ_j C_j and the
    residues removed W;
  - the hold of `rel_a` is set to zero; its counter gains H;
  - every machine of `pol_a` becomes free: F = M (8000 copies);
  - **the labels:** every class's amount at cell_0 is removed and recorded by label, the row's pre-event
    amount times its pre-event share. The emptied hold is recorded at the base label `resyn` in full.
    The supplied rows enter `resyn`. Every other class at cell_0 is then exactly zero;
  - nothing at space_0 or cell_1 changes.
- **The newcomer's rates** from the event on are the template's (`templates.T_a.rates`): k_I of `tx_a`,
  k of `deg_R_a` and `deg_R_s_a`, and k_E of `exp_a`. Everything else of cell_0 (the template copy, the
  pool's M, τ, p, the chain's structure, the coupling) is the founder's.
- **Generations:** the founder is g0 from t = 0 to t_e, the newcomer g1 from t_e on. Releases from the
  step leaving t_e on carry g1's labels.

## 6. The counters and their generations

Each counter is cumulative from t = 0 and never reset (§9.7, §9.16 item 3):
- per chain: initiations ∫J^I, stage exits ∫S, completions ∫Q;
- per release: the releases into each fate, ∫Q^d and ∫Q^s;
- per loss route: its net loss ∫J_r;
- per export: its net transfer ∫J_E, and its forward and backward parts ∫J⁺ and ∫J⁻;
- per replaced chain and release (family A's `tx_a`, `rel_a`): the chains removed, the residues removed,
  and the hold removed, each a sum over events.

**A generation's own counter** (family A, cell_0's routes `tx_a`, `rel_a`, `deg_R_a`, `deg_R_s_a` and
`exp_a`), for each cumulative counter X above but the removal counters and the export's net. The
operator holds birth values for the export's two one-way parts, not for its net, so the net's own
counter is the forward part's less the backward part's (the builder's B7):
- **before its birth:** exactly 0;
- **during its life:** X(t) − X(t_b), where t_b is its birth (0 for g0, t_e for g1);
- **after its death:** its total at death, X(t_d) − X(t_b), constant.

So g1's own counters are exactly 0 at t_e, and g0's are constant after t_e.

## 7. Free energy and heat (reported, not judged)

    G(t) = RT · { Σ_places Σ_rows n_s [ μ°_s + ln(n_s / (V c°)) − 1 ]  +  Σ_chains μ°_res (W + L H) }

- **RT** in kJ/mol (`inputs.json`'s `RT_kJ_per_mol`), n in fmol, V in pL: G is in pJ.
- **The rows** are the gene unit's listed rows at every place it writes: at the cells N, M, Pi, R, R_s
  and any coupling row or second monomer the family declares; at the node R and M. A row that never
  moves contributes exactly 0 to G − G(0).
- **Deviation form.** Form each row's contribution as n(t)[…] − n(0)[…], so that a row that barely
  moves keeps its digits.
- **The heat classes** (§3.4, §9.5, §9.17.2): transcription's stage exits, r (−ΔG_tx) per exit with no
  release term; each release, ∫Q^f (−RT ln(c_f/c°)); each loss route, ∫J_r × RT (μ̃_f − L μ̃_(m_r));
  each export, ∫J_E × RT (−x_E).
- **The identity:** G(t) − G(0) + Σ heats = 0 in families C and D, and in family A before t_e.
- **Across the event** (§9.16, item 5): G(t) − G(0) + Σ heats + Σ_events (G^out − G^in) = 0, with
  G^out the departing occupant's rows at t_e (pre-event) plus RT μ°_res (W + L H) of its removed transit
  and hold, and G^in the template's rows, at cell_0's volume.

## 8. Family D's near-constant stock

The hold and R start near their steady state under constant initiation:
- the chain's steady completion rate J = λ M_pol / (1 + λ τ_c), with λ = k_I c_T and τ_c = L / (v φ)
  at the start's state (§4.2; the sheet's §5 closed form);
- H(0) ≈ J τ, and R(0) ≈ p J / k_net, with k_net = Σ_r k_r (1 − e^(y_r)) at the start's affinities.

The declared starts (`inputs.json`, `steady_start`) are those values rounded as stated: they are inputs,
not results. The stock still moves a little: the chain's complexes start at zero, and the monomers M and
M2 accumulate. Compute its exact trajectory.

## 9. Route 2's host form

The engine side's route 2 is this host form, applied by the judge to the engine's own counters on the
output grid. You publish its target, the cohort's class at each sample time (READOUTS.md §3), and you
apply the form to your own counters only to size plants (SPEC.md §10).

**The cohort** of chain ρ's generation g, fate f and window w = [t1, t2). **Its places** P: f's places
(R: every cell with an export of R or its producer, and the node; R_s: its producer's cell alone).
**The grid:** the outputs t_0 … t_N, interval i = [t_i, t_(i+1)], h_i = t_(i+1) − t_i.

On each interval, every per-molecule rate is constant:
- **loss at place q:** K_q,i, the summed declared gross rate of f's routes at q in force over the
  interval (the newcomer's from t_e on);
- **an export e from c into o:** forward α_e,i = ΔE⁺_e,i / I_c,i per molecule at c, and backward
  β_e,i = ΔE⁻_e,i / I_o,i per molecule at o. ΔE± are the one-way counters' increments over the
  interval, and I_q,i = (n_f,q(t_i) + n_f,q(t_(i+1))) h_i / 2 is the trapezoid of f's amount at q. On the
  interval that starts at an event's time, the replaced cell's start value is its supplied amount, not
  the row at t_e;
- **the inflow** u_i = ΔA_i / h_i into the producer's cell on intervals inside w, with A the
  generation's own release counter into f (§6). Outside w, u_i = 0.

With x the cohort's amounts over P, and K_i the matrix of these rates (diagonal: minus the place's
loss and outgoing transfer rates; off-diagonal: the transfer rates):

    x(t_(i+1)) = exp(K_i h_i) x(t_i) + [ ∫_0^h_i exp(K_i s) ds ] u_i e_c,   x(t1) = 0

- **At a replacement of cell c at t_e** the form follows the rows: its value at t_e is the state before
  the event, and a readout at ts = t_e reads it so. The removal acts after that readout: the interval
  leaving t_e starts from x_c(t_e⁺) = 0, the members there removed, and every other place's amount as it
  was.
- **Its readouts:** x_q(ts) at each place, and their sum Σ_q x_q(ts), at each sample time ts.
- **Reductions.** At one place with no export it is the known-rate form,
  x(ts) = Σ_i ΔA_i e^(−K (ts − t_(i+1))) (1 − e^(−K h_i)) / (K h_i). At K = 0 that factor is 1.
- **Its grid error** g(ts) is |the form on every output − the form on the outputs of even index (counted
  from t_0)|, per readout. Every t1, t2, t_e and ts is an output of even index, so the coarse grid keeps
  them.
- **Exactness.** It is exact for constant per-molecule rates and uniform releases within each interval,
  in well-mixed places. Its error is its grid error.
- **A structural zero:** where every increment ΔA_i of the generation's own release counter over the
  intervals inside w is exactly 0 (a generation unborn during w, or dead before it, whose counter is
  then constant), the form is exactly 0 by rule, at every place and sample.

## 10. The analytic bounds, the registration's own

No domain refusal can occur at the registered inputs. These are bounds from the laws and the inputs,
not trajectories; every quantity they use is an input or a bound on one.

- **The fate row's floor.** Every place's R and R_s start at or above the trace, 10⁻¹⁵ M, and no route
  adds a negative amount. A molecule departs a cell only by a loss route's forward part or an export's
  forward part, and a node only by its loss's forward part or an export's backward part. So
  c(t) ≥ 10⁻¹⁵ e^(−K_max t) M, with K_max the largest summed per-molecule departure rate at any place of
  the family, taken at its bound (φ ≤ 1, and a_e at its largest for the backward part):
  - family A: K_max = 1/1000 s⁻¹ (R_s at cell_1), so c ≥ 10⁻¹⁵ e^(−12) M over 12,000 s;
  - family C: K_max = k_o + k_E e^(a_max) V_c/V_o < 2.81 × 10⁻³ s⁻¹ (R at the node), so
    c ≥ 10⁻¹⁵ e^(−30.4) M over 10,800 s;
  - family D: K_max = k_a + k_b = 1/2000 s⁻¹ (R), so c ≥ 10⁻¹⁵ e^(−4.8) M over 9600 s.

  Each floor lies above 10⁻³⁰ M, so the term −ln(c_f/c°)/L adds at most ln(10³⁰)/1080 < 0.064 to any y.
  A replaced cell's rows restart at the supplied amounts, above the trace.
- **The monomers.** Even if every RNA molecule ever present degraded at one place, M and M2 rise there
  by at most L times that amount over the place's volume. That amount is bounded by every start, every
  hold and every initiation at k_I c_T M_pol over the horizon.
- **Family C's export.** With r = n_R,o / n_R,c, u = e^(x_E) = (V_c/V_o) e^(a) r, and the releases
  dropped (they only lower r):

      dr/dt ≤ k_E (1 + r) − r [ k_o (1 − e^(y_o,max)) − k_f ]

  so r stays below r* = k_E / (k_o (1 − e^(y_o,max)) − k_f − k_E) once it starts there. At the
  registered inputs this gives x_E ≤ −1.51 over the whole horizon.
- **Family A's export from cell_1** (the moderate drive). The node holds at most every molecule ever
  present, and cell_1's R stays above its start's decay at k_f + k_E plus its hold's releases, the
  hold's arrivals dropped. This gives x_E ≤ −3.2.
- **Family A's export from cell_0** (the NTP drive), the founder's and the newcomer's from its supplied
  start: x_E ≤ −28.
- **The losses' affinities:** y ≤ −16.9 at every place of family A; y ≤ −1.72 (cell) and −1.87 (node)
  in family C; y ≤ −1.46 (route a) and −2.39 (route b) in family D. Plant `Pd1`'s leak on R_s at 2⁻⁴⁰ s⁻¹
  returns M at cell_0 and reads the same M as route a, so its y is bounded as route a's, y ≤ −1.46.
- **Transcription** is far inside its domain in every family (x_tx ≤ −20.8), and c_R stays below
  10⁻⁸ M.

Report, as one of your checks (SPEC.md §9), the largest x_E of each export and the largest y of each
loss route over your solution. Each must lie below −1.
