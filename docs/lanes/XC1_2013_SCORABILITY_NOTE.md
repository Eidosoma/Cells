# XC1 and the 2013 data: what can and cannot be scored

*29 November 2026, the Xenopus lane's XC1 restart (D438). Docs only. Licence rule (D227): bare published numbers
with their citation; no figures, tables, supplement text or article text reproduced. One study is an indication throughout.
Statements below are about what the published numbers imply under stated assumptions; none says the paper is wrong.*

**Source:** Chernet BT, Levin M (2013), Dis Model Mech 6:595-607, doi:10.1242/dmm.010835 (CC BY-NC-SA 3.0), with its supplement
(Fig. S1 and S2 legends only were obtainable; Table S1 was not).

## 1. Conclusion

On the 2013 data alone XC1 cannot be scored as a replication. The KRAS arms have no published voltage, no embryo counts and no
intervals, so their incidence ratios separate neither the arms nor a model from a direct-voltage baseline. In the Xrel3/GlyR
voltage family, no voltage is pinned down by the published data: the one combined prediction (Xrel3 + GlyR) depends on how the
oncogene acts, which the data do not identify, and the family's voltages rest on an intracellular chloride that has not been
measured at these stages. The physics is nonetheless informative: a code-blind closed-form study shows what the published voltages imply
about the recorded cells. The result is "tested physics plus conditional projections" (D226, D227, D438), and the data that
would make it testable are listed in section 6.

## 2. The KRAS arms (KRAS alone; + Kir4.1; + Kir4.1 + Vito-C)

- Ratios to a shared KRAS-only reference of 1, in one figure and one table (Fig. 6B, Table 2): Kir4.1 1.32-fold decrease
  (P = 0.01; the legend says 1.3), Kir4.1 + Vito-C 1.02 (P = 0.4), butyric acid 75 uM 1.28, trichostatin 1.42 (each P < 0.05).
  The Fig. 6B bars are consistent with 1/1.32.
- Not published for these arms: embryo counts, replicates, clutches, absolute incidence, scoring stage, Kir4.1 dose, any
  voltage (KRAS depolarisation is "data not shown"), any butyrate or Vito-C flux. There is no Vito-C-alone arm.
- Intervals implied by the reported P values (derived, assuming one-sample t tests on replicate ratios): K1 about 0.76 with a
  95 % half-width of about 0.11 to 0.18. K1, the butyric-acid and the trichostatin arms are not separable. A magnitude test at
  baseline incidence 0.25 to 0.5 would need about 260 to 730 embryos per arm. Only the direction of the Kir4.1 effect and its
  loss with Vito-C are usable.
- The one transport-level ratio: whole-embryo butyrate content 253 vs 175 ug per 60 embryos (1.45) after a 10 mM sodium
  butyrate bath, KRAS + Kir4.1 against KRAS, in a supplementary table not obtained; exposure time and assay unstated.
- Carrier stoichiometry for butyrate is not sourced: 2:1 is reported for lactate (Coady 2007; Gopal 2004), 4:1 for propionate
  (Gopal 2004), and 3:1 (Coady 2004) was superseded by its authors. The 2013 paper is not a source. n_Na stays a declared
  parameter.

## 3. Free parameters against scored numbers

Free: Kir g_ref, the oncogene's conductance change, carrier capacity, residual capacity under Vito-C, response slope and
offset (6 at least; 8 to 10 or more with K_B, n_Na, exposure and HDAC occupancy). Scored after Kir4.1 sets the response scale:
K2 (direction), the butyrate ratio, and K3 and K4, which bypass the carrier. Voltages for the KRAS arms: none. Scored does not
exceed free, so XC1 cannot fail as a replication on these arms; F6 (a direct-voltage baseline ties) and F8 (the response layer
is not identifiable) are expected outcomes.

## 4. The Xrel3 and GlyR-F99A voltage family

Published resting potentials (supplementary Fig. S1 legend, mV, n): uninjected control in 0.1x MMR -22.6 (5); control in 70 mM
Cl- -25.6 (5); GlyR-F99A in 70 mM Cl- -42.06 (5); Xrel3 -11.4 (5); Xrel3 + GlyR-F99A in 70 mM Cl- -24.7 (12). No error is
printed; stage, tissue and exposure time are unstated. The text's 19.4 mV and 11 mV match the differences from the 0.1x MMR control.

**Provenance of the sign pair (depolarising in 0.1x MMR, hyperpolarising in 70 mM Cl-).** The 2013 text cites Blackiston et al.
2011 (Dis Model Mech 4:67, CC BY-NC-SA). That paper uses the native GlyCl channel opened by ivermectin and reads out melanocyte
hyperpigmentation, not voltage. Its depolarisation in 0.1x MMR is inferred from a quoted intracellular chloride of 40 to 60 mM
(Gillespie 1983); its high-chloride arm is the phenotype failing to appear at 60 and 90 mM bath chloride. Its constitutively
open mutant is D97R (Beckstead et al. 2002), not F99A. The F99A reference in 2013 (Vafa et al. 1999) is a loop-A alanine scan
whose abstract reports no constitutive activity. No F99A voltage in 0.1x MMR was found. The sign pair is therefore assembled
across channels, readouts and studies, not observed in one preparation.

**Intracellular chloride.** The only measurement series found is Gillespie 1983 (ion-sensitive microelectrodes): about 60 mM
from egg to 4-cell, about 30 mM by the 128-cell stage. No measurement at neurula or later stages was found. The 2013 text's
"about 60 mM" carries no citation in its sentence; its traceable origin is the egg-to-4-cell value.

**Closed-form results** (code-blind, textbook GHK and pump-leak physics, no measured voltage used;
`/mnt/workspaces/Cells/xc1-chloride-closed-form-20261129/`, DERIVATION.md and DERIVATION_P2.md):
- With only passive pathways, the steady-state voltage and intracellular chloride do not depend on the GlyR permeability (proved):
  GlyR changes the voltage only transiently, over minutes to hours depending on its permeability.
- A chloride-conductance change moves the voltage at steady state only if a transporter holds intracellular chloride away
  from its passive level. Over the swept grid the sign of the voltage change equals the sign of the net transporter chloride
  influx in the control cell: GlyR depolarises where the transporters load chloride, hyperpolarises where they extrude, and does
  nothing at zero (checked over a grid, not proved).
- Holding 60 mM inside cannot be done passively in any of the three baths, nor by a reversible NKCC1-like cotransporter at the
  bath's 0.2 mM K+; it needs an energised or irreversible chloride source.
  With 60 mM inside and 70 mM outside E_Cl is about -4 mV, so an open channel would depolarise.
- An open chloride channel moves the voltage toward E_Cl and never past it. So, at 22 degrees C (RT/F = 25.4 mV), a GlyR
  hyperpolarisation implies E_Cl below the control voltage, and the full published shift implies E_Cl at or below -42.06 mV.
  - If the impalements were made in the 70 mM chloride bath (against the 70 mM control, -25.6 mV): intracellular chloride below
    about 25.6 mM for any hyperpolarisation, and at or below about 13.4 mM for the full shift.
  - The Methods name 0.1x MMR (about 10 mM chloride) as the recording solution. If the impalements were made in it (against
    the 0.1x MMR control, -22.6 mV): below about 4.1 mM, and at or below about 1.9 mM.
  - The low chloride needs an explanation, and the published data cannot choose between two:
    - at steady state, a transporter holding the cell's chloride away from its passive level;
    - an impalement made within minutes of the change to 70 mM, while chloride is still near its low passive level in
      0.1x MMR. In the closed-form study's second part, a passive cell with no transporter, stepped from 0.1x MMR to
      70 mM, shows a GlyR hyperpolarisation of about 12 to 16 mV that decays over about ten minutes, at a GlyR permeability
      equal to P_K.
    The impalements' timing and bath are not published. So the recording bath, the balancing cation, and steady state
    against transient are declared alternatives, and only a statement that holds in every one of them is drawn.
  These are implications of the published numbers under the stated model, not measurements of the cells.

## 5. What the physics supports

The carrier law, the Kir4.1 route and a chloride leak parse on today's main; the gaps are evidence (sourced constants, voltages,
counts) and long-time reduction, not declarations. XC1's physical levels can be reported as conditional on declared ion sets
and on a declared transporter state; the incidence layer is a fitted observer. The combined voltage (Xrel3 + GlyR in 70 mM
Cl-) is a prediction only once the oncogene's action is specified. Across three admissible routes (raising P_Na, lowering P_K,
raising P_Cl), the closed-form study's predicted value spans tens of millivolts (DERIVATION_P2, section 3). So on the published
data it is not a scorable test.

## 6. Data that would make it testable

No one is asked for these. The lane works from published and independent public sources alone (the user, 29 November
2026; D440).


Table S1; raw ITLS counts with n per arm and replicate; stage, tissue and recording bath of the impalements and the time in
70 mM Cl- before recording; errors for Fig. S1; the GlyR construct's identity; intracellular chloride of the recorded cells;
any KRAS, Kir4.1 or Vito-C voltage; a Vito-C-alone arm; butyrate-specific carrier electrophysiology (coupling ratio, K_m, voltage
dependence).

## 7. Sources and licences

Chernet and Levin 2013 (CC BY-NC-SA 3.0); Blackiston et al. 2011 (CC BY-NC-SA); Gillespie 1983, Coady 2004 and 2007, Vafa
1999, Beckstead 2002, Gopal 2004 (abstracts only, not open access except Gopal 2004's abstract record, CC BY); Tyan et al. 2026
(CC BY-NC-ND; blastula Vm only, X. tropicalis). Working files: `/mnt/workspaces/Cells/xenopus-xc1-plan-20261129/` and `/mnt/workspaces/Cells/xc1-chloride-closed-form-20261129/`.

**Later papers** (Chernet and Levin 2014, PMC4102810; Chernet, Fields and Levin 2014, PMC4298169; Chernet et al. 2016,
PMC4991402; all CC BY): no measured voltage, transport flux or intracellular concentration was found. Their data are incidence
counts with n, which allow intervals but not a voltage test.
