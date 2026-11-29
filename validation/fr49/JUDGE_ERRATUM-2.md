# FR-49's judge: erratum 2, 28 November 2026

This erratum is to the judge of `fr49-compartment-compositions-v1`, `validation/fr49/judge_l.py`, tagged
`fr49-compartment-compositions-v1-judge-2026-11-24`, with its erratum 1 (`JUDGE_ERRATUM-1.md`, tagged
`fr49-compartment-compositions-v1-judge-erratum-1-2026-11-24`). It is written under D371's rule (Q7: an erratum only
where a judge must change), and it lands with liquid routing's label path (`cells.operator.liquid_routing@1`, FR-57;
`docs/LIQUID_ROUTING_DESIGN.md` §3.5).

**What changed.** `LABELS_ONLY`, the judge's explicit list of the label owner's fields, gains one name:
`label_collected_fmol`.
- The label path adds this owner field: what reached each collector of routed liquid, by label, cumulative from t = 0.
- It is zero-size in a world without a collector. No FR-49 world declares the router, so it is zero-size in every one.
- Without the name, L2's check that the labelled run's extra fields are the label owner's alone would fail on any FR-49
  world run at an engine with the field, although the physics comparison would find no difference. This is erratum 1's
  case again.
- The list reaches `validation/fr49/judge_bc.py` and `validation/fr49/judge_c4.py` by import (`from
  validation.fr49.judge_l import ... LABELS_ONLY`). So World B's, C1's and C2's share checks and C4-4's extra-field
  check read the same list.

**What did not change:**
- **L2's intent:** every field, observation and diagnostic of the unlabelled twin is bit for bit in the labelled run,
  which adds the label owner's fields alone.
- **Everything else in the judges:** no criterion, bound or plant is changed. The list stays explicit and independent
  of the engine's declarations.

**FR-49's verdicts stand:** World L's (D331), World B's, C1's and C2's (D426), and C4's (D431). Each was judged before
this change, at an engine without the field. This erratum serves later reruns only: a rerun of any FR-49 part at an
engine that has the label path.
