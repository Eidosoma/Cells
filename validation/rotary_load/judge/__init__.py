"""The judge of the registered comparison rotary-load-v1 (FR-61, FR-62).

Written from docs/ROTARY_LOAD_PROTOCOL.md and validation/rotary_load/spec/ alone, at the criteria tag
rotary-load-criteria-2026-11-29, before the engine's code exists (D308). It reads no engine source, no
test, no builder code and no other validation folder. The standard library is its only dependency.

Modules:
- dec: decimal arithmetic and the bit-level predicates of class E;
- jsonio: JSON with every occurrence of a repeated key kept, NaN and Infinity as values, SHA256SUMS;
- registry: inputs.json (or inputs_invented.json): worlds, runs, classes, segments, S = t/h;
- laws: LAWS.md's formulas in decimal (the root, e_j, E_y, the rates, the scales);
- notes: the strings note, the engine constants note, the format-sample notes;
- reference: a reference file and C0 (CRITERIA.md section 4);
- tables: the table reader (TABLE.md sections 1 to 7), its faults and refusals, and the structure-only mode;
- messages: M1's form, M1 and M2 (CRITERIA.md section 3.6);
- criteria: C3 to C6, class S, D;
- plants: the record and mapping plants, and every plant's scoring (CRITERIA.md section 6.3);
- verdict: runs, arms and requests (CRITERIA.md section 8), the retry (section 7) and the record;
- selftest: T1 to T18 (CRITERIA.md section 6.4), on fabricated sets only.
"""

VERSION = "rotary-load judge, version 1"
