# The engine constants of the rotor's root (FR-61, FR-62): their derivation

This is the derivation that `CRITERIA.md` §11 files beside `ENGINE-CONSTANTS-2026-11-29.json`, under reading 4 of
29 November (`READING-4-2026-11-29.md`).
- **Whose it is.** The builder derived the values from its code at `build_revision`. The plant reviewer traced them
  again from `src/` and confirmed all four: each equals the code's constant, none was raised toward a ceiling, and the
  builder's constants check accepts the note. The author files them. The author read the builder's draft and the
  reviewer's record as text and opened no source.
- **What it rests on.** No registered world was stepped, nothing was fitted, and no output of a registered world is
  used or quoted.
- **The model of arithmetic** is `LAWS.md` §9's: each rounded operation errs by at most u times its result, with
  u = 2⁻⁵³. A function's bound in ulps counts twice that in u, since one ulp is at most 2u of its value.

| Constant | Key | Value | Ceiling (§11) |
| --- | --- | --- | --- |
| L_br | `bracket_halvings` | 52 | L_br ≥ 52: at its edge |
| c₊ | `c_forward` | 906 | 0 ≤ c₊ ≤ 1024 |
| c₋ | `c_reverse` | 966 | 0 ≤ c₋ ≤ 1024 |
| a_max | `argument_bound` | 60 | small enough that c± stay within their ceilings |

## 1. L_br = 52, in the halving variable (reading 4, item 2)

**The bracket.** The solve brackets the root on [0, e] in j = t e, with e = sign(j_free) min(|j_free|, |x + w₀|/r),
so that |e| ≤ |j_free|. It then halves t ∈ [0, 1] 52 times (`BISECTIONS`), keeping one end each time.
- After k halvings both ends of the t-bracket are multiples of 2⁻ᵏ in [0, 1]. Their sum and its product by ½ are
  exact up to k = 52, so the t-bracket's last width is exactly 2⁻⁵².
- §9.4's sentence, "the engine's last bracket width is at most 2^(−L_br) |j_free|", is read as that width in the
  halving variable, times |j_free|. So L_br = 52.
- **The ends in j** are t e, each rounded once, which can add up to 2u |j_free| to the width in j. That rounding is not
  part of L_br.
- **The polish.** Four Newton steps follow (`POLISH`), each clamped inside the bracket, so they never widen it. With
  r = 0 the root is j_free itself.

**Why e_j still holds.** `LAWS.md` §9.1's e_j rests on its premise: at the returned j, the engine's own evaluation of f
is at most 2^(−L_br) |j_free| f′ plus the evaluation's error.
- The engine's root check (`root_admitted`) enforces that premise at L_br = 52 for every root it admits, with an
  allowance formed from c± as filed here.
- Any other root is refused by name ("the root's check"), with kind `domain` (`CRITERIA.md` §3.7).
- So e_j holds for every admitted root, whatever form f's evaluation takes. The code forms f's net term as one
  exponential times an `expm1`. The reviewer's first-order estimate (by hand, not machine-checked) leaves part of the
  check's allowance unused; no change was asked.

## 2. a_max = 60: a declared domain (reading 4, item 3)

**The refusal.** The kind refuses a stage, through the population's stage validity, where either argument's absolute
sum of parts exceeds `ARGUMENT_BOUND` = 60. That constant is unchanged since the module's first commit. The arguments,
as the code forms them:

    ln J⁺ = ((ln k + ln a) + ln S + ζ q ψ) − λ (w₀ + r j),        ln J⁻ = ln J⁺ + (x + w)

**The parts, as the refusal sums them:**
- for ln J⁺: |ln k|, |ln a|, ln S's parts, ζ |q| times ψ's parts, and λ times the load's parts (|w₀| + |r j|);
- for ln J⁻: those, plus x's parts and the load's parts again.

**ψ's parts** are (F/RT)(|φ_N| + |φ_P|), the two node potentials (`LAWS.md` §9.4, B15). Since |x| and |w| are among
ln J⁻'s parts, an admitted stage has |x|, |w| and |X| ≤ 60. The refusal names itself "the argument bound", kind
`domain`.

**How it was chosen.** The builder's derivation, and the module's docstring, justify 60 by the registered worlds'
argument sums.
- Those sums are worked out from the worlds' declared inputs alone, never from a run or an output, and are at most
  about 42.6.
- §11's "never from a registered world" is read as never from a registered world's run or outputs (reading 4). A
  declared domain that contains the registered worlds' declared inputs, with margin, is admissible.
- c± stay within their ceilings for a_max up to (1024 − 6)/16, about 63.6.
- The step smoke keeps each argument's sum against a_max (TABLE.md §7), so that no registered run meets the refusal
  first.

## 3. c₊ = 906 and c₋ = 966 (reading 4, item 1)

Each term of one rotor is j± = (N_PER_FMOL / N_r) e^(ln J±). Its relative error from the stage's inputs has three
parts.

**The argument's.** A part formed through k roundings errs by at most k u of its size. An argument therefore errs by
at most K u Σ|parts| ≤ K u a_max, with K the longest chain of roundings from a stage's input. K counts each rounded
operation and each constant's representation, and a logarithm counts 2 for its one-ulp bound. The chains, in the
code's order:
- **r j, the longest:**
  - Θ = 2π/c costs 2 (π's representation and the division), so Θ² costs 2 + 2 + 1 = 5;
  - a per-Hz drag's π and division cost 2, and the product with Θ² 1, so the product reaches 8;
  - k_BT = k_B × 10²¹ × T costs 2 (its constant's representation and the product), and the division by it 1, so r
    reaches 11;
  - the product with j, the sum with w₀, the product with λ and the subtraction from the drag-free part give **15** in
    ln J⁺, and ln J⁻'s last sum gives **16**.
- **ψ:** F costs three (N_A's and e's representations and their product) and RT four, then the division, φ_N − φ_P and
  the product: 10 in all. ζ q's product follows (q = ±1 or ±2, an exact scaling), then the sum into the drag-free
  part and the subtraction: 13 in ln J⁺, 14 in ln J⁻.
- **w₀:** Θ's two, the product with τ, k_BT's two and the division: 6. Then the sum, λ's product and the
  subtraction: 9 and 10.
- **ln k, ln a, ln c:** two for each logarithm and at most four sums: at most 7.

So K₊ = 15 and K₋ = 16. A part that appears twice is counted twice in ln J⁻'s sum.

**The exponential's own.** It is 2 ulps (`EXPONENTIAL_ULPS`, the kind's M2 bound for `exp` in
`tests/unit/test_cycle_kind.py`), so at most **4 u**.

**The per-rotor conversion: two roundings, as the code makes them.**
- §11's text names one rounding. The code makes two:
  - the division N_PER_FMOL / N_r that forms the per-rotor scale at parse, which rounds for a general count;
  - the scale's product with the exponential at each step (`SCALE_ROUNDINGS` = 2).
- The derivation counts both (reading 4). Counting one, by the letter of §11, would give 905 and 965 and leave out a
  rounding that the code makes.

**So:**

    c₊ = 15 × 60 + 4 + 2 = 906,        c₋ = 16 × 60 + 4 + 2 = 966

These are `FORWARD_BOUND` and `REVERSE_BOUND`. Both lie within the ceiling of 1024, and the root check uses them as
derived.

## 4. `build_revision`, and the modules read (reading 4, item 4)

**The revision.** `build_revision` is 83925b28cc5b732780351027682d6d869c1d707a, the tooling head the plant reviewer
confirmed. Its `src/` tree is 3ad88922858d5dcbceb183294e3a73901ef2835d, the same at every head from b18a89b0 on. It is
also the same at the tooling branch's head when this note was filed, 6998240e, whose `src/` diff from
`build_revision` is empty.

**The modules the derivation read.** For the checker's diff, `src/` and the one test file, each at `build_revision`:

| Module | What the derivation read there |
| --- | --- |
| `src/cells/laws/mechanics/overdamped_rotor.py` | the root's solve and polish (`BISECTIONS`, `POLISH`), the root check (`root_admitted`), the one-way terms, and the constants `ARGUMENT_BOUND`, `EXPONENTIAL_ULPS`, `SCALE_ROUNDINGS`, `FORWARD_BOUND` and `REVERSE_BOUND` |
| `src/cells/kinds/transporter.py` | the turning step (`_turning`), the voltage's parts (`_psi_parts`), the argument-bound refusal and its sums, the stage validity, and the per-rotor scale formed at parse |
| `src/cells/laws/electrochemistry.py` | F and R, as literals and their products |
| `src/cells/laws/forms.py` | the rotary law's monomial, and f's net term (`sign_exact_flux`) |
| `tests/unit/test_cycle_kind.py` | the kind's M2 bound for `exp` and its test |

The checker confirms that the registered snapshot holds the same code for each module: an empty diff from
`build_revision`.

## 5. The note's form (reading 4, item 5)

The note holds exactly six keys in §11's layout, none repeated:
- `bracket_halvings` is an integer;
- `c_forward`, `c_reverse` and `argument_bound` are reals;
- `build_revision` is 40 lowercase hex digits.

A note with a duplicate key is refused by every reader of it, by name. At filing it was parsed with a duplicate-key
refusal and found none.

## Disclosures

**Read, at the lead's direction, as text, whole:**
- the builder's draft, `ENGINE-CONSTANTS-derivation-draft.md`, the one file of the builder's plan folder that the lead
  named;
- the plant reviewer's record, `CONSTANTS-REVIEW.md`;
- reading 4.

**Not read:** any source, the references, the judge's code, any run or its output.

**The draft's figures for the registered worlds' argument sums,** which come from declared inputs, are quoted here only
as reading 4 quotes them (at most about 42.6).

**The checks at filing:**
- the JSON's parse with a duplicate-key refusal, which found six keys, none repeated, in §11's layout and types;
- the builder's constants check (`python -B -m validation.rotary_load.constants check`), run on the note from a scratch
  copy of the tooling branch's head 6998240e, with `src/` on the path. It accepted the note: "the note holds the
  code's constants, within the ceilings", exit 0.
