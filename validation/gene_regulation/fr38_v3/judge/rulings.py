"""The judge's questions of RULES.md section 18, and where each is ruled.

Every question is ruled: reading 1 (READING-1-2026-11-29.md) ruled Q7, Q9, Q14 and Q15; the lead ruled Q8 and
Q22 on 29 November; amendment 1 (AMENDMENT-1-2026-11-29.md, tagged fr38-v3-criteria-amendment-1-2026-11-29) ruled
Q1 to Q26. A question whose state is None would be held: its results reported as held, never as passed or failed.
None is held now.
"""

AMENDMENT_1 = "AMENDMENT-1-2026-11-29.md"

# Question -> (ruling, where it stands)
RULINGS = {
    "Q1": ("the EXECUTION-KEYS note, compared leaf for leaf", "amendment 1, item 1"),
    "Q2": ("E1: a recursive subset, lists compared whole; E2: equality", "amendment 1, item 2"),
    "Q3": ("inputs.grid.step_s", "amendment 1, item 13"),
    "Q4": ("labels.schedules = {source: the change's schedule list}", "amendment 1, item 13"),
    "Q5": ("a C4 catch at honest-passing outputs; either check catches; N01 per check", "amendment 1, item 3"),
    "Q6": ("within 1e-12 relative of the formed scale; a zero scale exactly 0.0", "amendment 1, item 4"),
    "Q7": ("invented_inputs.json", "reading 1, item 3"),
    "Q8": ("two FORMAT-SAMPLE notes; their hashes' union refused; a faulty or missing note stops",
           "the lead's ruling of 29 November; amendment 1, item 5"),
    "Q9": ("int_E@<e>", "reading 1, item 6"),
    "Q10": ("the type rule covers the contract's own keys; extra keys in inputs refuse", "amendment 1, item 6"),
    "Q11": ("a departing execution: refused, its numbers read, a fail standing", "amendment 1, item 13"),
    "Q12": ("a failing C2 where C3 only reports fails the run", "amendment 1, item 7"),
    "Q13": ("C2's compared times are the stepped entries; plant distances over stepped entries",
            "amendment 1, item 8"),
    "Q14": ("two series, empty lists, its own checks", "reading 1, item 1"),
    "Q15": ("route2/<cohort>@<place>, survival_ratio/<cohort>, grid_error", "reading 1, item 2; amendment 1, item 8"),
    "Q16": ("the restart's t = 0 terms and g0's n_f(t_e) from part 1's rows", "amendment 1, item 13"),
    "Q17": ("a refused run has no rows and forms no entry", "amendment 1, item 9"),
    "Q18": (True, "amendment 1, item 10: int_D_row is constant at t = 0"),
    "Q19": ("a row naming no run covers D and D rate0 alike", "amendment 1, item 13"),
    "Q20": ("confirmed as implemented", "amendment 1, item 13"),
    "Q21": ("confirmed as implemented", "amendment 1, item 13"),
    "Q22": ("direct", "the lead's ruling of 29 November; amendment 1, item 13"),
    "Q23": ("unscorable where the honest verdict is refused, or every named entry reads a refused rung",
            "amendment 1, item 13"),
    "Q24": ("S = horizon / h at both parts", "amendment 1, item 11"),
    "Q25": ("every judged p named; reported: complexes and transit 3, heats 2, G's 3", "amendment 1, item 12"),
    "Q26": ("that table missing from the list, refused for its hash, entries judged", "amendment 1, item 14"),
}

# Questions implemented as written and awaiting confirmation: none, since amendment 1 confirmed them.
TO_CONFIRM = {}

SCALE_TOLERANCE = 1e-12   # amendment 1, item 4


def ruling(question):
    """The ruling on `question`, or None while it is held."""
    return RULINGS[question][0]


def held(question):
    return RULINGS[question][0] is None


class Held(Exception):
    """Raised where a result depends on a held question."""

    def __init__(self, question, what):
        super().__init__(f"held ({question}): {what}")
        self.question = question
        self.what = what
