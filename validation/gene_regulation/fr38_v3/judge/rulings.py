"""The open questions of RULES.md section 18, and the lead's rulings on them.

A question whose value is None is held: no reading is chosen for it, and every result that depends on it is
reported as held, never as passed or failed. A ruling arrives as a dated lead's note; it is entered here with
the note's name, and the code path it unblocks is then implemented.
"""

# Question -> (state, where the ruling stands). A state of None is held.
RULINGS = {
    "Q1": (None, "execution keys: no reader path in definition"),
    "Q2": (None, "the shape of checks for E1's subset and E2's equality"),
    "Q3": (None, "step_s in the echo: inputs.step_s or inputs.grid.step_s"),
    "Q4": (None, "Pa1's labels.schedules shape"),
    "Q5": (None, "Pd4's C4 catch, and either or both checks"),
    "Q6": (None, "the tolerance of C0's scale check"),
    "Q7": ("invented_inputs.json", "reading 1, item 3"),
    "Q8": ("FORMAT-SAMPLE notes", "the lead's answer of 29 November"),
    "Q9": ("int_E@<e>", "reading 1, item 6"),
    "Q10": (None, "the type rules' scope, and extra keys in the echo"),
    "Q11": (None, "energy_check: C0 refusal or departing execution"),
    "Q12": (None, "a C2 fail where C3 only reports, its order outside the window"),
    "Q13": (None, "constant entries in C2's compared times, for plant catches"),
    "Q14": ("two series, empty lists, own checks", "reading 1, item 1"),
    "Q15": ("route2/<cohort>@<place>, survival_ratio/<cohort>, grid_error", "reading 1, item 2"),
    "Q16": (None, "C4 on a restart's part 2"),
    "Q17": (None, "a refused rung's partial rows"),
    "Q18": (None, "int_D_row at t = 0 under rule 10"),
    "Q19": (None, "D rate0's non-R_s readouts in (d)'s sub-controls"),
    "Q20": ("as written, to confirm", "h at the retry; E3's S_h; one-way counters' generations' p"),
    "Q21": ("as written, to confirm", "plant scoring's tau_h with the filed constants"),
    "Q22": ("direct", "the lead's answer of 29 November"),
    "Q23": (None, "a plant whose honest run is refused"),
    "Q24": ("as written, to confirm", "S for C4 on a restart's parts"),
    "Q25": ("as written, to confirm", "the energy readouts: gaps and orders, no tolerance without a declared p"),
    "Q26": ("as written, to confirm", "a name listed twice in SHA256SUMS: that table missing from the list"),
}


# Questions the judge implements as the text is written, awaiting the lead's confirmation. Results that rest
# on them are reported with a "to confirm" note and are not held.
TO_CONFIRM = {
    "Q20": "h = 0.25 s at the retry; E3's rho_R with S_h at every rung; a one-way counter's generations take "
           "the note's p",
    "Q21": "plant scoring's tau_h formed with the filed constants",
    "Q24": "S for C4 on a restart's parts: part 1 its own span over h, part 2 the horizon over h",
    "Q25": "energy readouts reported with gaps and orders, without a tolerance, since no p is declared",
    "Q26": "a name listed twice in SHA256SUMS leaves its table missing from the list",
}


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
