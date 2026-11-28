"""The judge's readings where the spec (at ``liquid-routing-amendment-6-2026-11-25``) leaves a choice open.

Each is cited by its ID at the line where it bites, so a ruling changes one place. None was chosen to make a
pass easier: ``easier`` says what the other reading would do. They wait for the lead's ruling.
"""

READINGS = {
    "J01": ("Class R adds the reference's accuracy everywhere, T4's R included (CRITERIA §3.2's general rule); "
            "class B adds none (§3.3 and §3.4 state B as bound + e_round).",
            "The alternative, no accuracy in T4's R, is stricter by ≤ 10⁻³⁸ of s_F; either is negligible."),
    "J03": ("A table-level integrity fault (its sha256 absent from or departing from SHA256SUMS, equal to a format "
            "sample's, a duplicate key, an unreadable file) refuses every run in the file, and nothing of the file is "
            "judged: its readouts are not established as the engine's.",
            "The other reading judges them and lets a fail stand. Neither can pass; the difference is fail against "
            "inconclusive on a file that is not the recorded one."),
    "J04": ("A table's top level departing from TABLE §2 (kind, arm against the file name, units) is a provenance "
            "fault of every run in it: refused, its readouts judged, a fail stands.", "Not easier: refused."),
    "J05": ("A run name found more than once over a phase's tables (two files' runs, or runs and missing) refuses "
            "the run as a provenance fault; the entry in the first file in name order is judged.", "Not easier."),
    "J06": ("The inputs echo's keys must equal the world block's (without outputs_s and compare_s, with step_s); an "
            "extra key is a departing echo. Lists other than links and faces compare in order.",
            "TABLE's 'extra keys are allowed and ignored' read into the echo would let a key that carries physics "
            "pass unseen: easier."),
    "J07": ("step_s equals the registered step exactly (R7 says 'equal'), not to 10⁻¹² relative.",
            "The relative reading is looser; every registered step is a short binary literal."),
    "J09": ("Arm 2's R identities (the sums, the exact H_face identity) are judged at every registered output "
            "(every step); class S at compare_s alone.", "Judging the identities at compare_s only is easier."),
    "J10": ("Amendment 5's V7 does not reach CRITERIA §3.4's L pairs (its replacement table names §3.5 alone): a "
            "pair with either error at most 10 e_round is unresolved and reported, and an L entry with no resolved "
            "pair is reported, not judged.",
            "Applying V7 to L would make such an entry inconclusive by order. T1 and T4's class R catch the run V7 "
            "guards against (one exact at a step). The lead may rule the stricter reading."),
    "J11": ("SPEC §4's structural zeros are judged on the run's own series wherever they apply: every heat at t = 0 "
            "(each H_<i> in arms 3, 4 and 6 included, which READOUTS otherwise records), J0's collector and router "
            "heats at every output. A formed sum (H_tot) is judged through its parts.",
            "Judging only the entries the references publish would leave arm 3's and J0's router heats unjudged: "
            "easier."),
    "J12": ("CRITERIA §1's event term (8 u s, once) is added to every entry whose path crosses an event: rows after "
            "the exchange (the sum, the exact heat identity, the first step after it), class S's e_round when the "
            "last compared time is after it, and the exchange's sample and heat by class S; not to before, and not "
            "to the R entries §1 states outright (8 u N_x, 32 u s_F).",
            "It is §1's formula; it moves e_round by under 1 %, which matters only to the 10 e_round thresholds."),
    "J13": ("In class S, τ's accuracy is the largest of the reference's over the compared times.",
            "The smallest would be stricter by ≤ 10⁻³⁸ of the scale."),
    "J14": ("The exchange's heat by class S: m_f + 24 (C2) at S = te/h₃ and s_F with its own supply (amendment 2 "
            "item 2); before and sample: m_f, N_x without their own supply (C3).", "As C2 and C3 read."),
    "J15": ("Class U compares |H| with its bound (H_tot and each H_<i> of H5); being never negative is class N's.",
            "H ≤ bound alone would pass a negative H here: easier."),
    "J16": ("P8 with a departing echo or a provenance fault is 'refused for another reason': unscorable.",
            "Scoring it would read a run that is not the registered one."),
    "J17": ("P18 is formed from every stop's message in arms 1 and 2's tables (expected stops, recorded and judged "
            "runs' stops, P8 event's); each must fail M1 with its digits removed. With no stop it is unscorable.",
            "'any stop' read as one chosen stop is easier."),
    "J18": ("A row matches a registered output within 10⁻¹² s absolute (C7 and R5 say 'within 10⁻¹² of it').",
            "Relative is looser above 1 s and stricter below; the registered grids are binary."),
    "J19": ("S = t/h is the integer t/h lies within 10⁻⁹ relative of; a time off the step grid leaves its entry "
            "not formed.", "Rounding S up would raise e_round: easier."),
    "J20": ("Λ skips a declared zero concentration, which has no logarithm (none is registered).", "None registered."),
    "J21": ("Arm 6's F(supplied) (C10) needs, for each supplied species, one inlet at one concentration; otherwise "
            "the energy identity is not formed.", "J1 has one inlet at one concentration."),
    "J22": ("A retry is owed only for an entry inconclusive by order none of whose runs is refused (provenance "
            "included) or stopped (CRITERIA §2: 'A refused or stopped run takes none'). Such an entry is still "
            "formed from the refused run's rows (nothing hides a fail) and stays inconclusive.",
            "Owing it would retry around a refused run: easier."),
    "J23": ("A failure of arm 7's C0 for a pair (the operators not differing by the wash and the router alone, a "
            "missing definition, the wash definition not hashing to the note's, the shared parts hashing apart, a "
            "pointer that is empty or does not resolve) refuses the pair and nothing of it is judged, as a "
            "departing echo does.", "Judging digests of a pair not bound to the registration is not evidence."),
    "J24": ("A departure of a pair's map from L1 or V5 (a required meaning not given, mapped:<meaning> absent from a "
            "side, an array saved by one side alone and not named, the wash_only marks, a record naming an array "
            "its side does not save) refuses the pair, and every digest that can be compared still is, a fail "
            "standing.", "Not easier: refused."),
    "J25": ("The lead's note of the format sample's sha256s (TABLE §4) is read in SHA256SUMS form, each name as "
            "'<folder>/<file>' or '<file>'. Its name and form are the lead's to fix.", "A layout gap."),
    "J26": ("The first pass always writes retry_owed.json, its runs empty when none is owed, so the lead can record "
            "its sha256 either way.", "Not a verdict."),
    "J27": ("plants_reported is read as a list (or object) of entries naming their engine plant by 'run' or "
            "'plant' ('P8 event', 'P8 flow'), with H_missing a list of strings beside times_s for P8 flow (C12). "
            "The published form is checked at step 7.", "A layout gap: L4 gives no inner form."),
    "J28": ("C0 compares the constants N_A and k_B by value.", "A string comparison would refuse '6.02214076E+23'."),
    "J29": ("Arm 2's reference event block: one object per exchange world, before, sample, supplied and heat as "
            "decimal strings, accuracy an object with those four keys. Checked at step 7.",
            "A layout gap: L4 says the block holds class, time_s and accuracy, not their inner forms."),
    "J30": ("C0 also refuses a plant row whose distance over expected_tolerance is below 10, beside its margin.",
            "Reading the margin alone would trust a mis-copied margin: easier."),
    "J31": ("For the registered files C0 requires a plants row at every place CRITERIA §6.1 names (plant, world, "
            "step, heat), since the judge scores a plant at its rows' places (D9). Not for the invented file.",
            "Without it, a place the references omit would go unscored: easier."),
    "J32": ("A plant is caught when, at every place its rows name, every series it names fails its check at some "
            "entry (time), with the honest run's tolerance (§6.3).",
            "'every entry fails' cannot be meant (a t = 0 entry equals the honest one); 'any place' would let one "
            "place stand for all: easier."),
    "J34": ("Arm 4's H_K is judged through H_tot (Σ H_<i>, which is H_K there) against the reference's H_tot "
            "(amendment 2 item 6).", "As amendment 2 reads."),
    "J38": ("P5 and P19 are scored with the final honest S entry's τ (the retry's if owed, C13); P19's planted order "
            "is resolved against that entry's 10 e_round, and an unresolved planted order does not leave its window, "
            "so the plant is then not caught.", "Counting an unresolved order as outside would be easier."),
    "J39": ("P7 is scored at its rows' step (the registered finest), whether or not a retry adds a finer one.",
            "Its planted series exist only there."),
    "J40": ("P16's places are its rows' (the registered eq-mid default steps and exact j = 0); a retry run is no "
            "plant place.", "Adding a retry place could only add a place to catch."),
    "J44": ("A table's events that is not a list (null included) is an R5 departure in a completed run of arms 1 to "
            "6: a provenance fault. R1's 'null equals []' is the echo's.", "Not easier: refused."),
    "J45": ("Arm 7's E entries are owned by both runs of their pair.", "A fail fails both; the arm reads the same."),
}


def ids():
    return sorted(READINGS)


def table():
    return [{"id": key, "reading": text, "why": why} for key, (text, why) in sorted(READINGS.items())]
