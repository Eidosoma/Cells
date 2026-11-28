"""The judge's readings where the spec (at ``liquid-routing-amendment-6-2026-11-25``) leaves a choice open.

Each is cited by its ID at the line where it bites, so a ruling changes one place. Every one takes the
stricter side but the two the lead ruled as the text on 28 November 2026, each the looser of its two
readings (``LOOSER``): J10, CRITERIA §3.4 as written, and J12, §1's event term. The second string of each
says what the other reading would do.
"""

# J10, ruled by the lead on 28 November 2026: CRITERIA §3.4 as written, since amendment 5's V7 is §3.5's alone.
# A pair of T2's or T4's local orders is resolved only where both errors exceed 10 e_round; an unresolved pair's
# order is reported, not judged. True would read V7 into §3.4 (a pair with exactly one error at rounding making
# the entry inconclusive by order); it is not the registered reading and is unused.
L_PAIRS_TAKE_V7 = False

LOOSER = ("J10", "J12")

READINGS = {
    "J01": ("T4's class R is CRITERIA §3.4's formula as written, |H_face − H_def| ≤ e_round, with no accuracy; "
            "every other class-R entry adds the reference's accuracy (§3.2); class B adds none (§3.3, §3.4).",
            "Adding the accuracy to T4's R (§3.2's general rule) is looser by ≤ 10⁻³⁸ of s_F."),
    "J03": ("A table whose sha256 is missing from or departs from its folder's SHA256SUMS refuses every run in "
            "it, its readouts judged and a fail standing (CRITERIA §4: the departing echo is the one place a fail "
            "goes unseen). A file that cannot be read as one table (unreadable, a duplicate key, C16) or whose "
            "sha256 is a format sample's (TABLE §4) refuses every run with nothing of it judged: its numbers are "
            "not readouts.", "Judging a sample's meaningless numbers would form fails from no run. J23 is the same "
            "question for an arm 7 pair."),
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
    "J10": ("Ruled by the lead on 28 November 2026: CRITERIA §3.4 as written (switch L_PAIRS_TAKE_V7, off). A pair "
            "of T2's or T4's local orders is resolved where both errors exceed 10 e_round, and a resolved q_j "
            "outside [2.5, 3.5] makes the entry inconclusive by order; an unresolved pair's order is reported, not "
            "judged, and an entry with no resolved pair is reported.",
            "Amendment 5's V7 is §3.5's alone: its replacement table names §3.5, and no amendment from 2 to 6 "
            "reaches §3.4's pairs. Reading V7 into them (the switch on) was the stricter reading, and would have "
            "left an honest run inconclusive where the finest pair sits near 10 e_round (eq-hi, r4-hi; amendment 2 "
            "item 5)."),
    "J11": ("SPEC §4's structural zeros are judged on the run's own series wherever they apply: every heat at t = 0 "
            "(each H_<i> in arms 3, 4 and 6 included, which READOUTS otherwise records), J0's collector and router "
            "heats at every output. A formed sum (H_tot) is judged through its parts.",
            "Judging only the entries the references publish would leave arm 3's and J0's router heats unjudged: "
            "easier."),
    "J12": ("LOOSER. CRITERIA §1's event term (8 u s, once) is added to every e_round whose path crosses an event: "
            "rows after the exchange (the sum, as amendment 2 item 1 says, the exact heat identity, the first step "
            "after it), class S's e_round when the last compared time is after it, and the exchange's sample and "
            "heat by class S; not to before, nor to the R entries §1 states outright (8 u N_x, 32 u s_F).",
            "Leaving it out where only the sum is named would be stricter by under 1 % of e_round. The lead may rule "
            "it out of the identities, the first step and class S."),
    "J13": ("In class S, τ's accuracy is the reference's at the last compared time, where §3.5 and C5 take its "
            "e_round.", "The largest over the compared times is looser by ≤ 10⁻³⁸ of the scale."),
    "J14": ("The exchange's heat by class S: m_f + 24 (C2) at S = te/h₃ and s_F with its own supply (amendment 2 "
            "item 2); before and sample: m_f, N_x without their own supply (C3).", "As C2 and C3 read."),
    "J15": ("Class U compares |H| with its bound (H_tot and each H_<i> of H5); being never negative is class N's.",
            "H ≤ bound alone would pass a negative H here: easier."),
    "J16": ("A plant that reads an honest run refused by any route (provenance and a departing echo included), "
            "stopped or missing is unscorable (CRITERIA §6.3), for record and mapping plants as for P8; P8 with a "
            "departing echo or a provenance fault is 'refused for another reason'.",
            "Scoring a plant from a run refused for provenance would read a run not shown to be the registered one."),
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
    "J47": ("P3's negative control is formed at each P3 place whose world's nodes have one volume (LAWS §11: at "
            "equal volumes its amounts are the honest ones): there n_T_B and n_T_K must pass R at every entry, or "
            "P3 is unscorable, and V_K must fail; at the other places all three must fail.",
            "CRITERIA §6.1 names F1 and F3; the rule says where the control stands in an invented world too."),
    "J48": ("The lead's dated phase-2 note (V4) is read as {\"entries\": [\"<run>|<readout>|<class>\"]}; each entry "
            "it names is recorded and not judged, and arm 6 is then at best inconclusive.",
            "A layout gap: V4 names the note, not its form."),
    "J49": ("A recorded run's, P8's and every stop's M1 is formed only on a run whose echo is the registered one.",
            "A departing echo is not the registered run (CRITERIA §4)."),
}


def ids():
    return sorted(READINGS)


def table():
    return [{"id": key, "reading": text, "why": why} for key, (text, why) in sorted(READINGS.items())]
