"""The judge's readings, as the lead's reading note of 28 November 2026 and amendment 7 rule them.

The readings were first written where the spec (at ``liquid-routing-amendment-6-2026-11-25``) left a choice open.
The lead's reading note (``spec/READINGS-2026-11-28.md``) sorts every one of J01 to J49: what the text already says
(its pile A), the strict choice where the text is silent (pile B), and what amendment 7
(``spec/AMENDMENT-7-2026-11-28.md``) adds or rules against a sentence (pile C). Where the note or amendment 7 rules
a reading differently from its first form, they govern, and the text here is theirs. Each reading is cited by its
ID at the line where it bites, with the amendment item where one governs.

Every reading takes the stricter side but those the lead or amendment 7 ruled the looser way (``LOOSER``): J10,
CRITERIA §3.4 as written; J12, §1's event term for each event a quantity's path crosses; and J39 and J40, a retry's
step as no plant place (amendment 7, item 10). The second string of each says why, and what the other reading would
do. The numbers J02, J08, J33, J35 to J37, J41 to J43 and J46 were never used (the reading note, §7).
"""

# J10, ruled by the lead on 28 November 2026 (the reading note, §1): CRITERIA §3.4 as written, since amendment 5's V7
# is §3.5's alone. A pair of T2's or T4's local orders is resolved only where both errors exceed 10 e_round; an
# unresolved pair's order is reported, not judged. True would read V7 into §3.4 (a pair with exactly one error at
# rounding making the entry inconclusive by order); it is not the registered reading and is unused.
L_PAIRS_TAKE_V7 = False

LOOSER = ("J10", "J12", "J39", "J40")

READINGS = {
    "J01": ("Amendment 7, item 1, with the note's J01a: T4's class R is CRITERIA §3.4's formula, |H_face − H_def| ≤ "
            "e_round, with no accuracy; every other class-R entry adds the reference's accuracy (§3.2); class B adds "
            "none (§3.3, §3.4).",
            "Item 1 rules it so: §3.4's formula governs T4's class R. Adding the accuracy (§3.2's general rule) would "
            "be looser by at most 10⁻³⁸ of s_F."),
    "J03": ("The note's J03a and J03b, and amendment 7's items 2 and 3. A table whose sha256 is missing from or "
            "departs from its folder's SHA256SUMS refuses every run in it, its readouts judged and a fail standing. A "
            "file that does not parse refuses every run in it, and nothing of it can be formed. A table with a "
            "duplicate key is refused as one whose hash departs: every run in it is refused, and every entry that can "
            "be formed is judged, from each occurrence of a repeated key, and from every combination where two "
            "repeated keys reach one entry, a fail in any standing (item 2). A table whose sha256 is a line of either "
            "of the lead's notes of the format sample refuses every run in it, and nothing of it is judged (items 3 "
            "and 9).",
            "Not taken (item 2): the first reading, that nothing of a table with a duplicate key is judged. It would "
            "add a second place where a fail goes unseen, which CRITERIA §4 does not hold. A sample's numbers are no "
            "run's, so nothing of such a table is judged (item 3). J23 is item 8."),
    "J04": ("The note's pile B: a table's top level departing from TABLE §2 (kind, arm against the file name, units) "
            "is a provenance fault of every run in it: refused, its readouts judged, a fail stands. The format "
            "sample's structure-only parse reads no number, so it does not check arm (the note's G22).",
            "Looser: a departing echo (a fail unseen), or a flag (a pass possible)."),
    "J05": ("Amendment 7, item 4: a run's name found more than once over a phase's tables (two files' runs, runs and "
            "another's missing, or one file's runs and missing) refuses the run with a provenance fault, and every "
            "entry under that name is judged as that run, a fail in any standing.",
            "Not taken (item 4): the first reading, that the entry in the first file in name order is judged. It "
            "chooses by a file's position, which TABLE §2 rules out, and leaves the other entry's fail unseen."),
    "J06": ("Amendment 7, item 5, with the note's J06b. TABLE's opening does not reach inside inputs: at every level "
            "the echo holds exactly the keys of its world's block, without outputs_s and compare_s, with step_s, and "
            "a key the block lacks, or one it holds that the echo lacks, is a departing echo. Lists compare in order, "
            "but links and faces, which R1 makes sets. Arm 7's {} (item 8's) and the no-router runs' echo stand. A "
            "run refused at parse echoes its world's block as registered, with its step_s and end_s a number, never "
            "the engine's raw definition.",
            "Looser: TABLE's 'extra keys are allowed and ignored' read into the echo, which would let a key that "
            "carries physics pass unseen; lists as sets."),
    "J07": ("The note's pile B: step_s equals the registered run's step bit for bit, the registered double (R7's "
            "'equal'), not to 10⁻¹² relative, which stays the rule for the echo's inputs.step_s.",
            "The first reason given, that every registered step is a short binary literal, does not hold for the "
            "expected stops' 0.4 s and 0.8 s (the note's correction); exact equality holds there too where the "
            "exporter writes the registered double (SPEC §0). The relative reading is looser."),
    "J09": ("The note's pile B: arm 2's R identities (the sums, the exact H_face identity) are judged at every "
            "registered output, every step there; class S at compare_s alone.",
            "Looser: the identities at compare_s alone."),
    "J10": ("LOOSER, ruled by the lead on 28 November 2026 (the note, §1): CRITERIA §3.4 as written (switch "
            "L_PAIRS_TAKE_V7, off). A pair of T2's or T4's local orders is resolved where both errors exceed 10 "
            "e_round, and a resolved q_j outside [2.5, 3.5] makes the entry inconclusive by order; a pair with "
            "either error at most 10 e_round is unresolved, its order reported, not judged, and an entry with no "
            "resolved pair is reported.",
            "V7 names §3.5 alone, is written in §3.5's terms (d₁, d₂, τ), and its gap does not arise in §3.4, where "
            "class B and R judge every step. Reading V7 into §3.4 (the switch on) would make an honest entry "
            "inconclusive where its finest pair has one error at rounding (eq-hi, r4-hi; amendment 2 item 5)."),
    "J11": ("The note's pile A: SPEC §4's structural zeros are judged on the run's own series wherever they apply: "
            "every heat at t = 0, each H_<i> included, and J0's collector and router heats at every output; a formed "
            "H_tot through its parts. READOUTS §1's 'never judged' for H_<i> outside arm 5 means not against a "
            "reference: class N judges them (READOUTS §3, V9).",
            "Looser: only the entries the references publish, which would leave arm 3's and J0's router heats "
            "unjudged."),
    "J12": ("LOOSER, kept with its scope as the lead ruled it (the note, §1): every event in TABLE's sense, an "
            "exchange or one of arm 4's deliveries, adds 8 u s once to the e_round of every quantity whose path "
            "crosses it, for each event: arm 2's rows after an exchange (the sum, the exact heat identity, the first "
            "step after it), class S's e_round where the last compared time is after it, the exchange's sample and "
            "heat by class S; arm 4's amounts, volumes, supplied, heats and sums after a delivery, and a portion's "
            "own amount, volume and loss (its own delivery and each earlier one). Not before, which is class E, nor "
            "the exchange's R entries, whose bounds §1 states in full (8 u N_x, 32 u s_F), nor M2, whose e_round C4 "
            "states and J12 does not name.",
            "CRITERIA §1's plain words, 'An event adds 8 u s, once', for each event. It is looser than reading the "
            "term into the sum alone by the term itself, and looser than once for a run by 8 u s for each delivery "
            "after the first (at most 16 u s in a registered world, G3 and G4). It changes no count."),
    "J13": ("Amendment 7, item 6: in class S, τ takes the smallest of the reference's accuracies over the compared "
            "times.",
            "Not taken (item 6): the first reading, the accuracy at the last compared time, which is larger where an "
            "earlier time's is smaller, by at most R8's bound (10⁻³⁸ of the scale for a closed form, 10⁻¹² for an "
            "integral, arms 5's and 6's heats). Disclosed: the reference's error at the time of the largest "
            "difference may exceed the accuracy taken, by at most the same bound."),
    "J14": ("The note's pile A: the exchange's heat by class S takes m_f + 24 (C2) at S = te/h₃ and s_F with its own "
            "supply (amendment 2 item 2); before and sample take m_f and N_x without their own supply (C3).",
            "As C2, C3 and amendment 2 item 2 read."),
    "J15": ("The note's pile B: class U compares |H| with its bound, for H_tot and each H_<i> of H5; that a heat is "
            "never negative is class N's.",
            "Looser: H ≤ bound, which passes any negative H."),
    "J16": ("The note's pile A, with the lead's correction of 28 November: a plant that reads an honest run refused "
            "by any route (a provenance fault or a departing echo included), stopped or missing is unscorable. A P8 "
            "run whose echo departs is unscorable, since nothing of it is judged. A P8 run with a provenance fault "
            "is scored as it ran, a fail standing: one that completes is not caught, whatever provenance fault it "
            "carries, and so is one whose M1 or M2 fails; one stopped as named with M1 and M2 holding is unscorable, "
            "'refused for another reason' (CRITERIA §6.3).",
            "The first reading made a P8 run with a provenance fault 'refused for another reason' whatever it did; "
            "under it a completed P8 run turned FR-57's fail into an inconclusive."),
    "J17": ("The note's pile B: P18 is formed from every stop's message in arms 1 and 2's tables (the expected "
            "stops, the recorded and judged runs' stops, P8 event's); each must fail M1 with its digits removed. "
            "With no stop it is unscorable.",
            "Looser: one stop chosen."),
    "J18": ("The note's pile A: a row matches a registered output within 10⁻¹² s absolute (C7 and R5: 'within "
            "10⁻¹² of it').",
            "The folder writes 'relative' where it means it (CRITERIA §4)."),
    "J19": ("Amendment 7, item 7: h divides t where t/h is an integer in exact arithmetic on the registered values, "
            "inputs.json's literals read as decimals, a retry's step as amendment 4 item 2 gives it (the exact half "
            "of the finest step), and in the rehearsal inputs_invented.json's literals; S is that integer. No "
            "tolerance enters, and S is never read from a table. A time off the step grid leaves its entry not "
            "formed.",
            "Not taken (item 7): the first reading, the integer that t/h lies within 10⁻⁹ relative of, a number the "
            "folder does not hold. On the registered runs the two agree on every pair."),
    "J20": ("The note's pile B: Λ leaves out a declared zero concentration, which has no logarithm (none is "
            "registered).",
            "Looser: taking it in, which makes s_F infinite."),
    "J21": ("The note's pile A: arm 6's F(supplied) (C10) is formed where each supplied species has one inlet at one "
            "concentration, as J1 has; elsewhere the energy identity is not formed.",
            "J1 forms it; the rehearsal only."),
    "J22": ("The note's pile B: a retry is owed only for an entry inconclusive by order none of whose runs is "
            "refused (a provenance fault included) or stopped (CRITERIA §2: 'A refused or stopped run takes none'). "
            "Such an entry is still formed from the runs' rows where they may be judged, and stays inconclusive; a "
            "departing echo's rows are not judged.",
            "Looser: owed, so that a finer triple forms around the refused run."),
    "J23": ("Amendment 7, item 8: a pair is bound where its wash side's definition is present and hashes, in L1's "
            "canonical form, to the strings note's hash; a bound pair's digests are compared whatever else departs. "
            "An omitted definition on either side, shared parts hashing apart, a pointer empty or unresolved, "
            "operators departing from the note or not differing by the wash and the router, t, solver, heat, "
            "heat_id, world, variant, step_s or steps differing between the sides, an inputs other than {}, and two "
            "pairs whose wash sides hash alike each refuse the pair, every digest that can be compared still "
            "compared, a fail standing. A wash definition present and hashing to another value is arm 7's departing "
            "echo: refused, nothing of it judged.",
            "Not taken (item 8): the first reading, and the amendment's first form, that each of these is a "
            "departing echo with nothing judged: a pointer fault or an omitted definition would leave a bound "
            "pair's digest fail unseen."),
    "J24": ("The note's pile B: a pair's map departing from L1 or V5 (a required meaning not given, mapped:<meaning> "
            "absent from a side, an array one side alone saves and the map does not name, the wash_only marks, L1's "
            "pointers), or a record that names an array its side does not save, refuses the pair, and every digest "
            "that can be compared still is, a fail standing, as amendment 7's item 8 has it for every bound pair. A "
            "refused map refuses every pair it binds (item 2), and an array of a ledger's error marked true beside "
            "the magnitude refuses its pair (item 14).",
            "Looser: nothing judged, and the record trigger left out."),
    "J25": ("Amendment 7, item 9: two notes stand, FORMAT-SAMPLE-SHA256SUMS-<yyyy-mm-dd> for the sample the judge "
            "parses before its tag and FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<yyyy-mm-dd> for the one regenerated at "
            "the registration tag, each in SHA256SUMS form: the sha256 in 64 lowercase hex digits, two spaces, and the "
            "file's path relative to the sample's root, with / between parts and any depth. Every file of the sample "
            "is listed. The judge recomputes each line of the first note before its tag, and refuses in judgement a "
            "table whose sha256 is a line of either note.",
            "Item 9 settles the names, any depth, where the first reading had '<folder>/<file>' or '<file>'."),
    "J26": ("The note's pile B: the first pass always writes retry_owed.json, its runs empty when none is owed, so "
            "the lead records its sha256 either way.", "Not a verdict."),
    "J27": ("The note's pile A, the lead's ruling: plants_reported is read in its published form alone, a list with "
            "an entry for each engine plant, named by its run (plant, run, world, step_s, times_s, and H_missing a "
            "list of decimal strings beside times_s), confirmed at step 7 by structure (keys, nesting and types), and "
            "C0 refuses a file whose entries depart from it. The reader reads P8 flow's H_missing at the stop row's "
            "time (C12); P8 event's H_missing is formed from the run's own row (CRITERIA §3.7). The lead's ruling of "
            "28 November on P8 event's stop row: its entry's 16.0 is the last accepted row, the state the failing "
            "step started from (the references' README: 'the exchange's heat for P8 event'), so the failed row is "
            "matched as 16.0 + h. TABLE L53 makes refusal.time_s 'the time of the row that failed' and L75 a stop a "
            "check that 'failed a completed row'; a row at an event's time is the state before it, and the event acts "
            "at the start of the step that leaves it, so the row that failed is the first completed row after the "
            "exchange, 16.25 s at 0.25 s. The 16 s row comes before it and stays in series (R10 excludes only rows at "
            "or after the failed row), and M2 forms H_ev from it (CRITERIA L127); M2's S is the steps to the failed "
            "row (C4). A failed row other than te + h is flagged to the checker.",
            "The candidate forms (an object, or a name by plant) are read no more from the judge's tag."),
    "J28": ("The note's pile B, the lead's ruling: C0 compares the constants N_A and k_B with LAWS §0's by exact "
            "decimal value, not as doubles.",
            "Looser: not compared, or compared as doubles. A spelling carries nothing, since values are strings."),
    "J29": ("The note's pile A, the lead's ruling: arm 2's reference event block is read in its published form "
            "alone, one object a world with an exchange: before, sample, supplied and heat as decimal strings, "
            "accuracy an object with those four keys, confirmed at step 7 by structure.",
            "A list of blocks is read no more from the judge's tag."),
    "J30": ("The note's pile A: C0 refuses a plant row whose distance over expected_tolerance is below 10, whatever "
            "its margin says.", "CRITERIA §6.2: the margin is that ratio, at least 10."),
    "J31": ("Amendment 7, item 10: in each registered file C0 requires a plants row at each place CRITERIA §6.1 "
            "names, by plant, world, step and heat (a row names its heat where two heats share a world, P16's), and "
            "not one for each series; its margin at least 10, or a class-E row with a non-zero distance. P8 and P18 "
            "take none, the class-S plants P5 and P19 one a world, and the invented file is exempt. P17's place is "
            "by plant, world and step: its run is the exact one (amendment 6, item 4), and its row names no heat.",
            "Item 10's table names the places; the tagged references hold every row, which the lead's C0 dry run "
            "confirms."),
    "J32": ("The note's pile B, with the lead's ruling: a plant is caught when, at every place its rows name, every "
            "series it names fails its check at some entry, with the honest run's tolerance (§6.3); where §6.1 names "
            "a time (P1 and P10, 'at 8 s'), at that time alone, which is their rows' time_s.",
            "Looser: any one place standing for all. 'Every entry fails' cannot be meant (a t = 0 entry equals the "
            "honest one)."),
    "J34": ("The note's pile A: arm 4's H_K is judged through H_tot, which is H_K there, against the reference's "
            "H_tot (amendment 2 item 6).", "As amendment 2 reads."),
    "J38": ("The note's pile B, with the lead's ruling: P5 and P19 are scored with the final honest S entry's τ (the "
            "retry's where one was owed, C13); P19's planted order is resolved against that entry's 10 e_round (the "
            "retry's, the larger), and an unresolved planted order does not leave its window, so the plant is then "
            "not caught; V7's case of exactly one difference at rounding counts as not leaving the window either.",
            "V7's inconclusive serves honest entries. Looser: an unresolved or one-sided order counted as outside."),
    "J39": ("LOOSER, amendment 7, item 10: P7 is scored at its rows' step, the registered finest, whether or not a "
            "retry adds a finer one; §6.1's 'at the finest step' reads on CRITERIA §2's registered grid.",
            "A retry's step is no plant place (item 10): a retry place could leave a plant unscorable or unsized, so "
            "that the retry would have no use (V7). The strict alternative, a retry's step as a place with its own "
            "row and series, would reopen the tagged references."),
    "J40": ("LOOSER, amendment 7, item 10: P16's places are its rows' (the registered eq-mid default steps and exact "
            "j = 0), and P14's the registered exact steps; a retry run is no plant place. The retry still enters "
            "through τ: the honest τ is the retry's (C13).",
            "The first reason given is corrected (item 10): under J32 a place adds a condition to the catch, so "
            "leaving one out is the looser choice; it is left out for item 10's reasons, and no power is stated at a "
            "retry's step (D366)."),
    "J44": ("The note's pile B: a table's events that is not a list (null included) is an R5 departure in a "
            "completed run of arms 1 to 6: a provenance fault. R1's 'null equals []' is the echo's.",
            "Looser: null read as []."),
    "J45": ("The note's pile B: arm 7's E entries are owned by both runs of their pair: a fail fails both.",
            "The arm reads the same; each run's verdict depends on it."),
    "J47": ("The note's pile B: P3's negative control is formed at each P3 place whose world's nodes have one volume "
            "(LAWS §11: at equal volumes its amounts are the honest ones): there n_T_B and n_T_K must pass R at every "
            "entry, or P3 is unscorable, and V_K must fail; at the other places all three must fail.",
            "At the registered places this is CRITERIA §6.1 as written."),
    "J48": ("Amendment 7, item 11: the lead's phase-2 note is validation/liquid_routing/phase2_not_judged.json, "
            "{\"entries\": [{\"entry\": \"<run>|<readout>|<class>\", \"rests_on\": \"<run>|<readout>|<class>\"}]}. "
            "An arm 6 entry that cites its miss, the repeated rehearsal's recorded miss with the entry's own readout "
            "and class, is recorded and not judged, and arm 6 is then at best inconclusive. An entry with no such "
            "citation, one whose cited miss the rehearsal's record does not hold, or one whose readout or class is "
            "not its miss's, is judged like any other; a name that is no arm 6 entry is recorded and changes "
            "nothing. The judge confirms a citation against the rehearsal's record it is given, and with none given "
            "it sets nothing aside.",
            "Not taken (item 11): the first form, a list of names, under which an entry named with no miss behind it "
            "would leave its fail unseen."),
    "J49": ("The note's pile A: a recorded run's, P8's and every stop's M1 is formed only on a run whose echo is the "
            "registered one.", "A departing echo is not the registered run (CRITERIA §4)."),
}


def ids():
    return sorted(READINGS)


def table():
    return [{"id": key, "reading": text, "why": why} for key, (text, why) in sorted(READINGS.items())]
