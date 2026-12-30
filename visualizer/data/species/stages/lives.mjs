// The frog's life as one changing form (address word `life=1`; schema/SPECIES_STAGES.md, "A drawn life"): its words, its stops and phases in the seconds it plays, and
// the papers they rest on. An illustration, and kept apart from the species' own stages and from what a saved run fills: nothing here is a run, and nothing here is
// read unless its strip's Play or the address asks for it. What is known carries its source; `drawn` says what is the picture's choice. `src/scene/life_stages.js` holds it to its contract.
//
// Papers: the text says what was taken from each. The two of the species' own file (zahn2022, sato2025) are named here by their keys.

export default {
  xenopus: {
    says: "Illustration: not a run. Its shapes and its pace are the picture's, after published descriptions.",
    ends: "The picture ends at the animal here: nothing smaller is drawn for this stage.",
    modelled: "Nothing of the frog between its egg and the adult is modelled. What is seen is an illustration, not a run.",
    lasts_s: 60,
    stops: [
      {"id": "egg", "at_s": 0, "short": "Egg", "label": "Fertilised egg", "index": "1", "known": ["One cell, about 1.2 mm across. Its dark half turns up within minutes of fertilisation and its pale, yolky half down."], "drawn": "How far it lies over before it turns is the picture's, and so are its shades.", "sources": ["zahn2022", "sato2025"]},
      {"id": "two-cell", "at_s": 4.4, "short": "Two cells", "label": "Two cells", "index": "2", "age": "about 90 minutes", "known": ["The first division comes about 90 minutes after fertilisation at 23 °C, and splits the egg into a right and a left half."], "sources": ["zahn2022"]},
      {"id": "four-cell", "at_s": 7.2, "short": "Four cells", "label": "Four cells", "index": "3", "known": ["The second division follows the first by 20 to 30 minutes at 23 °C, at a right angle to it. The embryo does not grow while it divides."], "sources": ["zahn2022"]},
      {"id": "hollow-ball", "at_s": 17.6, "short": "Hollow ball", "label": "Hollow ball of cells", "index": "8", "known": ["After twelve divisions the embryo is a ball of about 4,000 cells round a hollow, the cells above smaller than those below. It is still 1.2 mm across when the next steps begin."], "drawn": "The picture opens a quarter of the ball to show the hollow. How large the hollow is, and where each cell lies, are the picture's.", "sources": ["zahn2022", "nguyen2022", "shook2018"]},
      {"id": "tadpole", "at_s": 34, "short": "Tadpole", "label": "Free-swimming tadpole", "index": "35-36", "age": "about 2 days", "known": ["It breaks out of its membrane and swims. Its heart beats, its eyes are black, and muscle blocks stand in rows along its back and tail.", "At NF 37 to 38, about two days old, a tadpole is about 5 mm long from snout to tail tip; the picture takes that length."], "drawn": "Its skin clears at NF 40 to 46; here it is clear already, from the tail forward, so that the inside can be seen. The blocks and swellings on the embryo before it are drawn after descriptions: how many and how large is the picture's. The organs' places and shapes are the picture's, and Cells models none of them.", "sources": ["zahn2022", "li2007", "ferrario2021"]},
      {"id": "legs", "at_s": 47.6, "short": "Legs", "label": "Tadpole with four legs", "index": "61", "age": "from about 44 days", "known": ["Hind legs come first, as buds at NF 46. The front legs grow under the skin and break out at NF 58, about 44 days after fertilisation at 23 °C, elbows first.", "Tadpoles raised in test laboratories measured 16.7 mm from snout to vent at NF 54 and 24.5 mm at about NF 57, on average over 53 control groups. The picture takes those two lengths."], "drawn": "How long the tail and the legs are at each moment is the picture's.", "sources": ["zahn2022", "epaama"]},
      {"id": "froglet", "at_s": 54, "short": "Froglet", "label": "Froglet", "index": "66", "age": "about 58 days", "known": ["The tail has gone into the body.", "Two weeks later a froglet is about 1.5 cm long."], "drawn": "Its length here, 1.8 cm from snout to vent, lies between that and the tadpole's before it. It is the picture's choice.", "sources": ["zahn2022", "colombo2015", "devidts2019"]},
      {"id": "adult", "at_s": 60, "short": "Frog", "label": "Adult frog", "known": ["The adult, 12.1 cm from snout to vent, as the page's frog has it."]},
    ],
    phases: [
      {"to_s": 2.4, "now": "Fertilised egg", "of": "one cell, 1.2 mm across"},
      {"to_s": 4.6, "now": "The first division", "of": "about 90 minutes after fertilisation"},
      {"to_s": 7.6, "now": "The second division", "of": "20 to 30 minutes later"},
      {"to_s": 15.2, "now": "Dividing, without growing", "of": "twelve divisions in all"},
      {"to_s": 20, "now": "A hollow ball", "of": "about 4,000 cells"},
      {"to_s": 23, "now": "Dark skin closes over the yolk", "of": ""},
      {"to_s": 25.8, "now": "Two folds rise and meet along the back", "of": "they become brain and spinal cord"},
      {"to_s": 31, "now": "The body draws out and a tail grows", "of": ""},
      {"to_s": 35.5, "now": "A free-swimming tadpole", "of": "about 2 days old, about 5 mm long"},
      {"to_s": 38.5, "now": "It feeds, and begins to grow", "of": ""},
      {"to_s": 44.6, "now": "Hind legs grow", "of": ""},
      {"to_s": 48.4, "now": "Front legs break out", "of": "about 44 days old"},
      {"to_s": 53.4, "now": "The tail goes in", "of": ""},
      {"to_s": 55, "now": "A froglet", "of": "about 58 days old"},
      {"to_s": 59.9, "now": "The froglet grows", "of": ""},
      {"to_s": 60, "now": "Adult frog", "of": "12.1 cm from snout to vent"},
    ],
    sources: {
      nguyen2022: {"text": "Nguyen T, Costa EJ, Deibert T, Reyes J, Keber FC, Tomschik M, Stadlmeier M, Gupta M, Kumar CK, Cruz ER, Amodeo A, Gatlin JC, Wühr M (2022) Differential nuclear import sets the timing of protein access to the embryonic genome. Nature Communications 13:5887. Its text gives the frog's embryo about 4,000 cells after twelve divisions.", "doi": "10.1038/s41467-022-33429-z", "licence": "CC BY 4.0", "class": "permissive", "accessed": "2026-12-29"},
      shook2018: {"text": "Shook DR, Kasprowicz EM, Davidson LA, Keller R (2018) Large, long range tensile forces drive convergence during Xenopus blastopore closure and body axis elongation. eLife 7:e26944. Its text gives the gastrula a diameter of 1.2 mm.", "doi": "10.7554/eLife.26944", "licence": "CC BY 4.0", "class": "permissive", "accessed": "2026-12-29"},
      li2007: {"text": "Li WC, Cooke T, Sautois B, Soffe SR, Borisyuk R, Roberts A (2007) Axon and dendrite geography predict the specificity of synaptic connections in a functioning spinal cord network. Neural Development 2:17. Its text gives the tadpole at NF 37/38 a length of about 5 mm, two days old.", "doi": "10.1186/1749-8104-2-17", "licence": "CC BY 2.0", "class": "permissive", "accessed": "2026-12-29"},
      ferrario2021: {"text": "Ferrario A, Palyanov A, Koutsikou S, Li W, Soffe S, Roberts A, Borisyuk R (2021) From decision to action: Detailed modelling of frog tadpoles reveals neuronal mechanisms of decision-making and reproduces unpredictable swimming movements in response to sensory signals. PLoS Computational Biology 17(12):e1009654. Its text gives the same length and the tadpole's parts.", "doi": "10.1371/journal.pcbi.1009654", "licence": "CC BY 4.0", "class": "permissive", "accessed": "2026-12-29"},
      epaama: {"text": "U.S. Environmental Protection Agency, control groups of the amphibian metamorphosis assay (data set). Averages only, worked out for this page over 53 control groups: 16.7 mm from snout to vent at NF 54, and 24.5 mm three weeks after NF 51 (NF 56 to 64, most often 57).", "doi": "10.23719/1531896", "licence": "United States public domain, by the agency's licence for its data; the set compiles companies' studies and has no statement of its own, so only averages are taken", "class": "permissive", "accessed": "2026-12-29"},
      colombo2015: {"text": "Colombo BM, Scalvenzi T, Benlamara S, Pollet N (2015) Microbiota and mucosal immunity in amphibians. Frontiers in Immunology 6:111. A review: it gives the end of metamorphosis, NF 66, at about 58 days.", "doi": "10.3389/fimmu.2015.00111", "licence": "CC BY 4.0", "class": "permissive", "accessed": "2026-12-29"},
      devidts2019: {"text": "De Vidts S, Méndez-Olivos E, Palacios M, Larraín J, Mery D (2019) Characterization of spinal cord damage based on automatic video analysis of froglet swimming. Biology Open 8(12):bio042960. Its froglets, two weeks after NF 66, are about 1.5 cm long and 1 cm wide.", "doi": "10.1242/bio.042960", "licence": "CC BY 4.0", "class": "permissive", "accessed": "2026-12-29"},
    },
  },
};
