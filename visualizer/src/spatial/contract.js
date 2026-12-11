// The names, limits and small shared rules of the spatial replay contract, v2: the reader's copy.
//
// The contract is schema/SPATIAL_REPLAY.md, revision 2.0 of docs/spatial_replay_v2/SPECIFICATION.md (the formats @3, the
// schema version 3.0.0, and a package of revision 1.6 or 1.7, @2, refused by its format, in words): comparisons; a field
// given by a rule, whose forms are a table here, rule_forms, and whose evaluation is src/spatial/fields.js, and on a grid;
// storage: each chunk's least and most, range_keys, the layout of bricks, array_bricks@1, brickCounts and brickExtent, and
// how deep a document may nest, nestsPast; populations: populations@1, an epoch's table, population_columns, and a
// member's derived id, memberId, memberParts and memberNumber; a large sheet's names and a summary's; and a document of
// hints on how a package is first shown, `presentation`, whose rules are src/spatial/presentation.js: the
// engine's lead agreed its names, and a name changes in the engine's table first
// (src/cells/records/spatial_replay_contract.py, which tools/lib/replay_contract.py gives the tools). Every name the
// reader uses is written here once, so that a renamed format, capability or field is changed in one place, and
// tests/spatial_replay.test.mjs holds this copy equal to the engine's table.

/** Every name and number shared with the tools (replay_contract.names()). */
export const NAMES = Object.freeze({
  "formats": {
    "package": "cells.experiment_package@3",
    "view": "cells.run_view@3",
    "source_arrays": "cells.source_arrays@3",
    "replay": "cells.visualizer.replay@3"
  },
  "first_path_formats": [
    "cells.experiment_package@1",
    "cells.run_view@1",
    "cells.visualizer.replay@1"
  ],
  "earlier_formats": [
    "cells.experiment_package@2",
    "cells.run_view@2",
    "cells.source_arrays@2",
    "cells.visualizer.replay@2"
  ],
  "schema_version": "3.0.0",
  "manifest_file": "experiment_package.json",
  "report_file": "packaging_report.json",
  "levels": [
    "source",
    "play"
  ],
  "visibilities": [
    "public",
    "private"
  ],
  "completions": [
    "complete",
    "partial",
    "failed"
  ],
  "origins": [
    "simulated",
    "reconstructed",
    "prescribed",
    "empirical",
    "observed",
    "illustrative"
  ],
  "instance_kinds": [
    "individual",
    "aggregate",
    "context"
  ],
  "capabilities": {
    "raw_binary@1": "Arrays as little-endian binary resources with an index, each resource read whole and checked",
    "entity_quantity@1": "Scalar, categorical, or vector quantities on entities, on a stream",
    "events@1": "Exact events, and events located only within an interval",
    "phase_attachment@1": "An unwrapped phase track and a frame turned by it about a mounted axis",
    "rigid_pose@1": "Position and full orientation of a frame over time",
    "position@1": "Position of an entity over time, with no orientation",
    "direction@1": "A unit direction over time, drawn as a heading with no roll",
    "curve_geometry@1": "A centerline of fixed point count within a topology epoch",
    "material_frames@1": "An orientation at each point of a curve",
    "curve_quantity@1": "Quantities at the points of a curve",
    "sheet_geometry@1": "A surface of polygons with topology epochs, its vertices static or sampled",
    "surface_quantity@1": "Quantities on the faces or the vertices of a surface",
    "lifetimes@1": "Entities that are born or retired within the run",
    "shape_forms@1": "Six more forms of a shape (an ellipsoid, a cylinder, a ring, a cone, a box and a helix), and a shape drawn so that what lies inside it can be seen",
    "quantity_members@1": "Quantities of numbers over a named axis of members, each member with an id and a label, given or missing together",
    "junctions@1": "Junctions: entities that join two others, each end named by a relationship of its own kind, with how a quantity of them is signed, and a straight seam where the two ends share no edge",
    "field_rule@1": "A quantity in space, a field, given in an epoch by a rule of the contract's table (a uniform value, a gradient or a step), everywhere or in a box",
    "array_bricks@1": "Arrays cut into bricks along the axes of a grid, each chunk one brick of a run of rows, a brick at the grid's high edge holding only the cells there are",
    "field_grid@1": "A quantity in space, a field, given in an epoch on a regular grid of cells or of nodes, its samples on a track of kind field, with a static mask of where the medium is and coarser levels the packager makes",
    "field_exchange@1": "An exchange between bodies and a field given on a grid: for each body and each row, the cells it met since the row saved before and the amount that moved with each, signed",
    "populations@1": "Many like bodies as a population: a domain whose epochs each give a table of members in typed arrays, each member an entity whose id is the population's and its number, and tracks and shapes that name the population in place of its members",
    "body_model@1": "A view's body models: an entity that may be drawn with a viewer's model of a kind of body the registry names, its frames and tracks bound to the kind's ports, an illustration"
  },
  "reserved_capabilities": [],
  "dtypes": {
    "float64": 8,
    "float32": 4,
    "uint8": 1,
    "uint32": 4,
    "int32": 4
  },
  "track_kinds": [
    "phase",
    "rigid_pose",
    "position",
    "direction",
    "quantity",
    "curve",
    "material_frames",
    "surface",
    "field",
    "exchange"
  ],
  "interpolations": [
    "sample_only",
    "hold",
    "linear",
    "slerp",
    "phase_linear"
  ],
  "track_capability": {
    "phase": "phase_attachment@1",
    "rigid_pose": "rigid_pose@1",
    "position": "position@1",
    "direction": "direction@1",
    "quantity": "entity_quantity@1",
    "curve": "curve_geometry@1",
    "material_frames": "material_frames@1",
    "surface": "sheet_geometry@1",
    "field": "field_grid@1",
    "exchange": "field_exchange@1"
  },
  "quantity_roles": [
    "state",
    "rate",
    "cumulative",
    "categorical",
    "diagnostic"
  ],
  "quantity_associations": {
    "entity": "entity_quantity@1",
    "material_point": "curve_quantity@1",
    "face": "surface_quantity@1",
    "vertex": "surface_quantity@1"
  },
  "domain_kinds": [
    "material_curve",
    "surface",
    "population"
  ],
  "domain_capability": {
    "surface": "sheet_geometry@1",
    "population": "populations@1"
  },
  "material_coordinates": [
    "reference_arc_length",
    "normalized",
    "index"
  ],
  "event_timings": [
    "exact",
    "interval"
  ],
  "length_units": [
    "m",
    "mm",
    "um",
    "nm"
  ],
  "quaternion_order": "xyzw",
  "component_axes": {
    "xyz": [
      "x",
      "y",
      "z"
    ],
    "xyzw": [
      "x",
      "y",
      "z",
      "w"
    ]
  },
  "lifetime_capability": "lifetimes@1",
  "unit_norm_bound": {
    "float64": 1e-09,
    "json": 1e-09,
    "float32": 1e-05
  },
  "detail": {
    "physical_approximation": {
      "words": ["label", "model", "equations", "validity", "evidence"],
      "lists": ["resolved", "eliminated", "assumptions"],
      "flags": []
    },
    "recording_reduction": {
      "words": ["sampling", "selection", "precision", "filtering", "interpolation", "checked_error"],
      "lists": [],
      "flags": []
    },
    "rendering_representation": {
      "words": ["primitive", "tessellation", "aggregation", "magnification"],
      "lists": [],
      "flags": ["context_only"]
    }
  },
  "detail_stages": [
    "source",
    "packaging"
  ],
  "detail_applies": [
    "tracks",
    "entities",
    "representations"
  ],
  "detail_physical_origins": [
    "simulated",
    "reconstructed"
  ],
  "limits": {
    "manifest": 1048576,
    "json": 8388608,
    "resource": 1073741824,
    "whole": 9007199254740991,
    "depth": 64,
    "axes": 8,
    "places": 16,
    "id": 256
  },
  "patterns": {
    "id": "^(?=.{1,256}$)[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$",
    "namespaced": "^(?=.{1,256}$)[a-z][a-z0-9_]*\\.[a-z][a-z0-9_]*$",
    "capability": "^[a-z][a-z0-9_]*@[1-9][0-9]*$",
    "path": "^(?!\\.\\.?(/|$))(?!.*/\\.\\.?(/|$))[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$",
    "sha256": "^[0-9a-f]{64}$",
    "words": "[^ \\t\\n\\r]",
    "version": "^3\\.[0-9]+\\.[0-9]+$",
    "created": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$",
    "category": "^(0|[1-9][0-9]*)$",
    "machine": "(?<![A-Za-z0-9_.-])/(?:home|mnt|Users|tmp|var|root|opt|srv)/|(?<![A-Za-z0-9])[A-Za-z]:[\\\\/]"
  },
  "source_kinds": [
    "raw",
    "npz_member"
  ],
  "byte_order": "little",
  "array_order": "C",
  "events_capability": "events@1",
  "arrays_capability": "raw_binary@1",
  "example_says": "Invented numbers · no run of Cells' engine",
  "engine_namespace": "cells",
  "cells_entity_types": [
    "cells.rotor"
  ],
  "cells_event_kinds": [
    "cells.control_set"
  ],
  "shape_capability": {
    "ellipsoid": "shape_forms@1",
    "cylinder": "shape_forms@1",
    "ring": "shape_forms@1",
    "cone": "shape_forms@1",
    "box": "shape_forms@1",
    "helix": "shape_forms@1",
    "segment": "junctions@1"
  },
  "see_through_capability": "shape_forms@1",
  "quantity_field_capability": {
    "members": "quantity_members@1",
    "directed": "junctions@1"
  },
  "junction_kinds": [
    "junction_from",
    "junction_to"
  ],
  "directions": [
    "from_to",
    "to_minus_from",
    "from_minus_to"
  ],
  "relationship_capability": {
    "junction_from": "junctions@1",
    "junction_to": "junctions@1"
  },
  "comparison_kinds": {
    "control": {
      "fields": [
        "control",
        "changes"
      ],
      "says": "One case is the control of the others, and each other case has at least one change: what was done to it and not to its control"
    },
    "sweep": {
      "fields": [
        "parameter_ids"
      ],
      "says": "Each case is a point: its runs and refused picks give a number for each of one or two parameters, and no two cases give the same point"
    },
    "models": {
      "fields": [
        "same"
      ],
      "says": "The cases are models of one thing, and `same` says what they were given alike"
    }
  },
  "no_unit": "1",
  "pair_kinds": [
    "tracks",
    "entities"
  ],
  "sweep_parameters": [
    1,
    2
  ],
  "field_rule_capability": "field_rule@1",
  "range_keys": [
    "value_min",
    "value_max"
  ],
  "bricks_capability": "array_bricks@1",
  "field_ways": [
    "rule",
    "grid"
  ],
  "rule_forms": {
    "uniform": {
      "fields": {
        "value": "number"
      },
      "says": "value"
    },
    "gradient": {
      "fields": {
        "value": "number",
        "at": "triple",
        "gradient": "triple"
      },
      "says": "(((value + gx*(px-ax)) + gy*(py-ay)) + gz*(pz-az))"
    },
    "step": {
      "fields": {
        "below": "number",
        "above": "number",
        "at": "triple",
        "normal": "unit"
      },
      "says": "above where ((nx*(px-ax) + ny*(py-ay)) + nz*(pz-az)) >= 0.0; else below"
    }
  },
  "region_kinds": {
    "everywhere": [],
    "box": [
      "low",
      "high"
    ]
  },
  "field_grid_capability": "field_grid@1",
  "field_vector_capability": "field_vector@1",
  "field_exchange_capability": "field_exchange@1",
  "exchange_amount_keys": ["meaning", "unit", "positive"],
  "exchange_positive": ["from_field", "to_field"],
  "slot_axis": "slot",
  "grid_keys": ["shape", "low", "spacing", "values_at", "between", "basis", "arrays"],
  "grid_values_at": ["cell", "node"],
  "grid_between": ["sample_only", "linear"],
  "grid_axes": ["z", "y", "x"],
  "grid_statics": ["present"],
  "bricked_roles": ["value", "validity", "level value", "level validity", "present"],
  "level_factor": 2,
  "grid_limits": { "values": 4294967296, "brick": 4194304, "fields": 4294967296, "held": 268435456 },
  "populations_capability": "populations@1",
  "member_mark": ":",
  "member_number_pattern": "^(0|[1-9][0-9]*)$",
  "member_number_limit": 4294967295,
  "population_limit": 524288,
  "population_columns": {
    "numbers": "uint32",
    "birth_s": "float64",
    "born": "uint8",
    "death_s": "float64",
    "retired": "uint8",
    "parent": "uint32",
    "has_parent": "uint8",
    "from": "uint32",
    "to": "uint32",
    "seam": "float64",
    "has_seam": "uint8"
  },
  "population_pairs": [
    ["birth_s", "born"],
    ["death_s", "retired"],
    ["parent", "has_parent"]
  ],
  "junction_fields": ["joins", "from_entity_id", "to_entity_id", "seam_origin"],
  "junction_ends": { "from": "from_entity_id", "to": "to_entity_id" },
  "junction_columns": ["from", "to", "seam", "has_seam"],
  "seam_pair": ["seam", "has_seam"],
  "seam_origin": "seam_origin",
  "seam_ends": 2,
  "population_column_axes": { "seam": ["entity", "end", "xyz"] },
  "face_population_keys": ["domain_id", "epoch_id"],
  "summary_keys": ["population_id", "statistic", "of_track_id", "q", "where"],
  "summary_statistics": {
    "count": { "of_track": false, "says": "the number of members" },
    "sum": { "of_track": true, "says": "the sum of a quantity over the members" },
    "mean": { "of_track": true, "says": "the mean of a quantity over the members" },
    "least": { "of_track": true, "says": "the least of a quantity over the members" },
    "most": { "of_track": true, "says": "the most of a quantity over the members" },
    "quantile": { "of_track": true, "says": "the q-quantile of a quantity over the members" },
    "distribution": { "of_track": true, "says": "how many members' values lie in each bin" }
  },
  "summary_where": { "box": ["frame_id", "low", "high"], "category": ["track_id", "value"] },
  "bin_keys": ["low", "high"],
  "population_tracks": ["position", "direction", "rigid_pose", "phase", "quantity", "exchange"],
  "population_shapes": ["marker", "sphere", "capsule", "heading_glyph", "ellipsoid", "cylinder", "ring", "cone", "box", "helix"],
  "detail_physical_only": [
    "label",
    "pieces",
    "parameters",
    "reads",
    "sets"
  ],
  "piece_keys": [
    "id",
    "role"
  ],
  "piece_roles": [
    "model",
    "kind",
    "law",
    "operator"
  ],
  "piece_pattern": "^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)*\\.[a-z][A-Za-z0-9_]*@(0|[1-9][0-9]*)$",
  "detail_parameter_keys": [
    "parameter_id",
    "value",
    "source"
  ],
  "reads_keys": [
    "tracks",
    "fields"
  ],
  "sets_keys": [
    "tracks",
    "event_kinds"
  ],
  "body_model_capability": "body_model@1",
  "body_model_keys": [
    "body_model_id",
    "entity_id",
    "kind",
    "taxon",
    "origin",
    "ports"
  ],
  "body_model_required": [
    "body_model_id",
    "entity_id",
    "kind",
    "origin",
    "ports"
  ],
  "body_origin": "illustrative",
  "body_ports": [
    "pose",
    "shape",
    "turning",
    "places"
  ],
  "body_port_keys": {
    "pose": [
      "frame_id"
    ],
    "shape": [
      "representation_id",
      "stands_for"
    ]
  },
  "turning_keys": [
    "entity_id",
    "frame_id",
    "role",
    "leaves",
    "foot",
    "state_track_id"
  ],
  "turning_required": [
    "entity_id",
    "frame_id",
    "role",
    "leaves",
    "foot"
  ],
  "place_keys": [
    "track_id",
    "place",
    "display"
  ],
  "leaves": [
    "+axis",
    "-axis"
  ],
  "feet": [
    "mount",
    "placed"
  ],
  "body_displays": {
    "tint": {
      "roles": [
        "state",
        "categorical"
      ],
      "signed": false
    },
    "beads": {
      "roles": [
        "rate"
      ],
      "signed": true
    },
    "level": {
      "roles": [
        "state"
      ],
      "signed": false
    }
  },
  "body_kinds": {
    "rod_bacterium": {
      "required": [
        "pose",
        "shape"
      ],
      "shapes": [
        "capsule"
      ],
      "surfaces": [
        "cell_membrane",
        "outer_surface"
      ],
      "roles": [
        "flagellum"
      ],
      "places": {
        "envelope": {
          "of": "body",
          "displays": [
            "tint"
          ]
        },
        "cytoplasm": {
          "of": "body",
          "displays": [
            "level"
          ]
        },
        "filament": {
          "of": "turning",
          "displays": [
            "tint"
          ]
        },
        "motor": {
          "of": "turning",
          "displays": [
            "beads"
          ]
        }
      }
    }
  },
  "presentation": {
    "format": "cells.presentation@3",
    "file": "presentation.json",
    "limit": 262144,
    "keys": ["format", "schema_version", "says", "opening", "charts", "camera_presets"],
    "opening_keys": ["run_ids", "comparison_id", "time_s", "side", "camera_preset_id", "centre_on", "colour_by", "fields", "exchange", "trails_of", "select"],
    "opening_runs": [1, 2],
    "sides": ["at", "before"],
    "colour_keys": { "track_id": ["track_id", "member_id"], "field_id": ["field_id"] },
    "drawn": ["slice", "level", "volume"],
    "field_entry_keys": ["field_id", "drawn"],
    "exchange_keys": ["track_id", "entity_id"],
    "chart_keys": ["chart_id", "label", "kind", "series"],
    "series_keys": ["track_id", "entity_id", "member_id", "worked"],
    "chart_kinds": ["line", "strip", "rows", "pair"],
    "worked": ["rate", "turns"],
    "pair_series": 2,
    "opened_charts": 8,
    "opened_series": 8,
    "preset_keys": ["preset_id", "label", "frame_id", "position", "target", "up"]
  }
});

export const FORMATS = NAMES.formats;
export const MANIFEST_FILE = NAMES.manifest_file;
export const CAPABILITIES = NAMES.capabilities;
export const LIMITS = NAMES.limits;
export const DTYPES = NAMES.dtypes;

/** The typed array of each dtype. */
export const TYPED = Object.freeze({ float64: Float64Array, float32: Float32Array, uint8: Uint8Array, uint32: Uint32Array, int32: Int32Array });

const PATH = new RegExp(NAMES.patterns.path);
const ID = new RegExp(NAMES.patterns.id);
const NAMESPACED = new RegExp(NAMES.patterns.namespaced);
const CAPABILITY = new RegExp(NAMES.patterns.capability);
const SHA256 = new RegExp(NAMES.patterns.sha256);

/** Whether a path of a package is relative, with forward slashes, no `..` part, no empty part and no drive letter. */
export const safePath = (text) => typeof text === "string" && PATH.test(text);
export const isId = (value) => typeof value === "string" && ID.test(value);
/** How many characters a string holds, as the tools' validator counts them (code points: a pair of surrogates is one). */
export function codePoints(value) {
  let count = 0;
  for (let k = 0; k < value.length; k += 1) {
    const unit = value.charCodeAt(k), before = k > 0 ? value.charCodeAt(k - 1) : 0;
    if (!(unit >= 0xdc00 && unit <= 0xdfff && before >= 0xd800 && before <= 0xdbff)) count += 1;
  }
  return count;
}
/** Whether an id of any words (an array's, an entity's) is at most LIMITS.id characters long (D1 of the lead's review of
 *  the combined head, 11 December 2026), counted as the tools' validator counts them. */
export const withinIdLimit = (value) => value.length <= LIMITS.id || (value.length <= 2 * LIMITS.id && codePoints(value) <= LIMITS.id);
export const isNamespaced = (value) => typeof value === "string" && NAMESPACED.test(value);
/** Whether a capability is written <name>@<major>. */
export const isCapability = (value) => typeof value === "string" && CAPABILITY.test(value);
export const isDigest = (value) => typeof value === "string" && SHA256.test(value);
const WORDS = new RegExp(NAMES.patterns.words);
/** Words: a string with a character other than space, tab, line feed and carriage return. */
export const isText = (value) => typeof value === "string" && WORDS.test(value);
const NESTING = /[\\"[\]{}]/g;
/**
 * Whether a JSON text nests deeper than `limit` (O28: the lead, 10 December 2026; nests_past): found on its text before
 * it is parsed, with no recursion and in one pass. Containers are counted, {} and [] 1 deep, [[1]] 2: outside a string,
 * each [ or { opens one a level deeper and each ] or } closes one; a string runs from a quote to the next quote that no
 * backslash escapes. A text that is not JSON is read the same way, and the parser says what else is wrong with it.
 */
export function nestsPast(text, limit = LIMITS.depth) {
  let depth = 0, inside = false, skip = -1;
  for (const found of text.matchAll(NESTING)) {
    const at = found.index, mark = found[0];
    if (at === skip) continue;
    if (inside) {
      if (mark === "\\") skip = at + 1;
      else if (mark === '"') inside = false;
    } else if (mark === '"') inside = true;
    else if (mark === "[" || mark === "{") {
      depth += 1;
      if (depth > limit) return true;
    } else if (mark === "]" || mark === "}") depth -= 1;
  }
  return false;
}

/** Whether a JSON value is a finite 64-bit number (never true or false). */
export const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
/** A whole number, judged by its value: an integer no further from 0 than 2**53 - 1 (1.0 is one). */
export const isWhole = (value) => Number.isSafeInteger(value) && Math.abs(value) <= LIMITS.whole;
/** A whole number from 0. */
export const isCount = (value) => isWhole(value) && value >= 0;
/** Whether a parsed JSON object (or a table of names) has a key of its own: never one it inherits, such as `constructor`. */
export const own = (object, key) => object !== null && typeof object === "object" && !Array.isArray(object) && typeof key === "string" && Object.hasOwn(object, key);
/** The value an object has under a key of its own, else undefined. */
export const ownValue = (object, key) => (own(object, key) ? object[key] : undefined);

/** Two times are the same only as the same 64-bit number: no tolerance (section 9.1). +0 and -0 are one time. */
export const sameTime = (a, b) => isNumber(a) && isNumber(b) && a === b;

/** A path a document names, resolved against the folder of the document that names it; null where it leaves the package. */
export function joinPath(base, text) {
  const parts = base ? base.split("/").filter(Boolean) : [];
  for (const part of String(text).split("/")) {
    if (part === "" || part === "." || part === "..") return null;
    parts.push(part);
  }
  return parts.join("/");
}

export const folderOf = (path) => (path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "");

/** Bytes of one row (one step along axis zero) of an array of that dtype and shape. */
export const rowBytes = (dtype, shape) => DTYPES[dtype] * shape.slice(1).reduce((product, n) => product * n, 1);

/** The number of bricks along each axis of a grid: its cells over a brick's, rounded up (revision 2.0, step 4). */
export const brickCounts = (grid, bricks) => grid.map((n, a) => Math.ceil(n / bricks[a]));
/** The cells one brick holds along each axis: a whole brick's, or at the grid's high edge only the cells there are. */
export const brickExtent = (grid, bricks, brick) => grid.map((n, a) => Math.min(bricks[a], n - brick[a] * bricks[a]));

// ---- a member of a population (revision 2.0, step 5: docs/spatial_replay_v2/POPULATIONS.md)

const MEMBER_NUMBER = new RegExp(NAMES.member_number_pattern);
/** A member's id: its population's id, the mark and its number in canonical decimal (`bodies:17`). Derived, never stored. */
export const memberId = (domainId, number) => `${domainId}${NAMES.member_mark}${number}`;
/** [population id, what follows the mark] of an id of a member's form: a string whose first mark has an id of the id form
 *  before it; null for any other value. The engine's table holds the same (member_parts). */
export function memberParts(text) {
  if (typeof text !== "string") return null;
  const at = text.indexOf(NAMES.member_mark);
  return at >= 0 && isId(text.slice(0, at)) ? [text.slice(0, at), text.slice(at + NAMES.member_mark.length)] : null;
}
/** The number a member's id writes after its mark, where it writes it the one way (decimal digits, no sign and no leading
 *  zero but 0's own) and a uint32 holds it; else null (member_number). */
export function memberNumber(rest) {
  if (!(typeof rest === "string" && MEMBER_NUMBER.test(rest))) return null;
  const number = Number(rest);
  return rest.length <= 10 && number <= NAMES.member_number_limit ? number : null;
}

const SURROGATE = /[\uD800-\uDFFF]/;
/** The first `count` characters of a string, counted as codePoints counts them (as Python slices a string), read from no
 *  more than its first 2 x `count` units; and its last `count` (`lastOf`). */
export const firstOf = (words, count) => (SURROGATE.test(words.slice(0, 2 * count)) ? Array.from(words.slice(0, 2 * count)).slice(0, count).join("") : words.slice(0, count));
const lastOf = (words, count) => (SURROGATE.test(words.slice(-2 * count)) ? Array.from(words.slice(-2 * count)).slice(-count).join("") : words.slice(-count));

/** How many characters of a sentence a validator's report says, as the tools' validator's report cuts it (its
 *  SENTENCE_LIMIT, counted in characters as it counts them: codePoints), the rest said as " ...": so that a report of
 *  many sentences that quote a long word can be written (B7 of the bounds round's search: 1,000 sentences each quoting a
 *  stop of 3 MB). A problem's sentence is cut where the problem is made (problemOf). */
export const SENTENCE_LIMIT = 2000;
export function cutSentence(words) {
  if (typeof words !== "string" || words.length <= SENTENCE_LIMIT) return words;
  if (words.length <= 2 * SENTENCE_LIMIT && SURROGATE.test(words) && codePoints(words) <= SENTENCE_LIMIT) return words;
  return `${firstOf(words, SENTENCE_LIMIT)} ...`;
}

/** The place and the file a problem names are said in at most PLACE_LIMIT characters: a longer one is cut to its first
 *  and last PLACE_ENDS with its length said between them, `<first 448>\u2026(1,000,017 characters)\u2026<last 448>`,
 *  shorter than the limit, so that a place bounded twice is bounded once (the root of D1 of the lead's review of the
 *  combined head, 11 December 2026: a word of a document written whole into each of many problems). Two places stay
 *  apart wherever they differ in their first or last 448 characters or in their length, an index at the end among them,
 *  so the keys of the problems (problemKey, F11) are made of the places so bounded. Counted in characters as the tools'
 *  validator counts them (its bounded_place). */
export const PLACE_LIMIT = 4 * LIMITS.id;
export const PLACE_ENDS = 448;
export function boundedPlace(words) {
  if (typeof words !== "string" || words.length <= PLACE_LIMIT) return words;
  const count = SURROGATE.test(words) ? codePoints(words) : words.length;
  if (count <= PLACE_LIMIT) return words;
  return `${firstOf(words, PLACE_ENDS)}\u2026(${count.toLocaleString("en-US")} characters)\u2026${lastOf(words, PLACE_ENDS)}`;
}

/** A problem as a report holds it, bounded where it is made: its sentence cut (cutSentence), its place and its file
 *  bounded (boundedPlace), as the tools' validator's Report.add makes one. Every problem and note of the reader is made
 *  here, or by ReplayProblem, which makes its own the same way. */
export const problemOf = (code, says, file = null, field = null) => ({ code, file: boundedPlace(file), field: boundedPlace(field), says: cutSentence(says) });

/**
 * One thing a package has wrong, as the tools' validator says it (tools/check_replay_package.py --codes): a code,
 * the file and the field, and one sentence, bounded as problemOf bounds them. A reader throws it where it cannot go on,
 * and lists it where it can.
 */
export class ReplayProblem extends Error {
  constructor(code, says, file = null, field = null) {
    const made = problemOf(code, says, file, field);
    super(made.says);
    this.name = "ReplayProblem";
    this.code = code;
    this.says = made.says;
    this.file = made.file;
    this.field = made.field;
  }
}
