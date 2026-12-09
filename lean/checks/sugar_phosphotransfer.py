"""Probe the four signed material rows and the chemical stall of a compiled sugar cycle."""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from cells.kinds import transporter
from cells.laws.cycles import pep_sugar_phosphotransferase as pts
from cells.laws.electrochemistry import R
from tests.unit import test_cycle_kind as fixture

SPECIES = ("Sugar", "PEP", "SugarP", "Pyruvate")
G0 = math.log(2.0)
CAP, K_SUGAR, K_PEP, T = 0.0025, 0.04, 0.15, 310.15
DATA = Path(__file__).parent / "data/sugar_phosphotransfer.json"


@jax.jit
def stage(state, p, control, ids, sugar, internal, mv):
    outside = state.extracellular_amount_increment.at[ids[0], 0].set(
        sugar * p.extracellular_volume[0] - p.extracellular_amount_reference[ids[0], 0]
    )
    inside = state.amount_increment.at[ids[1:], 0].set(
        internal * p.volume[0] - p.amount_reference[ids[1:], 0]
    )
    changed = state._replace(amount_increment=inside, extracellular_amount_increment=outside)
    e = transporter.probe(changed, jnp.stack((mv / 1000, 0.0)), control, p, xp=jnp)
    return (
        e.modes.x[0, 0],
        e.modes.j[0, 0],
        e.modes.j_plus[0, 0],
        e.modes.j_minus[0, 0],
        e.rows.rate[:4, 0],
        e.populations.charge_a_to_b_fmol_s[0],
        e.populations.heat_pJ_s[0],
        e.populations.work_pJ_s[0],
        e.populations.valid[0],
    )


def reader():
    population = {
        "id": "pts",
        "law": pts.LAW_ID,
        "orientation": {"N": "a"},
        "capacity_fmol_s": CAP,
        "roles": {s: s for s in SPECIES},
        "parameters": {"K_Sugar_mM": K_SUGAR, "K_PEP_mM": K_PEP},
        "held_rows": [],
    }
    raw, *_ = fixture._bioenergetic_base_world(
        [population],
        c_out={"Sugar": 1.0},
        c_cell=dict.fromkeys(SPECIES[1:], 1.0),
        mu_RT={"Sugar": 0.0, "PEP": 0.0, "SugarP": G0, "Pyruvate": 0.0},
        temperature_K=T,
    )
    with fixture.tk.scoped():
        spec = fixture.parse_spec(raw)
        _, state, p, control = fixture.start(spec)
    np.testing.assert_array_equal(p.cycle_nu[0, :4, 0], [-1, -1, 1, 1])
    assert int(p.cycle_charge_moved[0, 0]) == 0
    indices = jnp.array([list(spec.model.species_ids).index(s) for s in SPECIES])
    state, p, control = jax.tree.map(jnp.asarray, (state, p, control))

    def read(sugar, internal, mv):
        *values, valid = stage(
            state, p, control, indices, float(sugar), jnp.array(internal), float(mv)
        )
        assert valid, (sugar, internal, mv)
        return tuple(np.asarray(v) for v in values)

    return read


def run():
    read = reader()

    def sugar_row(sugar, internal, mv):
        return float(read(sugar, internal, mv)[4][0])

    rowsign = np.array([-1, -1, 1, 1])
    roots = []
    max_flux_error = 0.0
    states = 0
    # Change PEP, sugar phosphate and pyruvate separately from the first clamp.
    for internal in ((1.0, 0.5, 0.5), (4.0, 0.5, 0.5), (1.0, 1.0, 0.5), (1.0, 0.5, 2.0)):
        pep, sugar_p, pyruvate = internal
        root = math.exp(G0) * sugar_p * pyruvate / pep
        measured = []
        for multiple in (0.25, 1.0, 4.0):
            sugar = root * multiple
            one_way = CAP * sugar / (sugar + K_SUGAR) * pep / (pep + K_PEP)
            drive = G0 + math.log(sugar_p * pyruvate / (sugar * pep))
            reference = -one_way * math.expm1(drive)
            at_first_voltage = None
            for mv in (-120.0, 0.0, 60.0):
                x, rate, forward, reverse, rows, charge, heat, work = read(sugar, internal, mv)
                np.testing.assert_allclose(x, drive, rtol=0, atol=8e-14)
                np.testing.assert_allclose(
                    [rate, forward, reverse],
                    [reference, one_way, one_way * math.exp(drive)],
                    rtol=1e-13,
                    atol=1e-17,
                )
                np.testing.assert_allclose(math.log(forward / reverse), -drive, atol=8e-14, rtol=0)
                np.testing.assert_allclose(rows, rowsign * rate, rtol=1e-14, atol=0)
                np.testing.assert_allclose(heat, -R * T / 1000 * rate * x, rtol=1e-13, atol=1e-25)
                assert charge == work == 0.0 and heat >= 0.0
                if multiple != 1.0:
                    assert np.sign(rate) == np.sign(multiple - 1)
                current = np.r_[x, rate, forward, reverse, rows, heat]
                if at_first_voltage is None:
                    at_first_voltage = current
                else:
                    np.testing.assert_array_equal(current, at_first_voltage)
                max_flux_error = max(max_flux_error, float(abs(rate - reference)))
                states += 1
        for mv in (-120.0, 0.0, 60.0):
            zero = brentq(sugar_row, root / 4, 4 * root, args=(internal, mv), xtol=1e-14)
            np.testing.assert_allclose(zero, root, atol=1e-12, rtol=0)
            measured.append(zero)
        roots.append(
            {"internal_mM": internal, "predicted_sugar_mM": root, "sugar_row_zeros_mM": measured}
        )
    # Use independent material rows to form the observable in the whole-cell study.
    rows = read(2.0, (1.0, 0.5, 0.5), 0.0)[4]
    native = float((-rows[0]) / (-rows[1]))
    assert rows[2] == -rows[0] and native == 1.0
    study = json.loads(DATA.read_text())["studies"][0]
    observed = study["sugar_uptake"] / study["pep_depletion"]
    return {
        "states": states,
        "max_flux_error_fmol_s": max_flux_error,
        "stalls": roots,
        "voltage_clamps_mV": [-120, 0, 60],
        "sugar_per_pep": {
            "study": study["id"],
            "observed": observed,
            "compiled": native,
            "observed_minus_compiled": observed - native,
        },
    }


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    print(json.dumps(run(), indent=2, allow_nan=False))
