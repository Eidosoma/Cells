"""Test two compiled respiratory laws and compare the oxidase proton row to oxygen pulses."""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from cells.kinds import transporter
from cells.laws.cycles import nadh_quinone_oxidoreductase_nonpumping as ndh
from cells.laws.cycles import quinol_oxygen_proton_cycle as qox
from cells.laws.electrochemistry import F, R
from tests.unit import test_cycle_kind as fixture

DATA = Path(__file__).parent / "data" / "respiratory_quinone.json"
T = 310.15
CAP = 0.0025  # fmol/s per population
O2_REF = 0.125  # mM
THERMAL_MV = 1000 * R * T / F


@jax.jit
def stage(state, control, p, indices, nad, oxygen, voltage_mv):
    # Clamp free NAD and O2 on the N side of an unbuffered finite compartment.
    amounts = state.amount_increment.at[indices, 0].set(
        jnp.stack((nad, oxygen)) * p.volume[0] - p.amount_reference[indices, 0]
    )
    potential = jnp.stack((voltage_mv / 1000, 0.0))
    e = transporter.probe(state._replace(amount_increment=amounts), potential, control, p, xp=jnp)
    return (
        e.modes.x[0],
        e.modes.j[0],
        e.modes.j_plus[0],
        e.modes.j_minus[0],
        e.rows.rate,
        e.populations.charge_a_to_b_fmol_s,
        e.populations.heat_pJ_s,
        e.populations.valid,
    )


def native_reader():
    def population(name, law, roles, parameters):
        return {
            "id": name,
            "law": law,
            "orientation": {"N": "a"},
            "capacity_fmol_s": CAP,
            "roles": {s: s for s in roles},
            "parameters": parameters,
            "held_rows": [],
        }

    pops = [
        population(
            "ndh", ndh.LAW_ID, ("NADH", "Q", "NAD", "QH2", "H"), {"K_NADH_mM": 0.25, "K_Q_mM": 0.5}
        )
    ]
    pops += [
        population(
            f"oxidase_{h:02d}", qox.LAW_ID, ("Q", "QH2", "O2", "H"), {"n_H": h, "k_O2": 0.00025}
        )
        for h in range(13)
    ]
    # Synthetic standards set both chemical roots at the reference concentrations.
    raw, *_ = fixture._bioenergetic_base_world(
        pops,
        temperature_K=T,
        c_cell={"NADH": 1, "NAD": 1, "Q": 1, "QH2": 1, "O2": O2_REF, "H": 0.001},
        c_out={"H": 0.002},
        mu_RT={
            "NADH": 0,
            "NAD": -math.log(1e6),
            "Q": 0,
            "QH2": 0,
            "O2": math.log(1000 / O2_REF),
            "H": 0,
        },
    )
    with fixture.tk.scoped():
        spec = fixture.parse_spec(raw)
        _, state, p, control = fixture.start(spec)
    expected_rows = [(-1, -1, 1, 1, -1)] + [(-2, -1, 2, -h, h) for h in range(13)]
    np.testing.assert_array_equal(p.cycle_nu[0, :5].T, expected_rows)
    np.testing.assert_array_equal(p.cycle_charge_moved[0], [0, *range(13)])
    ids = list(spec.model.species_ids)
    indices = jnp.array([ids.index("NAD"), ids.index("O2")])
    state, control, p = jax.tree.map(jnp.asarray, (state, control, p))

    def read(nad, oxygen, mv):
        *values, valid = stage(state, control, p, indices, float(nad), float(oxygen), float(mv))
        assert np.all(valid), (nad, oxygen, mv)
        return tuple(np.asarray(v) for v in values)

    return read, np.array(expected_rows).T


def compare_rates(read, nu):
    count = 0
    max_error = 0.0
    h = np.arange(13)
    for nad in (0.25, 1, 4):
        for oxygen in (O2_REF / 4, O2_REF, O2_REF * 4):
            previous_ndh = None
            for mv in (-60, 0, 60):
                x, j, jp, jm, rows, charge, heat = read(nad, oxygen, mv)
                x_ref = np.r_[
                    math.log(nad), -math.log(oxygen / O2_REF) + h * (math.log(2) - mv / THERMAL_MV)
                ]
                prefactor = np.r_[CAP / (1.25 * 1.5), np.full(13, CAP / (1 + 0.25 / oxygen) / 4)]
                shares = np.array([1, *([4] * 13)])
                j_ref = -prefactor * np.expm1(x_ref / shares)
                np.testing.assert_allclose(x, x_ref, rtol=1e-13, atol=2e-14)
                np.testing.assert_allclose(j, j_ref, rtol=5e-14, atol=5e-17)
                np.testing.assert_allclose(np.log(jp / jm), -x_ref, rtol=1e-13, atol=2e-14)
                np.testing.assert_allclose(rows[:5], nu * j, rtol=5e-14)
                np.testing.assert_allclose(charge, np.r_[0, h] * j, rtol=5e-14)
                np.testing.assert_allclose(heat, -R * T / 1000 * j * x, rtol=5e-14, atol=1e-25)
                assert np.all(heat >= 0)
                assert previous_ndh is None or j[0] == previous_ndh
                previous_ndh = j[0]
                max_error = max(max_error, float(np.max(np.abs(j - j_ref))))
                count += len(j)
    return {"population_states": count, "max_abs_flux_error_fmol_s": max_error}


def stalls(read):
    def ndh_rate(nad, mv):
        return read(nad, O2_REF, mv)[1][0]

    def neutral_oxidase(oxygen, mv):
        return read(1, oxygen, mv)[1][1]

    def oxygen_row(mv, oxygen, h):
        return read(1, oxygen, mv)[4][1, 1 + h]

    voltages = (-60, 0, 60)
    nad = [brentq(ndh_rate, 0.25, 4, args=(mv,)) for mv in voltages]
    oxygen = [brentq(neutral_oxidase, O2_REF / 4, O2_REF * 4, args=(mv,)) for mv in voltages]
    np.testing.assert_allclose(nad, 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(oxygen, O2_REF, atol=1e-10, rtol=0)
    roots = []
    for h in range(1, 13):
        roots_h = []
        for c in (O2_REF, 4 * O2_REF):
            # Read zero of the native O2 material row. It has opposite sign to forward extent.
            assert oxygen_row(-30, c, h) > 0 > oxygen_row(45, c, h)
            root = brentq(oxygen_row, -30, 45, args=(c, h), xtol=1e-11)
            prediction = THERMAL_MV * (math.log(2) - math.log(c / O2_REF) / h)
            np.testing.assert_allclose(root, prediction, atol=1e-8, rtol=0)
            roots_h.append(root)
        shift = roots_h[1] - roots_h[0]
        reference = -THERMAL_MV * math.log(4) / h
        np.testing.assert_allclose(shift, reference, atol=1e-8, rtol=0)
        roots.append(
            {
                "H_per_O2": h,
                "zeros_mV": roots_h,
                "oxygen_shift_mV": shift,
                "predicted_shift_mV": reference,
            }
        )
    return {
        "NDH_NAD_roots_mM": nad,
        "zero_charge_O2_roots_mM": oxygen,
        "voltage_clamps_mV": voltages,
        "oxidase": roots,
    }


def measured_ejection(read):
    _, _, _, _, rows, _, _ = read(1, O2_REF * 4, 40)
    # Each turnover consumes one O2 (four electrons) and writes h protons to P.
    compiled = {h: float(rows[4, h + 1] / (-4 * rows[1, h + 1])) for h in (0, 4, 8)}
    np.testing.assert_allclose(list(compiled.values()), [0, 1, 2], rtol=1e-14)
    studies = json.loads(DATA.read_text())["oxidase"]
    comparisons = []
    for observation in studies:
        for row in observation["energized"]:
            value = row["outward_H_per_electron"]
            comparisons.append(
                {
                    "dataset": observation["id"],
                    **row,
                    "outward_H_per_O2": 4 * value,
                    "above_one_scalar_H_per_electron": value > compiled[4],
                    "observed_minus_n8_H_per_electron": value - compiled[8],
                }
            )
    return {"compiled_H_per_electron": compiled, "measurements": comparisons}


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    probe, coefficients = native_reader()
    print(
        json.dumps(
            {
                "synthetic": compare_rates(probe, coefficients),
                "stalls": stalls(probe),
                "oxygen_pulses": measured_ejection(probe),
            },
            indent=2,
            allow_nan=False,
        )
    )
