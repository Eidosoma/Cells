"""Locate ATP-row zeros in the compiled one-ATP and multi-ATP synthases."""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from cells.kinds import transporter
from cells.laws.cycles import proton_coupled_atp_synthase_stoichiometric as single
from cells.laws.cycles import proton_coupled_multi_atp_synthase as multi
from cells.laws.electrochemistry import F, R
from tests.unit import test_cycle_kind as fixture

DATA = Path(__file__).parent / "data" / "atp_synthase_loads.json"
C0_MM = 1000.0


@jax.jit
def stage(state, control, params, h_index, h_p_mm, voltage_mv):
    """Clamp the P-side free proton concentration and V_N minus V_P."""
    extra = state.extracellular_amount_increment.at[h_index, 0].set(
        h_p_mm * params.extracellular_volume[0] - params.extracellular_amount_reference[h_index, 0]
    )
    changed = state._replace(extracellular_amount_increment=extra)
    potentials = jnp.stack((voltage_mv / 1000.0, 0.0))
    probe = transporter.probe(changed, potentials, control, params, xp=jnp)
    return (probe.rows.rate[2], probe.modes.j[0], probe.modes.x[0],
            probe.modes.j_plus[0], probe.modes.j_minus[0], probe.populations.valid)


def make_probe(gears, temp_k, inside, outside, mu_atp):
    populations = []
    for i, (law, h, a, share) in enumerate(gears):
        roles = {name: name for name in ("ATP", "ADP", "Pi", "H")}
        parameters = {"n_H": h, "K_ADP_mM": 0.08, "K_Pi_mM": 1.2}
        if law == multi.LAW_ID:
            roles["Water"] = "Water"
            parameters.update(n_ATP=a, affinity_share=share)
        else:
            parameters["K_ATP_mM"] = 0.6
        populations.append({
            "id": f"synth_{i:02d}", "law": law, "orientation": {"N": "a"},
            "capacity_fmol_s": 0.0025 * (1 + i / 10), "roles": roles,
            "parameters": parameters, "held_rows": [],
        })
    raw, *_ = fixture._multi_atp_world(
        populations, temperature_K=temp_k, c0_mM=C0_MM,
        c_cell=inside, c_out=outside, mu_RT={"ATP": mu_atp},
    )
    with fixture.tk.scoped():
        spec = fixture.parse_spec(raw)
        _, state, params, control = fixture.start(spec)
    h_index = list(spec.model.species_ids).index("H")
    for i, (law, h, a, _) in enumerate(gears):
        expected = [-a, -a, a, h - a, -h] + ([a] if law == multi.LAW_ID else [])
        mask = params.cycle_row_present[:, i]
        np.testing.assert_array_equal(params.cycle_nu[0, mask, i], expected)
        assert params.cycle_charge_moved[0, i] == -h
    state, control, params = jax.tree.map(jnp.asarray, (state, control, params))

    def read(i, mv, hp):
        atp, extent, x, plus, minus, valid = stage(state, control, params, h_index, hp, mv)
        assert bool(valid[i]), (gears[i], mv, hp)
        return tuple(float(value[i]) for value in (atp, extent, x, plus, minus))

    return read


def synthetic():
    def atp_rate(mv, read, i, hp):
        return read(i, mv, hp)[0]

    gears = [(single.LAW_ID, h, 1, 1) for h in (1, 3, 4, 8)]
    gears.extend((multi.LAW_ID, h, a, m) for h, a, m in (
        (4, 1, 1), (3, 3, 1), (1, 6, 8), (8, 3, 3), (10, 3, 1),
        (10, 3, 3), (10, 3, 8), (24, 6, 8),
    ))
    temp_k, mu_atp = 310.15, -20.0
    thermal_mv = 1000 * R * temp_k / F
    records = []
    for label, atp, water in (("baseline", 2, 1000), ("double_ATP", 4, 1000),
                              ("half_water", 2, 500)):
        inside = {"H": 0.001, "ADP": 1.0, "Pi": 5.0, "ATP": atp}
        outside = {"H": 0.004, "Water": water}
        read = make_probe(gears, temp_k, inside, outside, mu_atp)
        for i, (law, h, a, share) in enumerate(gears):
            cost = mu_atp + math.log(atp * C0_MM / (inside["ADP"] * inside["Pi"]))
            cost -= math.log(inside["H"] / C0_MM)
            if law == multi.LAW_ID:
                cost += math.log(water / C0_MM)
            theory = thermal_mv * (math.log(outside["H"] / inside["H"]) - a * cost / h)
            # Bracket on both sides of the predicted null, then solve the native ATP row.
            margin = 2 * thermal_mv / h
            for sign in (-1, 1):
                mv = theory + sign * margin
                flux, extent, x, plus, minus = read(i, mv, outside["H"])
                assert sign * flux < 0
                np.testing.assert_allclose(flux, a * extent, rtol=3e-14)
                np.testing.assert_allclose(math.log(plus / minus), -x, rtol=0, atol=1e-13)
            root = brentq(atp_rate, theory - margin, theory + margin,
                          args=(read, i, outside["H"]), xtol=1e-11)
            np.testing.assert_allclose(root, theory, atol=1e-8, rtol=0)
            records.append({"chemistry": label, "law": law, "H": h, "ATP": a,
                            "share": share, "compiled_mV": root, "analytical_mV": theory})
    return {"roots": records, "max_abs_error_mV": max(
        abs(row["compiled_mV"] - row["analytical_mV"]) for row in records
    )}


def measured_shifts(study):
    gears = [(single.LAW_ID, 3, 1, 1), (multi.LAW_ID, 10, 3, 6)]
    temp_k = 273.15 + study["temperature_C"]
    thermal_mv = 1000 * R * temp_k / F
    ph_n = study["pH_N"]
    yeast = study["readout"] == "pH_N_minus_pH_P"
    ph_p = ph_n - 1 if yeast else study["pH_P"]
    outside = {"H": C0_MM * 10**-ph_p, "Water": C0_MM}

    def atp_rate(trial, read, i):
        if yeast:
            return read(i, -study["voltage_P_minus_N_mV"], C0_MM * 10**(trial - ph_n))[0]
        chemical_mv = thermal_mv * math.log(10) * (ph_n - ph_p)
        return read(i, chemical_mv - trial, outside["H"])[0]

    zeros, loads = [], []
    for condition in study["conditions"]:
        atp, adp, pi = condition["atp_nM"] * 1e-6, condition["adp_uM"] * 1e-3, condition["pi_mM"]
        loads.append(atp * C0_MM / (adp * pi))
        inside = {"H": C0_MM * 10**-ph_n, "ATP": atp, "ADP": adp, "Pi": pi}
        # A common arbitrary standard energy cancels from the difference of the two stalls.
        read = make_probe(gears, temp_k, inside, outside, mu_atp=0.0)
        bounds = (0.1, 3.5) if yeast else (40.0, 210.0)
        zeros.append([brentq(atp_rate, *bounds, args=(read, i), xtol=1e-11)
                      for i in range(len(gears))])
    low, high = study["conditions"]
    if yeast:
        observed = high["corrected_zero"] - low["corrected_zero"]
        width = low["corrected_fit_extent"] + high["corrected_fit_extent"]
        interval = [observed - width, observed + width]
        evidence = {"raw_shift": high["raw_zero"] - low["raw_zero"],
                    "corrected_shift": observed, "corrected_endpoint_fit_extents": interval}
    else:
        observed = high["interpolated_zero_mV"] - low["interpolated_zero_mV"]
        lower, upper = low["mean_sign_bracket_mV"], high["mean_sign_bracket_mV"]
        interval = [upper[0] - lower[1], upper[1] - lower[0]]
        evidence = {"interpolated_shift_mV": observed,
                    "sampled_mean_sign_shift_bracket_mV": interval}
    results = []
    for i, (law, h, a, share) in enumerate(gears):
        shift = zeros[1][i] - zeros[0][i]
        scale = 1 / math.log(10) if yeast else thermal_mv
        analytical = scale * (a / h) * math.log(loads[1] / loads[0])
        np.testing.assert_allclose(shift, analytical, atol=1e-8, rtol=0)
        results.append({"law": law, "H": h, "ATP": a, "share": share,
                        "compiled_shift": shift, "analytical_shift": analytical,
                        "observed_minus_compiled": observed - shift,
                        "within_reported_endpoint_range": interval[0] <= shift <= interval[1]})
    return {"dataset": study["dataset_id"], "readout": study["readout"],
            "Q_high_over_low": loads[1] / loads[0], "observations": evidence, "models": results}


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    studies = json.loads(DATA.read_text())
    print(json.dumps({"synthetic": synthetic(),
                      "measurements": {k: measured_shifts(v) for k, v in studies.items()}},
                     indent=2, allow_nan=False))
