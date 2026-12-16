"""FR-65. Check a moving-volume run and replay paired fish amounts and water."""

import json
import math
from pathlib import Path

import jax
import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.registry.models import get_model
from lean.checks.osmometry import stall_volume
from validation.tissue import secreted_species_fixtures as tracer
from validation.tissue import shared_inventory_fixtures as fixture


def data(name):
    return json.loads((Path(__file__).with_name("data") / (name + ".json")).read_text())


def synthetic(spec, row, make, clear):
    """Compiled composite trajectory. The scheduled rates are independent of the fish."""
    result = run(spec)
    obs = result.observations
    ts = np.array(spec.to_dict()["experiment"]["observation_times"])
    at = np.searchsorted(result.times, ts - 1e-12)
    np.testing.assert_allclose(np.asarray(result.times)[at], ts, atol=1e-12, rtol=0)
    hist = result.history
    n = obs.amount[:, row, 0]
    v = obs.cell_volume_pL[:, 0]
    c = obs.cell_concentration_mM[:, row, 0]
    # The reference state is 1 fmol in 1 pL. Closing the two gross books
    # tests more than reconstructing the net change from concentrations.
    ref = 1 + (1 - make / clear) * np.expm1(-clear * ts)
    made = np.asarray(hist.turnover_produced_fmol)[at, row, 0]
    lost = np.asarray(hist.turnover_cleared_fmol)[at, row, 0]
    np.testing.assert_array_equal(n, 1 + np.asarray(hist.amount_increment)[at, row, 0])
    np.testing.assert_array_equal(v, 1 + np.asarray(hist.volume_increment_pL)[at, 0])
    np.testing.assert_allclose(
        [n, made, lost], [ref, make * ts, 1 + make * ts - ref], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(c, ref / v, rtol=0, atol=1e-14)
    delta = (made - lost) / v - c[0] * (v - v[0]) / v
    err = float(np.max(np.abs(c - c[0] - delta)))
    assert err < 1e-14
    assert np.all(np.diff(v) > 0) and np.all(np.diff(n) < 0)
    # A fixed initial denominator or a fixed initial pool must fail after t=0.
    assert np.all(np.abs(c[1:] - n[1:] / v[0]) > 0.01)
    assert np.all(np.abs(c[1:] - n[0] / v[1:]) > 0.01)
    return dict(
        time_s=ts.tolist(),
        amount_fmol=n.tolist(),
        water_pL=v.tolist(),
        concentration_mM=c.tolist(),
        produced_fmol=made.tolist(),
        cleared_fmol=lost.tolist(),
        max_change_error_mM=err,
    )


def read_pair(spec, row, n0, n1, w0, w1):
    """Condition the native observer on two normalized states. No kinetic fit.

    Timestamps label two rows in the fixture. They do not set experimental
    times. Only the amount, water volume and concentration columns are used.
    """
    assert min(n0, n1, w0, w1) > 0
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    assert p.amount_reference[row, 0] == p.volume[0] == 1.0
    rn, rw = n1 / n0, w1 / w0
    samples = type(state)(*(np.stack([x, x]) for x in state))
    samples.amount_increment[1, row, 0] = rn - 1
    samples.volume_increment_pL[1, 0] = rw - 1
    times = np.array([0.0, 1.0])
    obs = model.observe_history(times, samples, p, times, spec)
    n = obs.amount[:, row, 0]
    v = obs.cell_volume_pL[:, 0]
    c = obs.cell_concentration_mM[:, row, 0]
    ratio = float(c[1] / c[0])
    direct = (n1 / w1) / (n0 / w0)
    np.testing.assert_allclose(
        [n[1] / n[0], v[1] / v[0], ratio], [rn, rw, direct], rtol=1e-14, atol=0
    )
    # Change relative to the control concentration, evaluated from native outputs.
    pool, water = (n[1] - n[0]) / (v[1] * c[0]), -(v[1] - v[0]) / v[1]
    assert abs(ratio - 1 - pool - water) < 1e-14 and (ratio < 1) == (rn < rw)
    return dict(
        amount_ratio=rn,
        water_ratio=rw,
        derived_concentration_ratio=ratio,
        net_amount_term=float(pool),
        water_term=float(water),
        dilution_only_ratio=1 / rw,
    )


def water_test(condition, bath):
    """Predict water independently of the water assay using measured solute changes.

    At fixed bath, start with bath * W osmoles. Find the water-law zero
    after adding the four changes. W is arbitrary in this ideal limit.
    """
    changes = condition["solute_changes"]
    total = math.fsum(q[0] for q in changes.values())

    def change(w, delta):
        # Temperature and positive conductance cancel at zero flow.
        return stall_volume(w, bath + delta / w, bath, 0.0, 298.15) - w

    predicted = change(1.0, total)
    np.testing.assert_allclose([predicted, change(2.0, total)], total / bath, atol=2e-14, rtol=0)
    observed, sem = condition["measured_water"]
    omitted = change(1.0, total - changes["taurine"][0])
    return dict(
        sum_umol_per_g=total,
        reported_total_umol_per_g=condition["reported_total_osmoles"][0],
        predicted_g_per_g=predicted,
        measured_g_per_g=observed,
        measured_sem=sem,
        residual_g_per_g=predicted - observed,
        omit_taurine_g_per_g=omitted,
    )


def compare():
    make, clear = 0.015, 0.3
    raw = fixture.swelling_turnover(
        dt=0.04, end=1.0, every=0.2, network_multiplier=0.0, make=make, clear=clear
    )
    raw["model"]["cells"][0]["initial_amount_fmol"][tracer.SPECIES] = 1.0
    spec = parse_spec(raw)
    row = list(spec.model.species_ids).index(tracer.SPECIES)
    f = data("fugelli1986_flounder_taurine")
    t = data("guizouarn2000_water_solutes")
    extra = data("fish_volume_replay")
    for key, source in (("flounder", f), ("trout", t)):
        for field in ("dataset_id", "doi"):
            assert extra[key][field] == source[field]
    estimates = f["figure_estimates"]
    nf = estimates["endpoint_taurine_umol_per_g_dry_cells"]["mean"]
    wf = estimates["endpoint_water_percent_of_control"]["mean"]
    ef, et = extra["flounder"], extra["trout"]
    conditions = {c["bath_cation"]: c for c in t["conditions"]}
    na = conditions["Na"]
    peak = et["swollen_water_g_per_g_dry_cells"]
    pre = peak / et["swollen_to_pre_shock_volume"]
    end = peak + na["measured_water"][0]
    # Conditional reconstruction. The caption's initial concentration is
    # pre-shock. Assume no taurine loss between that baseline and peak.
    initial = et["pre_shock_taurine_mM"][0] * pre
    final = initial + na["solute_changes"]["taurine"][0]
    cl = et["swollen_chloride_umol_per_g_dry_cells"]
    k = conditions["K"]
    assert k["solute_changes"]["taurine"][0] < 0 < k["measured_water"][0]
    return dict(
        synthetic=synthetic(spec, row, make, clear),
        flounder_240min=dict(
            from_control=read_pair(
                spec, row, estimates["control_taurine_umol_per_g_dry_cells"], nf, 100.0, wf
            ),
            from_early=read_pair(
                spec,
                row,
                ef["early_taurine_umol_per_g_dry_cells"],
                nf,
                ef["early_water_percent_of_control"],
                wf,
            ),
        ),
        trout_na_60min=dict(
            conditional_from_control=read_pair(spec, row, initial, final, pre, end),
            conditional_from_swollen=read_pair(spec, row, initial, final, peak, end),
            chloride_from_swollen=read_pair(
                spec, row, cl, cl + na["solute_changes"]["Cl"][0], peak, end
            ),
        ),
        trout_k_60min=dict(direction="decrease", concentration_ratio=None),
        trout_water={
            name: water_test(condition, t["bath_mOsm_per_kg_water"])
            for name, condition in conditions.items()
        },
    )


if __name__ == "__main__":
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    print(json.dumps(compare(), indent=2, allow_nan=False))
