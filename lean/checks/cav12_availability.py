"""Replay CaV1.2 availability from test-pulse currents on the compiled tissue host."""

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar

from cells.definitions.specs import parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.laws.channels import cav1p2_m2h
from cells.models import surface_pump_v3 as tissue
from cells.numerics.exponential_gates import advance
from cells.registry.models import get_model
from tests.unit.test_kv1_channel_laws import calcium_world
from validation.tissue import cav_reference

DATA = Path(__file__).parent / "data/cav12_availability.json"
LAW = cav1p2_m2h.LAW_ID
# Absolute free cytoplasmic calcium was unavailable across the preparations.
# At a common test voltage the fixed full-open current cancels from the ratio.
CELL_CA_MM = 1e-4
SAMPLES = 4001


@lru_cache
def reference_kinetics(mv):
    steady, tau = cav_reference.kinetics(mv / 1000, "Cav1p2")
    return np.array(steady, dtype=float), np.array(tau, dtype=float) * 1000


@lru_cache
def reference_opening(hold, conditioning, duration, gap, test, test_ms, pre_ms):
    """Use the independent mV/Decimal kinetics and continuous held-gate solution."""

    def move(g, v, ms):
        steady, tau = reference_kinetics(v)
        return steady + (g - steady) * np.exp(-ms / tau)

    initial = reference_kinetics(hold)[0]
    conditioned = move(move(initial, test, pre_ms), conditioning, duration)
    start = move(conditioned, hold, gap)

    def peak(g):
        def opening(t):
            m, h = move(g, test, t)
            return m * m * h

        # Include endpoints and bracket the maximum before refining its time.
        grid = np.linspace(0, test_ms, 65)
        k = int(np.argmax([opening(t) for t in grid]))
        lo, hi = grid[max(0, k - 1)], grid[min(64, k + 1)]
        best = minimize_scalar(lambda time: -opening(time), bounds=(lo, hi), method="bounded")
        return max(opening(lo), opening(hi), -best.fun)

    return np.array([peak(start), peak(initial)])


@lru_cache
def native_reader(bath_mM):
    raw = calcium_world(LAW, cell_mM=CELL_CA_MM, bath_mM=bath_mM)
    model = raw["model"]
    model["channels"] = [c for c in model["channels"] if c["kinetic_law"] == LAW]
    raw["experiment"]["channel_controls"] = [
        c
        for c in raw["experiment"]["channel_controls"]
        if c["channel_id"] == model["channels"][0]["id"]
    ]
    raw["execution"]["channel_capacity"] = 1
    spec = parse_spec(raw)
    host = get_model(spec.model)
    state, p = host.initial_values(spec)
    control = host.Control(*(values[0] for values in control_values(spec, [0.0])))
    state, p, control = jax.tree.map(jnp.asarray, (state, p, control))

    def kinetics(mv):
        volts = jnp.reshape(mv * 0.001, (1,))
        return tissue.channel_kinetics(volts, p.channel_laws, structure=host.structure, xp=jnp)

    @jax.jit
    def pulse(hold, conditioning, duration, gap, test, test_ms, pre_ms):
        def move(g, v, ms):
            target, tau = kinetics(v)
            return advance(g, target, tau, target, tau, ms * 0.001, xp=jnp)

        def current(g):
            saved = state._replace(channel_gate=g)
            return host.clamped_channel_flux(saved, control, p, test * 0.001, xp=jnp)[1][0]

        def peak(g):
            times = jnp.linspace(0.0, test_ms, SAMPLES)[:, None, None]
            gates = move(g, test, times)
            opened = tissue.channel_opening(gates, p.channel_laws, structure=host.structure, xp=jnp)
            # The calcium drive is fixed for the entire test. Score the native inward current.
            return -current(gates[jnp.argmax(opened[:, 0])])

        start = kinetics(hold)[0]
        after_pre = move(start, test, pre_ms)
        after_condition = move(after_pre, conditioning, duration)
        after_gap = move(after_condition, hold, gap)
        return jnp.stack((peak(after_gap), peak(start), -current(jnp.ones_like(start))))

    def read(hold, conditioning, duration, gap, test, test_ms, pre_ms):
        values = (hold, conditioning, duration, gap, test, test_ms, pre_ms)
        currents = np.asarray(pulse(*map(float, values)))
        assert np.all(currents > 0), values
        np.testing.assert_allclose(
            currents[:2] / currents[2], reference_opening(*values), rtol=8e-6, atol=2e-14
        )
        return currents

    return read, jax.jit(kinetics)


def curve(read: Callable, study, hold, gap, test, normalization):
    grid = study["conditioning_grid_mV"]
    pre_ms = study["test_ms"] if normalization == "pre" else 0.0
    peaks = np.array(
        [
            read(hold, mv, study["conditioning_ms"], gap, test, study["test_ms"], pre_ms)
            for mv in grid
        ]
    )
    scale = {"pre": peaks[0, 1], "first": peaks[0, 0], "max": max(peaks[:, 0])}[normalization]
    return dict(zip(grid, (peaks[:, 0] / scale).tolist(), strict=True))


def run():
    data = json.loads(DATA.read_text())
    studies = data["studies"]
    _, kinetics = native_reader(10)
    for mv in np.linspace(-120.0, 60.0, 181):
        steady, tau = kinetics(mv)
        expected, tau_ms = reference_kinetics(mv)
        np.testing.assert_allclose(steady[:, 0], expected, rtol=3e-14, atol=1e-16)
        np.testing.assert_allclose(tau[:, 0] * 1000, tau_ms, rtol=3e-14, atol=1e-14)
    results = []
    for study in studies:
        for arm in study["arms"]:
            read, _ = native_reader(arm["bath_mM"])
            hold = study["hold_mV"] if study["hold_mV"] is not None else -100.0
            gap = study["gap_ms"] if study["gap_ms"] is not None else 0.0
            voltages = study["test_voltages_mV"]
            test = voltages[0]
            normalization = study["normalize_to"]
            native = curve(read, study, hold, gap, test, normalization)
            observed = dict(zip(study["marker_mV"], arm["markers"], strict=True))
            # The per-preparation reference and absolute carrier drive cancel here.
            ratio = native[-20] / native[-40]
            trials = [(hold, gap, v) for v in voltages]
            if study["gap_ms"] is None:
                trials.extend((h, g, test) for h in (-80.0, -100.0) for g in (0.0, 5.0, 20.0))
            alternate = []
            for h, g, v in dict.fromkeys(trials):
                post = [
                    read(
                        h,
                        mv,
                        study["conditioning_ms"],
                        g,
                        v,
                        study["test_ms"],
                        study["test_ms"] if normalization == "pre" else 0.0,
                    )[0]
                    for mv in (-40, -20)
                ]
                alternate.append(
                    {
                        "hold_mV": h,
                        "gap_ms": g,
                        "test_mV": v,
                        "minus20_over_minus40": post[1] / post[0],
                    }
                )
            results.append(
                {
                    "study": study["id"],
                    "experimental_carrier": arm["carrier"],
                    "model_carrier": "Ca",
                    "test_mV": test,
                    "hold_mV": hold,
                    "gap_ms": gap,
                    "compiled_at_markers": [native[v] for v in observed],
                    "observed_markers": arm["markers"],
                    "marker_mV": study["marker_mV"],
                    "native_minus20_over_minus40": ratio,
                    "observed_minus20_over_minus40": observed[-20] / observed[-40],
                    "sensitivity": alternate,
                }
            )
    return {
        "model": "cells.model.resolved_pump_tissue@3",
        "law": LAW,
        "gate_clamps": 181,
        "test_pulse_samples": SAMPLES,
        "studies": results,
    }


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    print(json.dumps(run(), indent=2, allow_nan=False))
