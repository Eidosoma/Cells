"""Device row checks on a composite with an operator's own ledger (water@1's OsmoticWater).

docs/WINDOW_DEVICE_CHECKS_DESIGN.md §9.3–§9.6, conditions C1 and C2 for a composition. Its
device diagnostics list the operator's own ledger before the energy and charge ratios, and its
host diagnostics after them, so a device-decided window must report them in the host's order.
Windows the device decides and windows it hands back merge into one run's diagnostics. Every
array stays host mode's, bitwise.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution import row_checks
from cells.execution.errors import NumericalError, message_head
from cells.execution.windows import WindowPolicy, run_windowed
from cells.registry.models import get_model
from tests.window_row_check_fixtures import assert_agreement, assert_same_windows, windows
from validation.tissue import composite_crossrev as crossrev

WIDTH = 4  # water_sheet's 10 steps: windows of 4, 4 and 2.


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def runs():
    spec = parse_spec(crossrev.worlds()["water_sheet"])
    return spec, windows(spec, WIDTH, "host"), windows(spec, WIDTH, "device")


def test_device_mode_keeps_every_array_and_the_host_order_of_the_diagnostics(runs):
    spec, host, device = runs
    model = get_model(spec.model)
    assert [len(w.times) - 1 for w in host] == [4, 4, 2]
    assert set(host[0].diagnostics) == set(model.DEVICE_DIAGNOSTICS)
    assert list(host[0].diagnostics) != list(model.DEVICE_DIAGNOSTICS)  # The orders differ.
    assert_same_windows(host, device)
    assert assert_agreement(spec, host, device) == len(device)


def test_device_and_host_decided_windows_merge_into_one_run(runs, monkeypatch):
    spec, host, device = runs
    peaks = [max(w.row_checks.ratios.values()) for w in device]
    assert min(peaks) < max(peaks)
    monkeypatch.setattr(row_checks, "HOST_DECIDES_ABOVE", (min(peaks) * max(peaks)) ** 0.5)
    mixed = windows(spec, WIDTH, "device")
    assert {w.row_checks.decided_by for w in mixed} == {"device", "host"}
    assert_same_windows(host, mixed)
    whole_host = run_windowed(spec, WindowPolicy(WIDTH, "checkpoints"))
    whole = run_windowed(spec, WindowPolicy(WIDTH, "checkpoints", "device"))
    assert list(whole.diagnostics) == list(whole_host.diagnostics)
    handed = sum(w.row_checks.decided_by == "host" for w in mixed)
    assert whole.resources["row_checks"]["host_decided"] == {"failed": 0, "above_band": handed}


def test_composite_check_values_layout_reuse_single_own_ledgers_and_deferred_history(
    runs, monkeypatch
):
    """Profile #8/#9 regression on water_sheet: layout= skips initial_values, own_ledgers runs
    once per row (not 3x), planted own-ledger failures match identically, and run_windowed
    defers full host history cleanly while falling back on monkeypatched observe_history."""
    from cells.operators import osmotic_water

    spec, host, _ = runs
    model = get_model(spec.model)
    w0 = host[0]
    host_layout = type(w0.final.layout)(*(np.asarray(v) for v in w0.final.layout))
    steps = np.arange(len(w0.times))

    comp = model.composition
    init_calls = 0
    orig_init = comp.initial_values

    def counting_init(s):
        nonlocal init_calls
        init_calls += 1
        return orig_init(s)

    wl_calls = 0
    orig_wl = osmotic_water.water_ledgers

    def counting_wl(*args, **kwargs):
        nonlocal wl_calls
        wl_calls += 1
        return orig_wl(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comp, "initial_values", counting_init)
        patch.setattr(osmotic_water, "water_ledgers", counting_wl)
        diag_reused = model.check_values(w0.history, spec, steps=steps, layout=host_layout)
        assert init_calls == 0
        # 1 call per row inside ledger_terms (instead of 3x across ledger_terms/_own_failures/diag).
        assert wl_calls == len(w0.times)
        diag_default = model.check_values(w0.history, spec, steps=steps)
        assert init_calls == 1
    assert diag_reused == diag_default

    # Planted own-ledger failure raises identical NumericalError with layout= and single-pass check.
    bad_vol = np.array(w0.history.volume_increment_pL, copy=True)
    bad_vol[-1, 0] += 1.0
    bad_hist = w0.history._replace(volume_increment_pL=bad_vol)
    with pytest.raises(NumericalError) as exc_reused:
        model.check_values(bad_hist, spec, steps=steps, layout=host_layout)
    with monkeypatch.context() as patch:
        # Force fallback path (_own_ledgers instance-patched) to compare exact error message.
        patch.setattr(comp, "_own_ledgers", comp._own_ledgers)
        with pytest.raises(NumericalError) as exc_fallback:
            model.check_values(bad_hist, spec, steps=steps)
    assert str(exc_reused.value) == str(exc_fallback.value)

    # Profile #9: run_windowed (observations, device) matches full bitwise with less host history.
    rw_full = run_windowed(spec, WindowPolicy(WIDTH, "full", "device"))
    rw_obs = run_windowed(spec, WindowPolicy(WIDTH, "observations", "device"))
    assert rw_obs.diagnostics == rw_full.diagnostics
    assert rw_obs.resources["row_checks"] == rw_full.resources["row_checks"]
    assert rw_obs.resources["validated_observations"] == rw_full.resources["validated_observations"]
    for a, b in zip(rw_obs.final.state, rw_full.final.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert (
        rw_obs.resources["peak_host_history_bytes"] < rw_full.resources["peak_host_history_bytes"]
    )

    # Monkeypatched observe_history must disable deferred history and receive every row.
    seen_lens = []
    orig_obs = model.observe_history

    def spy_obs(times, history, layout, requested, definition):
        seen_lens.append((len(times), len(history.amount_increment)))
        return orig_obs(times, history, layout, requested, definition)

    with monkeypatch.context() as patch:
        patch.setattr(model, "observe_history", spy_obs)
        run_windowed(spec, WindowPolicy(WIDTH, "observations", "device"))
    assert seen_lens == [(5, 5), (5, 5), (3, 3)]

    # @functools.wraps class/module patches must fail closed; unpatched @3 InnerImplementation
    # activates deferred history; instance-patched comp._ledgers disables reuse_own.
    import functools

    from cells.execution.windows import _can_defer_host_history
    from cells.models import pump_composite, surface_pump_v3

    orig_comp_obs = pump_composite.Composition.observe_history

    @functools.wraps(orig_comp_obs)
    def wrapped_comp_obs(self, *args, **kwargs):
        return orig_comp_obs(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pump_composite.Composition, "observe_history", wrapped_comp_obs)
        assert not _can_defer_host_history(spec, model)

    v3_spec = parse_spec(crossrev.replication_worlds()["linear_norton"])
    v3_model = get_model(v3_spec.model)
    assert isinstance(v3_model, surface_pump_v3.InnerImplementation)
    assert _can_defer_host_history(v3_spec, v3_model)
    orig_v3_obs = surface_pump_v3.observe_history

    @functools.wraps(orig_v3_obs)
    def wrapped_v3_obs(*args, **kwargs):
        return orig_v3_obs(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(surface_pump_v3, "observe_history", wrapped_v3_obs)
        assert not _can_defer_host_history(v3_spec, v3_model)

    ledgers_calls = 0
    orig_ledgers = comp._ledgers

    def counting_ledgers(*args, **kwargs):
        nonlocal ledgers_calls
        ledgers_calls += 1
        return orig_ledgers(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(comp, "_ledgers", counting_ledgers)
        model.check_values(w0.history, spec, steps=steps, layout=host_layout)
    assert ledgers_calls == len(w0.times)


@pytest.mark.skipif(os.environ.get("CELLS_TEST_GPU") != "1", reason="explicit CUDA G3 test")
def test_gpu_composite_gj_line_and_planted_total_fault_on_cuda(monkeypatch):
    """G3 on L4 GPU: GJ-N1 line under FR-17 sparse solver keeps bitwise arrays, <= 1e-12 total
    spread, mixed host/device band merge, and refuses a planted +2x atol single-cell total fault
    identically on host and L4 device."""
    from validation.gap_junction_tissue import neither

    dt = neither.step(1e-13, 2)
    raw = neither.coupled_world(1e-13, neither.STAGE1_END_UNITS, end=12 * dt, shape="line")
    raw["execution"]["field_solver"] = (
        "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"
    )
    raw["execution"]["backend"] = "gpu"
    spec = parse_spec(raw)
    model = get_model(spec.model)
    host, device = windows(spec, 4, "host"), windows(spec, 4, "device")
    assert_same_windows(host, device)
    _, p = model.initial_values(spec)
    p_np = type(p)(*(np.asarray(v) for v in p))
    constants = model.device_check_constants(spec)
    for w_dev in device:
        first = w_dev.final.step_index - (len(w_dev.times) - 1)
        hist = type(w_dev.history)(*(np.asarray(v) for v in w_dev.history))
        host_total_ratio = 0.0
        t_idx = model.DEVICE_CHECKS[1:-1].index("total")
        for k in range(len(w_dev.times)):
            row = type(hist)(*(v[k] for v in hist))
            b = model.balances(row, p_np)
            _, bnds = model.ledger_limits(
                row,
                p_np,
                np.asarray(constants.material_atol),
                np.asarray(constants.energy_rtol),
                steps=first + k,
                magnitudes=model.magnitudes(row, p_np, xp=np),
                xp=np,
            )
            mag = np.abs(np.asarray(b["total"]))
            host_total_ratio = max(
                host_total_ratio, float(np.max(np.where(mag == 0, 0.0, mag / bnds[t_idx])))
            )
        assert abs(host_total_ratio - w_dev.row_checks.ratios["total"]) <= 1e-12
    # Mixed host/device band merge works cleanly on GPU.
    peaks = [max(w.row_checks.ratios.values()) for w in device]
    assert min(peaks) < max(peaks)
    monkeypatch.setattr(row_checks, "HOST_DECIDES_ABOVE", (min(peaks) * max(peaks)) ** 0.5)
    mixed = windows(spec, 4, "device")
    assert {w.row_checks.decided_by for w in mixed} == {"device", "host"}
    assert_same_windows(host, mixed)
    # Planted +2x bound single-cell total fault on row 1 refused identically on host and L4 device.
    hist0 = type(host[0].history)(*(np.asarray(v) for v in host[0].history))
    row0 = type(hist0)(*(v[0] for v in hist0))
    row1 = type(hist0)(*(v[1] for v in hist0))
    t_idx = model.DEVICE_CHECKS[1:-1].index("total")
    _, bnds1 = model.ledger_limits(
        row1,
        p_np,
        np.asarray(constants.material_atol),
        np.asarray(constants.energy_rtol),
        steps=1,
        magnitudes=model.magnitudes(row1, p_np, xp=np),
        xp=np,
    )
    bad_di = np.array(row1.amount_increment, copy=True)
    bad_di[0, 12] += 2.0 * float(np.asarray(bnds1[t_idx])[0])
    bad_row1 = row1._replace(amount_increment=bad_di)
    with pytest.raises(NumericalError) as exc:
        model.check_values(
            type(hist0)(*(np.asarray(v)[None] for v in bad_row1)), spec, steps=[1]
        )
    assert message_head(str(exc.value)) in (
        "Resolved pump accounting failed: local",
        "Resolved pump accounting failed: total",
    )
    p_dev = jax.tree.map(jnp.asarray, p_np)
    c_dev = jax.tree.map(jnp.asarray, constants)
    failed, _, _ = jax.jit(
        lambda a, b: model.device_checks(a, b, p_dev, c_dev, jnp.int64(1), margins=True)
    )(jax.tree.map(jnp.asarray, row0), jax.tree.map(jnp.asarray, bad_row1))
    assert bool(np.asarray(failed)[1 + t_idx])
