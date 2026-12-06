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
    if min(peaks) < max(peaks):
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
