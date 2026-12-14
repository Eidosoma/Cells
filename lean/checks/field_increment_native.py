"""FR-84 native increment energy and a sealed moving-port restage on CPU."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from field_increment import CASES, arithmetic, reference
from moving_port_inventory import fixture

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.laws.electrochemistry import R
from cells.numerics import continuum_grid as grid
from cells.operators import continuum_field_exchange as exchange
from cells.records.continuum_replay import ContinuumReplayRecorder
from cells.registry.models import get_model
from tests.unit.test_spatial_replay_recorder import _continuum_metadata


def initial_record(mode):
    """Only the storage declaration differs between these two initial frames."""
    raw = fixture().to_dict()
    raw["model"]["operators"][0]["grid"]["storage_mode"] = mode
    spec = parse_spec(raw)
    state, _ = get_model(spec.model).initial_values(spec)
    with TemporaryDirectory() as tmp:
        try:
            with ContinuumReplayRecorder(
                Path(tmp) / "out", spec, metadata=_continuum_metadata()
            ) as recorder:
                recorder.record_initial(0.0, state)
        except AttributeError as exc:
            if exc.name != "field_amount_fmol":
                raise
            return dict(recorded=False, error=str(exc))
    return dict(recorded=True)


def rates(xp):
    # At exact unit concentration the ideal energy is minimal for any baseline.
    probes = list(CASES)
    for num in (173, 178, 346, 356, 384):
        b = num / 256
        d = 1 - b
        for sign in (-1, 1):
            probes.append(
                (f"unit_{num}_{sign}", b, d, math.nextafter(d, sign * math.inf), 1.0, 1.0)
            )
    inputs = np.asarray([case[1:] for case in probes]).T

    def evaluate(b, d, e, v, scale):
        native = grid.ideal_dF_increment_change_pJ(b, d, e, v, 300.0, xp=xp)
        centered = arithmetic(b, d, e, v, scale, xp=xp)[-1]
        return scale * native / (0.3 * R), centered, grid._log_conc_increment(b, d, v, xp=xp)

    run = evaluate if xp is np else jax.jit(evaluate)
    observed = np.asarray(run(*map(xp.asarray, inputs)))
    assert np.isfinite(observed).all()
    results = []
    for (name, *params), (actual, centered, log) in zip(probes, observed.T, strict=True):
        ref = reference(params)
        assert math.isclose(centered, ref, rel_tol=1e-13, abs_tol=0.0)
        results.append(
            dict(
                case=name,
                reference=ref,
                actual=float(actual),
                log_initial=float(log),
                centered=float(centered),
                agrees=math.isclose(actual, ref, rel_tol=1e-13),
            )
        )
    return results


def moving(xp):
    raw = fixture().to_dict()
    op_raw = raw["model"]["operators"][0]
    op_raw["grid"]["storage_mode"] = "increment"
    op_raw["species"][0]["initial"]["concentration_mM"] = 55000.0
    for port in raw["model"]["extracellular"]:
        port["initial_amount_fmol"]["S"] = 55000.0
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    op = model.operators[0]
    assert float(p.field_baseline_amount_fmol[0]) == 55000.0
    species = int(p.field_species_rows[0])
    slot = int(p.field_port_outside_slots[0])
    event, half = op.event, op.half_step
    energy = exchange._grid_energy_residual_increment
    if xp is jnp:
        event, half, energy = [jax.jit(f, static_argnames=("xp",)) for f in (event, half, energy)]
        state, p = jax.tree.map(jnp.asarray, (state, p))
    controls = control_values(spec, [i * 0.01 for i in range(6)])
    change = 2**-40
    rows = []
    for i in range(6):
        u = type(controls)(*(xp.asarray(x[i]) for x in controls))
        state, ok = event(state, u, p, xp=xp)
        assert bool(ok)
        staged = float(state.extracellular_amount_increment[species, slot])
        if i % 2 == 0:
            assert staged == [0.0, -27500.0, change][i // 2]
        state, ok = half(state, 0.005, u, p, xp=xp)
        assert bool(ok)
        # Secrete a sub-ULP amount at the first site before sharing a different voxel.
        if i == 0:
            ext = np.array(state.extracellular_amount_increment)
            cells = np.array(state.amount_increment)
            ext[species, slot] += change
            cells[species, 0] -= change
            state = state._replace(
                extracellular_amount_increment=xp.asarray(ext), amount_increment=xp.asarray(cells)
            )
        state, ok = half(state, 0.005, u, p, xp=xp)
        assert bool(ok)
        pending = float(state.field_interval_uptake_fmol[0, 0])
        delta = np.asarray(state.field_amount_increment_fmol).flatten()
        assert np.array_equal(delta, [change if i >= 1 else 0.0, 0.0, 0.0, 0.0])
        assert delta.sum() + float(state.amount_increment[species, 0]) - pending == 0
        residual = float(energy(state, p, xp=xp))
        if i % 2:
            assert abs(residual) <= 1e-23
        rows.append(
            dict(
                step=i + 1,
                staged_fmol=staged,
                pending_fmol=pending,
                grid_change_fmol=float(delta[0]),
                residual_pJ=residual,
            )
        )
    assert 55000.0 + change == 55000.0
    return rows


if __name__ == "__main__":
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    out = {
        k: dict(energy=rates(xp), ports=moving(xp)) for k, xp in (("numpy", np), ("jax_cpu", jnp))
    }
    energy_ok = all(r["agrees"] for a in out.values() for r in a["energy"])
    frames = {mode: initial_record(mode) for mode in ("total", "increment")}
    frame_ok = all(t["recorded"] for t in frames.values())
    print(
        json.dumps(
            dict(operators=out, frames=frames, energy_ok=energy_ok, frames_ok=frame_ok),
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(int(not (energy_ok and frame_ok)))
