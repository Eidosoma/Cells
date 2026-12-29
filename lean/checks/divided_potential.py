"""Fixed-increment derivative of the ideal chemical potential secant on CPU.

n and dn are in fmol, V in pL and standard in pJ/fmol. The independent
reference differences endpoint energies and endpoint chemical potentials.
For each input the two AD modes vary only the initial amount.
"""

import json
import math
import sys
from decimal import Decimal as D
from decimal import localcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp

from cells.laws.electrochemistry import R
from cells.operators import species_reactions as sr

RT = 1e-3 * R * 310.0
SLOPE_RTOL = 1e-13
VALUE_ATOL = 2e-12


def cases():
    yield "unchanged", 1.0, 0.0, 2.0, 0.0
    yield "withdrawal", 1.0, -0.5, 2.0, 0.0
    yield "small_increment", 1.0, 2.0**-24, 2.0, 0.0
    yield "unit", 1.0, 1.0, 1.0, 10.0
    yield "large_control", 1.0, 5e307, 1.0, 10.0
    # RT/dn crosses the smallest normal while the *final* slope stays normal.
    boundary = math.ldexp(RT, 1022)
    yield "last_normal_factor", 1.0, boundary, 1.0, 10.0
    yield "next_increment", 1.0, math.nextafter(boundary, math.inf), 1.0, 10.0
    large = math.ldexp(1.5, 1023)
    yield "large_increment", 1.0, large, 1.0, 10.0
    yield "overflowing_ratio", 0.5, large, 1.0, 10.0
    yield "small_start", 2.0**-1000, large, 1.0, 10.0
    # All three have the same endpoint concentrations and finite row energies.
    for power in (-500, 0, 1018):
        scale = 2.0**power
        yield f"same_concentrations_{power}", scale, 48 * scale, 16 * scale, 0.0


def reference(n, dn, v, standard):
    a, d, cap, mu, rt = map(D.from_float, (n, dn, v, standard, RT))
    b = a + d
    assert min(a, b, cap, rt) > 0

    def potential(x):
        return rt * (x / cap).ln() + mu

    if d == 0:
        return float(potential(a)), float(rt / a)
    va, vb = potential(a), potential(b)
    energy_difference = b * (vb - rt) - a * (va - rt)
    return float(energy_difference / d), float((vb - va) / d)


def potential(n, dn, v, standard):
    net = SimpleNamespace(volume=v[None], RT=RT, standard_pJ=standard[None])
    return sr.divided_potential(n[None, None], dn[None, None], net, xp=jnp, subnormal_safe=True)[
        0, 0
    ]


@jax.jit
def read(n, dn, v, standard):
    args = (n, dn, v, standard)
    return potential(*args), jax.jacfwd(potential)(*args), jax.jacrev(potential)(*args)


def finite(x):
    return x if math.isfinite(x) else None


def check(label, n, dn, v, standard):
    value, slope = reference(n, dn, v, standard)
    assert math.isfinite(value) and sys.float_info.min <= slope < math.inf
    actual, fwd, rev = map(float, read(n, dn, v, standard))
    value_ok = math.isclose(actual, value, rel_tol=0.0, abs_tol=VALUE_ATOL)
    # No absolute floor. A zero must fail even for a very small expected value.
    fwd_ok, rev_ok = (math.isclose(x, slope, rel_tol=SLOPE_RTOL, abs_tol=0.0) for x in (fwd, rev))
    return dict(
        label=label,
        n_fmol=n,
        dn_fmol=dn,
        dn_hex=dn.hex(),
        volume_pL=v,
        standard_pJ_per_fmol=standard,
        reference=value,
        actual=finite(actual),
        expected_slope=slope,
        forward=finite(fwd),
        reverse=finite(rev),
        value_ok=value_ok,
        forward_ok=fwd_ok,
        reverse_ok=rev_ok,
        passed=value_ok and fwd_ok and rev_ok,
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]), localcontext() as ctx:
        ctx.prec = 800
        rows = [check(*case) for case in cases()]
    passed = all(row["passed"] for row in rows)
    print(
        json.dumps(
            dict(
                rt_pJ_per_fmol=RT,
                value_atol_pJ_per_fmol=VALUE_ATOL,
                slope_unit="pJ/fmol^2",
                slope_rtol=SLOPE_RTOL,
                slope_atol=0.0,
                rows=rows,
                passed=passed,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(0 if passed else 1)
