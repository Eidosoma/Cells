"""Unit and guarded live-GPU tests for the periodic cube-contact continuum operator.

Cold CPU runtime: ~4.5 s (Tier 1).
Reason: validates PeriodicCubeContactSpec schema/refusals, exact 1D/3D periodic
cube heat kernel symmetry & wrap invariance, host C++17 (g++) parity of the
production real-space kernel math vs Python CPU reference (< 1e-15), multi-step
CPU mass conservation & mode separation (SHARED / FOCAL_SELF / FOCAL_MATCHED),
batched M-chamber equivalence, and spectrum checkpointing; includes guarded
live-GPU tests (skipped cleanly when CUDA_VISIBLE_DEVICES="" or no GPU).
"""

from __future__ import annotations

import ctypes as ct
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cells.execution.cuda_fused.periodic_contact import (
    PeriodicContactError,
    PeriodicCubeContactCpu,
    PeriodicCubeContactGpu,
    PeriodicCubeContactMode,
    PeriodicCubeContactSpec,
    _eval_short_lag_kernels_dd,
    _ldexp_safe,
    _td_div_td_rn,
    _td_peer_offer_rn_scalar,
    _td_to_f64_rn,
    antiderivative_1d,
    audit_periodic_contact_conservation,
    build_gauss_legendre_nodes,
    build_gauss_legendre_nodes_dd,
    compile_periodic_contact_library,
    cube_heat_kernel_1d,
    decode_pcc_error,
    eval_self_lag0_kernel,
    eval_short_lag_kernels,
)
from cells.execution.cuda_fused.toolchain import (
    find_toolchain,
    has_cuda_gpu,
    has_cuda_toolchain,
)

_KERNEL_CU = (
    Path(__file__).resolve().parents[2]
    / "src/cells/execution/cuda_fused/kernels/periodic_cube_contact.cu"
)


def _base_spec(**overrides: object) -> PeriodicCubeContactSpec:
    kwargs: dict[str, object] = {
        "box_lengths_um": (20.0, 20.0, 16.0),
        "cube_side_um": 2.0,
        "diffusivity_um2_s": 500.0,
        "dt_s": 0.0125,
        "background_conc_uM": 15.0,
        "n_bodies": 4,
        "mode": "shared",
        "gl_inner_nodes": 24,
        "gl_outer_nodes": 12,
        "k_max": 3,
        "n_chambers": 1,
    }
    kwargs.update(overrides)
    return PeriodicCubeContactSpec.create(**kwargs)  # type: ignore[arg-type]


# ===========================================================================
# 1. Spec Validation, Serialization & Fingerprinting
# ===========================================================================


class TestPeriodicCubeContactSpec:
    def test_create_roundtrip_and_sha256_stability(self) -> None:
        s1 = _base_spec(mode=PeriodicCubeContactMode.FOCAL_MATCHED, n_chambers=2)
        assert s1.mode == "focal_matched"
        assert s1.mode_enum == PeriodicCubeContactMode.FOCAL_MATCHED
        assert s1.is_focal is True
        assert s1.box_volume_um3 == pytest.approx(20.0 * 20.0 * 16.0)
        assert s1.mode_dims() == (7, 7, 7)
        assert s1.n_modes == 343
        assert s1.spectrum_shape == (2, 4, 7, 7, 7)
        assert s1.deficit_shape == (2, 4)

        d = s1.to_dict()
        s2 = PeriodicCubeContactSpec.from_dict(d)
        assert s2 == s1
        assert s2.sha256 == s1.sha256
        assert s1.short_lag_precision == "double_double"

        # Finding B: short_lag_precision roundtrip, distinct fingerprint, and fail-closed refusals
        for prec in ("double_double", "auto", "fp64"):
            sp_p = _base_spec(short_lag_precision=prec)
            assert sp_p.short_lag_precision == prec
            sp_rt = PeriodicCubeContactSpec.from_dict(sp_p.to_dict())
            assert sp_rt == sp_p and sp_rt.sha256 == sp_p.sha256
        assert _base_spec(short_lag_precision="auto").sha256 != _base_spec().sha256
        assert _base_spec(short_lag_precision="fp64").sha256 != _base_spec().sha256
        for bad_prec in ("fp32", "single", "", True, 0):
            with pytest.raises(ValueError, match="short_lag_precision"):
                _base_spec(short_lag_precision=bad_prec)
        with pytest.raises(ValueError, match="short_lag_precision"):
            PeriodicCubeContactCpu(_base_spec(), short_lag_precision="invalid")

    def test_cutoff_resolution_modes(self) -> None:
        # Tolerance-driven automatic cutoff
        s_tol = _base_spec(k_max=None, mode_cutoff_tol=1e-12)
        kx, ky, kz = s_tol.resolved_harmonic_cutoffs()
        assert kx == ky >= kz >= 1

        # Explicit anisotropic harmonic cutoff
        s_hc = _base_spec(k_max=None, harmonic_cutoff=(4, 3, 2))
        assert s_hc.resolved_harmonic_cutoffs() == (4, 3, 2)
        assert s_hc.mode_dims() == (9, 7, 5)

        # Explicit spatial frequency cutoff
        s_sf = _base_spec(k_max=None, spatial_freq_cutoff_inv_um=0.25)
        assert s_sf.resolved_harmonic_cutoffs() == (5, 5, 4)

    @pytest.mark.parametrize(
        "bad_overrides",
        [
            {"box_lengths_um": (0.0, 20.0, 16.0)},
            {"box_lengths_um": (20.0, -1.0, 16.0)},
            {"box_lengths_um": (math.nan, 20.0, 16.0)},
            {"cube_side_um": 0.0},
            {"cube_side_um": 16.0},  # must be strictly < min(box)
            {"cube_side_um": 18.0},
            {"diffusivity_um2_s": 0.0},
            {"dt_s": -0.01},
            {"background_conc_uM": 0.0},
            {"n_bodies": 0},
            {"n_bodies": True},
            {"n_chambers": 0},
            {"mode": "invalid_mode"},
            {"gl_inner_nodes": 4},
            {"gl_outer_nodes": 4},
            {"mode_cutoff_tol": 0.0},
            {"mode_cutoff_tol": 1.0},
            {"k_max": -1},
            {"k_max": 3, "harmonic_cutoff": (3, 3, 3)},
            {"k_max": 3, "spatial_freq_cutoff_inv_um": 0.2},
            {"k_max": None, "harmonic_cutoff": (-1, 2, 2)},
            {"k_max": None, "spatial_freq_cutoff_inv_um": -0.1},
        ],
    )
    def test_fail_closed_spec_refusals(self, bad_overrides: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            _base_spec(**bad_overrides)

    def test_error_decoder(self) -> None:
        assert "Success" in decode_pcc_error(0)
        assert "non-positive" in decode_pcc_error(-20).lower()
        assert "CUDA runtime error" in decode_pcc_error(-1002)


# ===========================================================================
# 2. Exact Kernel Math, Symmetry, Periodic Wrap & Host C++17 Parity
# ===========================================================================


class TestPeriodicCubeContactKernelMath:
    def test_quadrature_normalization_and_1d_kernel_integral(self) -> None:
        nodes = build_gauss_legendre_nodes(500.0, 0.0125, 40, 12)
        assert float(np.sum(nodes[:, 1])) == pytest.approx(0.5, abs=1e-14)
        assert float(np.sum(nodes[:, 2])) == pytest.approx(1.0, abs=1e-14)

        # Verify 1D periodic cube heat kernel integrates to 1 over [-L/2, L/2]
        # (including wide-cube regime W > L/2!)
        for period, width, b in [(20.0, 2.0, 3.5), (5.0, 3.0, 1.8)]:
            xs, ws = np.polynomial.legendre.leggauss(96)
            pts = 0.5 * period * xs
            wts = 0.5 * period * ws
            vals = np.array([cube_heat_kernel_1d(abs(x), b, width, period) for x in pts])
            assert float(np.dot(wts, vals)) == pytest.approx(1.0, abs=1e-13)

        # Direct public cube_heat_kernel_1d wraps d > period/2 cleanly and validates inputs
        k_wrap_ref = cube_heat_kernel_1d(0.5, 0.25, 2.0, 20.0)
        assert abs(cube_heat_kernel_1d(19.5, 0.25, 2.0, 20.0) - k_wrap_ref) < 1e-15
        assert abs(cube_heat_kernel_1d(-20.5, 0.25, 2.0, 20.0) - k_wrap_ref) < 1e-15
        with pytest.raises(ValueError):
            cube_heat_kernel_1d(0.5, -1.0, 2.0, 20.0)
        with pytest.raises(ValueError):
            cube_heat_kernel_1d(0.5, 1.0, 20.0, 20.0)

        # D576 Tier 1: Composite multi-panel GL keeps exact [52, 3] ABI at default (40, 12)
        # and achieves < 1e-12 relative error vs adaptive scipy.integrate.quad down to
        # w = 0.01 um (eliminating both small-width near-depletion sign flips).
        from scipy import integrate

        box_sw = (20.0, 20.0, 16.0)
        b_max_sw = math.sqrt(4.0 * 500.0 * 0.0125)
        for w_sw in (2.0, 0.1, 0.01):
            nodes_sw = build_gauss_legendre_nodes(
                500.0, 0.0125, 40, 12, cube_side_um=w_sw, box_lengths_um=box_sw
            )
            assert nodes_sw.shape == (52, 3)
            assert float(np.sum(nodes_sw[:, 1])) == pytest.approx(0.5, abs=1e-13)
            assert float(np.sum(nodes_sw[:, 2])) == pytest.approx(1.0, abs=1e-13)
            spec_sw = _base_spec(
                box_lengths_um=box_sw,
                cube_side_um=w_sw,
                diffusivity_um2_s=500.0,
                dt_s=0.0125,
                background_conc_uM=100.0,
                n_bodies=1,
                mode="focal_self",
                gl_inner_nodes=40,
                gl_outer_nodes=12,
                k_max=0,
            )
            k0_sw, k1_sw = eval_short_lag_kernels((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), spec_sw)
            pts_sw = [
                p
                for p in (
                    (w_sw / (6.0 * b_max_sw)) ** 2,
                    (w_sw / b_max_sw) ** 2,
                    (2.0 * w_sw / b_max_sw) ** 2,
                    0.01,
                    0.1,
                )
                if 0.0 < p < 1.0
            ]

            def _k3_sw(s_val: float, w_cur: float = w_sw) -> float:
                b_cur = b_max_sw * math.sqrt(s_val)
                kx = cube_heat_kernel_1d(0.0, b_cur, w_cur, box_sw[0])
                kz = cube_heat_kernel_1d(0.0, b_cur, w_cur, box_sw[2])
                return kx * kx * kz

            r0_sw, _ = integrate.quad(
                lambda s: (1.0 - s) * _k3_sw(s),
                0.0,
                1.0,
                points=pts_sw,
                epsabs=0.0,
                epsrel=1e-13,
                limit=400,
            )
            r1a_sw, _ = integrate.quad(
                lambda s: s * _k3_sw(s),
                0.0,
                1.0,
                points=pts_sw,
                epsabs=0.0,
                epsrel=1e-13,
                limit=400,
            )
            r1b_sw, _ = integrate.quad(
                lambda s: (2.0 - s) * _k3_sw(s), 1.0, 2.0, epsabs=0.0, epsrel=1e-13, limit=200
            )
            r1_sw = r1a_sw + r1b_sw
            assert abs(k0_sw - r0_sw) / r0_sw < 1e-12
            assert abs(k1_sw - r1_sw) / r1_sw < 1e-12

            # Verify both small-width near-depletion sign flips are eliminated on CPU
            # (0.1 um false accept under old single-panel GL; 0.01 um false refusal)
            if w_sw in (0.1, 0.01):
                debit_ref = r0_sw + r1_sw
                pos1_sw = np.zeros((1, 3), dtype=np.float64)
                for mult, expect_pos in ((1.0 - 5e-7, False), (1.0 + 1e-4, True)):
                    spec_flip = _base_spec(
                        box_lengths_um=box_sw,
                        cube_side_um=w_sw,
                        diffusivity_um2_s=500.0,
                        dt_s=0.0125,
                        background_conc_uM=debit_ref * mult,
                        n_bodies=1,
                        mode="focal_self",
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                    )
                    with PeriodicCubeContactCpu(spec_flip) as s_fl:
                        s_fl.step(pos1_sw, [1.0])
                        if expect_pos:
                            c_fl = s_fl.offer(pos1_sw).item()
                            assert c_fl > 0.0
                            assert abs(c_fl - debit_ref * (mult - 1.0)) / debit_ref < 1e-12
                        else:
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                s_fl.offer(pos1_sw)

        # D578: Double-double GL node table (all 3 columns have low words) + quadrature
        # accuracy across ultra-small (0.005 um), wide (0.8*L, 0.99*L), and anisotropic
        # (5, 20, 100) geometries (W = 0.10, 0.50, 1.0 um) at default (40, 12) nodes.
        for box_g, w_g, d_g, dt_g, tol_g in (
            ((20.0, 20.0, 16.0), 0.005, 500.0, 0.0125, 1e-12),
            ((1.0, 1.0, 1.0), 0.80, 1.0, 0.02, 1e-12),
            ((1.0, 1.0, 1.0), 0.99, 1.0, 0.02, 1e-12),
            ((5.0, 20.0, 100.0), 0.10, 500.0, 0.0125, 2e-10),
            ((5.0, 20.0, 100.0), 0.50, 500.0, 0.0125, 1e-12),
            ((5.0, 20.0, 100.0), 1.0, 500.0, 0.0125, 1e-12),
        ):
            nh_g, nl_g = build_gauss_legendre_nodes_dd(
                d_g, dt_g, 40, 12, cube_side_um=w_g, box_lengths_um=box_g
            )
            assert nh_g.shape == (52, 3) and nl_g.shape == (52, 3)
            assert np.array_equal(
                nh_g,
                build_gauss_legendre_nodes(
                    d_g, dt_g, 40, 12, cube_side_um=w_g, box_lengths_um=box_g
                ),
            )
            assert np.all(np.isfinite(nl_g))
            assert all(np.any(nl_g[:, col] != 0.0) for col in range(3))
            spec_g = _base_spec(
                box_lengths_um=box_g,
                cube_side_um=w_g,
                diffusivity_um2_s=d_g,
                dt_s=dt_g,
                background_conc_uM=100.0,
                n_bodies=1,
                mode="focal_self",
                gl_inner_nodes=40,
                gl_outer_nodes=12,
                k_max=0,
            )
            k0_g, k1_g = eval_short_lag_kernels((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), spec_g)
            bmax_g = math.sqrt(4.0 * d_g * dt_g)
            ell_g = min(w_g, min(box_g) - w_g)
            pts_g = sorted(
                {
                    p
                    for p in (
                        (ell_g / (6.0 * bmax_g)) ** 2,
                        (ell_g / bmax_g) ** 2,
                        (2.0 * ell_g / bmax_g) ** 2,
                        (w_g / (6.0 * bmax_g)) ** 2,
                        (w_g / bmax_g) ** 2,
                        0.01,
                        0.09,
                        0.25,
                    )
                    if 0.0 < p < 1.0
                }
            )

            def _k3_g(
                s_val: float,
                w_cur: float = w_g,
                b_cur_max: float = bmax_g,
                bx_cur: tuple[float, float, float] = box_g,
            ) -> float:
                b_c = b_cur_max * math.sqrt(s_val)
                kx = cube_heat_kernel_1d(0.0, b_c, w_cur, bx_cur[0])
                ky = kx if bx_cur[1] == bx_cur[0] else cube_heat_kernel_1d(
                    0.0, b_c, w_cur, bx_cur[1]
                )
                kz = (
                    kx
                    if bx_cur[2] == bx_cur[0]
                    else (
                        ky
                        if bx_cur[2] == bx_cur[1]
                        else cube_heat_kernel_1d(0.0, b_c, w_cur, bx_cur[2])
                    )
                )
                return kx * ky * kz

            r0_g, _ = integrate.quad(
                lambda s: (1.0 - s) * _k3_g(s),
                0.0,
                1.0,
                points=pts_g,
                epsabs=0.0,
                epsrel=1e-13,
                limit=400,
            )
            r1a_g, _ = integrate.quad(
                lambda s: s * _k3_g(s),
                0.0,
                1.0,
                points=pts_g,
                epsabs=0.0,
                epsrel=1e-13,
                limit=400,
            )
            r1b_g, _ = integrate.quad(
                lambda s: (2.0 - s) * _k3_g(s), 1.0, 2.0, epsabs=0.0, epsrel=1e-13, limit=200
            )
            r1_g = r1a_g + r1b_g
            assert abs(k0_g - r0_g) / r0_g < tol_g
            assert abs(k1_g - r1_g) / r1_g < tol_g

        # D578 CPU moving half-period (20 ms, d=0.5) regression across (40,12), (80,24), (160,48)
        # and both periodic placements (0.0 -> 0.5 and 0.875 -> 0.375)
        mv_tick = Fraction(1, 1 << 56)
        mv_first = float(Fraction(1, 8) - 8 * mv_tick)
        mv_bg = float.fromhex("0x1.0edcf7c397cfbp-1")
        p0_c = np.array([[0.0, 0.0, 0.0], [0.875, 0.0, 0.0]], dtype=np.float64)
        p1_c = np.array([[0.5, 0.0, 0.0], [0.375, 0.0, 0.0]], dtype=np.float64)
        for inner_c, outer_c in ((40, 12), (80, 24), (160, 48)):
            spec_mv_c = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.875,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=mv_bg,
                n_bodies=2,
                mode="focal_matched",
                gl_inner_nodes=inner_c,
                gl_outer_nodes=outer_c,
                k_max=0,
            )
            with PeriodicCubeContactCpu(spec_mv_c) as s_pos:
                s_pos.step(p0_c, [mv_first, mv_first], matched_totals=mv_first)
                s_pos.step(p0_c, [0.25, 0.25], matched_totals=0.25)
                c_mv = s_pos.step(p1_c, [0.0, 0.0], matched_totals=0.0)
                assert float(c_mv[0]) == float(c_mv[1]) > 0.0
                if inner_c >= 80:
                    assert 7.98778e-19 <= float(c_mv[0]) <= 7.99315e-19
            with PeriodicCubeContactCpu(spec_mv_c) as s_neg:
                s_neg.step(
                    p0_c,
                    [mv_first, mv_first],
                    matched_totals=float(Fraction(1, 8) - 7 * mv_tick),
                )
                s_neg.step(p0_c, [0.25, 0.25], matched_totals=0.25)
                with pytest.raises(PeriodicContactError, match="non-positive"):
                    s_neg.step(p1_c, [0.0, 0.0], matched_totals=0.0)

        # Finding A: Overlapping-cube (0 < d < W) accuracy at default (40, 12) nodes via
        # quartic v-space (b = b_max * v^2, s = v^4) vs 240-node reference (< 1e-12).
        for box_ov, w_ov, d_ov, dt_ov, sep_ov in (
            ((40.0, 40.0, 25.0), 2.0, 915.0, 1.0 / 80.0, (0.083760, 0.298073, 0.080112)),
            ((20.0, 20.0, 16.0), 2.0, 500.0, 0.0125, (1.0, 0.0, 0.0)),
        ):
            sp_ov40 = _base_spec(
                box_lengths_um=box_ov,
                cube_side_um=w_ov,
                diffusivity_um2_s=d_ov,
                dt_s=dt_ov,
                background_conc_uM=100.0,
                n_bodies=2,
                mode="shared",
                gl_inner_nodes=40,
                gl_outer_nodes=12,
                k_max=0,
            )
            sp_ov240 = _base_spec(
                box_lengths_um=box_ov,
                cube_side_um=w_ov,
                diffusivity_um2_s=d_ov,
                dt_s=dt_ov,
                background_conc_uM=100.0,
                n_bodies=2,
                mode="shared",
                gl_inner_nodes=240,
                gl_outer_nodes=48,
                k_max=0,
            )
            k0_ov, k1_ov = eval_short_lag_kernels(sep_ov, (0.0, 0.0, 0.0), sp_ov40)
            r0_ov, r1_ov = eval_short_lag_kernels(sep_ov, (0.0, 0.0, 0.0), sp_ov240)
            assert abs(k0_ov - r0_ov) < 1e-12
            assert abs(k1_ov - r1_ov) / r1_ov < 1e-12

        # D584 Finding 3a: Narrow nonoverlapping gap (W=0.5, d=0.525, g=0.025 um)
        # near depletion, small-gap g/W sweep, GL(80, 24) at W=0.01 um, and O(1)
        # quadrature tolerance hint (excluded from spec.to_dict() / sha256).
        box_ng = (40.0, 40.0, 25.0)
        pos_ng = np.array([[0.0, 0.0, 0.0], [0.525, 0.0, 0.0]], dtype=np.float64)
        q_ng = np.array([1.0, 1.0], dtype=np.float64)
        sp_ng160 = _base_spec(
            box_lengths_um=box_ng,
            cube_side_um=0.5,
            diffusivity_um2_s=915.0,
            dt_s=1.0 / 80.0,
            background_conc_uM=100.0,
            n_bodies=2,
            mode="shared",
            gl_inner_nodes=160,
            gl_outer_nodes=48,
            k_max=0,
        )
        sp_ng40 = replace(sp_ng160, gl_inner_nodes=40, gl_outer_nodes=12)
        sp_ng80 = replace(sp_ng160, gl_inner_nodes=80, gl_outer_nodes=24)
        assert "estimated_short_lag_quadrature_tol" not in sp_ng40.to_dict()
        assert sp_ng40.estimated_short_lag_quadrature_tol < 1e-9
        assert sp_ng80.estimated_short_lag_quadrature_tol <= 1e-14
        r0_ng, r1_ng = eval_short_lag_kernels((0.525, 0.0, 0.0), (0.0, 0.0, 0.0), sp_ng160)
        bmax_ng = math.sqrt(4.0 * 915.0 / 80.0)
        pts_ng = [0.025 / bmax_ng, 0.5 / bmax_ng, 0.1, 0.3]

        def _ng_k3(u_val: float) -> float:
            b_v = bmax_ng * u_val
            return (
                cube_heat_kernel_1d(0.525, b_v, 0.5, 40.0)
                * cube_heat_kernel_1d(0.0, b_v, 0.5, 40.0)
                * cube_heat_kernel_1d(0.0, b_v, 0.5, 25.0)
            )

        q0_ng, _ = integrate.quad(
            lambda u_val: (1.0 - u_val * u_val) * 2.0 * u_val * _ng_k3(u_val),
            0.0,
            1.0,
            points=pts_ng,
            epsabs=1e-15,
            epsrel=1e-13,
            limit=300,
        )
        k0_ng40, k1_ng40 = eval_short_lag_kernels((0.525, 0.0, 0.0), (0.0, 0.0, 0.0), sp_ng40)
        k0_ng80, k1_ng80 = eval_short_lag_kernels((0.525, 0.0, 0.0), (0.0, 0.0, 0.0), sp_ng80)
        assert abs(r0_ng - q0_ng) / q0_ng < 1e-13
        assert abs(k0_ng40 - q0_ng) / q0_ng < 1e-10
        assert abs(k1_ng40 - r1_ng) / r1_ng < 1e-12
        assert abs(k0_ng80 - q0_ng) / q0_ng < 1e-13
        assert abs(k1_ng80 - r1_ng) / r1_ng < 1e-13
        with PeriodicCubeContactCpu(sp_ng160) as c_ng160:
            c_ng160.step(pos_ng, q_ng)
            true_def_ng = 100.0 - float(c_ng160.offer(pos_ng)[0])
        for sp_ng in (sp_ng40, sp_ng80, sp_ng160):
            with PeriodicCubeContactCpu(
                replace(sp_ng, background_conc_uM=true_def_ng - 7.31e-9)
            ) as c_neg:
                assert (
                    c_neg.estimated_short_lag_quadrature_tol
                    == sp_ng.estimated_short_lag_quadrature_tol
                )
                c_neg.step(pos_ng, q_ng)
                with pytest.raises(PeriodicContactError, match="non-positive"):
                    c_neg.offer(pos_ng)
        for sp_ng in (sp_ng40, sp_ng80):
            with PeriodicCubeContactCpu(
                replace(sp_ng, background_conc_uM=true_def_ng + 7.31e-9)
            ) as c_pos:
                c_pos.step(pos_ng, q_ng)
                o_pos = c_pos.offer(pos_ng)
                assert float(o_pos[0]) > 0.0 and abs(float(o_pos[0]) - 7.31e-9) < 1e-12
        for g_frac in (1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.1, 0.2):
            sep_g = (0.5 * (1.0 + g_frac), 0.0, 0.0)
            rg0, rg1 = eval_short_lag_kernels(sep_g, (0.0, 0.0, 0.0), sp_ng80)
            kg0, kg1 = eval_short_lag_kernels(sep_g, (0.0, 0.0, 0.0), sp_ng40)
            assert abs(kg0 - rg0) / rg0 < 1e-10
            assert abs(kg1 - rg1) / rg1 < 1e-12
        sp_w01_40 = replace(sp_ng40, cube_side_um=0.01)
        sp_w01_80 = replace(sp_ng80, cube_side_um=0.01)
        sp_w01_160 = replace(sp_ng160, cube_side_um=0.01)
        assert sp_w01_40.estimated_short_lag_quadrature_tol > 1e-7
        assert sp_w01_80.estimated_short_lag_quadrature_tol < 1e-11
        for frac_w01 in (0.0, 0.5, 1.0, 1.05, 2.0):
            sep_w01 = (0.01 * frac_w01, 0.0, 0.0)
            rw0, rw1 = eval_short_lag_kernels(sep_w01, (0.0, 0.0, 0.0), sp_w01_160)
            kw0, kw1 = eval_short_lag_kernels(sep_w01, (0.0, 0.0, 0.0), sp_w01_80)
            assert abs(kw0 - rw0) / rw0 < 1e-12
            assert abs(kw1 - rw1) / rw1 < 1e-12

        # Finding B (CPU): auto triggers Pass-2 DD at near-zero (0-ULP == double_double)
        # and fp64/auto match double_double to <= 1e-13 uM on safe offers.
        spec_mv_auto = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.875,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=mv_bg,
            n_bodies=2,
            mode="focal_matched",
            gl_inner_nodes=40,
            gl_outer_nodes=12,
            k_max=0,
        )
        with (
            PeriodicCubeContactCpu(spec_mv_auto, short_lag_precision="double_double") as s_dd,
            PeriodicCubeContactCpu(spec_mv_auto, short_lag_precision="auto") as s_au,
        ):
            assert s_dd.short_lag_precision == "double_double"
            assert s_au.short_lag_precision == "auto"
            s_dd.step(p0_c, [mv_first, mv_first], matched_totals=mv_first)
            s_au.step(p0_c, [mv_first, mv_first], matched_totals=mv_first)
            s_dd.step(p0_c, [0.25, 0.25], matched_totals=0.25)
            s_au.step(p0_c, [0.25, 0.25], matched_totals=0.25)
            c_dd = s_dd.step(p1_c, [0.0, 0.0], matched_totals=0.0)
            c_au = s_au.step(p1_c, [0.0, 0.0], matched_totals=0.0)
            assert np.array_equal(c_au, c_dd)
        spec_safe_ov = _base_spec(
            box_lengths_um=(40.0, 40.0, 25.0),
            cube_side_um=2.0,
            diffusivity_um2_s=915.0,
            dt_s=1.0 / 80.0,
            background_conc_uM=100.0,
            n_bodies=2,
            mode="shared",
            gl_inner_nodes=40,
            gl_outer_nodes=12,
            k_max=0,
        )
        p_ov = np.array([[0.0, 0.0, 0.0], [0.083760, 0.298073, 0.080112]], dtype=np.float64)
        with (
            PeriodicCubeContactCpu(spec_safe_ov, short_lag_precision="double_double") as c_s_dd,
            PeriodicCubeContactCpu(spec_safe_ov, short_lag_precision="auto") as c_s_au,
            PeriodicCubeContactCpu(spec_safe_ov, short_lag_precision="fp64") as c_s_fp,
        ):
            for q_step in ([0.2, 0.3], [0.15, 0.25], [0.0, 0.0]):
                o_dd = c_s_dd.step(p_ov, q_step)
                o_au = c_s_au.step(p_ov, q_step)
                o_fp = c_s_fp.step(p_ov, q_step)
                assert np.array_equal(o_au, o_fp)
                assert float(np.max(np.abs(o_fp - o_dd))) <= 1e-13

        # Audit R3 B1 (CPU): "auto" Pass-1 guard catches signed shared cancellation
        # (short_abs), scaled small-W (b_max/W)^2 cancellation (W=1e-4 um, force_dd=False),
        # and extreme small-W (W=1e-6 um, force_dd=True), refusing -20 like DD even where
        # raw "fp64" false-accepts a genuinely negative offer (evaluated at converged GL(160, 48)
        # so quadrature discretization error does not mask the FP64-vs-DD precision boundary).
        for w_b1, p_b1, q_b1 in (
            (
                2.0,
                np.array([[0.0, 0.0, 0.0], [2.0e-5, 0.0, 0.0]], dtype=np.float64),
                np.array([1.0e10, -1.0e10], dtype=np.float64),
            ),
            (1.0e-4, np.zeros((1, 3), dtype=np.float64), np.array([1.0], dtype=np.float64)),
            (1.0e-6, np.zeros((1, 3), dtype=np.float64), np.array([1.0], dtype=np.float64)),
        ):
            spec_b1_ref = _base_spec(
                box_lengths_um=(20.0, 20.0, 16.0),
                cube_side_um=w_b1,
                diffusivity_um2_s=500.0,
                dt_s=0.0125,
                background_conc_uM=1.0e12,
                n_bodies=len(q_b1),
                mode="shared",
                gl_inner_nodes=160,
                gl_outer_nodes=48,
                k_max=0,
            )
            with PeriodicCubeContactCpu(spec_b1_ref) as c_ref:
                c_ref.step(p_b1, q_b1)
                sd_b1, _ = c_ref._eval_short_range_dd(p_b1[None, :, :])
                sf_b1, _, _ = c_ref._eval_short_range_fp64(p_b1[None, :, :])
                s_dd_0 = float(sd_b1[0, 0])
                s_fp_0 = float(sf_b1[0, 0])
            assert s_fp_0 < s_dd_0
            spec_b1 = _base_spec(
                box_lengths_um=(20.0, 20.0, 16.0),
                cube_side_um=w_b1,
                diffusivity_um2_s=500.0,
                dt_s=0.0125,
                background_conc_uM=s_dd_0 - 0.3 * (s_dd_0 - s_fp_0),
                n_bodies=len(q_b1),
                mode="shared",
                gl_inner_nodes=160,
                gl_outer_nodes=48,
                k_max=0,
            )
            with PeriodicCubeContactCpu(spec_b1, short_lag_precision="fp64") as c_fp_only:
                c_fp_only.step(p_b1, q_b1)
                assert float(c_fp_only.offer(p_b1)[0]) > 0.0
            for prec_b1 in ("double_double", "auto"):
                with PeriodicCubeContactCpu(spec_b1, short_lag_precision=prec_b1) as c_b1:
                    c_b1.step(p_b1, q_b1)
                    with pytest.raises(PeriodicContactError, match="non-positive"):
                        c_b1.offer(p_b1)

        # D595 Finding #6 (CPU): near-depletion sign preservation across:
        #   - Cases 1a, 1b: small-W (b_max/W > 60) SHARED adaptive refinement from GL(40, 12)
        #   - Cases 2a, 2b, 2c: wide-cube & anisotropic SHARED analytic map (W > min(L)/2)
        #   - Moving focal (W=0.1, d=0.005) & moving wide-cube focal (W > min(L)/2):
        #     truthful est_tol & near-depletion refinement with base wide-cube table preserved
        #   - Small n_in < 20 (GL(12, 8)): near-depletion refinement
        from cells.execution.cuda_fused.periodic_contact import _quad_refine_stages

        # Base focal wide-cube table keeps its linear-in-u 3-panel schedule (n0 = 5 on [0, u0])
        # for fixed-order Lean proofs, while near-zero offer() refines via cosh-1 stages.
        mv_hi, mv_lo = build_gauss_legendre_nodes_dd(
            1.0, 0.02, 40, 12, cube_side_um=0.875, box_lengths_um=(1.0, 1.0, 1.0),
            off_diagonal=False,
        )
        u0_mv = 0.125 / (6.0 * math.sqrt(0.08))
        assert mv_hi.shape == (52, 3) and mv_lo.shape == (52, 3)
        assert int(np.sum(mv_hi[:40, 0] < u0_mv * math.sqrt(0.08))) == 5
        assert float(np.sum(mv_hi[:, 1] + mv_lo[:, 1])) == pytest.approx(0.5, abs=1e-15)
        assert float(np.sum(mv_hi[:, 2] + mv_lo[:, 2])) == pytest.approx(1.0, abs=1e-15)
        assert spec_mv_auto.estimated_short_lag_quadrature_tol > 1e-12
        assert len(_quad_refine_stages(spec_mv_auto)) >= 1

        d595_shared_cases = (
            ("1a", (40.0, 40.0, 25.0), 0.01, 915.0, 1.0 / 80.0, (0.10, 0.0, 0.0), 1e-8, 40, 12),
            ("1b", (40.0, 40.0, 25.0), 0.005, 915.0, 1.0 / 80.0, (0.00525, 0.0, 0.0), 1e-9, 40, 12),
            ("2a", (1.0, 1.0, 1.0), 0.51, 1.0, 0.02, (0.5, 0.0, 0.0), 1e-9, 40, 12),
            ("2b", (1.0, 1.0, 1.0), 0.875, 1.0, 0.02, (0.005, 0.0, 0.0), 1e-9, 40, 12),
            ("2c", (3.0, 40.0, 40.0), 2.0, 915.0, 1.0 / 80.0, (0.0, 2.05, 0.0), 1e-10, 40, 12),
            ("n12", (40.0, 40.0, 25.0), 0.5, 915.0, 1.0 / 80.0, (0.525, 0.0, 0.0), 1e-10, 12, 8),
        )
        q_pair_d595 = np.array([1.0, 1.0], dtype=np.float64)
        for tag_6, box_6, w_6, d_diff_6, dt_6, sep_6, eps_6, nin_6, nout_6 in d595_shared_cases:
            p_6 = np.array([[0.0, 0.0, 0.0], list(sep_6)], dtype=np.float64)
            sp_ref_6 = _base_spec(
                box_lengths_um=box_6,
                cube_side_um=w_6,
                diffusivity_um2_s=d_diff_6,
                dt_s=dt_6,
                background_conc_uM=100.0,
                n_bodies=2,
                mode="shared",
                gl_inner_nodes=240,
                gl_outer_nodes=64,
                k_max=0,
            )
            with PeriodicCubeContactCpu(sp_ref_6) as c_ref_6:
                c_ref_6.step(p_6, q_pair_d595)
                s_hi_6, s_lo_6 = c_ref_6._eval_short_range_dd(p_6[None, :, :])
                true_def_6 = float(s_hi_6[0, 0] + s_lo_6[0, 0])
            # Verify Case 2c wide-cube anisotropic SHARED converges cleanly at (40,12) & (160,48)
            if tag_6 == "2c":
                sp_2c_40 = replace(sp_ref_6, gl_inner_nodes=40, gl_outer_nodes=12)
                sp_2c_160 = replace(sp_ref_6, gl_inner_nodes=160, gl_outer_nodes=48)
                k0_40, k1_40 = eval_short_lag_kernels((0.0, 0.0, 0.0), sep_6, sp_2c_40)
                k0_160, k1_160 = eval_short_lag_kernels((0.0, 0.0, 0.0), sep_6, sp_2c_160)
                k0_240, k1_240 = eval_short_lag_kernels((0.0, 0.0, 0.0), sep_6, sp_ref_6)
                assert abs(k0_40 - k0_240) / k0_240 < 1e-12
                assert abs(k1_40 - k1_240) / k1_240 < 1e-12
                assert abs(k0_160 - k0_240) / k0_240 < 1e-14
                # Also verify focal ultra-wide-cube n0 cap removal converges without stalling
                sp_2c_foc160 = replace(sp_2c_160, mode="focal_self", n_bodies=1)
                sp_2c_foc240 = replace(sp_ref_6, mode="focal_self", n_bodies=1)
                kf0_160, kf1_160 = eval_short_lag_kernels(
                    (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), sp_2c_foc160
                )
                kf0_240, kf1_240 = eval_short_lag_kernels(
                    (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), sp_2c_foc240
                )
                kf0_ref, kf1_ref = eval_short_lag_kernels(
                    (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), sp_ref_6
                )
                assert abs(kf0_160 - kf0_ref) / kf0_ref < 1e-11
                assert abs(kf0_240 - kf0_ref) / kf0_ref < 1e-12
                assert abs(kf1_160 - kf1_ref) / kf1_ref < 1e-14
                assert abs(kf1_240 - kf1_ref) / kf1_ref < 1e-14
            for prec_6 in ("double_double", "auto"):
                sp_neg_6 = replace(
                    sp_ref_6,
                    gl_inner_nodes=nin_6,
                    gl_outer_nodes=nout_6,
                    background_conc_uM=true_def_6 - eps_6,
                    short_lag_precision=prec_6,
                )
                sp_pos_6 = replace(sp_neg_6, background_conc_uM=true_def_6 + eps_6)
                with PeriodicCubeContactCpu(sp_neg_6) as cn_6:
                    cn_6.step(p_6, q_pair_d595)
                    with pytest.raises(PeriodicContactError, match="non-positive"):
                        cn_6.offer(p_6)
                with PeriodicCubeContactCpu(sp_pos_6) as cp_6:
                    cp_6.step(p_6, q_pair_d595)
                    o_6 = cp_6.offer(p_6)
                    assert float(o_6[0]) > 0.0 and abs(float(o_6[0]) - eps_6) < 0.05 * eps_6

        # Moving focal (W=0.1, d=0.005): est_tol > 1e-10 and near-depletion sign protection
        p_mf0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        p_mf1 = np.array([[0.005, 0.0, 0.0]], dtype=np.float64)
        for mf_mode in ("focal_self", "focal_matched"):
            sp_mf_ref = _base_spec(
                box_lengths_um=(40.0, 40.0, 25.0),
                cube_side_um=0.1,
                diffusivity_um2_s=915.0,
                dt_s=1.0 / 80.0,
                background_conc_uM=100.0,
                n_bodies=1,
                mode=mf_mode,
                gl_inner_nodes=160,
                gl_outer_nodes=48,
                k_max=0,
            )
            with PeriodicCubeContactCpu(sp_mf_ref) as c_mf_ref:
                c_mf_ref.step(p_mf0, [1.0])
                sm_hi, sm_lo = c_mf_ref._eval_short_range_dd(p_mf1[None, :, :])
                true_def_mf = float(sm_hi[0, 0] + sm_lo[0, 0])
            for prec_mf in ("double_double", "auto"):
                sp_mf_neg = replace(
                    sp_mf_ref,
                    gl_inner_nodes=40,
                    gl_outer_nodes=12,
                    background_conc_uM=true_def_mf - 1.0e-11,
                    short_lag_precision=prec_mf,
                )
                assert sp_mf_neg.estimated_short_lag_quadrature_tol > 1e-10
                sp_mf_pos = replace(sp_mf_neg, background_conc_uM=true_def_mf + 1.0e-11)
                with PeriodicCubeContactCpu(sp_mf_neg) as c_mfn:
                    c_mfn.step(p_mf0, [1.0])
                    with pytest.raises(PeriodicContactError, match="non-positive"):
                        c_mfn.offer(p_mf1)
                with PeriodicCubeContactCpu(sp_mf_pos) as c_mfp:
                    c_mfp.step(p_mf0, [1.0])
                    o_mf = c_mfp.offer(p_mf1)
                    assert float(o_mf[0]) > 0.0 and abs(float(o_mf[0]) - 1.0e-11) < 1e-13

        # Moving wide-cube / anisotropic focal (W > min(L)/2, ell >= 0.25*b_max):
        # Panel 0 linear-in-u n0 triggers near-zero refinement at GL(40,12) & GL(80,24).
        d595_focal_wc_cases = (
            ((3.0, 40.0, 40.0), 1.6, 915.0, 0.005, (0.0, 0.2, 0.0), 1e-12, 40, 12),
            ((3.0, 40.0, 40.0), 1.6, 915.0, 0.005, (1.5, 0.0, 0.0), 1e-12, 40, 12),
            ((3.0, 40.0, 40.0), 1.6, 915.0, 0.005, (0.0, 0.2, 0.0), 1e-12, 80, 24),
            ((3.0, 40.0, 40.0), 1.6, 915.0, 0.005, (1.5, 0.0, 0.0), 1e-12, 80, 24),
            ((2.5, 30.0, 30.0), 1.5, 915.0, 0.002, (0.0, 0.05, 0.0), 2e-12, 40, 12),
            ((1.0, 1.0, 1.0), 0.51, 1.0, 0.02, (0.49, 0.0, 0.0), 2e-12, 40, 12),
            ((1.0, 1.0, 1.0), 0.875, 1.0, 0.02, (0.01, 0.0, 0.0), 1e-12, 40, 12),
        )
        for box_fw, w_fw, d_fw, dt_fw, d1_fw, eps_fw, nin_fw, nout_fw in d595_focal_wc_cases:
            p_fw1 = np.array([list(d1_fw)], dtype=np.float64)
            sp_fw_ref = _base_spec(
                box_lengths_um=box_fw,
                cube_side_um=w_fw,
                diffusivity_um2_s=d_fw,
                dt_s=dt_fw,
                background_conc_uM=100.0,
                n_bodies=1,
                mode="shared",
                gl_inner_nodes=240,
                gl_outer_nodes=64,
                k_max=0,
            )
            with PeriodicCubeContactCpu(sp_fw_ref) as c_fw_ref:
                c_fw_ref.step(p_mf0, [1.0])
                sfw_hi, sfw_lo = c_fw_ref._eval_short_range_dd(p_fw1[None, :, :])
                true_def_fw = float(sfw_hi[0, 0] + sfw_lo[0, 0])
            for fw_mode in ("focal_self", "focal_matched"):
                for prec_fw in ("double_double", "auto"):
                    sp_fw_neg = replace(
                        sp_fw_ref,
                        mode=fw_mode,
                        gl_inner_nodes=nin_fw,
                        gl_outer_nodes=nout_fw,
                        background_conc_uM=true_def_fw - eps_fw,
                        short_lag_precision=prec_fw,
                    )
                    assert sp_fw_neg.estimated_short_lag_quadrature_tol > 1e-12
                    assert len(_quad_refine_stages(sp_fw_neg)) >= 1
                    sp_fw_pos = replace(sp_fw_neg, background_conc_uM=true_def_fw + eps_fw)
                    with PeriodicCubeContactCpu(sp_fw_neg) as c_fwn:
                        c_fwn.step(p_mf0, [1.0])
                        with pytest.raises(PeriodicContactError, match="non-positive"):
                            c_fwn.offer(p_fw1)
                    with PeriodicCubeContactCpu(sp_fw_pos) as c_fwp:
                        c_fwp.step(p_mf0, [1.0])
                        o_fw = c_fwp.offer(p_fw1)
                        assert float(o_fw[0]) > 0.0 and abs(float(o_fw[0]) - eps_fw) < 0.05 * eps_fw

    def test_greens_kernel_symmetry_and_periodic_wrap_invariance(self) -> None:
        spec = _base_spec(
            box_lengths_um=(12.0, 10.0, 8.0),
            cube_side_um=2.5,
            gl_inner_nodes=16,
            gl_outer_nodes=8,
        )
        nodes = build_gauss_legendre_nodes(
            spec.diffusivity_um2_s, spec.dt_s, spec.gl_inner_nodes, spec.gl_outer_nodes
        )
        # D578 moving half-period 20 ms DD node table (hi + lo across all 3 columns)
        spec_mv = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.875,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=1.0,
            n_bodies=1,
            mode="focal_matched",
            gl_inner_nodes=40,
            gl_outer_nodes=12,
            k_max=0,
        )
        mv_nh, mv_nl = build_gauss_legendre_nodes_dd(
            1.0, 0.02, 40, 12, cube_side_um=0.875, box_lengths_um=(1.0, 1.0, 1.0)
        )
        mv_k0_ref, mv_k1_ref = _eval_short_lag_kernels_dd(
            (0.5, 0.0, 0.0), (0.0, 0.0, 0.0), spec_mv, nodes=mv_nh, nodes_lo=mv_nl
        )
        rng = np.random.default_rng(20261226)
        pts = rng.uniform(0.0, [12.0, 10.0, 8.0], size=(4, 3))

        for i in range(len(pts)):
            for j in range(len(pts)):
                k0_ij, k1_ij = eval_short_lag_kernels(pts[i], pts[j], spec, nodes=nodes)
                k0_ji, k1_ji = eval_short_lag_kernels(pts[j], pts[i], spec, nodes=nodes)
                assert abs(k0_ij - k0_ji) < 1e-15
                assert abs(k1_ij - k1_ji) < 1e-15
                assert k0_ij >= 0.0 and k1_ij >= 0.0

        # Periodic translation invariance by arbitrary integer box multiples
        pa = pts[0]
        pb = pts[1]
        k0_self_ref, _ = eval_short_lag_kernels(pa, pa, spec, nodes=nodes)
        assert abs(eval_self_lag0_kernel(spec, nodes=nodes) - k0_self_ref) < 1e-15
        k0_ref, k1_ref = eval_short_lag_kernels(pa, pb, spec, nodes=nodes)
        shifts = np.array([[2, -3, 1], [-1, 4, -2], [3, 2, -5]], dtype=np.float64)
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        for sh in shifts:
            k0_s, k1_s = eval_short_lag_kernels(pa + sh * box, pb, spec, nodes=nodes)
            assert abs(k0_s - k0_ref) < 1e-15
            assert abs(k1_s - k1_ref) < 1e-15

    def test_host_cpp17_production_kernel_parity(self) -> None:
        gxx = shutil.which("g++")
        if gxx is None:
            pytest.skip("g++ not available")

        spec = _base_spec(
            box_lengths_um=(14.0, 10.0, 5.0),
            cube_side_um=2.8,  # tests W > Lz/2 image-overlap path too!
            gl_inner_nodes=32,
            gl_outer_nodes=12,
        )
        nodes = build_gauss_legendre_nodes(
            spec.diffusivity_um2_s, spec.dt_s, spec.gl_inner_nodes, spec.gl_outer_nodes
        )
        # D578 moving half-period 20 ms DD node table (hi + lo across all 3 columns)
        spec_mv = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.875,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=1.0,
            n_bodies=1,
            mode="focal_matched",
            gl_inner_nodes=40,
            gl_outer_nodes=12,
            k_max=0,
        )
        mv_nh, mv_nl = build_gauss_legendre_nodes_dd(
            1.0, 0.02, 40, 12, cube_side_um=0.875, box_lengths_um=(1.0, 1.0, 1.0)
        )
        mv_k0_ref, mv_k1_ref = _eval_short_lag_kernels_dd(
            (0.5, 0.0, 0.0), (0.0, 0.0, 0.0), spec_mv, nodes=mv_nh, nodes_lo=mv_nl
        )

        # Build deterministic test cases for antiderivative_1d, kernel_1d, lag0 & lag1
        anti_cases = [(0.0, 2.5), (1.3, 2.5), (12.0, 1.5), (30.0, 1.5), (0.5, 0.0)]
        k1d_cases = [
            (0.0, 1.2, 2.8, 14.0),
            (1.1, 1.2, 2.8, 14.0),
            (6.9, 3.8, 2.8, 14.0),
            (2.4, 2.5, 2.8, 5.0),   # W > L/2 periodic wrap overlap
            (4.9, 0.2, 2.0, 20.0),  # beyond cutoff -> 0.0
        ]
        pair_cases = [
            ((1.2, 3.4, 0.7), (1.2, 3.4, 0.7)),
            ((1.2, 3.4, 0.7), (13.6, 9.8, 4.6)),  # wraps across all 3 periodic faces
            ((0.3, 5.0, 2.5), (7.1, 0.1, 4.9)),
            ((2.0, 2.0, 1.0), (2.0 + 28.0, 2.0 - 20.0, 1.0 + 15.0)),  # exact periodic shift
        ]

        cpp_src = f"""
#define PCC_HOST_MATH_ONLY
#include "{_KERNEL_CU}"
#include <cstdio>
#include <vector>

int main() {{
    const double nodes[{nodes.size}] = {{
        {", ".join(f"{float(v):.17g}" for v in nodes.ravel())}
    }};
    const int n_nodes = {nodes.shape[0]};
    const double W = {spec.cube_side_um:.17g};
    const double LX = {spec.box_lengths_um[0]:.17g};
    const double LY = {spec.box_lengths_um[1]:.17g};
    const double LZ = {spec.box_lengths_um[2]:.17g};
"""
        for idx, (x, b) in enumerate(anti_cases):
            cpp_src += (
                f'    std::printf("A {idx} %.17g\\n", '
                f"cells_pcc_math::antiderivative_1d({x:.17g}, {b:.17g}));\n"
            )
        for idx, (d, b, w, p) in enumerate(k1d_cases):
            cpp_src += (
                f'    std::printf("K {idx} %.17g\\n", '
                f"cells_pcc_math::kernel_1d({d:.17g}, {b:.17g}, {w:.17g}, {p:.17g}));\n"
            )
        for idx, (pa, pb) in enumerate(pair_cases):
            cpp_src += (
                f'    std::printf("P {idx} %.17g %.17g\\n", '
                f"cells_pcc_math::eval_short_pair_lag0("
                f"{pa[0]:.17g}, {pa[1]:.17g}, {pa[2]:.17g}, "
                f"{pb[0]:.17g}, {pb[1]:.17g}, {pb[2]:.17g}, W, LX, LY, LZ, n_nodes, nodes), "
                f"cells_pcc_math::eval_short_pair_lag1("
                f"{pa[0]:.17g}, {pa[1]:.17g}, {pa[2]:.17g}, "
                f"{pb[0]:.17g}, {pb[1]:.17g}, {pb[2]:.17g}, W, LX, LY, LZ, n_nodes, nodes));\n"
            )
        cpp_src += """
    {
        double hi = 0.0, lo = 0.0;
        for (int r = 0; r < 100; ++r) cells_pcc_math::dd_add_d(hi, lo, 0.1);
        std::printf("D 0 %.17g\\n", hi);
    }
    {
        double hi = 0.0, lo = 0.0;
        const double seq[3] = {512.0, std::ldexp(1.0, -45), -512.0};
        for (double v : seq) cells_pcc_math::dd_add_d(hi, lo, v);
        std::printf("D 1 %.17g\\n", hi);
    }
    {
        double hi = 0.0, lo = 0.0;
        const double seq[3] = {128.0, std::ldexp(1.0, -46), std::ldexp(1.0, -46)};
        for (double v : seq) cells_pcc_math::dd_add_d(hi, lo, v);
        std::printf("D 2 %.17g\\n", hi);
    }
    {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        const double seq[3] = {512.0, std::ldexp(1.0, -44), std::ldexp(1.0, -97)};
        for (double v : seq) cells_pcc_math::td_add_d(a0, a1, a2, v);
        std::printf("T 0 %.17g\\n", cells_pcc_math::td_div_td_rn(a0, a1, a2, 1.0, 0.0, 0.0));
    }
    {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        const double seq[3] = {std::ldexp(1.0, -97), std::ldexp(1.0, -44), 512.0};
        for (double v : seq) cells_pcc_math::td_add_d(a0, a1, a2, v);
        std::printf("T 1 %.17g\\n", cells_pcc_math::td_div_td_rn(a0, a1, a2, 1.0, 0.0, 0.0));
    }
    {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        const double b = 32.0 + 9.0 * std::ldexp(1.0, -47);
        cells_pcc_math::td_add_d(a0, a1, a2, 544.0);
        cells_pcc_math::td_add_d(a0, a1, a2, b);
        std::printf("T 2 %.17g\\n", cells_pcc_math::td_div_td_rn(a0, a1, a2, 1.125, 0.0, 0.0));
    }
    {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        const double b = std::nextafter(32.0 + 9.0 * std::ldexp(1.0, -47), 64.0);
        cells_pcc_math::td_add_d(a0, a1, a2, 544.0);
        cells_pcc_math::td_add_d(a0, a1, a2, b);
        std::printf("T 3 %.17g\\n", cells_pcc_math::td_div_td_rn(a0, a1, a2, 1.125, 0.0, 0.0));
    }
    {
        double xy0 = 0.0, xy1 = 0.0, p0 = 0.0, e0 = 0.0, p1 = 0.0, e1 = 0.0;
        double v0 = 0.0, v1 = 0.0, v2 = 0.0;
        cells_pcc_math::two_prod(2.249218486040066, 3.0565847472412435, xy0, xy1);
        cells_pcc_math::two_prod(xy0, 3.2334774417968393, p0, e0);
        cells_pcc_math::two_prod(xy1, 3.2334774417968393, p1, e1);
        cells_pcc_math::td_renorm4(p0, e0, p1, e1, v0, v1, v2);
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        const double seq[3] = {2537.184734901653, 1.9903838101662753e-13, 9.87592186443087e-30};
        for (double v : seq) cells_pcc_math::td_add_d(a0, a1, a2, v);
        std::printf("T 4 %.17g\\n", cells_pcc_math::td_div_td_rn(a0, a1, a2, v0, v1, v2));
    }
    {
        const double q_sub = 3.0 * std::ldexp(1.0, -1074);
        std::printf("T 5 %.17g\\n", cells_pcc_math::td_div_td_rn(q_sub, 0.0, 0.0, 1.25, 0.0, 0.0));
    }
    {
        const double lx = 1.0 + std::ldexp(1.0, -52);
        const double ly = 1.0 - std::ldexp(1.0, -53);
        const double lz = 1.0 + std::ldexp(1.0, -52);
        double xy0 = 0.0, xy1 = 0.0, p0 = 0.0, e0 = 0.0, p1 = 0.0, e1 = 0.0;
        double v0 = 0.0, v1 = 0.0, v2 = 0.0;
        cells_pcc_math::two_prod(lx, ly, xy0, xy1);
        cells_pcc_math::two_prod(xy0, lz, p0, e0);
        cells_pcc_math::two_prod(xy1, lz, p1, e1);
        cells_pcc_math::td_renorm4(p0, e0, p1, e1, v0, v1, v2);
        std::printf("T 6 %.17g\\n",
            cells_pcc_math::td_div_td_rn(2.2250738585072019e-308, 0.0, 0.0, v0, v1, v2));
    }
    {
        const double dmax = 0x1.fffffffffffffp+1023;
        const double hmax = 0x1.0p+970;
        const double msub = std::ldexp(1.0, -1074);
        std::printf("T 7 %.17g\\n", cells_pcc_math::td_div_td_rn(dmax, hmax, -msub, 1.0, 0.0, 0.0));
        const double ovf = cells_pcc_math::td_div_td_rn(dmax, hmax, 0.0, 1.0, 0.0, 0.0);
        std::printf("T 8 %d\\n", std::isinf(ovf) ? 1 : 0);
    }
    {
        const double bg15 = 5.0 / 12.0;
        const double tick15 = std::ldexp(1.0, -55);
        const double last15 = 0.25 + std::ldexp(1.0, -54);
        const int ks[6] = {-2, 0, 1, 2, 3, 8};
        for (int idx = 0; idx < 6; ++idx) {
            double i0 = 0.0, i1 = 0.0, i2 = 0.0;
            cells_pcc_math::td_add_d(i0, i1, i2, 0.25 - ks[idx] * tick15);
            cells_pcc_math::td_add_d(i0, i1, i2, last15);
            const double val = cells_pcc_math::td_peer_offer_rn(
                bg15, 0.0, 0.0, i0, i1, i2, last15, 0.0, 0.0, 1.5, 0.0, 0.0
            );
            std::printf("M %d %.17g\\n", idx, val);
        }
        const double bg10 = 0.75 + std::ldexp(1.0, -53);
        const double tick10 = std::ldexp(1.0, -54);
        const double last10 = 0.25 + std::ldexp(1.0, -53);
        for (int k = 0; k < 3; ++k) {
            double i0 = 0.0, i1 = 0.0, i2 = 0.0;
            cells_pcc_math::td_add_d(i0, i1, i2, 0.375 - k * tick10);
            cells_pcc_math::td_add_d(i0, i1, i2, last10);
            const double val = cells_pcc_math::td_peer_offer_rn(
                bg10, 0.0, 0.0, i0, i1, i2, last10, 0.0, 0.0, 1.0, 0.0, 0.0
            );
            std::printf("M %d %.17g\\n", 6 + k, val);
        }
        // Extreme 201-bit and 1151-bit peer cancellation checks
        std::printf(
            "M 9 %.17g\\n",
            cells_pcc_math::td_peer_offer_rn(
                1.0, 0.0, 0.0,
                std::ldexp(1.0, 200), 0.0, 0.0,
                -std::ldexp(1.0, 201), 0.0, 0.0,
                1.0, 0.0, 0.0
            )
        );
        std::printf(
            "M 10 %.17g\\n",
            cells_pcc_math::td_peer_offer_rn(
                std::ldexp(1.0, 950), 0.0, 0.0,
                std::ldexp(1.0, 950), 0.0, 0.0,
                -std::ldexp(1.0, -200), 0.0, 0.0,
                1.0, 0.0, 0.0
            )
        );
        // 3-limb sqrt(1.25) * inv(sqrt(1.25)) == 1.0
        double sv0 = 0.0, sv1 = 0.0, sv2 = 0.0;
        double isv0 = 0.0, isv1 = 0.0, isv2 = 0.0;
        double pr0 = 0.0, pr1 = 0.0, pr2 = 0.0;
        cells_pcc_math::td_sqrt(1.25, 0.0, 0.0, sv0, sv1, sv2);
        cells_pcc_math::td_inv(sv0, sv1, sv2, isv0, isv1, isv2);
        cells_pcc_math::td_mul_td(sv0, sv1, sv2, isv0, isv1, isv2, pr0, pr1, pr2);
        std::printf("M 11 %.17g\\n", cells_pcc_math::td_to_f64_rn(pr0, pr1, pr2));
        // B1 scaled-branch deferred-limb regressions (all 3 branches + V=1e150 + c1/3-term)
        std::printf("M 12 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, 600), 0.0, 0.0,
            std::ldexp(1.0, 600), std::ldexp(1.0, -498), 0.0,
            -std::ldexp(1.0, -499), 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        std::printf("M 13 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            1.0, 0.0, 0.0,
            1.0e150, std::ldexp(1.0, -500), 0.0,
            -std::ldexp(1.0, -501), 0.0, 0.0, 1.0e150, 0.0, 0.0
        ));
        std::printf("M 14 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            1.0, 0.0, 0.0,
            1.0e150, -std::ldexp(1.0, -500), 0.0,
            std::ldexp(1.0, -501), 0.0, 0.0, 1.0e150, 0.0, 0.0
        ));
        std::printf("M 15 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, 600), 0.0, 0.0,
            -std::ldexp(1.0, -500), 0.0, 0.0,
            std::ldexp(1.0, 601), std::ldexp(1.0, -498), 0.0, 1.0, 0.0, 0.0
        ));
        std::printf("M 16 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, -500), 0.0, 0.0,
            std::ldexp(1.0, 600), std::ldexp(1.0, -498), 0.0,
            -std::ldexp(1.0, 601), 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        std::printf("M 17 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, 600), -std::ldexp(1.0, -498), 0.0,
            std::ldexp(1.0, 600), 0.0, 0.0,
            std::ldexp(1.0, -499), 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        std::printf("M 18 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, 600), 0.0, 0.0,
            std::ldexp(1.0, 600), std::ldexp(1.0, -310), std::ldexp(1.0, -473),
            -std::ldexp(1.0, -309), 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        // Audit R2 B2: c_bg=2^1021 cancels I=2^1021 while short=2^-961 survives
        std::printf("M 19 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, 1021), 0.0, std::ldexp(1.0, -961),
            std::ldexp(1.0, 1021), 0.0, 0.0,
            -std::ldexp(1.0, -961), 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        // D574 --peer-order: monotone across h=0 vs h=2^-56 near local cancellation
        const double po_bg = 0x1.140188de98f12p-1;
        const double po_old = 0.125 - std::ldexp(1.0, -55);
        const double po_short = 0x1.a80311bd31e24p-2;
        std::printf("M 20 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            po_bg, po_old, po_short, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        std::printf("M 21 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            po_bg, po_old, po_short, std::ldexp(1.0, -56), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
        ));
        // D576 Tier 2: two-word (short_hi, short_lo) kept separate on 16 ms adjacent cutoffs
        const double t16_tick = std::ldexp(1.0, -56);
        const double t16_first = 0.125 - 8.0 * t16_tick;
        const double t16_hi = 30259346050315872.0 * t16_tick;
        const double t16_lo = std::ldexp(2974949119668827.0, -107);
        // j = m = 30259346050315873 (k=7 -> bg = first + (m+7)*tick) -> exact < 0
        const double t16_bg_m = t16_first + 30259346050315880.0 * t16_tick;
        std::printf("M 22 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            t16_bg_m, t16_first, t16_hi,
            7.0 * t16_tick, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, t16_lo
        ));
        // j = m + 1 = 30259346050315874 (k=6 -> bg = first + (m+1+6)*tick) -> exact > 0
        std::printf("M 23 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            t16_bg_m, t16_first, t16_hi,
            6.0 * t16_tick, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, t16_lo
        ));
        // D595 Finding #6: 3-limb delayed_mass (d0, d1, d2) exact cancellation & volume div
        std::printf("M 24 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            512.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0,
            512.0, -std::ldexp(1.0, -45), -std::ldexp(1.0, -98)
        ));
        {
            double xy0 = 0.0, xy1 = 0.0, p0 = 0.0, e0 = 0.0, p1 = 0.0, e1 = 0.0;
            double v0 = 0.0, v1 = 0.0, v2 = 0.0;
            cells_pcc_math::two_prod(1.1, 1.3, xy0, xy1);
            cells_pcc_math::two_prod(xy0, 1.7, p0, e0);
            cells_pcc_math::two_prod(xy1, 1.7, p1, e1);
            cells_pcc_math::td_renorm4(p0, e0, p1, e1, v0, v1, v2);
            const double c_star = 100.0 / (1.1 * 1.3 * 1.7);
            std::printf("M 25 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
                std::nextafter(c_star, 100.0), 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                v0, v1, v2, 0.0,
                100.0, 0.0, 0.0
            ));
        }
        std::printf("M 26 %.17g\\n", cells_pcc_math::td_peer_offer_rn(
            std::ldexp(1.0, 600), 0.0, 0.0,
            -std::ldexp(1.0, 600), 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0,
            std::ldexp(1.0, 601), -std::ldexp(1.0, -499), 0.0
        ));
    }
    {
        const double mv_nh[""" + str(mv_nh.size) + """] = {
            """ + ", ".join(f"{float(v):.17g}" for v in mv_nh.ravel()) + """
        };
        const double mv_nl[""" + str(mv_nl.size) + """] = {
            """ + ", ".join(f"{float(v):.17g}" for v in mv_nl.ravel()) + """
        };
        double k0h = 0.0, k0l = 0.0, k1h = 0.0, k1l = 0.0;
        cells_pcc_math::eval_short_pair_lag0_dd(
            0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.875, 1.0, 1.0, 1.0, """ + str(mv_nh.shape[0]) + """,
            mv_nh, mv_nl, k0h, k0l
        );
        cells_pcc_math::eval_short_pair_lag1_dd(
            0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.875, 1.0, 1.0, 1.0, """ + str(mv_nh.shape[0]) + """,
            mv_nh, mv_nl, k1h, k1l
        );
        std::printf("V 0 %.17g %.17g %.17g %.17g\\n", k0h, k0l, k1h, k1l);
    }
    {
        // Audit R3 B2: NaN inputs must propagate NaN immediately without looping
        const double qnan = std::nan("");
        const double a_fp = cells_pcc_math::antiderivative_1d_fp64(qnan, 1.0);
        const double k_fp = cells_pcc_math::kernel_1d_fp64(qnan, 1.0, 2.0, 20.0);
        double k_dd0 = 0.0, k_dd1 = 0.0;
        cells_pcc_math::kernel_1d_dd(qnan, 1.0, 0.0, 2.0, 20.0, k_dd0, k_dd1);
        double p0h = 0.0, p0l = 0.0, p1h = 0.0, p1l = 0.0;
        cells_pcc_math::eval_short_pair_lag0_fp64(
            qnan, 0.0, 0.0, 0.0, 0.0, 0.0, W, LX, LY, LZ, n_nodes, nodes, p0h, p0l
        );
        cells_pcc_math::eval_short_pair_lag1_dd(
            qnan, 0.0, 0.0, 0.0, 0.0, 0.0, W, LX, LY, LZ, n_nodes, nodes, nullptr, p1h, p1l
        );
        std::printf("N 0 %d %d %d %d %d\\n",
            std::isnan(a_fp) ? 1 : 0,
            std::isnan(k_fp) ? 1 : 0,
            std::isnan(k_dd0) ? 1 : 0,
            std::isnan(p0h) ? 1 : 0,
            std::isnan(p1h) ? 1 : 0);
    }
    return 0;
}
"""

        with tempfile.TemporaryDirectory(prefix="pcc_host_cpp_") as td:
            src_path = Path(td) / "verify_pcc_math.cpp"
            bin_path = Path(td) / "verify_pcc_math"
            src_path.write_text(cpp_src, encoding="utf-8")
            comp = subprocess.run(
                [gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 str(src_path), "-o", str(bin_path), "-lm"],
                capture_output=True,
                text=True,
            )
            assert comp.returncode == 0, f"g++ failed:\n{comp.stderr}"
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)

        max_err = 0.0
        for line in run.stdout.strip().splitlines():
            parts = line.split()
            tag, idx = parts[0], int(parts[1])
            if tag == "A":
                ref = antiderivative_1d(*anti_cases[idx])
                max_err = max(max_err, abs(float(parts[2]) - ref))
            elif tag == "K":
                ref = cube_heat_kernel_1d(*k1d_cases[idx])
                max_err = max(max_err, abs(float(parts[2]) - ref))
            elif tag == "P":
                pa, pb = pair_cases[idx]
                k0_ref, k1_ref = eval_short_lag_kernels(pa, pb, spec, nodes=nodes)
                max_err = max(
                    max_err,
                    abs(float(parts[2]) - k0_ref),
                    abs(float(parts[3]) - k1_ref),
                )
            elif tag == "D":
                dd_refs = (
                    math.fsum([0.1] * 100),
                    math.fsum([512.0, 2.0**-45, -512.0]),
                    math.fsum([128.0, 2.0**-46, 2.0**-46]),
                )
                assert float(parts[2]) == dd_refs[idx]
            elif tag == "N":
                assert [int(v) for v in parts[2:7]] == [1, 1, 1, 1, 1]
                from cells.execution.cuda_fused.periodic_contact import (
                    _antiderivative_1d_fp64_vec,
                    _kernel_1d_fp64_vec,
                )

                assert math.isnan(float(_antiderivative_1d_fp64_vec(np.nan, 1.0)))
                assert math.isnan(float(_kernel_1d_fp64_vec(np.nan, 1.0, 2.0, 20.0)))
            elif tag == "V":
                assert float(parts[2]) == mv_k0_ref[0]
                assert float(parts[3]) == mv_k0_ref[1]
                assert float(parts[4]) == mv_k1_ref[0]
                assert float(parts[5]) == mv_k1_ref[1]
            elif tag == "T":
                upper_512 = math.nextafter(512.0, math.inf)
                b2_v = (
                    Fraction(2.249218486040066)
                    * Fraction(3.0565847472412435)
                    * Fraction(3.2334774417968393)
                )
                b2_ref = float(
                    (
                        Fraction(2537.184734901653)
                        + Fraction(1.9903838101662753e-13)
                        + Fraction(9.87592186443087e-30)
                    )
                    / b2_v
                )
                if idx == 8:
                    assert int(parts[2]) == 1
                else:
                    td_refs = (
                        upper_512,
                        upper_512,
                        512.0,
                        upper_512,
                        b2_ref,
                        math.ldexp(2.0, -1074),
                        math.ldexp(1.0, -1022),
                        sys.float_info.max,
                    )
                    assert float(parts[2]) == td_refs[idx]
            elif tag == "M":
                bg15 = 5.0 / 12.0
                tick15 = math.ldexp(1.0, -55)
                last15 = 0.25 + math.ldexp(1.0, -54)
                bg10 = 0.75 + math.ldexp(1.0, -53)
                tick10 = math.ldexp(1.0, -54)
                last10 = 0.25 + math.ldexp(1.0, -53)
                m_refs = [
                    float(
                        Fraction(bg15)
                        - (
                            Fraction(0.25 - k * tick15)
                            + Fraction(last15)
                            + Fraction(last15) / 2
                        )
                        / Fraction(3, 2)
                    )
                    for k in (-2, 0, 1, 2, 3, 8)
                ] + [
                    float(
                        Fraction(bg10)
                        - (
                            Fraction(0.375 - k * tick10)
                            + Fraction(last10)
                            + Fraction(last10) / 2
                        )
                    )
                    for k in (0, 1, 2)
                ] + [
                    1.0,
                    math.ldexp(1.0, -201),
                    1.0,
                    -3.0 * math.ldexp(1.0, -500),
                    float(
                        (
                            -2 * Fraction(math.ldexp(1.0, -500))
                            + Fraction(math.ldexp(1.0, -501))
                        )
                        / (2 * Fraction(1.0e150))
                    ),
                    float(
                        (
                            2 * Fraction(math.ldexp(1.0, -500))
                            - Fraction(math.ldexp(1.0, -501))
                        )
                        / (2 * Fraction(1.0e150))
                    ),
                    float(
                        (
                            2 * Fraction(math.ldexp(1.0, -500))
                            - Fraction(math.ldexp(1.0, -498))
                        )
                        / 2
                    ),
                    float(
                        (
                            2 * Fraction(math.ldexp(1.0, -500))
                            - 2 * Fraction(math.ldexp(1.0, -498))
                        )
                        / 2
                    ),
                    3.0 * math.ldexp(1.0, -500),
                    -math.ldexp(1.0, -473),
                    -math.ldexp(1.0, -962),
                    math.ldexp(1.0, -55),
                    math.ldexp(1.0, -56),
                    float(
                        Fraction(30259346050315873, 1 << 56)
                        - Fraction(30259346050315872, 1 << 56)
                        - Fraction(2974949119668827, 1 << 107)
                    ),
                    float(
                        Fraction(30259346050315874, 1 << 56)
                        - Fraction(30259346050315872, 1 << 56)
                        - Fraction(2974949119668827, 1 << 107)
                    ),
                    math.ldexp(1.0, -45),
                    float(
                        Fraction(math.nextafter(100.0 / (1.1 * 1.3 * 1.7), 100.0))
                        - Fraction(100.0) / (Fraction(1.1) * Fraction(1.3) * Fraction(1.7))
                    ),
                    math.ldexp(1.0, -499),
                ]
                assert float(parts[2]) == m_refs[idx]
                if idx == 22:
                    assert m_refs[idx] < 0.0
                elif idx == 23:
                    assert m_refs[idx] > 0.0
        assert max_err < 1e-15, f"Host C++17 vs Python kernel mismatch: {max_err:.3e}"


# ===========================================================================
# 3. CPU Reference Solver, Conservation, Mode Separation & Checkpointing
# ===========================================================================


class TestPeriodicCubeContactCpu:
    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_conservation_and_periodic_invariance_all_modes(self, mode: str) -> None:
        spec = _base_spec(mode=mode, n_bodies=5, k_max=3, gl_inner_nodes=16, gl_outer_nodes=8)
        rng = np.random.default_rng(101 + int(spec.mode_enum))
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        n_steps = 8
        pos_seq = rng.uniform(0.0, box, size=(n_steps, 5, 3))
        q_seq = rng.uniform(0.2, 1.5, size=(n_steps, 5))

        with PeriodicCubeContactCpu(spec) as solver:
            offers = []
            for t in range(n_steps):
                c = solver.offer(pos_seq[t])
                assert c.shape == (5,)
                offers.append(c)
                solver.take(q_seq[t])
            spectrum = solver.export_spectrum()
            deficit = solver.mean_deficit_uM()

        report = audit_periodic_contact_conservation(
            spec,
            spectrum=spectrum,
            mean_deficit_uM=deficit,
            withdrawals_history=q_seq,
            offered_history=np.asarray(offers),
            sample_positions_um=pos_seq[0],
        )
        assert report.ok, f"Conservation audit failed: {report.errors}"
        assert report.max_mass_residual_uM < 1e-15
        assert report.max_mean_deficit_residual_uM < 1e-15
        assert report.max_kernel_asymmetry < 1e-15
        assert report.min_offered_conc_uM > 0.0

        # Periodic coordinate shift produces identical trajectory (< 1e-14)
        shifts = rng.integers(-3, 4, size=(n_steps, 5, 3)) * box[None, None, :]
        with PeriodicCubeContactCpu(spec) as solver_sh:
            offers_sh = [solver_sh.step(pos_seq[t] + shifts[t], q_seq[t]) for t in range(n_steps)]
            spec_sh = solver_sh.export_spectrum()
        assert float(np.max(np.abs(np.asarray(offers_sh) - np.asarray(offers)))) < 1e-14
        assert float(np.max(np.abs(spec_sh - spectrum))) < 1e-14

    def test_shared_vs_focal_matched_vs_focal_self_physics(self) -> None:
        # Two closely spaced bodies in a periodic box:
        #   - SHARED sees stronger local mutual depletion than FOCAL_MATCHED
        #   - FOCAL_MATCHED sees stronger depletion than FOCAL_SELF (peer bulk shift)
        #   - SHARED and FOCAL_MATCHED have identical chamber-mean deficit
        pos = np.array([[5.0, 5.0, 5.0], [6.0, 5.0, 5.0]], dtype=np.float64)
        q = np.array([2.5, 2.5], dtype=np.float64)

        results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mode in ("shared", "focal_matched", "focal_self"):
            spec = _base_spec(mode=mode, n_bodies=2, k_max=4)
            with PeriodicCubeContactCpu(spec) as s:
                for _ in range(6):
                    c = s.step(pos, q)
                results[mode] = (c, s.mean_deficit_uM())

        c_shared, d_shared = results["shared"]
        c_matched, d_matched = results["focal_matched"]
        c_self, d_self = results["focal_self"]

        assert np.all(c_shared < c_matched)
        assert np.all(c_matched < c_self)
        assert float(np.max(np.abs(d_matched - d_shared[0]))) < 1e-15
        assert float(np.max(np.abs(d_self - 0.5 * d_shared[0]))) < 1e-15

    def test_focal_matched_explicit_external_totals(self) -> None:
        spec = _base_spec(mode="focal_matched", n_bodies=3, k_max=2)
        pos = np.array([[2.0, 3.0, 4.0], [10.0, 8.0, 6.0], [16.0, 14.0, 12.0]], dtype=np.float64)
        q_hist = np.array([[1.0, 0.5, 0.25]] * 5, dtype=np.float64)
        mt_hist = np.array([4.0, 4.5, 3.8, 4.2, 4.1], dtype=np.float64)

        with PeriodicCubeContactCpu(spec) as s:
            offers = [s.step(pos, q_hist[t], matched_totals=mt_hist[t]) for t in range(5)]
            rep = audit_periodic_contact_conservation(
                spec,
                spectrum=s.export_spectrum(),
                mean_deficit_uM=s.mean_deficit_uM(),
                withdrawals_history=q_hist,
                offered_history=np.asarray(offers),
                matched_totals_history=mt_hist,
            )
        assert rep.ok, f"External matched audit failed: {rep.errors}"
        assert rep.max_mass_residual_uM < 1e-15

    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_batched_multi_chamber_matches_single_chamber(self, mode: str) -> None:
        rng = np.random.default_rng(777)
        spec_b = _base_spec(
            mode=mode, n_bodies=3, n_chambers=2, k_max=2, gl_inner_nodes=16, gl_outer_nodes=8
        )
        spec_1 = _base_spec(
            mode=mode, n_bodies=3, n_chambers=1, k_max=2, gl_inner_nodes=16, gl_outer_nodes=8
        )
        box = np.array(spec_b.box_lengths_um, dtype=np.float64)
        pos = rng.uniform(0.0, box, size=(6, 2, 3, 3))
        q = rng.uniform(0.1, 1.0, size=(6, 2, 3))

        with (
            PeriodicCubeContactCpu(spec_b) as sb,
            PeriodicCubeContactCpu(spec_1) as s0,
            PeriodicCubeContactCpu(spec_1) as s1,
        ):
            for t in range(6):
                cb = sb.step(pos[t], q[t])
                c0 = s0.step(pos[t, 0], q[t, 0])
                c1 = s1.step(pos[t, 1], q[t, 1])
                assert np.array_equal(cb[0], c0)
                assert np.array_equal(cb[1], c1)
            assert np.array_equal(sb.export_spectrum()[0], s0.export_spectrum()[0])
            assert np.array_equal(sb.export_spectrum()[1], s1.export_spectrum()[0])
            assert np.array_equal(sb.mean_deficit_uM()[0], s0.mean_deficit_uM()[0])
            assert np.array_equal(sb.mean_deficit_uM()[1], s1.mean_deficit_uM()[0])

    @pytest.mark.parametrize("mode", ["shared", "focal_self"])
    def test_spectrum_export_import_continuation(self, mode: str) -> None:
        rng = np.random.default_rng(31415)
        spec = _base_spec(mode=mode, n_bodies=3, k_max=2)
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        pos = rng.uniform(0.0, box, size=(10, 3, 3))
        q = rng.uniform(0.2, 0.9, size=(10, 3))
        q[4] = 0.0  # relaxation step clears lag-1 ring history cleanly

        with PeriodicCubeContactCpu(spec) as s_full, PeriodicCubeContactCpu(spec) as s_resume:
            for t in range(5):
                s_full.step(pos[t], q[t])
            ckpt = s_full.export_spectrum()
            s_resume.import_spectrum(ckpt)
            # Round-trip of the exported FP64 mode array is bitwise exact (0 ULP)
            assert np.array_equal(s_resume.export_spectrum(), ckpt)
            for t in range(5, 10):
                c_full = s_full.step(pos[t], q[t])
                c_res = s_resume.step(pos[t], q[t])
                assert float(np.max(np.abs(c_full - c_res))) <= 1e-15
            sp_full = s_full.export_spectrum()
            sp_res = s_resume.export_spectrum()
            # Spectrum-only import omits the prior sub-ULP k=0 tail (<= 1 ULP on k=0);
            # all non-zero spatial modes remain 0-ULP bitwise identical.
            assert float(np.max(np.abs(sp_full[..., 0, 0, 0] - sp_res[..., 0, 0, 0]))) <= 1e-15
            sp_full_nz = sp_full.copy()
            sp_res_nz = sp_res.copy()
            sp_full_nz[..., 0, 0, 0] = 0.0
            sp_res_nz[..., 0, 0, 0] = 0.0
            assert np.array_equal(sp_full_nz, sp_res_nz)

    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_compensated_zero_mode_and_signed_audit_verdicts(self, mode: str) -> None:
        """Double-double k=0/meter compensation and exact math.fsum conservation verdicts."""
        cases = (
            ("long_horizon", 20.0, [0.1] * 100, 10.0 + 2.0**-42),
            ("signed_cancel", 6000.0, [512.0, 2.0**-45, -512.0], 0.0),
            ("small_tail", 6000.0, [128.0, 2.0**-46, 2.0**-46], 128.0),
        )
        pos = np.zeros((1, 3), dtype=np.float64)
        for name, c_bg, hist, wrong_val in cases:
            spec = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=c_bg,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=1,
            )
            with PeriodicCubeContactCpu(spec) as solver:
                offers = [solver.step(pos, np.array([q_val])) for q_val in hist]
                sp = solver.export_spectrum()
                meter = solver.mean_deficit_uM()
            expected = math.fsum(hist)
            assert sp[..., 0, 0, 0].item() == expected
            assert meter.item() == expected

            q_arr = np.asarray(hist, dtype=np.float64)[:, None]
            rep_ok = audit_periodic_contact_conservation(
                spec,
                spectrum=sp,
                mean_deficit_uM=meter,
                withdrawals_history=q_arr,
                offered_history=offers,
            )
            assert rep_ok.ok and rep_ok.max_mass_residual_uM < 1e-15
            if name != "long_horizon":
                assert rep_ok.max_mass_residual_uM == 0.0

            # Auditor MUST reject naive-sum wrong values (e.g. 0.0 for signed cancellation)
            bad_sp = sp.copy()
            bad_sp[..., 0, 0, 0] = wrong_val
            rep_bad = audit_periodic_contact_conservation(
                spec,
                spectrum=bad_sp,
                mean_deficit_uM=np.full_like(meter, wrong_val),
                withdrawals_history=q_arr,
                offered_history=offers,
            )
            assert not rep_bad.ok

        # Non-unit volume long-horizon check (V = 1.875, irrational sqrt(V))
        if mode == "focal_matched":
            spec_v = _base_spec(
                box_lengths_um=(1.0, 1.25, 1.5),
                cube_side_um=0.25,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=20.0,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=1,
            )
            with PeriodicCubeContactCpu(spec_v) as sv:
                q_seq = np.full((100, 1), 0.1, dtype=np.float64)
                offers_v = [sv.step(pos, q_seq[t]) for t in range(100)]
                rep_v = audit_periodic_contact_conservation(
                    spec_v,
                    spectrum=sv.export_spectrum(),
                    mean_deficit_uM=sv.mean_deficit_uM(),
                    withdrawals_history=q_seq,
                    offered_history=offers_v,
                )
                assert rep_v.ok and rep_v.max_mass_residual_uM < 1e-14

    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_spectrum_and_full_state_restart_all_modes(self, mode: str) -> None:
        """Exact spectrum-only restart (exact checkpoint) and full-state 0-ULP restart."""
        spec = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=5.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=16,
            gl_outer_nodes=8,
            k_max=2,
        )
        pos = np.zeros((1, 3), dtype=np.float64)
        mt = mode == "focal_matched"
        with (
            PeriodicCubeContactCpu(spec) as s_orig,
            PeriodicCubeContactCpu(spec) as s_spec,
            PeriodicCubeContactCpu(spec) as s_full,
        ):
            s_orig.step(pos, [0.1], matched_totals=0.2 if mt else None)
            s_orig.step(pos, [0.0], matched_totals=0.0 if mt else None)
            s_spec.import_spectrum(s_orig.export_spectrum())
            assert np.array_equal(s_orig.export_spectrum(), s_spec.export_spectrum())
            s_full.import_state(s_orig.export_state())

            c_orig = s_orig.step(pos, [0.1], matched_totals=0.5 if mt else None)
            c_spec = s_spec.step(pos, [0.1], matched_totals=0.5 if mt else None)
            c_full = s_full.step(pos, [0.1], matched_totals=0.5 if mt else None)
            assert np.array_equal(c_orig, c_full)
            assert np.array_equal(c_orig, c_spec)
            assert np.array_equal(s_orig.export_spectrum(), s_full.export_spectrum())
            assert np.array_equal(s_orig.export_spectrum(), s_spec.export_spectrum())
            expected_k0 = 0.7 if mt else 0.2
            assert s_orig.export_spectrum()[..., 0, 0, 0].item() == expected_k0

    def test_full_state_export_import_mid_trajectory_zero_ulp(self) -> None:
        rng = np.random.default_rng(27182)
        spec = _base_spec(mode="focal_matched", n_bodies=3, k_max=2)
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        pos = rng.uniform(0.0, box, size=(8, 3, 3))
        q = rng.uniform(0.3, 1.1, size=(8, 3))

        with PeriodicCubeContactCpu(spec) as s_full, PeriodicCubeContactCpu(spec) as s_res:
            for t in range(4):
                s_full.step(pos[t], q[t])
            state = s_full.export_state()
            s_res.import_state(state)
            for t in range(4, 8):
                assert np.array_equal(s_full.step(pos[t], q[t]), s_res.step(pos[t], q[t]))
            assert np.array_equal(s_full.export_spectrum(), s_res.export_spectrum())

    def test_runtime_guards_and_conservation_fault_detection(self) -> None:
        spec = _base_spec(mode="shared", n_bodies=2, background_conc_uM=1.0, k_max=2)
        pos = np.array([[4.0, 4.0, 4.0], [8.0, 8.0, 8.0]], dtype=np.float64)

        s = PeriodicCubeContactCpu(spec)
        # take before offer -> fail closed
        with pytest.raises(PeriodicContactError):
            s.take(np.array([0.1, 0.1]))
        # wrong shape / non-finite -> fail closed
        with pytest.raises(ValueError):
            s.offer(np.zeros((3, 3)))
        with pytest.raises(ValueError):
            s.offer(np.array([[math.nan, 0.0, 0.0], [1.0, 1.0, 1.0]]))
        # matched_totals rejected in shared mode
        s.offer(pos)
        with pytest.raises(ValueError):
            s.take(np.array([0.1, 0.1]), matched_totals=0.5)
        # huge withdrawal drives next offer <= 0 -> fail closed
        s.take(np.array([1.0e5, 1.0e5]))
        with pytest.raises(PeriodicContactError):
            s.offer(pos)
        s.close()
        with pytest.raises(PeriodicContactError):
            s.offer(pos)

        # B2 regression: failed re-offer must clear offer_ready and never let take() commit bad pos
        spec_b2 = _base_spec(
            box_lengths_um=(20.0, 20.0, 16.0),
            cube_side_um=2.0,
            background_conc_uM=2.0,
            n_bodies=2,
            k_max=2,
        )
        pos_far = np.array([[1.0, 1.0, 1.0], [11.0, 11.0, 9.0]], dtype=np.float64)
        pos_overlap = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        with PeriodicCubeContactCpu(spec_b2) as sb2:
            sb2.step(pos_far, np.array([160.0, 160.0]))
            c_ok = sb2.offer(pos_far)
            assert np.all(c_ok > 0.0)
            # Re-offer at overlapping positions triggers strong lag-0 depletion -> c <= 0
            with pytest.raises(PeriodicContactError):
                sb2.offer(pos_overlap)
            # Subsequent take() MUST fail closed (offer_ready was cleared!)
            with pytest.raises(PeriodicContactError):
                sb2.take(np.array([0.1, 0.1]))
            # Fresh valid offer -> take still works cleanly
            c_recover = sb2.offer(pos_far)
            assert np.array_equal(c_recover, c_ok)
            # Failed replacement offer(NaN / wrong_shape) must ALSO clear offer_ready
            for bad_pos in (
                np.array([[math.nan, 1.0, 1.0], [11.0, 11.0, 9.0]], dtype=np.float64),
                np.zeros((3, 3), dtype=np.float64),
            ):
                assert np.array_equal(sb2.offer(pos_far), c_ok)
                with pytest.raises(ValueError):
                    sb2.offer(bad_pos)
                with pytest.raises(PeriodicContactError):
                    sb2.take(np.array([0.1, 0.1]))
            assert np.array_equal(sb2.offer(pos_far), c_ok)
            sb2.take(np.array([0.1, 0.1]))

        # N1 regression: import_state validates atomically before mutating solver state
        with PeriodicCubeContactCpu(spec_b2) as sn1:
            sn1.step(pos_far, np.array([1.0, 1.0]))
            good_state = sn1.export_state()
            for bad_patch in (
                {"step_idx": -1},
                {"step_idx": True},
                {"delayed": 0.0},
                {"delayed": np.full(spec_b2.spectrum_shape, math.nan)},
                {"last_q": np.zeros((1, 5))},
                {"last_q": np.array([[True, False]])},
                {"last_q": np.array([["1.0", "2.0"]])},
                {"last_q": np.array([[1.0 + 2.0j, 0.0 + 0.0j]])},
                {"cum_err2": np.array([True])},
                {"delayed_err2": np.array([math.nan])},
                {"recent_err2": np.array(["0.0"])},
                {"prior_u_err": np.array([[True, False]])},
                {"prior_u_err2": np.zeros((1, 5))},
            ):
                bad_st = dict(good_state)
                bad_st.update(bad_patch)
                with pytest.raises(ValueError):
                    sn1.import_state(bad_st)
            bad_missing = dict(good_state)
            bad_missing.pop("recent")
            with pytest.raises(ValueError):
                sn1.import_state(bad_missing)
            # Verify existing state remained completely uncorrupted
            assert sn1.step_index == 1
            assert np.array_equal(sn1.export_state()["delayed"], good_state["delayed"])

        # D584 Finding 3b: effective short_lag_precision alignment on solver.spec and
        # fail-closed checkpoint import_state(..., allow_precision_change=False).
        with PeriodicCubeContactCpu(spec_b2, short_lag_precision="fp64") as c_fp_3b:
            assert c_fp_3b.spec.short_lag_precision == "fp64"
            assert c_fp_3b.short_lag_precision == "fp64"
            assert c_fp_3b.spec.sha256 == replace(spec_b2, short_lag_precision="fp64").sha256
            assert c_fp_3b.spec.sha256 != spec_b2.sha256
            c_fp_3b.step(pos_far, np.array([1.0, 1.0]))
            st_fp_3b = c_fp_3b.export_state()
            assert st_fp_3b["short_lag_precision"] == "fp64"
            assert st_fp_3b["spec_sha256"] == c_fp_3b.spec.sha256
        with PeriodicCubeContactCpu(spec_b2) as c_dd_3b:
            assert c_dd_3b.spec.short_lag_precision == "double_double"
            assert c_dd_3b.spec.sha256 == spec_b2.sha256
            with pytest.raises(ValueError, match="short_lag_precision"):
                c_dd_3b.import_state(st_fp_3b)
            with pytest.raises(ValueError, match="allow_precision_change"):
                c_dd_3b.import_state(st_fp_3b, allow_precision_change=1)  # type: ignore[arg-type]
            for bad_3b in (
                {**st_fp_3b, "short_lag_precision": "bogus"},
                {**st_fp_3b, "short_lag_precision": None},
                {**st_fp_3b, "short_lag_precision": "auto"},
                {**st_fp_3b, "spec_sha256": replace(spec_b2, cube_side_um=1.5).sha256},
            ):
                with pytest.raises(ValueError):
                    c_dd_3b.import_state(bad_3b, allow_precision_change=True)
            c_dd_3b.import_state(st_fp_3b, allow_precision_change=True)
            assert c_dd_3b.step_index == 1
            # D595 Finding #7: legacy checkpoints lacking short_lag_precision fail closed
            # when allow_precision_change=False (unverified runtime precision) and resume
            # cleanly only with explicit allow_precision_change=True (preserving geometry check).
            st_legacy_3b = c_dd_3b.export_state()
            st_legacy_3b.pop("short_lag_precision")
            with pytest.raises(ValueError, match="short_lag_precision"):
                c_dd_3b.import_state(st_legacy_3b)
            assert c_dd_3b.step_index == 1
            c_dd_3b.import_state(st_legacy_3b, allow_precision_change=True)
            assert c_dd_3b.step_index == 1
            st_legacy_bad_geom = {
                **st_legacy_3b,
                "spec_sha256": replace(spec_b2, cube_side_um=1.5).sha256,
            }
            with pytest.raises(ValueError, match="spec_sha256"):
                c_dd_3b.import_state(st_legacy_bad_geom, allow_precision_change=True)
            # Pre-D595 state lacking delayed_mass/recent_mass (with valid short_lag_precision)
            # reconstructs via delayed/recent * sqrt(V), while partial _err keys fail closed.
            st_nodm_3b = {
                k: v
                for k, v in c_dd_3b.export_state().items()
                if not k.startswith(("delayed_mass", "recent_mass"))
            }
            c_dd_3b.import_state(st_nodm_3b)
            with pytest.raises(ValueError, match="delayed_mass"):
                c_dd_3b.import_state({**st_nodm_3b, "delayed_mass_err": np.zeros((1,))})
            with pytest.raises(ValueError, match="recent_mass"):
                c_dd_3b.import_state({**st_nodm_3b, "recent_mass_err2": np.zeros((1,))})
        with PeriodicCubeContactCpu(spec_b2, short_lag_precision="fp64") as c_fp_leg:
            with pytest.raises(ValueError, match="short_lag_precision"):
                c_fp_leg.import_state(st_legacy_3b)
            assert c_fp_leg.step_index == 0
            c_fp_leg.import_state(st_legacy_3b, allow_precision_change=True)
            assert c_fp_leg.step_index == 1

        # Planted 1e-6 uM mass-balance fault + B3 fail-closed auditor guards
        spec2 = _base_spec(mode="shared", n_bodies=2, k_max=2)
        with PeriodicCubeContactCpu(spec2) as s2:
            q_hist = np.array([[0.5, 0.5], [0.4, 0.6]], dtype=np.float64)
            offers = np.asarray([s2.step(pos, q_hist[t]) for t in range(2)])
            good_spec = s2.export_spectrum()
            good_def = s2.mean_deficit_uM()

            bad_spec = good_spec.copy()
            bad_spec[0, 0, 0, 0] += 1e-6 * math.sqrt(spec2.box_volume_um3)
            rep = audit_periodic_contact_conservation(
                spec2,
                spectrum=bad_spec,
                mean_deficit_uM=good_def,
                withdrawals_history=q_hist,
                offered_history=offers,
            )
            assert not rep.ok
            assert any("mass conservation" in e for e in rep.errors)

            # B3(1): NaN / negative tolerances must fail closed (raise ValueError)
            for bad_tol in (math.nan, -1e-12, math.inf):
                with pytest.raises(ValueError):
                    audit_periodic_contact_conservation(
                        spec2,
                        spectrum=bad_spec,
                        mean_deficit_uM=good_def,
                        withdrawals_history=q_hist,
                        mass_tol_uM=bad_tol,
                    )
                with pytest.raises(ValueError):
                    audit_periodic_contact_conservation(
                        spec2,
                        spectrum=good_spec,
                        mean_deficit_uM=good_def,
                        withdrawals_history=q_hist,
                        export_rel_tol=bad_tol,
                    )
                with pytest.raises(ValueError):
                    audit_periodic_contact_conservation(
                        spec2,
                        spectrum=good_spec,
                        mean_deficit_uM=good_def,
                        withdrawals_history=q_hist,
                        symmetry_tol=bad_tol,
                    )

            # B3(2): empty or wrong-shape offered_history must fail closed (ok=False)
            for bad_offers in (np.array([]), np.ones((1, 2)), np.ones((2, 1))):
                rep_bad_off = audit_periodic_contact_conservation(
                    spec2,
                    spectrum=good_spec,
                    mean_deficit_uM=good_def,
                    withdrawals_history=q_hist,
                    offered_history=bad_offers,
                )
                assert not rep_bad_off.ok
                assert any("offered_history" in e for e in rep_bad_off.errors)

            # B3(3): matched_totals_history in shared / focal_self must fail closed
            with pytest.raises(ValueError):
                audit_periodic_contact_conservation(
                    spec2,
                    spectrum=good_spec,
                    mean_deficit_uM=good_def,
                    withdrawals_history=q_hist,
                    matched_totals_history=np.array([1.0, 1.0]),
                )

            # B1 regression: overflowing decoded k=0 (1e308 / sqrt(1e-3) > DBL_MAX) must
            # fail closed (no inf > inf or 0.0 * inf = NaN bypass) with zero RuntimeWarnings.
            spec_ovf = _base_spec(
                box_lengths_um=(0.1, 0.1, 0.1),
                cube_side_um=0.05,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=20.0,
                n_bodies=1,
                mode="shared",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            sp_ovf = np.array([[[[1e308]]]], dtype=np.float64)
            for rel_tol_val in (2.0 * float(np.finfo(np.float64).eps), 0.0):
                rep_ovf = audit_periodic_contact_conservation(
                    spec_ovf,
                    spectrum=sp_ovf,
                    mean_deficit_uM=np.array([0.0], dtype=np.float64),
                    withdrawals_history=np.array([[0.0]], dtype=np.float64),
                    export_rel_tol=rel_tol_val,
                )
                assert not rep_ovf.ok
                assert any("Spectral k=0" in e for e in rep_ovf.errors)

            # Final negative/zero chamber inventory must fail closed in conservation audit
            spec_stock = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.25),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=1000.0,
                n_bodies=1,
                mode="shared",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=1,
            )
            pos1 = np.zeros((1, 3), dtype=np.float64)
            for q_over in (1251.0, 1250.0):
                with PeriodicCubeContactCpu(spec_stock) as s_st:
                    off_st = s_st.step(pos1, [q_over])
                    rep_st = audit_periodic_contact_conservation(
                        spec_stock,
                        spectrum=s_st.export_spectrum(),
                        mean_deficit_uM=s_st.mean_deficit_uM(),
                        withdrawals_history=np.array([[q_over]], dtype=np.float64),
                        offered_history=[off_st],
                    )
                    assert not rep_st.ok
                    assert any("chamber inventory" in e for e in rep_st.errors)
            # Sub-ULP exact stock exhaustion caught even with relaxed mass_tol & 1-ULP-low meter
            with PeriodicCubeContactCpu(spec_stock) as s_sub_st:
                off_sub = [s_sub_st.step(pos1, [2.0**-100]), s_sub_st.step(pos1, [1250.0])]
                rep_sub_st = audit_periodic_contact_conservation(
                    spec_stock,
                    spectrum=s_sub_st.export_spectrum(),
                    mean_deficit_uM=np.array([math.nextafter(1000.0, 0.0)], dtype=np.float64),
                    withdrawals_history=np.array([[2.0**-100], [1250.0]], dtype=np.float64),
                    offered_history=off_sub,
                    mass_tol_uM=1e-10,
                )
                assert not rep_sub_st.ok
                assert any("background stock" in e for e in rep_sub_st.errors)

            # D576 #4a: Intermediate negative/zero chamber inventory (15 -> -1 -> +1 uM
            # and 15 -> 0 -> +1 uM) must fail closed in audit_periodic_contact_conservation
            # across shared, focal_self, and focal_matched modes, while strictly positive
            # signed-return histories (15 -> +1 -> +3 uM) pass cleanly.
            for mode_dip in ("shared", "focal_self", "focal_matched"):
                spec_dip = _base_spec(
                    box_lengths_um=(1.0, 1.0, 1.0),
                    cube_side_um=0.5,
                    diffusivity_um2_s=1.0,
                    dt_s=0.02,
                    background_conc_uM=15.0,
                    n_bodies=2 if mode_dip == "shared" else 1,
                    mode=mode_dip,
                    gl_inner_nodes=8,
                    gl_outer_nodes=8,
                    k_max=0,
                )
                pos_dip = (
                    np.array([[0.1, 0.1, 0.1], [0.6, 0.6, 0.6]], dtype=np.float64)
                    if spec_dip.n_bodies == 2
                    else np.zeros((1, 3), dtype=np.float64)
                )
                for q_step0, q_step1, expect_ok in (
                    (16.0, -2.0, False),  # 15 -> -1 -> +1 uM (negative intermediate dip!)
                    (15.0, -1.0, False),  # 15 ->  0 -> +1 uM (zero intermediate dip!)
                    (2.0, -1.0, True),    # 15 -> +13 -> +14 uM (valid signed return!)
                ):
                    q_dip = (
                        np.array([[q_step0, 0.0], [q_step1, 0.0]], dtype=np.float64)
                        if spec_dip.n_bodies == 2
                        else np.array([[q_step0], [q_step1]], dtype=np.float64)
                    )
                    if mode_dip == "focal_matched":
                        mt_dip = np.array([q_step0, q_step1], dtype=np.float64)
                        q_used = np.zeros((2, 1), dtype=np.float64)
                    else:
                        mt_dip = None
                        q_used = q_dip
                    with PeriodicCubeContactCpu(spec_dip) as s_dip:
                        offs_dip = []
                        if expect_ok:
                            for t_d in range(2):
                                offs_dip.append(
                                    s_dip.step(
                                        pos_dip,
                                        q_used[t_d],
                                        matched_totals=float(mt_dip[t_d])
                                        if mt_dip is not None
                                        else None,
                                    )
                                )
                            sp_dip = s_dip.export_spectrum()
                            m_dip = s_dip.mean_deficit_uM()
                        else:
                            # Step 0 exhausts stock; construct valid final state after step 1 return
                            sp_dip = np.zeros(spec_dip.spectrum_shape, dtype=np.float64)
                            sp_dip[..., 0, 0, 0] = q_step0 + q_step1
                            m_dip = np.full(
                                spec_dip.deficit_shape, q_step0 + q_step1, dtype=np.float64
                            )
                        rep_dip = audit_periodic_contact_conservation(
                            spec_dip,
                            spectrum=sp_dip,
                            mean_deficit_uM=m_dip,
                            withdrawals_history=q_used,
                            offered_history=offs_dip if expect_ok else None,
                            matched_totals_history=mt_dip,
                        )
                        if expect_ok:
                            assert rep_dip.ok, rep_dip.errors
                        else:
                            assert not rep_dip.ok
                            assert any(
                                "Intermediate chamber inventory <= 0 at step 0" in e
                                for e in rep_dip.errors
                            )

    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_audit_export_spacing_and_initial_spectrum_cancellation(self, mode: str) -> None:
        """Export binary64 spacing (V=1.25, q=300) and imported-spectrum signed cancellation."""
        pos = np.zeros((1, 3), dtype=np.float64)

        # 1. Irrational sqrt(V) binary64 export spacing: V = 1.25, q = 300 -> exact meter 240 uM
        spec_exp = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.25),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=6000.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=1,
        )
        lo = 4720478864176477.0 / float(1 << 44)
        hi = math.nextafter(lo, math.inf)
        with PeriodicCubeContactCpu(spec_exp) as s_exp:
            offer = s_exp.step(pos, [300.0])
            sp = s_exp.export_spectrum()
            meter = s_exp.mean_deficit_uM()
        assert sp[..., 0, 0, 0].item() == lo
        assert meter.item() == 240.0

        kwargs_exp = dict(withdrawals_history=[[300.0]], offered_history=[offer])
        rep_act = audit_periodic_contact_conservation(
            spec_exp, spectrum=sp, mean_deficit_uM=meter, **kwargs_exp
        )
        assert rep_act.ok and rep_act.max_meter_residual_uM == 0.0

        sp_adj = sp.copy()
        sp_adj[..., 0, 0, 0] = hi
        assert audit_periodic_contact_conservation(
            spec_exp, spectrum=sp_adj, mean_deficit_uM=meter, **kwargs_exp
        ).ok

        sp_bad = sp.copy()
        sp_bad[..., 0, 0, 0] = lo + 1e-6
        assert not audit_periodic_contact_conservation(
            spec_exp, spectrum=sp_bad, mean_deficit_uM=meter, **kwargs_exp
        ).ok
        assert not audit_periodic_contact_conservation(
            spec_exp,
            spectrum=sp,
            mean_deficit_uM=np.full_like(meter, 240.0 + 1e-6),
            **kwargs_exp,
        ).ok

        # 2. Imported initial inventory cancellation: init k0=512, withdrawals [-512, eps]
        spec_init = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=6000.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=1,
        )
        init_sp = np.zeros(spec_init.spectrum_shape, dtype=np.float64)
        init_sp[..., 0, 0, 0] = 512.0
        variants = (False, True) if mode == "focal_matched" else (False,)
        for use_explicit_mt in variants:
            for eps in (2.0**-46, 2.0**-45, 2.0**-44):
                hist = [-512.0, eps]
                mt_hist = [-512.0, eps] if use_explicit_mt else None
                with PeriodicCubeContactCpu(spec_init) as s_init:
                    s_init.import_spectrum(init_sp)
                    offers_i = [
                        s_init.step(
                            pos,
                            [0.0] if use_explicit_mt else [q_v],
                            matched_totals=q_v if use_explicit_mt else None,
                        )
                        for q_v in hist
                    ]
                    sp_i = s_init.export_spectrum()
                    meter_i = s_init.mean_deficit_uM()
                assert sp_i[..., 0, 0, 0].item() == eps
                assert meter_i.item() == eps
                q_arr_i = np.zeros((2, 1)) if use_explicit_mt else np.array(hist)[:, None]
                rep_i_ok = audit_periodic_contact_conservation(
                    spec_init,
                    spectrum=sp_i,
                    mean_deficit_uM=meter_i,
                    withdrawals_history=q_arr_i,
                    offered_history=offers_i,
                    matched_totals_history=mt_hist,
                    initial_spectrum=init_sp,
                )
                assert rep_i_ok.ok and rep_i_ok.max_mass_residual_uM == 0.0

                sp_zero = sp_i.copy()
                sp_zero[..., 0, 0, 0] = 0.0
                rep_i_zero = audit_periodic_contact_conservation(
                    spec_init,
                    spectrum=sp_zero,
                    mean_deficit_uM=np.zeros_like(meter_i),
                    withdrawals_history=q_arr_i,
                    offered_history=offers_i,
                    matched_totals_history=mt_hist,
                    initial_spectrum=init_sp,
                )
                assert not rep_i_zero.ok
                assert rep_i_zero.max_zero_mode_residual_uM == eps
                assert rep_i_zero.max_meter_residual_uM == eps

        # 3. Single-binary64 meter spacing (V = 1.125 -> 800/3 uM; V = 1.0 -> 512 + 2^-45)
        for lz_val, hist_m, nearest_m in (
            (1.125, [300.0], 800.0 / 3.0),
            (1.0, [512.0, 2.0**-45], 512.0),
        ):
            spec_m = _base_spec(
                box_lengths_um=(1.0, 1.0, lz_val),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=6000.0,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=1,
            )
            with PeriodicCubeContactCpu(spec_m) as s_m:
                offers_m = [s_m.step(pos, [q_v]) for q_v in hist_m]
                sp_m = s_m.export_spectrum()
                meter_m = s_m.mean_deficit_uM()
            assert meter_m.item() == nearest_m
            q_arr_m = np.asarray(hist_m, dtype=np.float64)[:, None]
            rep_m_ok = audit_periodic_contact_conservation(
                spec_m,
                spectrum=sp_m,
                mean_deficit_uM=meter_m,
                withdrawals_history=q_arr_m,
                offered_history=offers_m,
            )
            assert rep_m_ok.ok and rep_m_ok.max_meter_residual_uM == 0.0
            rep_m_bad = audit_periodic_contact_conservation(
                spec_m,
                spectrum=sp_m,
                mean_deficit_uM=np.full_like(meter_m, nearest_m + 1e-6),
                withdrawals_history=q_arr_m,
                offered_history=offers_m,
            )
            assert not rep_m_bad.ok

        # 4. Exact 3-limb meter midpoint rounding (unit_above 106-bit span & V=9/8 box_tie)
        b_tie = 32.0 + 9.0 * 2.0**-47
        half_512 = 2.0**-44
        upper_512 = math.nextafter(512.0, math.inf)
        midpoint_cases = (
            (1.0, [512.0, half_512], 512.0),
            (1.0, [512.0, half_512, 2.0**-97], upper_512),
            (1.0, [512.0, half_512, 2.0**-96], upper_512),
            (1.125, [544.0, math.nextafter(b_tie, 0.0)], 512.0),
            (1.125, [544.0, b_tie], 512.0),
            (1.125, [544.0, math.nextafter(b_tie, math.inf)], upper_512),
        )
        for lz_val, vals, nearest_even in midpoint_cases:
            spec_mp = _base_spec(
                box_lengths_um=(1.0, 1.0, lz_val),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=6000.0,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=1,
            )
            for hist_mp in (vals, vals[::-1]):
                with PeriodicCubeContactCpu(spec_mp) as s_mp:
                    offers_mp = [s_mp.step(pos, [q_v]) for q_v in hist_mp]
                    sp_mp = s_mp.export_spectrum()
                    meter_mp = s_mp.mean_deficit_uM()
                    state_mp = s_mp.export_state()
                assert meter_mp.item() == nearest_even
                rep_mp = audit_periodic_contact_conservation(
                    spec_mp,
                    spectrum=sp_mp,
                    mean_deficit_uM=meter_mp,
                    withdrawals_history=np.asarray(hist_mp, dtype=np.float64)[:, None],
                    offered_history=offers_mp,
                )
                assert rep_mp.ok and rep_mp.max_meter_residual_uM == 0.0

                # Legacy 2-word export_state (without optional cum_err2/incoming_err2)
                # must still import cleanly, while bad cum_err2 shapes/NaNs fail closed.
                if lz_val == 1.125 and vals == [544.0, b_tie] and hist_mp == vals:
                    legacy_state = {
                        k: v for k, v in state_mp.items() if k not in ("cum_err2", "incoming_err2")
                    }
                    with PeriodicCubeContactCpu(spec_mp) as s_leg:
                        s_leg.import_state(legacy_state)
                        assert s_leg.mean_deficit_uM().item() == nearest_even
                        bad_st = dict(state_mp)
                        bad_st["cum_err2"] = np.full(spec_mp.deficit_shape, math.nan)
                        with pytest.raises(ValueError):
                            s_leg.import_state(bad_st)

        # 5. Exact Fraction meter_cut audit reference beyond 70-digit Decimal precision
        #    (a) unit-cube binary midpoint + 2^-224 / 2^-250 excess
        spec_ref = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=6000.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=1,
        )
        for pwr in (97, 224, 250):
            for hist_ref in ([512.0, half_512, 2.0**-pwr], [2.0**-pwr, half_512, 512.0]):
                with PeriodicCubeContactCpu(spec_ref) as s_ref:
                    off_ref = [s_ref.step(pos, [q_v]) for q_v in hist_ref]
                    sp_ref = s_ref.export_spectrum()
                    m_ref = s_ref.mean_deficit_uM()
                q_ref = np.asarray(hist_ref, dtype=np.float64)[:, None]
                rep_hi = audit_periodic_contact_conservation(
                    spec_ref,
                    spectrum=sp_ref,
                    mean_deficit_uM=np.full_like(m_ref, upper_512),
                    withdrawals_history=q_ref,
                    offered_history=off_ref,
                )
                rep_lo = audit_periodic_contact_conservation(
                    spec_ref,
                    spectrum=sp_ref,
                    mean_deficit_uM=np.full_like(m_ref, 512.0),
                    withdrawals_history=q_ref,
                    offered_history=off_ref,
                )
                assert rep_hi.ok and rep_hi.max_meter_residual_uM == 0.0
                assert not rep_lo.ok

        #    (b) V = 5/4 nonzero signed initial_spectrum with a = +-2^-224 across both parities
        spec_ib = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.25),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=6000.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=1,
        )
        for parity in (0, 1):
            lo_p = 512.0 + parity * 2.0**-43
            hi_p = math.nextafter(lo_p, math.inf)
            for a_init in (2.0**-44, -(2.0**-44), 2.0**-224, -(2.0**-224)):
                for factor in (1.0, 1.25):
                    hist_ib = [640.0, (2 * parity + 1) * 5.0 * 2.0**-46, -a_init * factor]
                    init_ib = np.zeros(spec_ib.spectrum_shape, dtype=np.float64)
                    init_ib[..., 0, 0, 0] = a_init
                    with PeriodicCubeContactCpu(spec_ib) as s_ib:
                        s_ib.import_spectrum(init_ib)
                        off_ib = [s_ib.step(pos, [q_v]) for q_v in hist_ib]
                        sp_ib = s_ib.export_spectrum()
                        m_ib = s_ib.mean_deficit_uM()
                    want_hi = (a_init > 0.0) == (factor == 1.0)
                    nearest_ib = hi_p if want_hi else lo_p
                    other_ib = lo_p if want_hi else hi_p
                    q_ib = np.asarray(hist_ib, dtype=np.float64)[:, None]
                    rep_ok_ib = audit_periodic_contact_conservation(
                        spec_ib,
                        spectrum=sp_ib,
                        mean_deficit_uM=np.full_like(m_ib, nearest_ib),
                        withdrawals_history=q_ib,
                        offered_history=off_ib,
                        initial_spectrum=init_ib,
                    )
                    rep_bad_ib = audit_periodic_contact_conservation(
                        spec_ib,
                        spectrum=sp_ib,
                        mean_deficit_uM=np.full_like(m_ib, other_ib),
                        withdrawals_history=q_ib,
                        offered_history=off_ib,
                        initial_spectrum=init_ib,
                    )
                    assert rep_ok_ib.ok and rep_ok_ib.max_meter_residual_uM == 0.0
                    assert not rep_bad_ib.ok
                    if abs(a_init) == 2.0**-44:
                        assert m_ib.item() == nearest_ib

        # 6. B2 regression: exact post-q2 & midpoint residual on 3-limb volume
        bx_b2 = (2.249218486040066, 3.0565847472412435, 3.2334774417968393)
        hist_b2 = [2537.184734901653, 1.9903838101662753e-13, 9.87592186443087e-30]
        want_b2 = float(
            sum(map(Fraction, hist_b2))
            / (Fraction(bx_b2[0]) * Fraction(bx_b2[1]) * Fraction(bx_b2[2]))
        )
        spec_b2 = _base_spec(
            box_lengths_um=bx_b2,
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=20000.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=1,
        )
        with PeriodicCubeContactCpu(spec_b2) as s_b2:
            off_b2 = [s_b2.step(pos, [q_v]) for q_v in hist_b2]
            sp_b2 = s_b2.export_spectrum()
            m_b2 = s_b2.mean_deficit_uM()
        assert m_b2.item() == want_b2
        rep_b2 = audit_periodic_contact_conservation(
            spec_b2,
            spectrum=sp_b2,
            mean_deficit_uM=m_b2,
            withdrawals_history=np.asarray(hist_b2, dtype=np.float64)[:, None],
            offered_history=off_b2,
        )
        assert rep_b2.ok and rep_b2.max_meter_residual_uM == 0.0

        # 7. B3 regression: subnormal division, near-DBL_MAX (0-D shape), and q = 2^998
        if mode == "shared":
            min_sub = math.nextafter(0.0, math.inf)
            for bx_sub, q_sub in (
                ((1.0, 1.0, 1.25), 3.0 * min_sub),
                ((1.0, 1.0, 1.25), 2.7813423231340002e-308),
                ((1.0 + 2.0**-52, 1.0 - 2.0**-53, 1.0 + 2.0**-52), 2.2250738585072019e-308),
            ):
                spec_sub = _base_spec(
                    box_lengths_um=bx_sub,
                    cube_side_um=0.5,
                    diffusivity_um2_s=1.0,
                    dt_s=0.02,
                    background_conc_uM=10.0,
                    n_bodies=1,
                    mode="shared",
                    gl_inner_nodes=8,
                    gl_outer_nodes=8,
                    k_max=0,
                )
                want_sub = float(
                    Fraction(q_sub)
                    / (Fraction(bx_sub[0]) * Fraction(bx_sub[1]) * Fraction(bx_sub[2]))
                )
                with PeriodicCubeContactCpu(spec_sub) as s_sub:
                    s_sub.step(pos, [q_sub])
                    assert s_sub.mean_deficit_uM().item() == want_sub

            fmax = sys.float_info.max
            hmax = 0.5 * math.ulp(fmax)
            r0d_max = _td_to_f64_rn(fmax, hmax, -min_sub)
            assert r0d_max.shape == () and float(r0d_max) == fmax
            assert float(_td_to_f64_rn(fmax, hmax, 0.0)) == math.inf
            assert float(_td_to_f64_rn(-fmax, -hmax, min_sub)) == -fmax
            assert float(_td_to_f64_rn(-fmax, -hmax, 0.0)) == -math.inf
            assert float(_td_div_td_rn(fmax, hmax, -min_sub, 1.0, 0.0, 0.0)) == fmax
            assert float(_td_div_td_rn(fmax, hmax, 0.0, 1.0, 0.0, 0.0)) == math.inf

            q998 = math.ldexp(1.0, 998)
            spec_998 = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.25),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=math.ldexp(1.0, 1005),
                n_bodies=1,
                mode="shared",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with PeriodicCubeContactCpu(spec_998) as s_998:
                s_998.step(pos, [q998])
                assert s_998.mean_deficit_uM().item() == float(Fraction(q998) / Fraction(5, 4))
                assert math.isfinite(s_998.export_spectrum().item())

        # 8. D571 peer-sign regression: exact matched peer offer sign & value at V=1.0 and V=1.5
        if mode == "focal_matched":
            for vol_ps, bg_ps, first_ps, tick_ps, last_ps, offsets_ps in (
                (1.0, 0.75 + 2.0**-53, 0.375, 2.0**-54, 0.25 + 2.0**-53, (0, 1, 2)),
                (1.5, 5.0 / 12.0, 0.25, 2.0**-55, 0.25 + 2.0**-54, (-2, 0, 1, 2, 3, 8)),
            ):
                for k_max_ps in (0, 2):
                    spec_ps = _base_spec(
                        box_lengths_um=(1.0, 1.0, vol_ps),
                        cube_side_um=0.5,
                        diffusivity_um2_s=1.0,
                        dt_s=0.02,
                        background_conc_uM=bg_ps,
                        n_bodies=1,
                        mode="focal_matched",
                        gl_inner_nodes=8,
                        gl_outer_nodes=8,
                        k_max=k_max_ps,
                    )
                    for k_off in offsets_ps:
                        peers = [first_ps - k_off * tick_ps, last_ps]
                        tot_f = sum(map(Fraction, peers))
                        exact_ps = Fraction(bg_ps) - (
                            tot_f + Fraction(last_ps) / 2
                        ) / Fraction(vol_ps)
                        with (
                            PeriodicCubeContactCpu(spec_ps) as s_dir,
                            PeriodicCubeContactCpu(spec_ps) as s_res,
                        ):
                            offs_ps = [s_dir.step(pos, [0.0], matched_totals=q) for q in peers]
                            st_ps = s_dir.export_state()
                            s_res.import_state(st_ps)
                            vals_ps = []
                            for eng in (s_dir, s_res):
                                try:
                                    v_out = eng.step(pos, [0.0], matched_totals=0.0).item()
                                    assert math.isfinite(v_out) and v_out > 0.0
                                    assert eng.step_index == 3
                                except PeriodicContactError as exc:
                                    assert decode_pcc_error(-20) in str(exc)
                                    assert eng.step_index == 2
                                    v_out = None
                                vals_ps.append(v_out)
                            assert vals_ps[0] == vals_ps[1]
                            assert (vals_ps[0] is not None) == (exact_ps > 0)
                            if exact_ps > 0:
                                assert vals_ps[0] == float(exact_ps)
                                offs_ps.append(np.array([vals_ps[0]]))
                                mt_used = peers + [0.0]
                            else:
                                mt_used = peers
                            rep_ps = audit_periodic_contact_conservation(
                                spec_ps,
                                spectrum=s_dir.export_spectrum(),
                                mean_deficit_uM=s_dir.mean_deficit_uM(),
                                withdrawals_history=np.zeros((len(mt_used), 1)),
                                offered_history=offs_ps,
                                matched_totals_history=np.array(mt_used),
                            )
                            assert rep_ps.ok

                            # Legacy checkpoint without err2/prior_u_err imports cleanly
                            if vol_ps == 1.5 and k_max_ps == 0 and k_off == 8:
                                leg_ps = {
                                    k: v
                                    for k, v in st_ps.items()
                                    if k
                                    not in (
                                        "delayed_err2",
                                        "recent_err2",
                                        "prior_u_err",
                                        "prior_u_err2",
                                    )
                                }
                                with PeriodicCubeContactCpu(spec_ps) as s_leg_ps:
                                    s_leg_ps.import_state(leg_ps)
                                    assert (
                                        s_leg_ps.step(pos, [0.0], matched_totals=0.0).item()
                                        == float(exact_ps)
                                    )

            # Extreme cancellation scales in _td_peer_offer_rn_scalar
            assert (
                _td_peer_offer_rn_scalar(
                    1.0, 0.0, 0.0, math.ldexp(1.0, 200), 0.0, 0.0,
                    -math.ldexp(1.0, 201), 0.0, 0.0, 1.0, 0.0, 0.0,
                )
                == 1.0
            )
            assert (
                _td_peer_offer_rn_scalar(
                    math.ldexp(1.0, 950), 0.0, 0.0, math.ldexp(1.0, 950), 0.0, 0.0,
                    -math.ldexp(1.0, -200), 0.0, 0.0, 1.0, 0.0, 0.0,
                )
                == math.ldexp(1.0, -201)
            )
            assert (
                _td_peer_offer_rn_scalar(
                    math.ldexp(1.0, 950), 0.0, 0.0, math.ldexp(1.0, 950), 0.0, 0.0,
                    math.ldexp(1.0, -200), 0.0, 0.0, 1.0, 0.0, 0.0,
                )
                == -math.ldexp(1.0, -201)
            )
            # Audit R1 B1: live 1076-step geometric halving (no false refusal at step 1073)
            spec_b1 = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=math.ldexp(1.0, 600),
                n_bodies=1,
                mode="focal_matched",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with PeriodicCubeContactCpu(spec_b1) as s_b1:
                for k_step in range(1076):
                    c_step = s_b1.step(pos, [0.0], matched_totals=math.ldexp(1.0, 599 - k_step))
                    if k_step == 1073:
                        assert c_step.item() == math.ldexp(1.0, -474)
            # Audit R1 B1: import_state negative offer must refuse -20 (no false accept)
            with PeriodicCubeContactCpu(spec_b1) as s_b1_neg:
                st_b1 = s_b1_neg.export_state()
                st_b1["incoming"] = np.array([[math.ldexp(1.0, 600)]], dtype=np.float64)
                st_b1["incoming_err"] = np.array([[math.ldexp(1.0, -473)]], dtype=np.float64)
                st_b1["incoming_err2"] = np.array([[0.0]], dtype=np.float64)
                st_b1["prior_u"] = np.array([[-math.ldexp(1.0, -474)]], dtype=np.float64)
                s_b1_neg.import_state(st_b1)
                with pytest.raises(PeriodicContactError):
                    s_b1_neg.offer(pos)
            # Audit R1 B1 direct V=1e150, p1, c1, 3-term, subnormal-truncated, NB2 & NB4 checks
            assert (
                _td_peer_offer_rn_scalar(
                    1.0, 0.0, 0.0, 1.0e150, math.ldexp(1.0, -500), 0.0,
                    -math.ldexp(1.0, -501), 0.0, 0.0, 1.0e150, 0.0, 0.0,
                )
                < 0.0
            )
            assert (
                _td_peer_offer_rn_scalar(
                    1.0, 0.0, 0.0, 1.0e150, -math.ldexp(1.0, -500), 0.0,
                    math.ldexp(1.0, -501), 0.0, 0.0, 1.0e150, 0.0, 0.0,
                )
                > 0.0
            )
            assert (
                _td_peer_offer_rn_scalar(
                    math.ldexp(1.0, 600), 0.0, 0.0, -math.ldexp(1.0, -500), 0.0, 0.0,
                    math.ldexp(1.0, 601), math.ldexp(1.0, -498), 0.0, 1.0, 0.0, 0.0,
                )
                < 0.0
            )
            assert (
                _td_peer_offer_rn_scalar(
                    math.ldexp(1.0, 600), -math.ldexp(1.0, -498), 0.0,
                    math.ldexp(1.0, 600), 0.0, 0.0,
                    math.ldexp(1.0, -499), 0.0, 0.0, 1.0, 0.0, 0.0,
                )
                == 3.0 * math.ldexp(1.0, -500)
            )
            assert (
                _td_peer_offer_rn_scalar(
                    math.ldexp(1.0, 600), 0.0, 0.0,
                    math.ldexp(1.0, 600), math.ldexp(1.0, -450) + math.ldexp(1.0, -490), 0.0,
                    -math.ldexp(1.0, -449), 0.0, 0.0, 1.0, 0.0, 0.0,
                )
                == -math.ldexp(1.0, -490)
            )
            assert math.copysign(1.0, _ldexp_safe(-1.0, -1080)) == -1.0
            # Audit R2 B2: c_bg=2^1021 cancels incoming while small normal short_val survives
            assert (
                _td_peer_offer_rn_scalar(
                    math.ldexp(1.0, 1021), 0.0, math.ldexp(1.0, -961),
                    math.ldexp(1.0, 1021), 0.0, 0.0,
                    -math.ldexp(1.0, -961), 0.0, 0.0, 1.0, 0.0, 0.0,
                )
                == -math.ldexp(1.0, -962)
            )
            spec_b2_live = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=math.ldexp(1.0, 1021),
                n_bodies=1,
                mode="focal_matched",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with PeriodicCubeContactCpu(spec_b2_live) as s_b2_live:
                for k_step in range(1985):
                    s_b2_live.step(pos, [0.0], matched_totals=math.ldexp(1.0, 1020 - k_step))
                c_1985 = s_b2_live.step(
                    pos, [math.ldexp(1.0, -965)], matched_totals=math.ldexp(1.0, -964)
                )
                assert c_1985.item() > 0.0
                with pytest.raises(PeriodicContactError):
                    s_b2_live.offer(pos)

            # D574 --peer-order regression: monotone non-increasing offer across h=0..4*2^-56
            po_base = float.fromhex("0x1.140188de98f12p-1")
            po_tick = math.ldexp(1.0, -56)
            po_first = 0.125 - 2.0 * po_tick
            po_pos2 = np.array([[0.0, 0.0, 0.0], [0.375, 0.375, 0.375]], dtype=np.float64)
            for n_po in (1, 2):
                pos_po = po_pos2[:n_po]
                for off_po in (-math.ldexp(1.0, -20), 0.0, math.ldexp(1.0, -20)):
                    spec_po = _base_spec(
                        box_lengths_um=(1.0, 1.0, 1.0),
                        cube_side_um=0.875,
                        diffusivity_um2_s=1.0,
                        dt_s=0.02,
                        background_conc_uM=po_base + off_po,
                        n_bodies=n_po,
                        mode="focal_matched",
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                    )
                    vals_po: list[float | None] = []
                    for h_po in (0.0, po_tick, 2.0 * po_tick, 4.0 * po_tick):
                        with (
                            PeriodicCubeContactCpu(spec_po) as s_po,
                            PeriodicCubeContactCpu(spec_po) as s_po_res,
                        ):
                            for own_q, peer_q in ((po_first, h_po), (0.25, 0.0)):
                                if n_po == 1:
                                    s_po.step(pos_po, [own_q], matched_totals=own_q + peer_q)
                                else:
                                    s_po.step(pos_po, [own_q, peer_q])
                            s_po_res.import_state(s_po.export_state())
                            pair_out: list[float | None] = []
                            for eng in (s_po, s_po_res):
                                try:
                                    c_out = eng.step(
                                        pos_po,
                                        np.zeros(n_po),
                                        matched_totals=0.0 if n_po == 1 else None,
                                    )
                                    pair_out.append(float(c_out[0]))
                                except PeriodicContactError:
                                    pair_out.append(None)
                            assert pair_out[0] == pair_out[1]
                            vals_po.append(pair_out[0])
                    if off_po != 0.0:
                        assert all((v is not None) == (off_po > 0.0) for v in vals_po)
                    assert all(
                        b is None or (a is not None and b <= a)
                        for a, b in zip(vals_po, vals_po[1:], strict=False)
                    )

        # 9. D571 inventory-return regression: 3-limb k=0 spectral mode survives 107-bit return
        for k_max_ir in (0, 2):
            spec_ir = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=2.0**67,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=k_max_ir,
            )
            for sign_ir in (1.0, -1.0):
                big_ir = sign_ir * 2.0**62
                mid_ir = sign_ir * 256.0
                tiny_ir = sign_ir * 2.0**-45
                for early_ir in (True, False):
                    hist_ir = [
                        big_ir,
                        mid_ir,
                        tiny_ir if early_ir else 0.0,
                        0.0,
                        -big_ir,
                        -mid_ir,
                        0.0 if early_ir else tiny_ir,
                        0.0,
                    ]
                    with (
                        PeriodicCubeContactCpu(spec_ir) as s_ir,
                        PeriodicCubeContactCpu(spec_ir) as s_ir_res,
                    ):
                        offs_ir = [s_ir.step(pos, [q_v]) for q_v in hist_ir[:4]]
                        s_ir_res.import_state(s_ir.export_state())
                        for q_v in hist_ir[4:]:
                            c_dir = s_ir.step(pos, [q_v])
                            c_res = s_ir_res.step(pos, [q_v])
                            assert np.array_equal(c_dir, c_res)
                            offs_ir.append(c_dir)
                        sp_ir = s_ir.export_spectrum()
                        m_ir = s_ir.mean_deficit_uM()
                        assert np.array_equal(s_ir_res.export_spectrum(), sp_ir)
                        assert np.array_equal(s_ir_res.mean_deficit_uM(), m_ir)
                        assert sp_ir[..., 0, 0, 0].item() == tiny_ir
                        assert m_ir.item() == tiny_ir
                        rep_ir = audit_periodic_contact_conservation(
                            spec_ir,
                            spectrum=sp_ir,
                            mean_deficit_uM=m_ir,
                            withdrawals_history=np.asarray(hist_ir, dtype=np.float64)[:, None],
                            offered_history=offs_ir,
                        )
                        assert rep_ir.ok and rep_ir.max_mass_residual_uM == 0.0

        # 10. D595 Finding #6 Cases 4a & 4b (CPU, all 3 modes): k = 0 3-limb delayed_mass
        #     compensation preserved in offer() with zero sqrt(V) round-trip error.
        for pwr_4a in (44, 45, 97):
            spec_4a = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.875,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=512.0,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            hist_4a: list[float] = []
            for exp_k in range(8, -pwr_4a - 1, -1):
                hist_4a.append(math.ldexp(1.0, exp_k))
                hist_4a.append(0.0)
            with PeriodicCubeContactCpu(spec_4a) as c_4a:
                for qv in hist_4a:
                    c_4a.step(pos, [qv])
                o_4a = c_4a.offer(pos)
                assert o_4a.item() == math.ldexp(1.0, -pwr_4a)
                st_4a = c_4a.export_state()
                if pwr_4a >= 45:
                    assert st_4a["delayed_mass"].item() == 512.0
                    assert st_4a["delayed_mass_err"].item() == -math.ldexp(1.0, -pwr_4a)
                # Legacy state lacking delayed_mass/recent_mass reconstructs exact +2^-pwr_4a
                st_4a_nodm = {
                    k: v
                    for k, v in st_4a.items()
                    if not k.startswith(("delayed_mass", "recent_mass"))
                }
                with PeriodicCubeContactCpu(spec_4a) as c_4a_leg:
                    c_4a_leg.import_state(st_4a_nodm)
                    assert np.array_equal(c_4a_leg.offer(pos), o_4a)

        for box_4b in ((1.1, 1.3, 1.7), (3.0, 3.0, 3.0)):
            vol_4b = Fraction(box_4b[0]) * Fraction(box_4b[1]) * Fraction(box_4b[2])
            c_star_4b = float(Fraction(100.0) / vol_4b)
            # Direct 2-step take(100.0), take(0.0) exact 0-ULP offer (no ±1-2 ULP drift)
            bg_hi_4b = c_star_4b + 1000.0
            sp_4b_hi = _base_spec(
                box_lengths_um=box_4b,
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.05,
                background_conc_uM=bg_hi_4b,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with PeriodicCubeContactCpu(sp_4b_hi) as c_4b_hi:
                c_4b_hi.step(pos, [100.0])
                c_4b_hi.step(pos, [0.0])
                assert c_4b_hi.offer(pos).item() == float(
                    Fraction(bg_hi_4b) - Fraction(100.0) / vol_4b
                )
                st_100_4b = c_4b_hi.export_state()
            # Exact ±1 ULP sign boundary around 100.0 / V
            for bg_4b in (
                math.nextafter(c_star_4b, -math.inf),
                c_star_4b,
                math.nextafter(c_star_4b, math.inf),
            ):
                exact_4b = Fraction(bg_4b) - Fraction(100.0) / vol_4b
                sp_4b = replace(sp_4b_hi, background_conc_uM=bg_4b)
                st_use = {**st_100_4b, "spec_sha256": sp_4b.sha256}
                with PeriodicCubeContactCpu(sp_4b) as c_4b:
                    c_4b.import_state(st_use)
                    if exact_4b <= 0:
                        with pytest.raises(PeriodicContactError, match="non-positive"):
                            c_4b.offer(pos)
                    else:
                        assert c_4b.offer(pos).item() == float(exact_4b)

        # Exact zero on irrational sqrt(27): L=(3,3,3), c_bg=1.0, delayed_mass=27.0 -> refuse!
        sp_4c_hi = _base_spec(
            box_lengths_um=(3.0, 3.0, 3.0),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.05,
            background_conc_uM=250.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=0,
        )
        sp_4c = replace(sp_4c_hi, background_conc_uM=1.0)
        with PeriodicCubeContactCpu(sp_4c_hi) as c_4c_hi:
            c_4c_hi.step(pos, [27.0])
            c_4c_hi.step(pos, [0.0])
            st_27_4c = {**c_4c_hi.export_state(), "spec_sha256": sp_4c.sha256}
        with PeriodicCubeContactCpu(sp_4c) as c_4c:
            c_4c.import_state(st_27_4c)
            with pytest.raises(PeriodicContactError, match="non-positive"):
                c_4c.offer(pos)


# ===========================================================================
# 4. Guarded Live-GPU Integration Tests (Skipped cleanly without CUDA GPU)
# ===========================================================================


_GPU_AVAILABLE = has_cuda_toolchain() and has_cuda_gpu()
_SKIP_GPU = pytest.mark.skipif(
    not _GPU_AVAILABLE,
    reason="Requires CUDA toolkit (nvcc) and visible NVIDIA GPU",
)


@pytest.fixture(scope="module")
def gpu_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("pcc_gpu_cache")


@_SKIP_GPU
class TestPeriodicCubeContactGpuLive:
    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    @pytest.mark.parametrize("fmad", [False, True])
    def test_gpu_vs_cpu_parity_all_modes(
        self, mode: str, fmad: bool, gpu_cache_dir: Path
    ) -> None:
        spec = _base_spec(
            box_lengths_um=(24.0, 20.0, 16.0),
            cube_side_um=2.0,
            diffusivity_um2_s=915.0,
            dt_s=0.0125,
            background_conc_uM=18.5,
            n_bodies=6,
            mode=mode,
            gl_inner_nodes=40,
            gl_outer_nodes=12,
            k_max=4,
            n_chambers=1,
        )
        rng = np.random.default_rng(2026 + int(spec.mode_enum))
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        n_steps = 15
        pos_seq = rng.uniform(0.0, box, size=(n_steps, 6, 3))
        q_seq = rng.uniform(0.1, 1.2, size=(n_steps, 6))

        with (
            PeriodicCubeContactCpu(spec) as cpu,
            PeriodicCubeContactGpu(spec, fmad=fmad, cache_dir=gpu_cache_dir) as gpu,
        ):
            assert gpu.ptxas_diagnostics is not None
            assert gpu.ptxas_diagnostics.total_spill_bytes == 0
            offers_gpu = []
            max_conc_diff = 0.0
            for t in range(n_steps):
                c_cpu = cpu.step(pos_seq[t], q_seq[t])
                c_gpu = gpu.step(pos_seq[t], q_seq[t])
                offers_gpu.append(c_gpu)
                max_conc_diff = max(max_conc_diff, float(np.max(np.abs(c_gpu - c_cpu))))
            spec_gpu = gpu.export_spectrum()
            spec_cpu = cpu.export_spectrum()
            def_gpu = gpu.mean_deficit_uM()
            def_cpu = cpu.mean_deficit_uM()

        assert max_conc_diff <= 5e-15, f"{mode} fmad={fmad} conc diff={max_conc_diff:.3e}"
        assert float(np.max(np.abs(spec_gpu - spec_cpu))) <= 5e-15
        assert float(np.max(np.abs(def_gpu - def_cpu))) <= 5e-15

        rep = audit_periodic_contact_conservation(
            spec,
            spectrum=spec_gpu,
            mean_deficit_uM=def_gpu,
            withdrawals_history=q_seq,
            offered_history=np.asarray(offers_gpu),
        )
        assert rep.ok and rep.max_mass_residual_uM < 1e-15

    def test_gpu_batched_m3_and_spectrum_roundtrip_zero_ulp(
        self, gpu_cache_dir: Path
    ) -> None:
        # Also verify cache hit does not recompile
        so1, _ = compile_periodic_contact_library(fmad=True, cache_dir=gpu_cache_dir)
        mtime1 = so1.stat().st_mtime_ns
        so2, _ = compile_periodic_contact_library(fmad=True, cache_dir=gpu_cache_dir)
        assert so2 == so1 and so2.stat().st_mtime_ns == mtime1

        spec_3 = _base_spec(mode="shared", n_bodies=4, n_chambers=3, k_max=3)
        spec_1 = _base_spec(mode="shared", n_bodies=4, n_chambers=1, k_max=3)
        rng = np.random.default_rng(4242)
        box = np.array(spec_3.box_lengths_um, dtype=np.float64)
        pos = rng.uniform(0.0, box, size=(10, 3, 4, 3))
        q = rng.uniform(0.2, 1.0, size=(10, 3, 4))
        q[5] = 0.0

        with (
            PeriodicCubeContactGpu(spec_3, cache_dir=gpu_cache_dir) as g3,
            PeriodicCubeContactGpu(spec_1, cache_dir=gpu_cache_dir) as g0,
            PeriodicCubeContactGpu(spec_1, cache_dir=gpu_cache_dir) as g1,
            PeriodicCubeContactGpu(spec_1, cache_dir=gpu_cache_dir) as g2,
            PeriodicCubeContactGpu(spec_3, cache_dir=gpu_cache_dir) as g3_ckpt,
        ):
            singles = [g0, g1, g2]
            for t in range(6):
                c3 = g3.step(pos[t], q[t])
                for ch, gs in enumerate(singles):
                    assert np.array_equal(c3[ch], gs.step(pos[t, ch], q[t, ch]))
            ckpt = g3.export_spectrum()
            g3_ckpt.import_spectrum(ckpt)
            assert np.array_equal(g3_ckpt.export_spectrum(), ckpt)
            for t in range(6, 10):
                c_ref = g3.step(pos[t], q[t])
                c_res = g3_ckpt.step(pos[t], q[t])
                assert float(np.max(np.abs(c_ref - c_res))) <= 1e-15
            sp_ref = g3.export_spectrum()
            sp_res = g3_ckpt.export_spectrum()
            assert float(np.max(np.abs(sp_ref[..., 0, 0, 0] - sp_res[..., 0, 0, 0]))) <= 1e-15
            sp_ref_nz = sp_ref.copy()
            sp_res_nz = sp_res.copy()
            sp_ref_nz[..., 0, 0, 0] = 0.0
            sp_res_nz[..., 0, 0, 0] = 0.0
            assert np.array_equal(sp_ref_nz, sp_res_nz)

    def test_gpu_device_pointer_api_zero_ulp_vs_host_api(
        self, gpu_cache_dir: Path
    ) -> None:
        tc = find_toolchain()
        cudart = ct.CDLL(str(tc.cudart_so))
        cudart.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        cudart.cudaMalloc.restype = ct.c_int
        cudart.cudaFree.argtypes = [ct.c_void_p]
        cudart.cudaFree.restype = ct.c_int
        cudart.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
        cudart.cudaMemcpy.restype = ct.c_int
        h2d, d2h = 1, 2

        spec = _base_spec(mode="focal_matched", n_bodies=5, n_chambers=2, k_max=3)
        rng = np.random.default_rng(9001)
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        pos = rng.uniform(0.0, box, size=(8, 2, 5, 3))
        q = rng.uniform(0.1, 0.8, size=(8, 2, 5))

        d_pos = ct.c_void_p()
        d_offer = ct.c_void_p()
        d_q = ct.c_void_p()
        pos_bytes = 2 * 5 * 3 * 8
        sc_bytes = 2 * 5 * 8
        assert cudart.cudaMalloc(ct.byref(d_pos), pos_bytes) == 0
        assert cudart.cudaMalloc(ct.byref(d_offer), sc_bytes) == 0
        assert cudart.cudaMalloc(ct.byref(d_q), sc_bytes) == 0
        host_out = np.empty((2, 5), dtype=np.float64)
        try:
            with (
                PeriodicCubeContactGpu(spec, cache_dir=gpu_cache_dir) as g_host,
                PeriodicCubeContactGpu(spec, cache_dir=gpu_cache_dir) as g_dev,
            ):
                for t in range(8):
                    c_host = g_host.step(pos[t], q[t])
                    p_t = np.ascontiguousarray(pos[t], dtype=np.float64)
                    q_t = np.ascontiguousarray(q[t], dtype=np.float64)
                    assert cudart.cudaMemcpy(d_pos, p_t.ctypes.data, pos_bytes, h2d) == 0
                    assert cudart.cudaMemcpy(d_q, q_t.ctypes.data, sc_bytes, h2d) == 0
                    sync_flag = (t % 2 == 0)
                    g_dev.offer_device(int(d_pos.value), int(d_offer.value), sync=sync_flag)
                    g_dev.take_device(int(d_q.value), sync=True)
                    assert g_dev.last_error_flag() == 0
                    assert cudart.cudaMemcpy(host_out.ctypes.data, d_offer, sc_bytes, d2h) == 0
                    assert np.array_equal(host_out, c_host)
                assert np.array_equal(g_dev.export_spectrum(), g_host.export_spectrum())
                assert np.array_equal(g_dev.mean_deficit_uM(), g_host.mean_deficit_uM())
        finally:
            cudart.cudaFree(d_pos)
            cudart.cudaFree(d_offer)
            cudart.cudaFree(d_q)

    def test_gpu_external_stream_sticky_async_error_and_reoffer_guard(
        self, gpu_cache_dir: Path
    ) -> None:
        """B1 & B2 GPU regression: non-null CUDA stream + sticky async -20 + failed re-offer."""
        tc = find_toolchain()
        cudart = ct.CDLL(str(tc.cudart_so))
        cudart.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        cudart.cudaMalloc.restype = ct.c_int
        cudart.cudaFree.argtypes = [ct.c_void_p]
        cudart.cudaFree.restype = ct.c_int
        cudart.cudaMemcpyAsync.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_void_p
        ]
        cudart.cudaMemcpyAsync.restype = ct.c_int
        cudart.cudaStreamCreate.argtypes = [ct.POINTER(ct.c_void_p)]
        cudart.cudaStreamCreate.restype = ct.c_int
        cudart.cudaStreamDestroy.argtypes = [ct.c_void_p]
        cudart.cudaStreamDestroy.restype = ct.c_int
        cudart.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        cudart.cudaStreamSynchronize.restype = ct.c_int
        h2d = 1

        spec = _base_spec(
            box_lengths_um=(20.0, 20.0, 16.0),
            cube_side_um=2.0,
            background_conc_uM=2.0,
            n_bodies=2,
            mode="shared",
            k_max=2,
        )
        pos_far = np.ascontiguousarray([[1.0, 1.0, 1.0], [11.0, 11.0, 9.0]], dtype=np.float64)
        pos_ovl = np.ascontiguousarray([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        q_big = np.ascontiguousarray([160.0, 160.0], dtype=np.float64)
        q_neg = np.ascontiguousarray([-160.0, -160.0], dtype=np.float64)
        q_small = np.ascontiguousarray([0.1, 0.1], dtype=np.float64)

        # B2 GPU check: failed re-offer clears Python & C offer_ready
        with PeriodicCubeContactGpu(spec, cache_dir=gpu_cache_dir) as g_b2:
            g_b2.step(pos_far, q_big)
            c_ok = g_b2.offer(pos_far)
            assert np.all(c_ok > 0.0)
            with pytest.raises(PeriodicContactError):
                g_b2.offer(pos_ovl)
            with pytest.raises(PeriodicContactError):
                g_b2.take(q_small)
            # Failed replacement offer(NaN / wrong_shape) & offer_device(0, ...) clear offer_ready
            for bad_pos in (
                np.ascontiguousarray([[math.nan, 1.0, 1.0], [11.0, 11.0, 9.0]], dtype=np.float64),
                np.zeros((3, 3), dtype=np.float64),
            ):
                assert np.array_equal(g_b2.offer(pos_far), c_ok)
                with pytest.raises(ValueError):
                    g_b2.offer(bad_pos)
                with pytest.raises(PeriodicContactError):
                    g_b2.take(q_small)
            assert np.array_equal(g_b2.offer(pos_far), c_ok)
            with pytest.raises(ValueError):
                g_b2.offer_device(0, 1)
            with pytest.raises(PeriodicContactError):
                g_b2.take(q_small)
            assert np.array_equal(g_b2.offer(pos_far), c_ok)
            g_b2.take(q_small)

        # B1 GPU check: explicit non-null stream + multi-step sync=False sticky error
        ext_stream = ct.c_void_p()
        d_pos_far = ct.c_void_p()
        d_pos_ovl = ct.c_void_p()
        d_offer = ct.c_void_p()
        d_q_big = ct.c_void_p()
        d_q_neg = ct.c_void_p()
        d_q_small = ct.c_void_p()
        pos_bytes = 2 * 3 * 8
        sc_bytes = 2 * 8
        assert cudart.cudaStreamCreate(ct.byref(ext_stream)) == 0
        for ptr, nbytes in (
            (d_pos_far, pos_bytes),
            (d_pos_ovl, pos_bytes),
            (d_offer, sc_bytes),
            (d_q_big, sc_bytes),
            (d_q_neg, sc_bytes),
            (d_q_small, sc_bytes),
        ):
            assert cudart.cudaMalloc(ct.byref(ptr), nbytes) == 0
        try:
            st = int(ext_stream.value)
            for dst, src, nbytes in (
                (d_pos_far, pos_far.ctypes.data, pos_bytes),
                (d_pos_ovl, pos_ovl.ctypes.data, pos_bytes),
                (d_q_big, q_big.ctypes.data, sc_bytes),
                (d_q_neg, q_neg.ctypes.data, sc_bytes),
                (d_q_small, q_small.ctypes.data, sc_bytes),
            ):
                assert cudart.cudaMemcpyAsync(dst, src, nbytes, h2d, ext_stream) == 0

            with PeriodicCubeContactGpu(spec, cache_dir=gpu_cache_dir) as g_ext:
                # Step 0 (healthy) on ext_stream, sync=False
                g_ext.offer_device(int(d_pos_far.value), int(d_offer.value), stream=st, sync=False)
                g_ext.take_device(int(d_q_big.value), stream=st, sync=False)
                # Step 1 (triggers -20 positivity failure on overlapping cubes!), sync=False
                g_ext.offer_device(int(d_pos_ovl.value), int(d_offer.value), stream=st, sync=False)
                g_ext.take_device(int(d_q_neg.value), stream=st, sync=False)
                # Step 2 (healthy again at pos_far after negative withdrawal!), sync=False
                g_ext.offer_device(int(d_pos_far.value), int(d_offer.value), stream=st, sync=False)
                g_ext.take_device(int(d_q_small.value), stream=st, sync=False)
                # Cross-stream readback on h->stream MUST wait for ext_stream & observe sticky -20!
                assert g_ext.last_error_flag() == -20
                # Cross-stream spectrum & deficit readback must also be race-free & finite
                sp_out = g_ext.export_spectrum()
                def_out = g_ext.mean_deficit_uM()
                assert np.all(np.isfinite(sp_out)) and np.all(np.isfinite(def_out))
                # Next healthy offer clears the previously observed error flag cleanly
                c_next = g_ext.offer(pos_far)
                assert np.all(c_next > 0.0)
                assert g_ext.last_error_flag() == 0

            # Audit R3 B2: device-NaN position via offer_device must fail closed (-20)
            # immediately (never hanging in periodic image loops) across all precisions.
            pos_nan = pos_far.copy()
            pos_nan[0, 0] = np.nan
            d_pos_nan = ct.c_void_p()
            assert cudart.cudaMalloc(ct.byref(d_pos_nan), pos_bytes) == 0
            try:
                rc_cp = cudart.cudaMemcpyAsync(
                    d_pos_nan, pos_nan.ctypes.data, pos_bytes, h2d, ext_stream
                )
                assert rc_cp == 0
                assert cudart.cudaStreamSynchronize(ext_stream) == 0
                for prec_nan in ("double_double", "auto", "fp64"):
                    with PeriodicCubeContactGpu(
                        spec, cache_dir=gpu_cache_dir, short_lag_precision=prec_nan
                    ) as g_nan:
                        g_nan.offer_device(
                            int(d_pos_far.value), int(d_offer.value), stream=st, sync=True
                        )
                        g_nan.take_device(int(d_q_small.value), stream=st, sync=True)
                        with pytest.raises(PeriodicContactError, match="non-positive"):
                            g_nan.offer_device(
                                int(d_pos_nan.value), int(d_offer.value), stream=st, sync=True
                            )
                        assert g_nan.last_error_flag() == -20
            finally:
                cudart.cudaFree(d_pos_nan)
            assert cudart.cudaStreamSynchronize(ext_stream) == 0
        finally:
            for ptr in (d_pos_far, d_pos_ovl, d_offer, d_q_big, d_q_neg, d_q_small):
                cudart.cudaFree(ptr)
            cudart.cudaStreamDestroy(ext_stream)

    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_gpu_compensated_zero_mode_and_restart_parity(
        self, mode: str, gpu_cache_dir: Path
    ) -> None:
        """GPU parity for 106-bit k=0/meter compensation and exact spectrum restart."""
        pos = np.zeros((1, 3), dtype=np.float64)
        for c_bg, hist in (
            (20.0, [0.1] * 100),
            (6000.0, [512.0, 2.0**-45, -512.0]),
            (6000.0, [128.0, 2.0**-46, 2.0**-46]),
        ):
            spec = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=c_bg,
                n_bodies=1,
                mode=mode,
                k_max=2,
            )
            with (
                PeriodicCubeContactCpu(spec) as cpu,
                PeriodicCubeContactGpu(spec, cache_dir=gpu_cache_dir) as gpu,
            ):
                for q_val in hist:
                    cpu.step(pos, [q_val])
                    gpu.step(pos, [q_val])
                expected = math.fsum(hist)
                assert gpu.export_spectrum()[..., 0, 0, 0].item() == expected
                assert gpu.mean_deficit_uM().item() == expected
                assert np.array_equal(
                    gpu.export_spectrum()[..., 0, 0, 0], cpu.export_spectrum()[..., 0, 0, 0]
                )
                assert np.array_equal(gpu.mean_deficit_uM(), cpu.mean_deficit_uM())

        # Exact spectrum restart parity on GPU
        spec_r = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=5.0,
            n_bodies=1,
            mode=mode,
            k_max=2,
        )
        mt = mode == "focal_matched"
        with (
            PeriodicCubeContactGpu(spec_r, cache_dir=gpu_cache_dir) as g_orig,
            PeriodicCubeContactGpu(spec_r, cache_dir=gpu_cache_dir) as g_spec,
        ):
            g_orig.step(pos, [0.1], matched_totals=0.2 if mt else None)
            g_orig.step(pos, [0.0], matched_totals=0.0 if mt else None)
            g_spec.import_spectrum(g_orig.export_spectrum())
            c_orig = g_orig.step(pos, [0.1], matched_totals=0.5 if mt else None)
            c_spec = g_spec.step(pos, [0.1], matched_totals=0.5 if mt else None)
            assert np.array_equal(c_orig, c_spec)
            assert np.array_equal(g_orig.export_spectrum(), g_spec.export_spectrum())
            assert g_orig.export_spectrum()[..., 0, 0, 0].item() == (0.7 if mt else 0.2)

        # Exact 3-limb meter midpoint & exact division GPU == CPU 0-ULP parity
        b_tie = 32.0 + 9.0 * 2.0**-47
        half_512 = 2.0**-44
        upper_512 = math.nextafter(512.0, math.inf)
        for lz_val, vals in (
            (1.0, [512.0, half_512]),
            (1.0, [512.0, half_512, 2.0**-97]),
            (1.125, [544.0, math.nextafter(b_tie, 0.0)]),
            (1.125, [544.0, b_tie]),
            (1.125, [544.0, math.nextafter(b_tie, math.inf)]),
        ):
            spec_mp = _base_spec(
                box_lengths_um=(1.0, 1.0, lz_val),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=6000.0,
                n_bodies=1,
                mode=mode,
                k_max=2,
            )
            nearest_even = float(sum(map(Fraction, vals)) / Fraction(lz_val))
            for hist_mp in (vals, vals[::-1]):
                with (
                    PeriodicCubeContactCpu(spec_mp) as cpu_mp,
                    PeriodicCubeContactGpu(spec_mp, cache_dir=gpu_cache_dir) as gpu_mp,
                ):
                    assert gpu_mp.ptxas_diagnostics is not None
                    assert gpu_mp.ptxas_diagnostics.total_spill_bytes == 0
                    off_g = [gpu_mp.step(pos, [q_v]) for q_v in hist_mp]
                    for q_v in hist_mp:
                        cpu_mp.step(pos, [q_v])
                    m_cpu = cpu_mp.mean_deficit_uM()
                    m_gpu = gpu_mp.mean_deficit_uM()
                    assert m_cpu.item() == nearest_even
                    assert m_gpu.item() == nearest_even
                    assert np.array_equal(m_gpu, m_cpu)
                    assert np.array_equal(
                        gpu_mp.export_spectrum()[..., 0, 0, 0],
                        cpu_mp.export_spectrum()[..., 0, 0, 0],
                    )
                    rep_g = audit_periodic_contact_conservation(
                        spec_mp,
                        spectrum=gpu_mp.export_spectrum(),
                        mean_deficit_uM=m_gpu,
                        withdrawals_history=np.asarray(hist_mp, dtype=np.float64)[:, None],
                        offered_history=off_g,
                    )
                    assert rep_g.ok and rep_g.max_meter_residual_uM == 0.0

        # GPU == CPU 0-ULP parity on V = 1.25 initial_boundary (a = +-2^-44, +-2^-224)
        spec_ib = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.25),
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=6000.0,
            n_bodies=1,
            mode=mode,
            k_max=2,
        )
        for a_init, factor in ((2.0**-44, 1.0), (-(2.0**-44), 1.25), (2.0**-224, 1.0)):
            hist_ib = [640.0, 5.0 * 2.0**-46, -a_init * factor]
            init_ib = np.zeros(spec_ib.spectrum_shape, dtype=np.float64)
            init_ib[..., 0, 0, 0] = a_init
            with (
                PeriodicCubeContactCpu(spec_ib) as cpu_ib,
                PeriodicCubeContactGpu(spec_ib, cache_dir=gpu_cache_dir) as gpu_ib,
            ):
                cpu_ib.import_spectrum(init_ib)
                gpu_ib.import_spectrum(init_ib)
                assert np.array_equal(gpu_ib.mean_deficit_uM(), cpu_ib.mean_deficit_uM())
                off_ib = [gpu_ib.step(pos, [q_v]) for q_v in hist_ib]
                for q_v in hist_ib:
                    cpu_ib.step(pos, [q_v])
                assert np.array_equal(gpu_ib.mean_deficit_uM(), cpu_ib.mean_deficit_uM())
                want_ib = upper_512 if ((a_init > 0.0) == (factor == 1.0)) else 512.0
                if abs(a_init) == 2.0**-44:
                    assert gpu_ib.mean_deficit_uM().item() == want_ib
                rep_ib = audit_periodic_contact_conservation(
                    spec_ib,
                    spectrum=gpu_ib.export_spectrum(),
                    mean_deficit_uM=np.full_like(gpu_ib.mean_deficit_uM(), want_ib),
                    withdrawals_history=np.asarray(hist_ib, dtype=np.float64)[:, None],
                    offered_history=off_ib,
                    initial_spectrum=init_ib,
                )
                assert rep_ib.ok and rep_ib.max_meter_residual_uM == 0.0

        # B2 GPU == CPU 0-ULP parity on 3-limb volume midpoint (all 3 modes)
        bx_b2 = (2.249218486040066, 3.0565847472412435, 3.2334774417968393)
        hist_b2 = [2537.184734901653, 1.9903838101662753e-13, 9.87592186443087e-30]
        want_b2 = float(
            sum(map(Fraction, hist_b2))
            / (Fraction(bx_b2[0]) * Fraction(bx_b2[1]) * Fraction(bx_b2[2]))
        )
        spec_b2 = _base_spec(
            box_lengths_um=bx_b2,
            cube_side_um=0.5,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=20000.0,
            n_bodies=1,
            mode=mode,
            k_max=1,
        )
        with (
            PeriodicCubeContactCpu(spec_b2) as cpu_b2,
            PeriodicCubeContactGpu(spec_b2, cache_dir=gpu_cache_dir) as gpu_b2,
        ):
            off_b2 = [gpu_b2.step(pos, [q_v]) for q_v in hist_b2]
            for q_v in hist_b2:
                cpu_b2.step(pos, [q_v])
            m_cpu_b2 = cpu_b2.mean_deficit_uM()
            m_gpu_b2 = gpu_b2.mean_deficit_uM()
            assert m_cpu_b2.item() == want_b2
            assert np.array_equal(m_gpu_b2, m_cpu_b2)
            rep_b2 = audit_periodic_contact_conservation(
                spec_b2,
                spectrum=gpu_b2.export_spectrum(),
                mean_deficit_uM=m_gpu_b2,
                withdrawals_history=np.asarray(hist_b2, dtype=np.float64)[:, None],
                offered_history=off_b2,
            )
            assert rep_b2.ok and rep_b2.max_meter_residual_uM == 0.0

        # B3(a) & B3(c) GPU == CPU 0-ULP parity for subnormals and q = 2^998
        if mode == "shared":
            min_sub = math.nextafter(0.0, math.inf)
            for bx_sub, q_sub in (
                ((1.0, 1.0, 1.25), 3.0 * min_sub),
                ((1.0 + 2.0**-52, 1.0 - 2.0**-53, 1.0 + 2.0**-52), 2.2250738585072019e-308),
            ):
                spec_sub = _base_spec(
                    box_lengths_um=bx_sub,
                    cube_side_um=0.5,
                    diffusivity_um2_s=1.0,
                    dt_s=0.02,
                    background_conc_uM=10.0,
                    n_bodies=1,
                    mode="shared",
                    k_max=0,
                )
                want_sub = float(
                    Fraction(q_sub)
                    / (Fraction(bx_sub[0]) * Fraction(bx_sub[1]) * Fraction(bx_sub[2]))
                )
                with (
                    PeriodicCubeContactCpu(spec_sub) as cpu_sub,
                    PeriodicCubeContactGpu(spec_sub, cache_dir=gpu_cache_dir) as gpu_sub,
                ):
                    cpu_sub.step(pos, [q_sub])
                    gpu_sub.step(pos, [q_sub])
                    assert gpu_sub.mean_deficit_uM().item() == want_sub
                    assert np.array_equal(gpu_sub.mean_deficit_uM(), cpu_sub.mean_deficit_uM())

            q998 = math.ldexp(1.0, 998)
            spec_998 = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.25),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=math.ldexp(1.0, 1005),
                n_bodies=1,
                mode="shared",
                k_max=0,
            )
            with (
                PeriodicCubeContactCpu(spec_998) as cpu_998,
                PeriodicCubeContactGpu(spec_998, cache_dir=gpu_cache_dir) as gpu_998,
            ):
                cpu_998.step(pos, [q998])
                gpu_998.step(pos, [q998])
                assert np.array_equal(gpu_998.mean_deficit_uM(), cpu_998.mean_deficit_uM())
                assert np.array_equal(gpu_998.export_spectrum(), cpu_998.export_spectrum())

        # D571 peer-sign GPU == CPU 0-ULP parity (V=1.0 & V=1.5, acceptance & -20 refusal)
        if mode == "focal_matched":
            for vol_ps, bg_ps, first_ps, tick_ps, last_ps, offsets_ps in (
                (1.0, 0.75 + 2.0**-53, 0.375, 2.0**-54, 0.25 + 2.0**-53, (0, 1, 2)),
                (1.5, 5.0 / 12.0, 0.25, 2.0**-55, 0.25 + 2.0**-54, (-2, 0, 1, 2, 3, 8)),
            ):
                for k_max_ps in (0, 2):
                    spec_ps = _base_spec(
                        box_lengths_um=(1.0, 1.0, vol_ps),
                        cube_side_um=0.5,
                        diffusivity_um2_s=1.0,
                        dt_s=0.02,
                        background_conc_uM=bg_ps,
                        n_bodies=1,
                        mode="focal_matched",
                        gl_inner_nodes=8,
                        gl_outer_nodes=8,
                        k_max=k_max_ps,
                    )
                    for k_off in offsets_ps:
                        peers = [first_ps - k_off * tick_ps, last_ps]
                        tot_f = sum(map(Fraction, peers))
                        exact_ps = Fraction(bg_ps) - (
                            tot_f + Fraction(last_ps) / 2
                        ) / Fraction(vol_ps)
                        with (
                            PeriodicCubeContactCpu(spec_ps) as cpu_ps,
                            PeriodicCubeContactGpu(spec_ps, cache_dir=gpu_cache_dir) as gpu_ps,
                        ):
                            for q_v in peers:
                                assert np.array_equal(
                                    cpu_ps.step(pos, [0.0], matched_totals=q_v),
                                    gpu_ps.step(pos, [0.0], matched_totals=q_v),
                                )
                            if exact_ps > 0:
                                c_cpu_ps = cpu_ps.step(pos, [0.0], matched_totals=0.0)
                                c_gpu_ps = gpu_ps.step(pos, [0.0], matched_totals=0.0)
                                assert np.array_equal(c_gpu_ps, c_cpu_ps)
                                assert c_gpu_ps.item() == float(exact_ps)
                            else:
                                with pytest.raises(PeriodicContactError):
                                    cpu_ps.step(pos, [0.0], matched_totals=0.0)
                                with pytest.raises(PeriodicContactError):
                                    gpu_ps.step(pos, [0.0], matched_totals=0.0)
                                assert gpu_ps.last_error_flag() == -20
                            assert np.array_equal(
                                gpu_ps.mean_deficit_uM(), cpu_ps.mean_deficit_uM()
                            )
                            assert np.array_equal(
                                gpu_ps.export_spectrum()[..., 0, 0, 0],
                                cpu_ps.export_spectrum()[..., 0, 0, 0],
                            )

            # Multi-body N=35 focal_matched (exercises warp_td_sum 3-limb prior_u_err/err2)
            spec_mb = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.5),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=20000.0,
                n_bodies=35,
                mode="focal_matched",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=1,
            )
            pos_mb = np.random.default_rng(135).uniform(0.0, [1.0, 1.0, 1.5], size=(35, 3))
            q1_mb = np.zeros(35, dtype=np.float64)
            q1_mb[0], q1_mb[1], q1_mb[2] = 512.0, math.ldexp(1.0, -44), math.ldexp(1.0, -97)
            q2_mb = -q1_mb
            with (
                PeriodicCubeContactCpu(spec_mb) as cpu_mb,
                PeriodicCubeContactGpu(spec_mb, cache_dir=gpu_cache_dir) as gpu_mb,
            ):
                for q_mb in (q1_mb, q2_mb, np.zeros(35, dtype=np.float64)):
                    c_c_mb = cpu_mb.step(pos_mb, q_mb)
                    c_g_mb = gpu_mb.step(pos_mb, q_mb)
                    assert float(np.max(np.abs(c_c_mb - c_g_mb))) <= 1e-11
                assert np.array_equal(gpu_mb.mean_deficit_uM(), cpu_mb.mean_deficit_uM())
                assert np.array_equal(
                    gpu_mb.export_spectrum()[..., 0, 0, 0],
                    cpu_mb.export_spectrum()[..., 0, 0, 0],
                )

            # Audit R1 B1 live GPU == CPU 0-ULP parity on 1076-step geometric halving
            spec_b1_g = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=math.ldexp(1.0, 600),
                n_bodies=1,
                mode="focal_matched",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with (
                PeriodicCubeContactCpu(spec_b1_g) as cpu_b1,
                PeriodicCubeContactGpu(spec_b1_g, cache_dir=gpu_cache_dir) as gpu_b1,
            ):
                for k_step in range(1076):
                    w_k = math.ldexp(1.0, 599 - k_step)
                    c_c_b1 = cpu_b1.step(pos, [0.0], matched_totals=w_k)
                    c_g_b1 = gpu_b1.step(pos, [0.0], matched_totals=w_k)
                    assert np.array_equal(c_g_b1, c_c_b1)
                    if k_step == 1073:
                        assert c_g_b1.item() == math.ldexp(1.0, -474)

            # Audit R2 B2 live GPU == CPU parity on 1986-step c_bg=2^1021 trajectory (refuses -20)
            spec_b2_g = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=math.ldexp(1.0, 1021),
                n_bodies=1,
                mode="focal_matched",
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with (
                PeriodicCubeContactCpu(spec_b2_g) as cpu_b2_g,
                PeriodicCubeContactGpu(spec_b2_g, cache_dir=gpu_cache_dir) as gpu_b2_g,
            ):
                for k_step in range(1985):
                    w_k = math.ldexp(1.0, 1020 - k_step)
                    assert np.array_equal(
                        cpu_b2_g.step(pos, [0.0], matched_totals=w_k),
                        gpu_b2_g.step(pos, [0.0], matched_totals=w_k),
                    )
                assert np.array_equal(
                    cpu_b2_g.step(
                        pos, [math.ldexp(1.0, -965)], matched_totals=math.ldexp(1.0, -964)
                    ),
                    gpu_b2_g.step(
                        pos, [math.ldexp(1.0, -965)], matched_totals=math.ldexp(1.0, -964)
                    ),
                )
                with pytest.raises(PeriodicContactError):
                    cpu_b2_g.offer(pos)
                with pytest.raises(PeriodicContactError):
                    gpu_b2_g.offer(pos)
                assert gpu_b2_g.last_error_flag() == -20

            # D574 --peer-order live GPU == CPU 0-ULP monotonicity parity (fmad=False & True)
            po_base = float.fromhex("0x1.140188de98f12p-1")
            po_tick = math.ldexp(1.0, -56)
            po_first = 0.125 - 2.0 * po_tick
            po_pos2 = np.array([[0.0, 0.0, 0.0], [0.375, 0.375, 0.375]], dtype=np.float64)
            for fmad_po in (False, True):
                for n_po in (1, 2):
                    pos_po = po_pos2[:n_po]
                    for off_po in (0.0, math.ldexp(1.0, -20)):
                        spec_po = _base_spec(
                            box_lengths_um=(1.0, 1.0, 1.0),
                            cube_side_um=0.875,
                            diffusivity_um2_s=1.0,
                            dt_s=0.02,
                            background_conc_uM=po_base + off_po,
                            n_bodies=n_po,
                            mode="focal_matched",
                            gl_inner_nodes=40,
                            gl_outer_nodes=12,
                            k_max=0,
                        )
                        vals_g: list[float | None] = []
                        for h_po in (0.0, po_tick, 2.0 * po_tick, 4.0 * po_tick):
                            with (
                                PeriodicCubeContactCpu(spec_po) as cpu_po,
                                PeriodicCubeContactGpu(
                                    spec_po, fmad=fmad_po, cache_dir=gpu_cache_dir
                                ) as gpu_po,
                            ):
                                for own_q, peer_q in ((po_first, h_po), (0.25, 0.0)):
                                    if n_po == 1:
                                        cpu_po.step(pos_po, [own_q], matched_totals=own_q + peer_q)
                                        gpu_po.step(pos_po, [own_q], matched_totals=own_q + peer_q)
                                    else:
                                        cpu_po.step(pos_po, [own_q, peer_q])
                                        gpu_po.step(pos_po, [own_q, peer_q])
                                try:
                                    c_c = float(
                                        cpu_po.step(
                                            pos_po,
                                            np.zeros(n_po),
                                            matched_totals=0.0 if n_po == 1 else None,
                                        )[0]
                                    )
                                except PeriodicContactError:
                                    c_c = None
                                try:
                                    c_g = float(
                                        gpu_po.step(
                                            pos_po,
                                            np.zeros(n_po),
                                            matched_totals=0.0 if n_po == 1 else None,
                                        )[0]
                                    )
                                except PeriodicContactError:
                                    c_g = None
                                    assert gpu_po.last_error_flag() == -20
                                assert c_g == c_c
                                vals_g.append(c_g)
                        assert all(
                            b is None or (a is not None and b <= a)
                            for a, b in zip(vals_g, vals_g[1:], strict=False)
                        )

        # D571 inventory-return GPU == CPU 0-ULP parity across all 3 modes
        for k_max_ir in (0, 2):
            spec_ir = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=2.0**67,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=k_max_ir,
            )
            for sign_ir in (1.0, -1.0):
                big_ir = sign_ir * 2.0**62
                mid_ir = sign_ir * 256.0
                tiny_ir = sign_ir * 2.0**-45
                hist_ir = [big_ir, mid_ir, tiny_ir, 0.0, -big_ir, -mid_ir, 0.0, 0.0]
                with (
                    PeriodicCubeContactCpu(spec_ir) as cpu_ir,
                    PeriodicCubeContactGpu(spec_ir, cache_dir=gpu_cache_dir) as gpu_ir,
                ):
                    offs_g_ir = []
                    for q_v in hist_ir:
                        cpu_ir.step(pos, [q_v])
                        offs_g_ir.append(gpu_ir.step(pos, [q_v]))
                    sp_g_ir = gpu_ir.export_spectrum()
                    m_g_ir = gpu_ir.mean_deficit_uM()
                    assert sp_g_ir[..., 0, 0, 0].item() == tiny_ir
                    assert m_g_ir.item() == tiny_ir
                    assert np.array_equal(
                        sp_g_ir[..., 0, 0, 0], cpu_ir.export_spectrum()[..., 0, 0, 0]
                    )
                    assert np.array_equal(m_g_ir, cpu_ir.mean_deficit_uM())
                    rep_g_ir = audit_periodic_contact_conservation(
                        spec_ir,
                        spectrum=sp_g_ir,
                        mean_deficit_uM=m_g_ir,
                        withdrawals_history=np.asarray(hist_ir, dtype=np.float64)[:, None],
                        offered_history=offs_g_ir,
                    )
                    assert rep_g_ir.ok and rep_g_ir.max_mass_residual_uM == 0.0

        # D576 GPU == CPU 0-ULP parity for small contact widths (2.0, 0.1, 0.01 um),
        # two-word (short_hi, short_lo) 16 ms adjacent thresholds & 160/48 margin,
        # and intermediate negative stock dip rejection on GPU outputs.
        if mode in ("shared", "focal_matched"):
            box_sw = (20.0, 20.0, 16.0)
            for fmad_d576 in (False, True):
                for w_sw in (2.0, 0.1, 0.01):
                    spec_sw = _base_spec(
                        box_lengths_um=box_sw,
                        cube_side_um=w_sw,
                        diffusivity_um2_s=500.0,
                        dt_s=0.0125,
                        background_conc_uM=100.0,
                        n_bodies=2 if mode == "shared" else 1,
                        mode=mode,
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                    )
                    p_sw0 = (
                        np.array([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]], dtype=np.float64)
                        if spec_sw.n_bodies == 2
                        else np.zeros((1, 3), dtype=np.float64)
                    )
                    p_sw1 = p_sw0 + 0.02
                    q_sw = (
                        np.array([1.0, 0.5], dtype=np.float64)
                        if spec_sw.n_bodies == 2
                        else np.array([1.0], dtype=np.float64)
                    )
                    with (
                        PeriodicCubeContactCpu(spec_sw) as cpu_sw,
                        PeriodicCubeContactGpu(
                            spec_sw, fmad=fmad_d576, cache_dir=gpu_cache_dir
                        ) as gpu_sw,
                    ):
                        for p_cur in (p_sw0, p_sw1, p_sw1):
                            cc_sw = cpu_sw.step(p_cur, q_sw)
                            cg_sw = gpu_sw.step(p_cur, q_sw)
                            assert np.array_equal(cg_sw, cc_sw)

        if mode == "focal_matched":
            # Two-word 16 ms adjacent-tick thresholds (40/12 & 160/48) + 20 ms 160/48 margin
            t16_tick = Fraction(1, 1 << 56)
            t16_first = Fraction(1, 8) - 8 * t16_tick
            m16 = 30259346050315873
            for fmad_d576 in (False, True):
                for inner_d, outer_d in ((40, 12), (160, 48)):
                    for j_tick in (m16, m16 + 1):
                        k_peer = (-j_tick) % 8
                        bg_16 = float(t16_first + (j_tick + k_peer) * t16_tick)
                        peer_16 = k_peer * t16_tick
                        spec_16 = _base_spec(
                            box_lengths_um=(1.0, 1.0, 1.0),
                            cube_side_um=0.875,
                            diffusivity_um2_s=1.0,
                            dt_s=0.016,
                            background_conc_uM=bg_16,
                            n_bodies=1,
                            mode="focal_matched",
                            gl_inner_nodes=inner_d,
                            gl_outer_nodes=outer_d,
                            k_max=0,
                        )
                        with (
                            PeriodicCubeContactCpu(spec_16) as cpu_16,
                            PeriodicCubeContactGpu(
                                spec_16, fmad=fmad_d576, cache_dir=gpu_cache_dir
                            ) as gpu_16,
                        ):
                            for q_s, mt_s in (
                                (float(t16_first), float(t16_first + peer_16)),
                                (0.25, 0.25),
                            ):
                                assert np.array_equal(
                                    cpu_16.step(pos, [q_s], matched_totals=mt_s),
                                    gpu_16.step(pos, [q_s], matched_totals=mt_s),
                                )
                            want_pos = j_tick > m16
                            vals_16 = []
                            for eng_16 in (cpu_16, gpu_16):
                                try:
                                    vals_16.append(
                                        eng_16.step(pos, [0.0], matched_totals=0.0).item()
                                    )
                                except PeriodicContactError:
                                    vals_16.append(None)
                            assert vals_16[0] == vals_16[1]
                            assert (vals_16[0] is not None) == want_pos

                # 20 ms 160/48 margin boundary (8*n + k = 145 positive vs 146 non-positive)
                bg_20_base = Fraction(2427774404183945, 1 << 52)
                first_20 = Fraction(1, 8) - 2 * t16_tick
                for n_step, k_peer, want_pos in ((18, 1, True), (18, 2, False)):
                    bg_20 = float(bg_20_base - 8 * n_step * t16_tick)
                    peer_20 = k_peer * t16_tick
                    spec_20 = _base_spec(
                        box_lengths_um=(1.0, 1.0, 1.0),
                        cube_side_um=0.875,
                        diffusivity_um2_s=1.0,
                        dt_s=0.02,
                        background_conc_uM=bg_20,
                        n_bodies=1,
                        mode="focal_matched",
                        gl_inner_nodes=160,
                        gl_outer_nodes=48,
                        k_max=0,
                    )
                    with (
                        PeriodicCubeContactCpu(spec_20) as cpu_20,
                        PeriodicCubeContactGpu(
                            spec_20, fmad=fmad_d576, cache_dir=gpu_cache_dir
                        ) as gpu_20,
                    ):
                        for q_s, mt_s in (
                            (float(first_20), float(first_20 + peer_20)),
                            (0.25, 0.25),
                        ):
                            assert np.array_equal(
                                cpu_20.step(pos, [q_s], matched_totals=mt_s),
                                gpu_20.step(pos, [q_s], matched_totals=mt_s),
                            )
                        vals_20 = []
                        for eng_20 in (cpu_20, gpu_20):
                            try:
                                vals_20.append(
                                    eng_20.step(pos, [0.0], matched_totals=0.0).item()
                                )
                            except PeriodicContactError:
                                vals_20.append(None)
                        assert vals_20[0] == vals_20[1]
                        assert (vals_20[0] is not None) == want_pos

                # Small-width (0.1 um & 0.01 um) near-depletion sign flips on live GPU
                for w_fl, mult_fl, want_pos in (
                    (0.1, 1.0 - 5e-7, False),
                    (0.01, 1.0 + 1e-4, True),
                ):
                    spec_ref = _base_spec(
                        box_lengths_um=(20.0, 20.0, 16.0),
                        cube_side_um=w_fl,
                        diffusivity_um2_s=500.0,
                        dt_s=0.0125,
                        background_conc_uM=100.0,
                        n_bodies=1,
                        mode="focal_self",
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                    )
                    k0_r, k1_r = eval_short_lag_kernels(
                        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), spec_ref
                    )
                    spec_fl = _base_spec(
                        box_lengths_um=(20.0, 20.0, 16.0),
                        cube_side_um=w_fl,
                        diffusivity_um2_s=500.0,
                        dt_s=0.0125,
                        background_conc_uM=(k0_r + k1_r) * mult_fl,
                        n_bodies=1,
                        mode="focal_self",
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                    )
                    with (
                        PeriodicCubeContactCpu(spec_fl) as cpu_fl,
                        PeriodicCubeContactGpu(
                            spec_fl, fmad=fmad_d576, cache_dir=gpu_cache_dir
                        ) as gpu_fl,
                    ):
                        cpu_fl.step(pos, [1.0])
                        gpu_fl.step(pos, [1.0])
                        if want_pos:
                            assert np.array_equal(gpu_fl.offer(pos), cpu_fl.offer(pos))
                        else:
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                cpu_fl.offer(pos)
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                gpu_fl.offer(pos)

                # D578 moving half-period (d=0.5) & quarter-period (d=0.25) 20 ms
                # regression across (40,12), (80,24), (160,48) and both periodic wraps
                # (evaluated simultaneously via n_bodies=2 with explicit matched_totals):
                # 0-ULP CPU == live L4 GPU parity under both fmad=False and fmad=True.
                mv_grid = (
                    (0.5, float.fromhex("0x1.0edcf7c397cfbp-1"), 0, 1, (40, 12)),
                    (0.5, float.fromhex("0x1.0edcf7c397cfbp-1"), 0, 1, (80, 24)),
                    (0.5, float.fromhex("0x1.0edcf7c397cfbp-1"), 0, 1, (160, 48)),
                    (0.25, float(Fraction(4795509444326931, 1 << 53)), 2, 3, (40, 12)),
                )
                for disp_mv, bg_mv, k_pos, k_neg, (inner_mv, outer_mv) in mv_grid:
                    spec_mv = _base_spec(
                        box_lengths_um=(1.0, 1.0, 1.0),
                        cube_side_um=0.875,
                        diffusivity_um2_s=1.0,
                        dt_s=0.02,
                        background_conc_uM=bg_mv,
                        n_bodies=2,
                        mode="focal_matched",
                        gl_inner_nodes=inner_mv,
                        gl_outer_nodes=outer_mv,
                        k_max=0,
                    )
                    p0_mv = np.array([[0.0, 0.0, 0.0], [0.875, 0.0, 0.0]], dtype=np.float64)
                    p1_mv = np.array(
                        [[disp_mv, 0.0, 0.0], [(0.875 + disp_mv) % 1.0, 0.0, 0.0]],
                        dtype=np.float64,
                    )
                    for k_peer_mv, want_pos_mv in ((k_pos, True), (k_neg, False)):
                        peer_mv = k_peer_mv * t16_tick
                        with (
                            PeriodicCubeContactCpu(spec_mv) as cpu_mv,
                            PeriodicCubeContactGpu(
                                spec_mv, fmad=fmad_d576, cache_dir=gpu_cache_dir
                            ) as gpu_mv,
                        ):
                            for q_s, mt_s in (
                                (float(t16_first), float(t16_first + peer_mv)),
                                (0.25, 0.25),
                            ):
                                q_pair = [q_s, q_s]
                                assert np.array_equal(
                                    cpu_mv.step(p0_mv, q_pair, matched_totals=mt_s),
                                    gpu_mv.step(p0_mv, q_pair, matched_totals=mt_s),
                                )
                            if want_pos_mv:
                                c_c_mv = cpu_mv.step(p1_mv, [0.0, 0.0], matched_totals=0.0)
                                c_g_mv = gpu_mv.step(p1_mv, [0.0, 0.0], matched_totals=0.0)
                                assert np.array_equal(c_g_mv, c_c_mv)
                                assert float(c_g_mv[0]) == float(c_g_mv[1]) > 0.0
                                if disp_mv == 0.5 and inner_mv >= 80:
                                    assert 7.98778e-19 <= float(c_g_mv[0]) <= 7.99315e-19
                            else:
                                with pytest.raises(PeriodicContactError, match="non-positive"):
                                    cpu_mv.step(p1_mv, [0.0, 0.0], matched_totals=0.0)
                                with pytest.raises(PeriodicContactError, match="non-positive"):
                                    gpu_mv.step(p1_mv, [0.0, 0.0], matched_totals=0.0)
                                assert gpu_mv.last_error_flag() == -20

                # Finding B (live GPU): "auto" mode hits exact 0-ULP DD parity at near-zero
                # moving half-period (positive + refusal) and small-width sign flips, while
                # invalid short_lag_precision fails closed.
                spec_mv_a = _base_spec(
                    box_lengths_um=(1.0, 1.0, 1.0),
                    cube_side_um=0.875,
                    diffusivity_um2_s=1.0,
                    dt_s=0.02,
                    background_conc_uM=float.fromhex("0x1.0edcf7c397cfbp-1"),
                    n_bodies=2,
                    mode="focal_matched",
                    gl_inner_nodes=40,
                    gl_outer_nodes=12,
                    k_max=0,
                )
                p0_a = np.array([[0.0, 0.0, 0.0], [0.875, 0.0, 0.0]], dtype=np.float64)
                p1_a = np.array([[0.5, 0.0, 0.0], [0.375, 0.0, 0.0]], dtype=np.float64)
                with (
                    PeriodicCubeContactGpu(
                        spec_mv_a,
                        fmad=fmad_d576,
                        cache_dir=gpu_cache_dir,
                        short_lag_precision="double_double",
                    ) as g_dd,
                    PeriodicCubeContactGpu(
                        spec_mv_a,
                        fmad=fmad_d576,
                        cache_dir=gpu_cache_dir,
                        short_lag_precision="auto",
                    ) as g_au,
                ):
                    assert g_au.short_lag_precision == "auto"
                    for q_s, mt_s in ((float(t16_first), float(t16_first)), (0.25, 0.25)):
                        g_dd.step(p0_a, [q_s, q_s], matched_totals=mt_s)
                        g_au.step(p0_a, [q_s, q_s], matched_totals=mt_s)
                    assert np.array_equal(
                        g_au.step(p1_a, [0.0, 0.0], matched_totals=0.0),
                        g_dd.step(p1_a, [0.0, 0.0], matched_totals=0.0),
                    )
                with PeriodicCubeContactGpu(
                    spec_mv_a,
                    fmad=fmad_d576,
                    cache_dir=gpu_cache_dir,
                    short_lag_precision="auto",
                ) as g_au_neg:
                    g_au_neg.step(
                        p0_a,
                        [float(t16_first), float(t16_first)],
                        matched_totals=float(t16_first + t16_tick),
                    )
                    g_au_neg.step(p0_a, [0.25, 0.25], matched_totals=0.25)
                    with pytest.raises(PeriodicContactError, match="non-positive"):
                        g_au_neg.step(p1_a, [0.0, 0.0], matched_totals=0.0)
                    assert g_au_neg.last_error_flag() == -20
                for w_fl, mult_fl, want_pos in (
                    (0.1, 1.0 - 5e-7, False),
                    (0.01, 1.0 + 1e-4, True),
                ):
                    spec_r = _base_spec(
                        box_lengths_um=(20.0, 20.0, 16.0),
                        cube_side_um=w_fl,
                        diffusivity_um2_s=500.0,
                        dt_s=0.0125,
                        background_conc_uM=100.0,
                        n_bodies=1,
                        mode="focal_self",
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                    )
                    k0_r, k1_r = eval_short_lag_kernels(
                        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), spec_r
                    )
                    spec_fa = _base_spec(
                        box_lengths_um=(20.0, 20.0, 16.0),
                        cube_side_um=w_fl,
                        diffusivity_um2_s=500.0,
                        dt_s=0.0125,
                        background_conc_uM=(k0_r + k1_r) * mult_fl,
                        n_bodies=1,
                        mode="focal_self",
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        k_max=0,
                        short_lag_precision="auto",
                    )
                    with (
                        PeriodicCubeContactCpu(spec_fa) as c_fa,
                        PeriodicCubeContactGpu(
                            spec_fa, fmad=fmad_d576, cache_dir=gpu_cache_dir
                        ) as g_fa,
                    ):
                        c_fa.step(pos, [1.0])
                        g_fa.step(pos, [1.0])
                        if want_pos:
                            o_c = c_fa.offer(pos)
                            o_g = g_fa.offer(pos)
                            assert float(o_c.item()) > 0.0 and float(o_g.item()) > 0.0
                            assert abs(float(o_g.item()) - float(o_c.item())) <= 1e-13 * (
                                k0_r + k1_r
                            )
                        else:
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                c_fa.offer(pos)
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                g_fa.offer(pos)
                            assert g_fa.last_error_flag() == -20

        if mode == "shared":
            # Finding B (live GPU): fp64 & auto match double_double <= 1e-13 uM on
            # overlapping (40x40x25, W=2.0, D=915, 80 Hz) shared chambers; bad precision fails.
            spec_g_ov = _base_spec(
                box_lengths_um=(40.0, 40.0, 25.0),
                cube_side_um=2.0,
                diffusivity_um2_s=915.0,
                dt_s=1.0 / 80.0,
                background_conc_uM=100.0,
                n_bodies=2,
                mode="shared",
                gl_inner_nodes=40,
                gl_outer_nodes=12,
                k_max=0,
            )
            p_g_ov = np.array([[0.0, 0.0, 0.0], [0.083760, 0.298073, 0.080112]], dtype=np.float64)
            with (
                PeriodicCubeContactGpu(
                    spec_g_ov, cache_dir=gpu_cache_dir, short_lag_precision="double_double"
                ) as g_ov_dd,
                PeriodicCubeContactGpu(
                    spec_g_ov, cache_dir=gpu_cache_dir, short_lag_precision="auto"
                ) as g_ov_au,
                PeriodicCubeContactGpu(
                    spec_g_ov, cache_dir=gpu_cache_dir, short_lag_precision="fp64"
                ) as g_ov_fp,
            ):
                assert g_ov_dd.spec.short_lag_precision == "double_double"
                assert g_ov_au.spec.short_lag_precision == "auto"
                assert g_ov_fp.spec.short_lag_precision == "fp64"
                assert g_ov_fp.spec.sha256 == replace(spec_g_ov, short_lag_precision="fp64").sha256
                assert g_ov_fp.spec.sha256 != spec_g_ov.sha256
                assert (
                    g_ov_dd.estimated_short_lag_quadrature_tol
                    == spec_g_ov.estimated_short_lag_quadrature_tol
                )
                for q_s in ([0.2, 0.3], [0.15, 0.25], [0.0, 0.0]):
                    od = g_ov_dd.step(p_g_ov, q_s)
                    oa = g_ov_au.step(p_g_ov, q_s)
                    of = g_ov_fp.step(p_g_ov, q_s)
                    assert np.array_equal(oa, of)
                    assert float(np.max(np.abs(of - od))) <= 1e-13
            # D584 Finding 3a (live GPU): W=0.5, d=0.525 narrow-gap 0-ULP CPU==GPU parity
            # and near-depletion -7.31e-9 uM refusal (-20).
            sp_gng160 = replace(spec_g_ov, cube_side_um=0.5, gl_inner_nodes=160, gl_outer_nodes=48)
            p_gng = np.array([[0.0, 0.0, 0.0], [0.525, 0.0, 0.0]], dtype=np.float64)
            q_gng = np.array([1.0, 1.0], dtype=np.float64)
            with PeriodicCubeContactCpu(sp_gng160) as c_gng_ref:
                c_gng_ref.step(p_gng, q_gng)
                def_gng = 100.0 - float(c_gng_ref.offer(p_gng)[0])
            sp_gng_pos = replace(
                spec_g_ov, cube_side_um=0.5, background_conc_uM=def_gng + 7.31e-9
            )
            sp_gng_neg = replace(
                spec_g_ov, cube_side_um=0.5, background_conc_uM=def_gng - 7.31e-9
            )
            with (
                PeriodicCubeContactCpu(sp_gng_pos) as c_gp,
                PeriodicCubeContactGpu(sp_gng_pos, fmad=False, cache_dir=gpu_cache_dir) as g_gp,
            ):
                c_gp.step(p_gng, q_gng)
                g_gp.step(p_gng, q_gng)
                oc_gp = c_gp.offer(p_gng)
                og_gp = g_gp.offer(p_gng)
                assert np.array_equal(oc_gp, og_gp)
                assert float(oc_gp[0]) > 0.0 and abs(float(oc_gp[0]) - 7.31e-9) < 1e-12
            with PeriodicCubeContactGpu(
                sp_gng_neg, fmad=False, cache_dir=gpu_cache_dir
            ) as g_gn:
                g_gn.step(p_gng, q_gng)
                with pytest.raises(PeriodicContactError, match="non-positive"):
                    g_gn.offer(p_gng)
                assert g_gn.last_error_flag() == -20
            with pytest.raises(ValueError, match="short_lag_precision"):
                PeriodicCubeContactGpu(
                    spec_g_ov, cache_dir=gpu_cache_dir, short_lag_precision="bad"
                )

            # Audit R3 B1 (live GPU, fmad=False & fmad=True): "auto" Pass-1 guard catches
            # signed shared cancellation (short_abs), scaled small-W (W=1e-4 um, force_dd=False),
            # and extreme small-W (W=1e-6 um, force_dd=True), refusing -20 like DD (at converged
            # GL(160, 48) so quadrature discretization error does not mask the FP64-vs-DD boundary).
            b1_gpu_cases: list[tuple[PeriodicCubeContactSpec, np.ndarray, np.ndarray]] = []
            for w_gb1, p_gb1, q_gb1 in (
                (
                    2.0,
                    np.array([[0.0, 0.0, 0.0], [2.0e-5, 0.0, 0.0]], dtype=np.float64),
                    np.array([1.0e10, -1.0e10], dtype=np.float64),
                ),
                (1.0e-4, pos, np.array([1.0], dtype=np.float64)),
                (1.0e-6, pos, np.array([1.0], dtype=np.float64)),
            ):
                sp_ref = _base_spec(
                    box_lengths_um=(20.0, 20.0, 16.0),
                    cube_side_um=w_gb1,
                    diffusivity_um2_s=500.0,
                    dt_s=0.0125,
                    background_conc_uM=1.0e12,
                    n_bodies=len(q_gb1),
                    mode="shared",
                    gl_inner_nodes=160,
                    gl_outer_nodes=48,
                    k_max=0,
                )
                with PeriodicCubeContactCpu(sp_ref) as c_ref:
                    c_ref.step(p_gb1, q_gb1)
                    sd_g, _ = c_ref._eval_short_range_dd(p_gb1[None, :, :])
                    sf_g, _, _ = c_ref._eval_short_range_fp64(p_gb1[None, :, :])
                    sd0, sf0 = float(sd_g[0, 0]), float(sf_g[0, 0])
                assert sf0 < sd0
                sp_b1 = _base_spec(
                    box_lengths_um=(20.0, 20.0, 16.0),
                    cube_side_um=w_gb1,
                    diffusivity_um2_s=500.0,
                    dt_s=0.0125,
                    background_conc_uM=sd0 - 0.3 * (sd0 - sf0),
                    n_bodies=len(q_gb1),
                    mode="shared",
                    gl_inner_nodes=160,
                    gl_outer_nodes=48,
                    k_max=0,
                )
                b1_gpu_cases.append((sp_b1, p_gb1, q_gb1))
            for fmad_b1 in (False, True):
                for sp_b1, p_b1, q_b1 in b1_gpu_cases:
                    for prec_b1 in ("double_double", "auto"):
                        with PeriodicCubeContactGpu(
                            sp_b1,
                            fmad=fmad_b1,
                            cache_dir=gpu_cache_dir,
                            short_lag_precision=prec_b1,
                        ) as g_b1:
                            g_b1.step(p_b1, q_b1)
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                g_b1.offer(p_b1)
                            assert g_b1.last_error_flag() == -20

            # D595 Finding #6 (live GPU 0-ULP parity): Cases 1a, 1b, 2a, 2b, 2c in SHARED mode
            # under both double_double and auto (fmad=False & fmad=True).
            q_g6 = np.array([1.0, 1.0], dtype=np.float64)
            for box_g6, w_g6, d_g6, dt_g6, sep_g6, eps_g6 in (
                ((40.0, 40.0, 25.0), 0.01, 915.0, 1.0 / 80.0, (0.10, 0.0, 0.0), 1e-8),
                ((40.0, 40.0, 25.0), 0.005, 915.0, 1.0 / 80.0, (0.00525, 0.0, 0.0), 1e-9),
                ((1.0, 1.0, 1.0), 0.51, 1.0, 0.02, (0.5, 0.0, 0.0), 1e-9),
                ((1.0, 1.0, 1.0), 0.875, 1.0, 0.02, (0.005, 0.0, 0.0), 1e-9),
                ((3.0, 40.0, 40.0), 2.0, 915.0, 1.0 / 80.0, (0.0, 2.05, 0.0), 1e-10),
            ):
                p_g6 = np.array([[0.0, 0.0, 0.0], list(sep_g6)], dtype=np.float64)
                sp_g6_ref = _base_spec(
                    box_lengths_um=box_g6,
                    cube_side_um=w_g6,
                    diffusivity_um2_s=d_g6,
                    dt_s=dt_g6,
                    background_conc_uM=100.0,
                    n_bodies=2,
                    mode="shared",
                    gl_inner_nodes=240,
                    gl_outer_nodes=64,
                    k_max=0,
                )
                with PeriodicCubeContactCpu(sp_g6_ref) as c_g6_ref:
                    c_g6_ref.step(p_g6, q_g6)
                    sh_g6, sl_g6 = c_g6_ref._eval_short_range_dd(p_g6[None, :, :])
                    td_g6 = float(sh_g6[0, 0] + sl_g6[0, 0])
                for prec_g6 in ("double_double", "auto"):
                    sp_g6_neg = replace(
                        sp_g6_ref,
                        gl_inner_nodes=40,
                        gl_outer_nodes=12,
                        background_conc_uM=td_g6 - eps_g6,
                        short_lag_precision=prec_g6,
                    )
                    sp_g6_pos = replace(sp_g6_neg, background_conc_uM=td_g6 + eps_g6)
                    for fmad_g6 in (False, True):
                        with (
                            PeriodicCubeContactCpu(sp_g6_pos) as c_g6p,
                            PeriodicCubeContactGpu(
                                sp_g6_pos, fmad=fmad_g6, cache_dir=gpu_cache_dir
                            ) as g_g6p,
                        ):
                            c_g6p.step(p_g6, q_g6)
                            g_g6p.step(p_g6, q_g6)
                            oc_g6 = c_g6p.offer(p_g6)
                            og_g6 = g_g6p.offer(p_g6)
                            assert np.array_equal(og_g6, oc_g6)
                            assert float(og_g6[0]) > 0.0
                        with PeriodicCubeContactGpu(
                            sp_g6_neg, fmad=fmad_g6, cache_dir=gpu_cache_dir
                        ) as g_g6n:
                            g_g6n.step(p_g6, q_g6)
                            with pytest.raises(PeriodicContactError, match="non-positive"):
                                g_g6n.offer(p_g6)
                            assert g_g6n.last_error_flag() == -20

        if mode == "focal_self":
            # D595 Finding #6 (live GPU 0-ULP parity): moving focal W=0.1, d=0.005
            p_gmf0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
            p_gmf1 = np.array([[0.005, 0.0, 0.0]], dtype=np.float64)
            sp_gmf_ref = _base_spec(
                box_lengths_um=(40.0, 40.0, 25.0),
                cube_side_um=0.1,
                diffusivity_um2_s=915.0,
                dt_s=1.0 / 80.0,
                background_conc_uM=100.0,
                n_bodies=1,
                mode="focal_self",
                gl_inner_nodes=160,
                gl_outer_nodes=48,
                k_max=0,
            )
            with PeriodicCubeContactCpu(sp_gmf_ref) as c_gmf_ref:
                c_gmf_ref.step(p_gmf0, [1.0])
                smh, sml = c_gmf_ref._eval_short_range_dd(p_gmf1[None, :, :])
                td_gmf = float(smh[0, 0] + sml[0, 0])
            for prec_gmf in ("double_double", "auto"):
                sp_gmf_neg = replace(
                    sp_gmf_ref,
                    gl_inner_nodes=40,
                    gl_outer_nodes=12,
                    background_conc_uM=td_gmf - 1.0e-11,
                    short_lag_precision=prec_gmf,
                )
                sp_gmf_pos = replace(sp_gmf_neg, background_conc_uM=td_gmf + 1.0e-11)
                with (
                    PeriodicCubeContactCpu(sp_gmf_pos) as c_gmfp,
                    PeriodicCubeContactGpu(
                        sp_gmf_pos, fmad=False, cache_dir=gpu_cache_dir
                    ) as g_gmfp,
                ):
                    c_gmfp.step(p_gmf0, [1.0])
                    g_gmfp.step(p_gmf0, [1.0])
                    assert np.array_equal(g_gmfp.offer(p_gmf1), c_gmfp.offer(p_gmf1))
                with PeriodicCubeContactGpu(
                    sp_gmf_neg, fmad=False, cache_dir=gpu_cache_dir
                ) as g_gmfn:
                    g_gmfn.step(p_gmf0, [1.0])
                    with pytest.raises(PeriodicContactError, match="non-positive"):
                        g_gmfn.offer(p_gmf1)
                    assert g_gmfn.last_error_flag() == -20

        if mode in ("focal_self", "focal_matched"):
            # D595 Finding #6 (live GPU 0-ULP parity): moving wide-cube focal refinement
            p_gfw0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
            for box_gfw, w_gfw, d_gfw, dt_gfw, d1_gfw, eps_gfw, nin_gfw, nout_gfw in (
                ((2.5, 30.0, 30.0), 1.5, 915.0, 0.002, (0.0, 0.05, 0.0), 2e-12, 40, 12),
                ((1.0, 1.0, 1.0), 0.51, 1.0, 0.02, (0.49, 0.0, 0.0), 2e-12, 40, 12),
                ((1.0, 1.0, 1.0), 0.875, 1.0, 0.02, (0.01, 0.0, 0.0), 1e-12, 40, 12),
                ((3.0, 40.0, 40.0), 1.6, 915.0, 0.005, (0.0, 0.2, 0.0), 1e-12, 80, 24),
            ):
                p_gfw1 = np.array([list(d1_gfw)], dtype=np.float64)
                sp_gfw_ref = _base_spec(
                    box_lengths_um=box_gfw,
                    cube_side_um=w_gfw,
                    diffusivity_um2_s=d_gfw,
                    dt_s=dt_gfw,
                    background_conc_uM=100.0,
                    n_bodies=1,
                    mode="shared",
                    gl_inner_nodes=240,
                    gl_outer_nodes=64,
                    k_max=0,
                )
                with PeriodicCubeContactCpu(sp_gfw_ref) as c_gfw_ref:
                    c_gfw_ref.step(p_gfw0, [1.0])
                    sgfw_hi, sgfw_lo = c_gfw_ref._eval_short_range_dd(p_gfw1[None, :, :])
                    td_gfw = float(sgfw_hi[0, 0] + sgfw_lo[0, 0])
                for prec_gfw in ("double_double", "auto"):
                    sp_gfw_neg = replace(
                        sp_gfw_ref,
                        mode=mode,
                        gl_inner_nodes=nin_gfw,
                        gl_outer_nodes=nout_gfw,
                        background_conc_uM=td_gfw - eps_gfw,
                        short_lag_precision=prec_gfw,
                    )
                    sp_gfw_pos = replace(sp_gfw_neg, background_conc_uM=td_gfw + eps_gfw)
                    with (
                        PeriodicCubeContactCpu(sp_gfw_pos) as c_gfwp,
                        PeriodicCubeContactGpu(
                            sp_gfw_pos, fmad=False, cache_dir=gpu_cache_dir
                        ) as g_gfwp,
                    ):
                        c_gfwp.step(p_gfw0, [1.0])
                        g_gfwp.step(p_gfw0, [1.0])
                        oc_gfw = c_gfwp.offer(p_gfw1)
                        og_gfw = g_gfwp.offer(p_gfw1)
                        assert float(oc_gfw[0]) > 0.0 and np.array_equal(og_gfw, oc_gfw)
                    with PeriodicCubeContactGpu(
                        sp_gfw_neg, fmad=False, cache_dir=gpu_cache_dir
                    ) as g_gfwn:
                        g_gfwn.step(p_gfw0, [1.0])
                        with pytest.raises(PeriodicContactError, match="non-positive"):
                            g_gfwn.offer(p_gfw1)
                        assert g_gfwn.last_error_flag() == -20

        # D595 Finding #6 Cases 4a & 4b (live GPU 0-ULP parity across all 3 modes)
        sp_g4a = _base_spec(
            box_lengths_um=(1.0, 1.0, 1.0),
            cube_side_um=0.875,
            diffusivity_um2_s=1.0,
            dt_s=0.02,
            background_conc_uM=512.0,
            n_bodies=1,
            mode=mode,
            gl_inner_nodes=8,
            gl_outer_nodes=8,
            k_max=0,
        )
        hist_g4a: list[float] = []
        for exp_gk in range(8, -46, -1):  # sum = 512 - 2^-45 (2-limb delayed_mass)
            hist_g4a.append(math.ldexp(1.0, exp_gk))
            hist_g4a.append(0.0)
        with (
            PeriodicCubeContactCpu(sp_g4a) as c_g4a,
            PeriodicCubeContactGpu(sp_g4a, fmad=False, cache_dir=gpu_cache_dir) as g_g4a,
        ):
            for qv_g in hist_g4a:
                c_g4a.step(pos, [qv_g])
                g_g4a.step(pos, [qv_g])
            oc_g4a = c_g4a.offer(pos)
            og_g4a = g_g4a.offer(pos)
            assert oc_g4a.item() == math.ldexp(1.0, -45)
            assert np.array_equal(og_g4a, oc_g4a)

        for box_g4b in ((1.1, 1.3, 1.7), (3.0, 3.0, 3.0)):
            vol_g4b = Fraction(box_g4b[0]) * Fraction(box_g4b[1]) * Fraction(box_g4b[2])
            c_star_g4b = float(Fraction(100.0) / vol_g4b)
            bg_hi_g4b = c_star_g4b + 1000.0
            sp_g4b = _base_spec(
                box_lengths_um=box_g4b,
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.05,
                background_conc_uM=bg_hi_g4b,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with (
                PeriodicCubeContactCpu(sp_g4b) as c_g4b,
                PeriodicCubeContactGpu(sp_g4b, fmad=False, cache_dir=gpu_cache_dir) as g_g4b,
            ):
                c_g4b.step(pos, [100.0])
                g_g4b.step(pos, [100.0])
                c_g4b.step(pos, [0.0])
                g_g4b.step(pos, [0.0])
                oc_g4b = c_g4b.offer(pos)
                og_g4b = g_g4b.offer(pos)
                assert oc_g4b.item() == float(Fraction(bg_hi_g4b) - Fraction(100.0) / vol_g4b)
                assert np.array_equal(og_g4b, oc_g4b)

        # Intermediate negative stock dip (15 -> -1 -> +1 uM) caught on live GPU audit
        if mode in ("shared", "focal_matched"):
            spec_gdip = _base_spec(
                box_lengths_um=(1.0, 1.0, 1.0),
                cube_side_um=0.5,
                diffusivity_um2_s=1.0,
                dt_s=0.02,
                background_conc_uM=15.0,
                n_bodies=1,
                mode=mode,
                gl_inner_nodes=8,
                gl_outer_nodes=8,
                k_max=0,
            )
            with PeriodicCubeContactGpu(spec_gdip, cache_dir=gpu_cache_dir) as gpu_dip:
                # Valid positive signed return (15 -> +13 -> +14 uM) passes
                mt_ok = np.array([2.0, -1.0]) if mode == "focal_matched" else None
                q_ok = (
                    np.zeros((2, 1), dtype=np.float64)
                    if mode == "focal_matched"
                    else np.array([[2.0], [-1.0]], dtype=np.float64)
                )
                offs_ok = [
                    gpu_dip.step(
                        pos,
                        q_ok[t_d],
                        matched_totals=float(mt_ok[t_d]) if mt_ok is not None else None,
                    )
                    for t_d in range(2)
                ]
                rep_gok = audit_periodic_contact_conservation(
                    spec_gdip,
                    spectrum=gpu_dip.export_spectrum(),
                    mean_deficit_uM=gpu_dip.mean_deficit_uM(),
                    withdrawals_history=q_ok,
                    offered_history=offs_ok,
                    matched_totals_history=mt_ok,
                )
                assert rep_gok.ok
                # Dip history (15 -> -1 -> +1 uM) with matching final state (+14 deficit) fails
                sp_dip_g = np.zeros(spec_gdip.spectrum_shape, dtype=np.float64)
                sp_dip_g[..., 0, 0, 0] = 14.0
                m_dip_g = np.full(spec_gdip.deficit_shape, 14.0, dtype=np.float64)
                rep_gdip = audit_periodic_contact_conservation(
                    spec_gdip,
                    spectrum=sp_dip_g,
                    mean_deficit_uM=m_dip_g,
                    withdrawals_history=np.zeros((2, 1))
                    if mode == "focal_matched"
                    else np.array([[16.0], [-2.0]]),
                    matched_totals_history=np.array([16.0, -2.0])
                    if mode == "focal_matched"
                    else None,
                )
                assert not rep_gdip.ok
                assert any(
                    "Intermediate chamber inventory <= 0 at step 0" in e for e in rep_gdip.errors
                )
