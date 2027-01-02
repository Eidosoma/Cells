"""Unit and guarded live-GPU tests for dense generalized RPY Stokes hydrodynamics.

Cold CPU runtime: ~2-4 s (Tier 1).
Reason: validates RpyConfig & fail-closed pre-launch guards, Zuk et al. (2014) Eq. 3.1
translational RPY (unequal radii, overlaps, group coupling, cyclic sector invariance),
equal-shell and split-shell Eqs. 3.2-3.5 against a 32-point Gauss-Legendre sphere-averaged
Stokeslet oracle (< 1e-14), pure-FP64 whitened Cholesky spin factors, ordered block
decomposition with Hager-Higham 1-norm rcond vs LAPACK dpocon (< 5%), and cuBLAS/cuSOLVER
CUDA toolchain discovery; includes guarded live-GPU parity & planted-fault tests (skipped
cleanly when CUDA_VISIBLE_DEVICES="" or no CUDA GPU/toolkit is available).
"""

from __future__ import annotations

import ctypes as ct
import math
import stat
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import lapack as scipy_lapack

from cells.execution.cuda_fused.rpy_mobility import (
    DenseRpyMobilityCpu,
    DenseRpyMobilityGpu,
    RpyConfig,
    RpyMobilityError,
    RpySolveResult,
    compile_rpy_mobility_library,
    decode_rpy_error,
    gauss_legendre_split_shell_rpy_reference,
    resolve_rpy_precision,
)
from cells.execution.cuda_fused.toolchain import (
    CudaToolchain,
    CudaToolchainError,
    arch_profile_for,
    find_toolchain,
    has_cuda_gpu,
    has_cuda_toolchain,
)


def _has_live_rpy_gpu() -> bool:
    if not (has_cuda_toolchain() and has_cuda_gpu()):
        return False
    try:
        tc = find_toolchain()
        return tc.cublas_so is not None and tc.cusolver_so is not None
    except CudaToolchainError:
        return False


# ---------------------------------------------------------------------------
# Deterministic Neutral Test Geometries
# ---------------------------------------------------------------------------


def _make_mixed_cluster(
    n_lead: int = 5,
    n_tail: int = 7,
    *,
    tail_radius: float = 0.08,
    seed: int = 20270101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 3D cluster containing non-overlapping, partially overlapping, and
    nested spheres with trailing tangent-bearing sites of uniform radius."""
    rng = np.random.default_rng(seed)
    n = n_lead + n_tail
    xyz = np.zeros((n, 3), dtype=np.float64)
    radii = np.empty(n, dtype=np.float64)

    # Leading sites with varied radii (large + small), including an inclusion & partial overlap
    for i in range(n_lead):
        ang = 2.0 * math.pi * i / max(1, n_lead)
        xyz[i] = [0.18 * i - 0.35, 0.28 * math.cos(ang) + 0.35, 0.24 * math.sin(ang) + 0.15]
        radii[i] = 0.06 + 0.055 * ((i % 3) + 1)
    if n_lead >= 2:
        # Force a controlled partial overlap between site 0 and site 1
        d_target = 0.65 * (radii[0] + radii[1])
        xyz[1] = xyz[0] + np.array([d_target, 0.0, 0.0])
    if n_lead >= 3:
        # Force complete inclusion (r < |a - b|) between site 2 (larger) and site 0
        radii[2] = radii[0] + 0.18
        xyz[2] = xyz[0] + np.array([0.0, 0.07, 0.03])

    # Trailing m sites along a smooth 3D helix (with consecutive overlap & far pairs)
    tangents = np.zeros((n_tail, 3), dtype=np.float64)
    for k in range(n_tail):
        s = 0.11 * k
        xyz[n_lead + k] = [
            0.35 + 0.12 * k,
            0.42 + 0.16 * math.cos(1.3 * s),
            0.18 * math.sin(1.3 * s),
        ]
        radii[n_lead + k] = tail_radius
        raw_t = np.array(
            [1.0 + 0.2 * math.sin(s), -0.35 * math.sin(1.3 * s), 0.45 * math.cos(1.3 * s)]
        )
        raw_t += 0.08 * rng.standard_normal(3)
        tangents[k] = raw_t / np.linalg.norm(raw_t)

    group_ids = np.array(
        [-1] * n_lead + [k % 2 for k in range(n_tail)],
        dtype=np.int32,
    )
    return xyz, radii, tangents, group_ids


def _make_kinematic_jacobian(xyz: np.ndarray, extra_cols: int = 2, seed: int = 17) -> np.ndarray:
    """Build a well-conditioned full-rank (3n, 6 + extra_cols) velocity Jacobian."""
    n = len(xyz)
    cols: list[np.ndarray] = []
    # 3 rigid translations + 3 rigid rotations
    for axis in range(3):
        v = np.zeros((n, 3), dtype=np.float64)
        v[:, axis] = 1.0
        cols.append(v.ravel())
    for axis in range(3):
        omega = np.zeros(3, dtype=np.float64)
        omega[axis] = 1.0
        cols.append(np.cross(omega, xyz).ravel())
    rng = np.random.default_rng(seed)
    for _ in range(extra_cols):
        cols.append(rng.standard_normal(3 * n))
    return np.column_stack(cols)


def _lapack_dpocon_rcond(M: np.ndarray) -> float:
    """Exact LAPACK dpocon 1-norm reciprocal condition number reference."""
    norm1 = float(np.max(np.sum(np.abs(M), axis=0)))
    L_fac, info_f = scipy_lapack.dpotrf(M, lower=1, overwrite_a=0)
    assert info_f == 0
    rcond, info_c = scipy_lapack.dpocon(L_fac, norm1, uplo="L")
    assert info_c == 0
    return float(rcond)


# ===========================================================================
# 1. Config, Error Decoder, Architecture Dispatch & Input Validation (CPU)
# ===========================================================================


class TestRpyConfigAndGuards:
    def test_valid_config_and_precision_dispatch(self) -> None:
        cfg = RpyConfig(eta=0.001, max_ir_iters=0, pinned_staging_mb=1)
        assert cfg.eta == 0.001
        assert cfg.precision == "auto"
        assert cfg.fmad is False
        assert cfg.max_ir_iters == 0

        for low_arch in ("sm_75", "sm_86", "sm_89"):
            assert resolve_rpy_precision("auto", low_arch) == "mixed_ir"
            assert resolve_rpy_precision("fp64", low_arch) == "fp64"
            assert resolve_rpy_precision("mixed_ir", low_arch) == "mixed_ir"
        for full_arch in ("sm_80", "sm_90", "sm_90a", "sm_100", "sm_100a"):
            assert resolve_rpy_precision("auto", full_arch) == "fp64"
            assert resolve_rpy_precision("mixed_ir", full_arch) == "mixed_ir"
        with pytest.raises(ValueError, match="precision"):
            resolve_rpy_precision("fp16", "sm_89")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"eta": 0.0},
            {"eta": -1.0},
            {"eta": math.nan},
            {"eta": math.inf},
            {"eta": True},
            {"eta": 1.0, "precision": "fp32"},
            {"eta": 1.0, "ir_tol": 0.0},
            {"eta": 1.0, "ir_tol": -1e-13},
            {"eta": 1.0, "ir_tol": math.nan},
            {"eta": 1.0, "ir_tol": 1e-10, "fallback_tol": 1e-11},
            {"eta": 1.0, "fallback_tol": 1e-6},
            {"eta": 1.0, "max_ir_iters": -1},
            {"eta": 1.0, "max_ir_iters": True},
            {"eta": 1.0, "device_id": -1},
            {"eta": 1.0, "device_id": False},
            {"eta": 1.0, "pinned_staging_mb": 0},
            {"eta": 1.0, "pinned_staging_mb": -4},
            {"eta": 1.0, "pinned_staging_mb": True},
            {"eta": 1.0, "fmad": 0},
        ],
    )
    def test_invalid_config_rejected(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            RpyConfig(**kwargs)  # type: ignore[arg-type]

    def test_error_decoder(self) -> None:
        assert "Success" in decode_rpy_error(0)
        assert "coincident" in decode_rpy_error(2).lower()
        assert "mismatched" in decode_rpy_error(3).lower()
        assert "dpotrf" in decode_rpy_error(104).lower()
        assert "dpotrs" in decode_rpy_error(201).lower()
        assert "CUDA runtime error" in decode_rpy_error(-1002)
        assert "cuBLAS" in decode_rpy_error(-2007)
        assert "cuSOLVER" in decode_rpy_error(-3003)
        assert "Unknown" in decode_rpy_error(9999)

    def test_pre_launch_input_guards_fail_closed(self) -> None:
        xyz, radii, tan, grp = _make_mixed_cluster(3, 4)
        jac = _make_kinematic_jacobian(xyz, extra_cols=0)
        cfg = RpyConfig(eta=1.0e-3)

        with DenseRpyMobilityCpu(cfg) as op:
            # Non-finite xyz / radii / tangents / jac / spin
            bad_xyz = xyz.copy()
            bad_xyz[0, 1] = math.nan
            with pytest.raises(ValueError, match="non-finite"):
                op.mobility(bad_xyz, radii)

            bad_rad = radii.copy()
            bad_rad[1] = 0.0
            with pytest.raises(ValueError, match="strictly positive"):
                op.mobility(xyz, bad_rad)

            bad_rad_inf = radii.copy()
            bad_rad_inf[0] = math.inf
            with pytest.raises(ValueError, match="non-finite"):
                op.mobility(xyz, bad_rad_inf)

            bad_jac = jac.copy()
            bad_jac[0, 0] = math.nan
            with pytest.raises(ValueError, match="non-finite"):
                op.resistance(xyz, radii, bad_jac)

            with pytest.raises(ValueError, match="Frobenius norm"):
                op.resistance(xyz, radii, np.zeros_like(jac))

            # Single zero-norm motion column among nonzero columns rejected
            jac_zero_col = jac.copy()
            jac_zero_col[:, 1] = 0.0
            with pytest.raises(ValueError, match="zero-norm"):
                op.resistance(xyz, radii, jac_zero_col)
            jac_aug_zero_col = np.ones((3 * len(xyz) + len(tan), 3), dtype=np.float64)
            jac_aug_zero_col[:, 2] = 0.0
            with pytest.raises(ValueError, match="zero-norm"):
                op.joint_resistance(xyz, radii, tan, jac_aug_zero_col, angular_scale=0.08)
            spin_valid = np.ones((len(tan), jac.shape[1]), dtype=np.float64)
            with pytest.raises(ValueError, match="zero-norm"):
                op.coupled_spin_factors(
                    xyz, radii, tan, jac_zero_col, spin_valid, angular_scale=0.08
                )
            spin_zero_tail = np.ones((len(tan), jac.shape[1] + 2), dtype=np.float64)
            spin_zero_tail[:, -1] = 0.0
            with pytest.raises(ValueError, match="zero-norm"):
                op.coupled_spin_factors(xyz, radii, tan, jac, spin_zero_tail, angular_scale=0.08)
            with pytest.raises(ValueError, match="zero-norm"):
                op.ordered_block_resolve(
                    xyz,
                    radii,
                    grp,
                    np.array([0, 9, 3 * len(xyz)], dtype=np.int32),
                    jac_zero_col,
                    jac,
                )

            # Invalid coupling / copies / group_ids / precision
            with pytest.raises(ValueError, match="coupling"):
                op.mobility(xyz, radii, coupling=3)
            with pytest.raises(ValueError, match="copies"):
                op.mobility(xyz, radii, copies=0)
            with pytest.raises(ValueError, match="integer"):
                op.mobility(xyz, radii, group_ids=np.zeros(len(xyz), dtype=np.float64))
            with pytest.raises(ValueError, match="precision"):
                op.resistance(xyz, radii, jac, precision="bad")  # type: ignore[arg-type]

            # Coincident sites fail closed even under coupling=0 and in axial_blocks / GL oracle
            dup_xyz = xyz.copy()
            dup_xyz[1] = dup_xyz[0]
            with pytest.raises(RpyMobilityError, match="Coincident"):
                op.mobility(dup_xyz, radii)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                op.mobility(
                    dup_xyz, radii, group_ids=np.arange(len(xyz), dtype=np.int32), coupling=0
                )
            with pytest.raises(RpyMobilityError, match="Coincident"):
                op.axial_blocks(dup_xyz, radii, tan)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gauss_legendre_split_shell_rpy_reference(dup_xyz, radii, tan, eta=cfg.eta)
            dup_tail = xyz.copy()
            dup_tail[-1] = dup_tail[-2]
            with pytest.raises(RpyMobilityError, match="Coincident"):
                op.axial_blocks(dup_tail, radii, tan)

            # Non-unit tangents rejected
            bad_tan = tan.copy()
            bad_tan[0] *= 1.0 + 1.0e-11
            with pytest.raises(ValueError, match="unit vectors"):
                op.axial_blocks(xyz, radii, bad_tan)

            # Mismatched trailing site force radii rejected (equal & split shell)
            mismatched_rad = radii.copy()
            mismatched_rad[-2] *= 1.05
            with pytest.raises(ValueError, match="uniform translational force radius"):
                op.axial_blocks(xyz, mismatched_rad, tan)
            with pytest.raises(ValueError, match="uniform translational force radius"):
                op.axial_blocks(xyz, mismatched_rad, tan, torque_radius=0.12)

            # Non-positive torque_radius & angular_scale rejected
            with pytest.raises(ValueError, match="torque_radius"):
                op.axial_blocks(xyz, radii, tan, torque_radius=0.0)
            with pytest.raises(ValueError, match="angular_scale"):
                op.joint_mobility(xyz, radii, tan, angular_scale=-0.1)

            # Invalid spin shape / non-finite spin
            bad_spin = np.zeros((len(tan), jac.shape[1] - 1), dtype=np.float64)
            with pytest.raises(ValueError, match="spin"):
                op.coupled_spin_factors(xyz, radii, tan, jac, bad_spin, angular_scale=0.08)

            # Invalid block_cuts (including int64 wraparound past 2**32)
            with pytest.raises(ValueError, match="block_cuts"):
                op.ordered_block_resolve(xyz, radii, grp, np.array([0, 3 * len(xyz)]), jac, jac)
            with pytest.raises(ValueError, match="strictly increasing"):
                op.ordered_block_resolve(
                    xyz, radii, grp, np.array([0, 9, 9, 3 * len(xyz)]), jac, jac
                )
            with pytest.raises(ValueError, match="strictly increasing"):
                op.ordered_block_resolve(
                    xyz,
                    radii,
                    grp,
                    np.array([0, (1 << 32) + 3, 3 * len(xyz)], dtype=np.int64),
                    jac,
                    jac,
                )

        # Closed instance refuses subsequent calls
        with pytest.raises(RpyMobilityError, match="closed"):
            op.mobility(xyz, radii)


# ===========================================================================
# 2. Translational Eq. 3.1, Coupling, Cyclic Copies & Split-Shell Oracle (CPU)
# ===========================================================================


class TestRpyPhysicsCpu:
    def test_translational_eq31_symmetry_spd_coupling_and_resistance(self) -> None:
        xyz, radii, _, grp = _make_mixed_cluster(4, 6)
        jac = _make_kinematic_jacobian(xyz, extra_cols=2)
        cfg = RpyConfig(eta=0.0012)

        with DenseRpyMobilityCpu(cfg) as op:
            M_full = op.mobility(xyz, radii, group_ids=grp, coupling=2, copies=1)
            M_part = op.mobility(xyz, radii, group_ids=grp, coupling=1, copies=1)
            M_iso = op.mobility(xyz, radii, group_ids=grp, coupling=0, copies=1)

            for M in (M_full, M_part, M_iso):
                assert M.shape == (3 * len(xyz), 3 * len(xyz))
                assert float(np.max(np.abs(M - M.T))) == 0.0
                assert float(np.linalg.eigvalsh(M).min()) > 0.0

            # Verify exact block zeroing under coupling=1 and coupling=0
            neg_idx = np.where(grp < 0)[0]
            pos_idx = np.where(grp >= 0)[0]
            for i in neg_idx:
                for j in pos_idx:
                    blk_part = M_part[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                    blk_iso = M_iso[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                    assert float(np.max(np.abs(blk_part))) == 0.0
                    assert float(np.max(np.abs(blk_iso))) == 0.0
                    assert float(np.max(np.abs(M_full[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]))) > 0.0

            for i in pos_idx:
                for j in pos_idx:
                    if grp[i] != grp[j]:
                        blk_iso_ij = M_iso[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                        blk_part_ij = M_part[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                        assert float(np.max(np.abs(blk_iso_ij))) == 0.0
                        assert float(np.max(np.abs(blk_part_ij))) > 0.0

            res = op.resistance(xyz, radii, jac, group_ids=grp, coupling=2, copies=1)
            assert isinstance(res, RpySolveResult)
            assert res.rel_residual < 1.0e-14
            assert res.reciprocity_err < 1.0e-14
            assert float(np.linalg.eigvalsh(res.R).min()) > 0.0
            assert float(np.linalg.norm(M_full @ res.forces - jac) / np.linalg.norm(jac)) < 1.0e-14

    @pytest.mark.parametrize("copies", [2, 3, 5])
    def test_cyclic_sector_copies_invariance(self, copies: int) -> None:
        """C-fold cyclic sector resistance matches explicit full C*N geometry to < 1e-14."""
        rng = np.random.default_rng(100 + copies)
        n = 5
        # Keep all sites away from the x-axis so rotated sector copies are well separated
        xyz0 = np.column_stack(
            [
                np.linspace(-0.4, 0.5, n),
                0.35 + 0.12 * rng.uniform(-1.0, 1.0, n),
                0.20 + 0.10 * rng.uniform(-1.0, 1.0, n),
            ]
        )
        rad0 = np.array([0.07, 0.09, 0.06, 0.11, 0.08], dtype=np.float64)
        J0 = rng.standard_normal((3 * n, 4))

        # Construct explicit full C*N system with equivariant Q_k-rotated coordinates and Jacobian
        xyz_list, rad_list, J_list = [], [], []
        for k in range(copies):
            ang = 2.0 * math.pi * k / float(copies)
            c, s = math.cos(ang), math.sin(ang)
            Q = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
            xyz_list.append(xyz0 @ Q.T)
            rad_list.append(rad0)
            J_k = np.einsum("ab,nbc->nac", Q, J0.reshape(n, 3, -1)).reshape(3 * n, -1)
            J_list.append(J_k)

        xyz_full = np.vstack(xyz_list)
        rad_full = np.concatenate(rad_list)
        J_full = np.vstack(J_list)

        with DenseRpyMobilityCpu(RpyConfig(eta=0.0015)) as op:
            res_cyc = op.resistance(xyz0, rad0, J0, copies=copies)
            res_full = op.resistance(xyz_full, rad_full, J_full, copies=1)
            rel_R = float(np.linalg.norm(res_cyc.R - res_full.R) / np.linalg.norm(res_full.R))
            assert rel_R < 1.0e-14
            assert res_cyc.rel_residual < 1.0e-14
            assert res_cyc.reciprocity_err < 1.0e-14

    @pytest.mark.parametrize(
        "tail_radius,torque_radius",
        [
            (0.09, None),  # Equal-shell (b == u)
            (0.07, 0.13),  # Split-shell (u > b)
            (0.14, 0.06),  # Split-shell (u < b)
        ],
    )
    def test_equal_and_split_shell_against_32pt_gauss_legendre_oracle(
        self,
        tail_radius: float,
        torque_radius: float | None,
    ) -> None:
        """Eqs. 3.2-3.5 match independent 32-pt Gauss-Legendre Stokeslet integral to < 1e-14."""
        eta = 0.0013
        # Place sites covering ALL regimes: non-overlapping, partial overlap (a>b and a<b),
        # complete inclusion (r < |a-b|), and overlapping torque pairs (r < 2a).
        xyz = np.array(
            [
                [0.00, 0.00, 0.00],  # lead 0: large sphere (for inclusion b > a & partial overlap)
                [0.32, 0.04, -0.02],  # lead 1: small sphere (for inclusion a > b & partial overlap)
                [0.95, -0.40, 0.25],  # lead 2: far non-overlapping sphere
                [0.03, 0.02, 0.01],  # tail 0: inside lead 0 if b0 >> a
                [0.14, 0.03, -0.01],  # tail 1: partial overlap with tail 0 & lead 0/1
                [0.30, 0.05, -0.01],  # tail 2: very close to lead 1 (inclusion if a > b1)
                [0.62, 0.22, -0.18],  # tail 3: far non-overlapping tail site
            ],
            dtype=np.float64,
        )
        radii = np.array(
            [0.24, 0.025, 0.11, tail_radius, tail_radius, tail_radius, tail_radius],
            dtype=np.float64,
        )
        raw_t = np.array(
            [
                [1.0, 0.2, -0.3],
                [-0.4, 0.9, 0.2],
                [0.3, -0.5, 0.8],
                [0.6, 0.7, -0.4],
            ],
            dtype=np.float64,
        )
        tangents = raw_t / np.linalg.norm(raw_t, axis=1, keepdims=True)

        with DenseRpyMobilityCpu(RpyConfig(eta=eta)) as op:
            G, D = op.axial_blocks(xyz, radii, tangents, torque_radius=torque_radius)
            G_ref, D_ref = gauss_legendre_split_shell_rpy_reference(
                xyz, radii, tangents, eta=eta, torque_radius=torque_radius, n_quad=32
            )
            rel_G = float(np.max(np.abs(G - G_ref)) / np.max(np.abs(G_ref)))
            rel_D = float(np.max(np.abs(D - D_ref)) / np.max(np.abs(D_ref)))
            assert rel_G < 1.0e-14
            assert rel_D < 1.0e-14

            # Extreme-overlap sep/a = 1e-10 cancellation-free accuracy check
            a_eff = tail_radius if torque_radius is None else torque_radius
            xyz_tiny = np.array([[0.0, 0.0, 0.0], [1.0e-10 * a_eff, 0.0, 0.0]], dtype=np.float64)
            rad_tiny = np.array([tail_radius, tail_radius], dtype=np.float64)
            tan_tiny = np.array([[0.6, 0.8, 0.0], [0.28, 0.96, 0.0]], dtype=np.float64)
            G_t, D_t = op.axial_blocks(xyz_tiny, rad_tiny, tan_tiny, torque_radius=torque_radius)
            G_t_ref, D_t_ref = gauss_legendre_split_shell_rpy_reference(
                xyz_tiny, rad_tiny, tan_tiny, eta=eta, torque_radius=torque_radius, n_quad=32
            )
            scale_Gt = max(
                float(np.max(np.abs(G_t))),
                (1.0 / (8.0 * math.pi * eta * (a_eff**3))) * (1.0e-10 * a_eff),
            )
            assert float(np.max(np.abs(G_t - G_t_ref)) / scale_Gt) < 1.0e-14
            assert float(np.max(np.abs(D_t - D_t_ref)) / np.max(np.abs(D_t))) < 1.0e-14

            # Verify joint_mobility is symmetric SPD and joint_resistance matches exact residual
            s_a = 0.09 if torque_radius is None else torque_radius
            M_aug = op.joint_mobility(
                xyz, radii, tangents, angular_scale=s_a, torque_radius=torque_radius
            )
            assert float(np.max(np.abs(M_aug - M_aug.T))) == 0.0
            assert float(np.linalg.eigvalsh(M_aug).min()) > 0.0

            rng = np.random.default_rng(77)
            J_aug = rng.standard_normal((M_aug.shape[0], 5))
            jr = op.joint_resistance(
                xyz, radii, tangents, J_aug, angular_scale=s_a, torque_radius=torque_radius
            )
            assert jr.rel_residual < 1.0e-14
            assert jr.reciprocity_err < 1.0e-14
            assert float(np.linalg.eigvalsh(jr.R).min()) > 0.0

    @pytest.mark.parametrize("torque_radius", [None, 0.12])
    def test_coupled_spin_factors_whitened_identities(self, torque_radius: float | None) -> None:
        xyz, radii, tan, _ = _make_mixed_cluster(4, 6, tail_radius=0.08)
        n, m = len(xyz), len(tan)
        d = 3 * n
        jac_tr = _make_kinematic_jacobian(xyz, extra_cols=1)
        n_tr = jac_tr.shape[1]
        n_tot = n_tr + 3
        rng = np.random.default_rng(303)
        spin = rng.standard_normal((m, n_tot))
        s_a = 0.08 if torque_radius is None else torque_radius

        with DenseRpyMobilityCpu(RpyConfig(eta=0.001)) as op:
            out = op.coupled_spin_factors(
                xyz, radii, tan, jac_tr, spin, angular_scale=s_a, torque_radius=torque_radius
            )
            Y = out["Y"]
            Z = out["Z"]
            bare = out["bare"]
            forces = out["forces"]
            torque = out["torque"]
            R = out["R"]

            assert out["min_diag_L"] > 0.0
            assert out["min_diag_LS"] > 0.0
            assert out["zero_pad_err"] == 0.0
            assert out["err_full"] < 1.0e-13
            assert out["err_lt"] < 1.0e-13
            assert out["err_bare"] < 1.0e-13

            # Whitened Gram identities: Y^T Y + Z^T Z == R
            R_recon = Z.T @ Z
            R_recon[:n_tr, :n_tr] += Y.T @ Y
            assert float(np.linalg.norm(R_recon - R) / np.linalg.norm(R)) < 1.0e-13
            assert float(np.linalg.norm(out["R_bare"] - Y.T @ Y) / np.linalg.norm(R)) < 1.0e-14
            assert float(np.linalg.norm(out["R_extra"] - Z.T @ Z) / np.linalg.norm(R)) < 1.0e-14

            # Direct block mobility equation check against unscaled (M_tt, G, D)
            M_tt = op.mobility(xyz, radii)
            G, D = op.axial_blocks(xyz, radii, tan, torque_radius=torque_radius)
            rhs_top = np.zeros((d, n_tot), dtype=np.float64)
            rhs_top[:, :n_tr] = jac_tr
            res_top = np.linalg.norm(M_tt @ forces + G @ torque - rhs_top) / np.linalg.norm(rhs_top)
            res_bot = np.linalg.norm(G.T @ forces + D @ torque - spin) / np.linalg.norm(spin)
            res_bare = np.linalg.norm(M_tt @ bare - jac_tr) / np.linalg.norm(jac_tr)
            assert res_top < 1.0e-13
            assert res_bot < 1.0e-13
            assert res_bare < 1.0e-13

            # Direct work bilinear form matches R
            work = spin.T @ torque
            work[:n_tr, :] += jac_tr.T @ forces
            assert float(np.linalg.norm(work - R) / np.linalg.norm(R)) < 1.0e-13
            assert float(np.max(np.abs(work - work.T)) / np.max(np.abs(work))) < 1.0e-13

    def test_ordered_block_resolve_and_rcond_vs_lapack_dpocon(self) -> None:
        xyz, radii, _, grp = _make_mixed_cluster(6, 12)
        n = len(xyz)
        dim = 3 * n
        block_cuts = np.array([0, 12, 24, 36, dim], dtype=np.int32)
        jac_probe = _make_kinematic_jacobian(xyz, extra_cols=0)[:, :5]
        jac_all = _make_kinematic_jacobian(xyz, extra_cols=3)

        with DenseRpyMobilityCpu(RpyConfig(eta=0.0011)) as op:
            out = op.ordered_block_resolve(xyz, radii, grp, block_cuts, jac_probe, jac_all)
            M = op.mobility(xyz, radii)

            # Bilinear contrast identities: form_01 == R_lead - R_block, form_12 == R_full - R_lead
            diff_01 = np.linalg.norm(out["form_block_to_lead"] - (out["R_lead"] - out["R_block"]))
            diff_12 = np.linalg.norm(out["form_lead_to_full"] - (out["R_full"] - out["R_lead"]))
            scale_r = float(np.linalg.norm(out["R_full"]))
            assert diff_01 / scale_r < 1.0e-13
            assert diff_12 / scale_r < 1.0e-13

            assert out["res_block"] < 1.0e-13
            assert out["res_lead"] < 1.0e-13
            assert out["res_full"] < 1.0e-13
            assert out["res_all"] < 1.0e-13

            # Full resistance matches standalone resistance()
            res_direct = op.resistance(xyz, radii, jac_all)
            rel_all = float(
                np.linalg.norm(out["R_all"] - res_direct.R) / np.linalg.norm(res_direct.R)
            )
            assert rel_all < 1.0e-13

            # Hager-Higham 1-norm rcond matches LAPACK dpocon within 5%
            rcond_lapack = _lapack_dpocon_rcond(M)
            ratio = out["rcond"] / rcond_lapack
            assert 0.95 <= ratio <= 1.05, f"rcond={out['rcond']:.6e} vs dpocon={rcond_lapack:.6e}"

    @pytest.mark.parametrize("eta_extreme", [1.0e20, 1.0e-20])
    def test_overflow_nan_fail_closed_cpu(self, eta_extreme: float) -> None:
        """Extreme viscosity + Jacobian scaling must fail closed with RpyMobilityError on CPU."""
        xyz, radii, tan, grp = _make_mixed_cluster(3, 4, tail_radius=0.08)
        dim = 3 * len(xyz)
        block_cuts = np.array([0, 9, dim], dtype=np.int32)
        signs = np.where((np.arange(dim)[:, None] + np.arange(3)[None, :]) % 2 == 0, 1.0, -1.0)
        J_huge = 1.0e305 * signs
        spin_huge = np.full((len(tan), 3), 1.0e305, dtype=np.float64)

        with DenseRpyMobilityCpu(RpyConfig(eta=eta_extreme)) as op:
            with pytest.raises(RpyMobilityError):
                op.ordered_block_resolve(xyz, radii, grp, block_cuts, J_huge, J_huge)
            with pytest.raises(RpyMobilityError):
                op.resistance(xyz, radii, J_huge, group_ids=grp)
            with pytest.raises(RpyMobilityError):
                op.coupled_spin_factors(xyz, radii, tan, J_huge, spin_huge, angular_scale=0.08)

    def test_single_sphere_singular_and_near_singular_resistance_refused_cpu(self) -> None:
        """Near-singular/redundant J must fail closed; well-conditioned control passes cleanly."""
        xyz1 = np.zeros((1, 3), dtype=np.float64)
        rad1 = np.array([0.05], dtype=np.float64)
        tan1 = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)

        with DenseRpyMobilityCpu(RpyConfig(eta=1.0e-3)) as op:
            for eps in (0.0, 1.0e-9):
                J_bad = np.array(
                    [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, eps]], dtype=np.float64
                )
                J_aug_bad = np.vstack([J_bad, np.zeros((1, 3), dtype=np.float64)])
                spin_zero = np.zeros((1, 3), dtype=np.float64)
                spin_extra = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

                with pytest.raises(RpyMobilityError, match="invertibility"):
                    op.resistance(xyz1, rad1, J_bad)
                with pytest.raises(RpyMobilityError, match="invertibility"):
                    op.joint_resistance(xyz1, rad1, tan1, J_aug_bad, angular_scale=0.05)
                with pytest.raises(RpyMobilityError, match="invertibility"):
                    op.coupled_spin_factors(xyz1, rad1, tan1, J_bad, spin_zero, angular_scale=0.05)
                with pytest.raises(RpyMobilityError, match="invertibility"):
                    op.coupled_spin_factors(xyz1, rad1, tan1, J_bad, spin_extra, angular_scale=0.05)

            # Well-conditioned control with 1e-4 z passes and is cleanly invertible
            J_ok = np.array(
                [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0e-4]], dtype=np.float64
            )
            J_aug_ok = np.vstack([J_ok, np.zeros((1, 3), dtype=np.float64)])
            spin_ok = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

            res = op.resistance(xyz1, rad1, J_ok)
            jres = op.joint_resistance(xyz1, rad1, tan1, J_aug_ok, angular_scale=0.05)
            sp = op.coupled_spin_factors(xyz1, rad1, tan1, J_ok, spin_ok, angular_scale=0.05)
            for R in (res.R, jres.R, sp["R"], sp["R_bare"]):
                inv_err = float(np.max(np.abs(R @ np.linalg.inv(R) - np.eye(R.shape[0]))))
                assert inv_err < 1.0e-6

            # Ordered block resolve also refuses near-singular jac_probe / jac_all
            xyz2 = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
            rad2 = np.array([0.05, 0.05], dtype=np.float64)
            cuts2 = np.array([0, 3, 6], dtype=np.int32)
            J_probe_bad = np.vstack([J_bad, J_bad])
            J_all_ok = np.eye(6, dtype=np.float64)[:, :3]
            with pytest.raises(RpyMobilityError, match="invertibility"):
                op.ordered_block_resolve(xyz2, rad2, None, cuts2, J_probe_bad, J_all_ok)
            with pytest.raises(RpyMobilityError, match="invertibility"):
                op.ordered_block_resolve(xyz2, rad2, None, cuts2, J_all_ok, J_probe_bad)

    def test_extreme_overlap_per_column_residual_never_masked_cpu(self) -> None:
        """Adding a large easy motion column must never mask a bad column's residual on CPU."""
        rad2 = np.array([1.0, 1.0], dtype=np.float64)
        tan2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        j_opp = np.array([[1.0], [0.0], [0.0], [-1.0], [0.0], [0.0]], dtype=np.float64)
        j_easy = np.array([[1.0e8], [0.0], [0.0], [1.0e8], [0.0], [0.0]], dtype=np.float64)
        J_comb = np.hstack([j_opp, j_easy])
        cuts = np.array([0, 3, 6], dtype=np.int32)

        with DenseRpyMobilityCpu(RpyConfig(eta=1.0e-3)) as op:
            # Extreme overlap where FP64 opposing solve violates residual gate: both alone
            # and combined with 1e8 easy motion must fail closed consistently.
            xyz_ext = np.array([[0.0, 0.0, 0.0], [1.0e-10, 0.0, 0.0]], dtype=np.float64)
            J_aug_opp = np.vstack([j_opp, np.zeros((2, 1), dtype=np.float64)])
            J_aug_comb = np.vstack([J_comb, np.zeros((2, 2), dtype=np.float64)])
            spin_opp = np.zeros((2, 1), dtype=np.float64)
            spin_comb = np.zeros((2, 2), dtype=np.float64)

            with pytest.raises(RpyMobilityError):
                op.resistance(xyz_ext, rad2, j_opp)
            with pytest.raises(RpyMobilityError):
                op.resistance(xyz_ext, rad2, J_comb)
            with pytest.raises(RpyMobilityError):
                op.joint_resistance(xyz_ext, rad2, tan2, J_aug_opp, angular_scale=1.0)
            with pytest.raises(RpyMobilityError):
                op.joint_resistance(xyz_ext, rad2, tan2, J_aug_comb, angular_scale=1.0)
            with pytest.raises(RpyMobilityError):
                op.coupled_spin_factors(xyz_ext, rad2, tan2, j_opp, spin_opp, angular_scale=1.0)
            with pytest.raises(RpyMobilityError):
                op.coupled_spin_factors(xyz_ext, rad2, tan2, J_comb, spin_comb, angular_scale=1.0)
            with pytest.raises(RpyMobilityError):
                op.ordered_block_resolve(xyz_ext, rad2, None, cuts, J_comb, J_comb)

            # Moderate overlap control: both columns achieve < 1e-8 per-column residual
            xyz_mod = np.array([[0.0, 0.0, 0.0], [1.0e-5, 0.0, 0.0]], dtype=np.float64)
            M_mod = op.mobility(xyz_mod, rad2)
            r_alone = op.resistance(xyz_mod, rad2, j_opp)
            r_comb = op.resistance(xyz_mod, rad2, J_comb)
            assert r_comb.rel_residual < 1.0e-8
            for col in range(J_comb.shape[1]):
                col_res = float(
                    np.linalg.norm((M_mod @ r_comb.forces - J_comb)[:, col])
                    / np.linalg.norm(J_comb[:, col])
                )
                assert col_res < 1.0e-8
            assert abs(r_comb.R[0, 0] - r_alone.R[0, 0]) / r_alone.R[0, 0] < 1.0e-10


# ===========================================================================
# 3. Toolchain cuBLAS/cuSOLVER Discovery & Link Flags (Pure Python / CPU)
# ===========================================================================


class TestToolchainMathLibDiscovery:
    def _make_fake_nvcc(self, bin_dir: Path) -> Path:
        bin_dir.mkdir(parents=True, exist_ok=True)
        nvcc = bin_dir / "nvcc"
        nvcc.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.4, V13.4.0'\n")
        nvcc.chmod(nvcc.stat().st_mode | stat.S_IXUSR)
        return nvcc

    def test_cuda13_unified_versioned_discovery_and_link_flags(self, tmp_path: Path) -> None:
        prefix = tmp_path / "venv_cu13"
        cu13 = prefix / "lib" / "python3.13" / "site-packages" / "nvidia" / "cu13"
        self._make_fake_nvcc(cu13 / "bin")
        (cu13 / "include").mkdir(parents=True)
        (cu13 / "include" / "cuda_runtime.h").write_text("// stub\n")
        lib = cu13 / "lib"
        lib.mkdir(parents=True)
        (lib / "libcudart.so.13").write_bytes(b"")
        (lib / "libcublas.so.13").write_bytes(b"")
        (lib / "libcublasLt.so.13").write_bytes(b"")
        (lib / "libcusolver.so.12").write_bytes(b"")
        (lib / "libcusolverMg.so.12").write_bytes(b"")

        tc = find_toolchain(arch="sm_89", env={}, python_prefix=prefix)
        assert tc.cudart_so.name == "libcudart.so.13"
        assert tc.cublas_so is not None and tc.cublas_so.name == "libcublas.so.13"
        assert tc.cusolver_so is not None and tc.cusolver_so.name == "libcusolver.so.12"
        assert tc.extra_lib_dirs == ()
        assert tc.extra_include_dirs == ()

        # Verify compile_shared command layout with and without extra_link_flags
        src = tmp_path / "kernel.cu"
        src.write_text("// kernel\n")
        out_so = tmp_path / "build" / "libtest.so"
        extra_dir = tmp_path / "extra_libs"
        extra_dir.mkdir()

        class _FakeProc:
            returncode = 0
            stdout = ""
            stderr = ""

        with patch("cells.execution.cuda_fused.toolchain.subprocess.run", return_value=_FakeProc()):
            cmd_plain, _ = tc.compile_shared(src, out_so, fmad=False)
            assert "-l:libcudart.so.13" in cmd_plain
            assert "-l:libcublas.so.13" not in cmd_plain

            cmd_math, _ = tc.compile_shared(
                src,
                out_so,
                fmad=False,
                extra_link_flags=(f"-l:{tc.cublas_so.name}", f"-l:{tc.cusolver_so.name}"),
                extra_lib_dirs=(extra_dir,),
            )
            src_idx = cmd_math.index(str(src))
            cublas_idx = cmd_math.index("-l:libcublas.so.13")
            cusolver_idx = cmd_math.index("-l:libcusolver.so.12")
            extra_l_idx = cmd_math.index(str(extra_dir))
            assert src_idx < extra_l_idx < cublas_idx < cusolver_idx
            assert f"-rpath,{extra_dir}" in cmd_math

    def test_cuda12_split_wheel_sibling_discovery(self, tmp_path: Path) -> None:
        prefix = tmp_path / "venv_cu12"
        nv = prefix / "lib" / "python3.13" / "site-packages" / "nvidia"
        self._make_fake_nvcc(nv / "cuda_nvcc" / "bin")
        (nv / "cuda_nvcc" / "include").mkdir(parents=True)
        (nv / "cuda_runtime" / "include").mkdir(parents=True)
        (nv / "cuda_runtime" / "include" / "cuda_runtime.h").write_text("// stub\n")
        (nv / "cuda_runtime" / "lib").mkdir(parents=True)
        (nv / "cuda_runtime" / "lib" / "libcudart.so.12").write_bytes(b"")

        (nv / "cublas" / "include").mkdir(parents=True)
        (nv / "cublas" / "lib").mkdir(parents=True)
        (nv / "cublas" / "lib" / "libcublas.so.12").write_bytes(b"")

        (nv / "cusolver" / "include").mkdir(parents=True)
        (nv / "cusolver" / "lib").mkdir(parents=True)
        (nv / "cusolver" / "lib" / "libcusolver.so.11").write_bytes(b"")

        tc = find_toolchain(arch="sm_80", env={}, python_prefix=prefix)
        assert tc.cudart_so == nv / "cuda_runtime" / "lib" / "libcudart.so.12"
        assert tc.cublas_so == nv / "cublas" / "lib" / "libcublas.so.12"
        assert tc.cusolver_so == nv / "cusolver" / "lib" / "libcusolver.so.11"
        assert (nv / "cublas" / "lib") in tc.extra_lib_dirs
        assert (nv / "cusolver" / "lib") in tc.extra_lib_dirs
        assert (nv / "cublas" / "include") in tc.extra_include_dirs
        assert (nv / "cusolver" / "include") in tc.extra_include_dirs

        # Backwards compatibility: constructing CudaToolchain with only original 9 args still works
        legacy = CudaToolchain(
            nvcc=tc.nvcc,
            cuda_root=tc.cuda_root,
            include_dir=tc.include_dir,
            lib_dir=tc.lib_dir,
            cudart_so=tc.cudart_so,
            nvrtc_so=None,
            arch="sm_80",
            nvcc_version="V12.4",
            arch_profile=arch_profile_for("sm_80"),
        )
        assert legacy.cublas_so is None
        assert legacy.cusolver_so is None
        assert legacy.extra_lib_dirs == ()
        assert legacy.extra_include_dirs == ()

    def test_has_cuda_gpu_respects_cuda_visible_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with patch(
            "cells.execution.cuda_fused.toolchain.subprocess.check_output", return_value="8.9\n"
        ):
            for masked in ("", "   ", "-1", "-1,0", "NoDevFiles", "none", "VOID"):
                monkeypatch.setenv("CUDA_VISIBLE_DEVICES", masked)
                assert has_cuda_gpu() is False
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
            assert has_cuda_gpu() is True
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
            assert has_cuda_gpu() is True

    def test_compile_cache_key_includes_rpath_lib_dirs(self, tmp_path: Path) -> None:
        """Changing lib_dir or extra_lib_dirs produces distinct build cache directories."""
        tc_paths: list[Path] = []
        for idx in (0, 1):
            root = tmp_path / f"cuda_{idx}"
            lib_d = root / "lib"
            extra_d = tmp_path / f"extra_{idx}"
            inc_d = root / "include"
            lib_d.mkdir(parents=True)
            extra_d.mkdir(parents=True)
            inc_d.mkdir(parents=True)
            nvcc = self._make_fake_nvcc(root / "bin")
            cudart = lib_d / "libcudart.so.13"
            cublas = lib_d / "libcublas.so.13"
            cusolver = lib_d / "libcusolver.so.12"
            for f in (cudart, cublas, cusolver):
                f.write_bytes(b"")
            tc = CudaToolchain(
                nvcc=nvcc,
                cuda_root=root,
                include_dir=inc_d,
                lib_dir=lib_d,
                cudart_so=cudart,
                nvrtc_so=None,
                arch="sm_89",
                nvcc_version="V13.4",
                arch_profile=arch_profile_for("sm_89"),
                cublas_so=cublas,
                cusolver_so=cusolver,
                extra_lib_dirs=(extra_d,),
            )

            def _fake_compile(
                cu_src: Path,
                out_so: Path,
                *_args,
                **_kwargs,
            ):
                out_so.parent.mkdir(parents=True, exist_ok=True)
                out_so.write_bytes(b"ELF")
                return (str(cu_src),), None

            with patch.object(CudaToolchain, "compile_shared", side_effect=_fake_compile):
                so_path, _ = compile_rpy_mobility_library(
                    fmad=False, cache_dir=tmp_path / "cache", toolchain=tc
                )
            tc_paths.append(so_path)
        assert tc_paths[0] != tc_paths[1]


# ===========================================================================
# 4. Guarded Live-GPU Parity & Planted-Fault Verification
# ===========================================================================


@pytest.mark.skipif(
    not _has_live_rpy_gpu(),
    reason="CUDA toolkit (nvcc + cuBLAS + cuSOLVER) and live NVIDIA GPU required",
)
class TestDenseRpyMobilityGpuLive:
    def test_compile_zero_warnings_and_ptxas_diagnostics(self, tmp_path: Path) -> None:
        for fmad in (False, True):
            so_path, diag = compile_rpy_mobility_library(
                fmad=fmad, cache_dir=tmp_path / f"fmad_{int(fmad)}"
            )
            assert so_path.is_file()
            assert diag is not None
            assert len(diag.kernels) >= 6
            assert "warning:" not in diag.raw_log.lower()
            for kernel in diag.kernels:
                assert kernel.spill_stores_bytes == 0, (
                    f"fmad={fmad} {kernel.name} spill_stores={kernel.spill_stores_bytes}B"
                )
                assert kernel.spill_loads_bytes == 0, (
                    f"fmad={fmad} {kernel.name} spill_loads={kernel.spill_loads_bytes}B"
                )

    def test_cpu_gpu_parity_all_four_operator_families(self, tmp_path: Path) -> None:
        xyz, radii, tan, grp = _make_mixed_cluster(6, 12, tail_radius=0.08)
        n, m = len(xyz), len(tan)
        dim = 3 * n
        jac_tr = _make_kinematic_jacobian(xyz, extra_cols=2)
        rng = np.random.default_rng(404)
        jac_aug = rng.standard_normal((dim + m, 7))
        spin = rng.standard_normal((m, jac_tr.shape[1] + 3))
        block_cuts = np.array([0, 12, 24, 36, dim], dtype=np.int32)
        jac_probe = jac_tr[:, :5]

        cfg = RpyConfig(eta=0.0012, precision="auto", fmad=False)
        with (
            DenseRpyMobilityCpu(cfg) as cpu,
            DenseRpyMobilityGpu(cfg, cache_dir=tmp_path) as gpu,
        ):
            # 1a. Translational mobility (coupling 2, 1, 0 and copies=1, 3)
            for coupling in (2, 1, 0):
                Mc = cpu.mobility(xyz, radii, group_ids=grp, coupling=coupling, copies=1)
                Mg = gpu.mobility(xyz, radii, group_ids=grp, coupling=coupling, copies=1)
                assert float(np.max(np.abs(Mg - Mc)) / np.max(np.abs(Mc))) < 1.0e-14

            # Cyclic sector copies=3 (shift away from x-axis so copies don't overlap)
            xyz_cyc = xyz.copy()
            xyz_cyc[:, 1] += 1.5
            Mc3 = cpu.mobility(xyz_cyc, radii, group_ids=grp, coupling=2, copies=3)
            Mg3 = gpu.mobility(xyz_cyc, radii, group_ids=grp, coupling=2, copies=3)
            assert float(np.max(np.abs(Mg3 - Mc3)) / np.max(np.abs(Mc3))) < 1.0e-14

            # 1b. Translational resistance across mixed_ir, fp64, auto, copies=3, coupling=1
            res_cpu = cpu.resistance(xyz, radii, jac_tr, group_ids=grp, coupling=2, copies=1)
            for prec in ("mixed_ir", "fp64", "auto"):
                res_gpu = gpu.resistance(
                    xyz, radii, jac_tr, group_ids=grp, coupling=2, copies=1, precision=prec
                )
                assert res_gpu.rel_residual < 1.0e-13
                assert res_gpu.reciprocity_err < 1.0e-13
                rel_R = float(np.linalg.norm(res_gpu.R - res_cpu.R) / np.linalg.norm(res_cpu.R))
                rel_F = float(
                    np.linalg.norm(res_gpu.forces - res_cpu.forces) / np.linalg.norm(res_cpu.forces)
                )
                assert rel_R < 1.0e-13
                assert rel_F < 1.0e-13
                if prec == "fp64":
                    assert res_gpu.ir_iters == 0
                    assert res_gpu.used_fp64_fallback is False

            res_c3 = cpu.resistance(xyz_cyc, radii, jac_tr, group_ids=grp, coupling=1, copies=3)
            res_g3 = gpu.resistance(xyz_cyc, radii, jac_tr, group_ids=grp, coupling=1, copies=3)
            assert res_g3.rel_residual < 1.0e-13
            assert float(np.linalg.norm(res_g3.R - res_c3.R) / np.linalg.norm(res_c3.R)) < 1.0e-13

            # 2. Equal-shell and split-shell axial_blocks, joint_mobility, joint_resistance
            for torque_r, s_a in ((None, 0.08), (0.13, 0.13), (0.05, 0.05)):
                Gc, Dc = cpu.axial_blocks(xyz, radii, tan, torque_radius=torque_r)
                Gg, Dg = gpu.axial_blocks(xyz, radii, tan, torque_radius=torque_r)
                assert float(np.max(np.abs(Gg - Gc)) / np.max(np.abs(Gc))) < 1.0e-14
                assert float(np.max(np.abs(Dg - Dc)) / np.max(np.abs(Dc))) < 1.0e-14

                Mac = cpu.joint_mobility(xyz, radii, tan, angular_scale=s_a, torque_radius=torque_r)
                Mag = gpu.joint_mobility(xyz, radii, tan, angular_scale=s_a, torque_radius=torque_r)
                assert float(np.max(np.abs(Mag - Mac)) / np.max(np.abs(Mac))) < 1.0e-14

                jrc = cpu.joint_resistance(
                    xyz, radii, tan, jac_aug, angular_scale=s_a, torque_radius=torque_r
                )
                for prec in ("mixed_ir", "fp64", "auto"):
                    jrg = gpu.joint_resistance(
                        xyz,
                        radii,
                        tan,
                        jac_aug,
                        angular_scale=s_a,
                        torque_radius=torque_r,
                        precision=prec,
                    )
                    assert jrg.rel_residual < 1.0e-13
                    assert jrg.reciprocity_err < 1.0e-13
                    assert float(np.linalg.norm(jrg.R - jrc.R) / np.linalg.norm(jrc.R)) < 1.0e-13
                    assert (
                        float(np.linalg.norm(jrg.forces - jrc.forces) / np.linalg.norm(jrc.forces))
                        < 1.0e-13
                    )

            # 3. Coupled spin whitened factors (equal-shell and split-shell)
            for torque_r, s_a in ((None, 0.08), (0.12, 0.12)):
                sc = cpu.coupled_spin_factors(
                    xyz, radii, tan, jac_tr, spin, angular_scale=s_a, torque_radius=torque_r
                )
                sg = gpu.coupled_spin_factors(
                    xyz, radii, tan, jac_tr, spin, angular_scale=s_a, torque_radius=torque_r
                )
                for key in ("Y", "Z", "bare", "forces", "torque", "R", "R_bare", "R_extra"):
                    err_k = float(np.linalg.norm(sg[key] - sc[key]) / np.linalg.norm(sc[key]))
                    assert err_k < 1.0e-13, f"coupled_spin_factors mismatch on {key}: {err_k:.3e}"
                assert abs(sg["min_diag_L"] - sc["min_diag_L"]) / sc["min_diag_L"] < 1.0e-13
                assert abs(sg["min_diag_LS"] - sc["min_diag_LS"]) / sc["min_diag_LS"] < 1.0e-13

            # 4. Ordered block resolve + GPU Hager-Higham rcond vs LAPACK dpocon (< 5%)
            bc = cpu.ordered_block_resolve(xyz, radii, grp, block_cuts, jac_probe, jac_tr)
            bg = gpu.ordered_block_resolve(xyz, radii, grp, block_cuts, jac_probe, jac_tr)
            for key in (
                "F_block",
                "F_lead",
                "F_full",
                "F_all",
                "R_block",
                "R_lead",
                "R_full",
                "R_all",
                "form_block_to_lead",
                "form_lead_to_full",
            ):
                err_k = float(np.linalg.norm(bg[key] - bc[key]) / np.linalg.norm(bc[key]))
                assert err_k < 1.0e-13, f"ordered_block_resolve mismatch on {key}: {err_k:.3e}"

            M_ref = cpu.mobility(xyz, radii)
            rcond_lapack = _lapack_dpocon_rcond(M_ref)
            ratio = bg["rcond"] / rcond_lapack
            assert 0.95 <= ratio <= 1.05, (
                f"GPU rcond={bg['rcond']:.6e} vs dpocon={rcond_lapack:.6e}"
            )
            assert abs(bg["norm1_M"] - bc["norm1_M"]) / bc["norm1_M"] < 1.0e-14
            for rkey in ("res_block", "res_lead", "res_full", "res_all"):
                assert bg[rkey] < 1.0e-13

    def test_planted_fault_forced_ir_to_fp64_fallback(self, tmp_path: Path) -> None:
        """Planted fault 1: max_ir_iters=0 forces fail-closed FP64 Dpotrf recovery."""
        xyz, radii, tan, grp = _make_mixed_cluster(5, 8, tail_radius=0.08)
        jac = _make_kinematic_jacobian(xyz, extra_cols=2)
        rng = np.random.default_rng(505)
        jac_aug = rng.standard_normal((3 * len(xyz) + len(tan), 6))

        cfg_fb = RpyConfig(
            eta=0.001,
            precision="mixed_ir",
            ir_tol=1.0e-13,
            fallback_tol=1.0e-11,
            max_ir_iters=0,
            fmad=False,
        )
        with (
            DenseRpyMobilityCpu(cfg_fb) as cpu,
            DenseRpyMobilityGpu(cfg_fb, cache_dir=tmp_path) as gpu,
        ):
            r_cpu = cpu.resistance(xyz, radii, jac, group_ids=grp)
            r_gpu = gpu.resistance(xyz, radii, jac, group_ids=grp)
            assert r_gpu.used_fp64_fallback is True
            assert r_gpu.ir_iters == 0
            assert r_gpu.rel_residual < 1.0e-13
            assert float(np.linalg.norm(r_gpu.R - r_cpu.R) / np.linalg.norm(r_cpu.R)) < 1.0e-13

            jr_cpu = cpu.joint_resistance(xyz, radii, tan, jac_aug, angular_scale=0.08)
            jr_gpu = gpu.joint_resistance(xyz, radii, tan, jac_aug, angular_scale=0.08)
            assert jr_gpu.used_fp64_fallback is True
            assert jr_gpu.ir_iters == 0
            assert jr_gpu.rel_residual < 1.0e-13
            assert float(np.linalg.norm(jr_gpu.R - jr_cpu.R) / np.linalg.norm(jr_cpu.R)) < 1.0e-13

    def test_planted_fault_coincident_sites_and_device_guards(self, tmp_path: Path) -> None:
        """Planted fault 2: coincident sites & direct device-side guards fail closed."""
        xyz, radii, tan, grp = _make_mixed_cluster(3, 4, tail_radius=0.08)
        jac = _make_kinematic_jacobian(xyz, extra_cols=0)
        jac_aug = np.ones((3 * len(xyz) + len(tan), 2), dtype=np.float64)
        spin = np.ones((len(tan), jac.shape[1]), dtype=np.float64)
        cuts = np.array([0, 9, 3 * len(xyz)], dtype=np.int32)

        dup_xyz = xyz.copy()
        dup_xyz[1] = dup_xyz[0]

        cfg = RpyConfig(eta=0.001, fmad=False)
        with DenseRpyMobilityGpu(cfg, cache_dir=tmp_path) as gpu:
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.mobility(dup_xyz, radii)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.resistance(dup_xyz, radii, jac)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.axial_blocks(dup_xyz, radii, tan)
            dup_tail = xyz.copy()
            dup_tail[-1] = dup_tail[-2]
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.axial_blocks(dup_tail, radii, tan)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.joint_mobility(dup_xyz, radii, tan, angular_scale=0.08)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.joint_resistance(dup_xyz, radii, tan, jac_aug, angular_scale=0.08)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.coupled_spin_factors(dup_xyz, radii, tan, jac, spin, angular_scale=0.08)
            with pytest.raises(RpyMobilityError, match="Coincident"):
                gpu.ordered_block_resolve(dup_xyz, radii, grp, cuts, jac, jac)

            # Direct C ABI device-side guard verification (bypassing Python host validators):
            # 1) coincident sites -> rc == 2
            n, m = len(xyz), len(tan)
            M_out = np.empty((3 * n, 3 * n), dtype=np.float64, order="F")
            rc_dup = gpu._dll.cells_rpy_mobility(
                gpu._ensure_open(),
                n,
                float(cfg.eta),
                dup_xyz.ctypes.data_as(ct.POINTER(ct.c_double)),
                radii.ctypes.data_as(ct.POINTER(ct.c_double)),
                grp.ctypes.data_as(ct.POINTER(ct.c_int)),
                2,
                1,
                M_out.ctypes.data_as(ct.POINTER(ct.c_double)),
            )
            assert rc_dup == 2

            # 2) mismatched trailing force radii -> rc == 3
            bad_rad = radii.copy()
            bad_rad[-2] *= 1.15
            G_out = np.empty((3 * n, m), dtype=np.float64, order="F")
            D_out = np.empty((m, m), dtype=np.float64, order="F")
            rc_rad = gpu._dll.cells_rpy_axial_blocks(
                gpu._ensure_open(),
                n,
                m,
                float(cfg.eta),
                0.10,
                xyz.ctypes.data_as(ct.POINTER(ct.c_double)),
                bad_rad.ctypes.data_as(ct.POINTER(ct.c_double)),
                tan.ctypes.data_as(ct.POINTER(ct.c_double)),
                G_out.ctypes.data_as(ct.POINTER(ct.c_double)),
                D_out.ctypes.data_as(ct.POINTER(ct.c_double)),
            )
            assert rc_rad == 3

    def test_persistent_workspace_zero_realloc_and_pinned_d2h_staging(self, tmp_path: Path) -> None:
        """Planted checks 3 & 4: persistent zero-realloc reuse + multi-chunk pinned D2H staging."""
        # Build n=180 sites (dim=540, 540^2 * 8 = 2.33 MiB > 1 MiB staging buffer -> >= 3 chunks)
        n = 180
        rng = np.random.default_rng(606)
        idx = np.arange(n, dtype=np.float64)
        xyz = np.column_stack(
            [
                0.25 * (idx % 12),
                0.25 * ((idx // 12) % 5) + 0.03 * rng.standard_normal(n),
                0.25 * (idx // 60) + 0.03 * rng.standard_normal(n),
            ]
        )
        radii = np.full(n, 0.07, dtype=np.float64)
        radii[:30] = 0.09
        jac = _make_kinematic_jacobian(xyz, extra_cols=2, seed=607)

        cfg = RpyConfig(eta=0.001, pinned_staging_mb=1, fmad=False)
        with (
            DenseRpyMobilityCpu(cfg) as cpu,
            DenseRpyMobilityGpu(cfg, cache_dir=tmp_path) as gpu,
        ):
            M_gpu_1 = gpu.mobility(xyz, radii)
            st1 = gpu.workspace_stats()
            assert st1["pinned_d2h_transfers"] == 1
            assert st1["pinned_d2h_chunks"] >= 3
            assert st1["cap_dim"] >= 3 * n

            # Second mobility call + repeated resistance calls reuse buffers with 0 reallocs
            r1 = gpu.resistance(xyz, radii, jac)
            st2 = gpu.workspace_stats()
            alloc_after_warmup = st2["alloc_events"]

            M_gpu_2 = gpu.mobility(xyz, radii)
            r2 = gpu.resistance(xyz, radii, jac)
            st3 = gpu.workspace_stats()
            assert st3["alloc_events"] == alloc_after_warmup
            assert st3["pinned_d2h_transfers"] == 2
            assert st3["pinned_d2h_chunks"] >= 6

            M_cpu = cpu.mobility(xyz, radii)
            assert float(np.max(np.abs(M_gpu_1 - M_cpu)) / np.max(np.abs(M_cpu))) < 1.0e-14
            assert np.array_equal(M_gpu_1, M_gpu_2)
            assert r1.rel_residual < 1.0e-13 and r2.rel_residual < 1.0e-13

        # Idempotent close + fail-closed after context exit
        assert gpu.closed is True
        gpu.close()
        with pytest.raises(RpyMobilityError, match="closed"):
            gpu.mobility(xyz, radii)

    @pytest.mark.parametrize("eta_extreme", [1.0e20, 1.0e-20])
    def test_planted_fault_overflow_nan_fail_closed_gpu(
        self, tmp_path: Path, eta_extreme: float
    ) -> None:
        """Planted fault: overflow/NaN in ordered_block_resolve/resistance/spin fails closed."""
        xyz, radii, tan, grp = _make_mixed_cluster(3, 4, tail_radius=0.08)
        n = len(xyz)
        dim = 3 * n
        block_cuts = np.array([0, 9, dim], dtype=np.int32)
        signs = np.where((np.arange(dim)[:, None] + np.arange(3)[None, :]) % 2 == 0, 1.0, -1.0)
        J_huge = np.asfortranarray(1.0e305 * signs, dtype=np.float64)
        spin_huge = np.asfortranarray(np.full((len(tan), 3), 1.0e305, dtype=np.float64))

        cfg = RpyConfig(eta=eta_extreme, fmad=False)
        with DenseRpyMobilityGpu(cfg, cache_dir=tmp_path) as gpu:
            with pytest.raises(RpyMobilityError):
                gpu.ordered_block_resolve(xyz, radii, grp, block_cuts, J_huge, J_huge)
            with pytest.raises(RpyMobilityError):
                gpu.resistance(xyz, radii, J_huge, group_ids=grp)
            with pytest.raises(RpyMobilityError):
                gpu.coupled_spin_factors(xyz, radii, tan, J_huge, spin_huge, angular_scale=0.08)

            # Verify sticky NaN propagation in device atomicMaxDouble directly via C ABI
            if eta_extreme > 1.0:
                F0 = np.empty((dim, 3), dtype=np.float64, order="F")
                F1 = np.empty((dim, 3), dtype=np.float64, order="F")
                F2 = np.empty((dim, 3), dtype=np.float64, order="F")
                Fa = np.empty((dim, 3), dtype=np.float64, order="F")
                fm01 = np.empty((3, 3), dtype=np.float64, order="F")
                fm12 = np.empty((3, 3), dtype=np.float64, order="F")
                stats = np.zeros(6, dtype=np.float64)
                rc = gpu._dll.cells_rpy_ordered_block_resolve(
                    gpu._ensure_open(),
                    n,
                    float(eta_extreme),
                    xyz.ctypes.data_as(ct.POINTER(ct.c_double)),
                    radii.ctypes.data_as(ct.POINTER(ct.c_double)),
                    grp.ctypes.data_as(ct.POINTER(ct.c_int)),
                    2,
                    block_cuts.ctypes.data_as(ct.POINTER(ct.c_int)),
                    3,
                    3,
                    J_huge.ctypes.data_as(ct.POINTER(ct.c_double)),
                    J_huge.ctypes.data_as(ct.POINTER(ct.c_double)),
                    F0.ctypes.data_as(ct.POINTER(ct.c_double)),
                    F1.ctypes.data_as(ct.POINTER(ct.c_double)),
                    F2.ctypes.data_as(ct.POINTER(ct.c_double)),
                    Fa.ctypes.data_as(ct.POINTER(ct.c_double)),
                    fm01.ctypes.data_as(ct.POINTER(ct.c_double)),
                    fm12.ctypes.data_as(ct.POINTER(ct.c_double)),
                    stats.ctypes.data_as(ct.POINTER(ct.c_double)),
                )
                assert rc == 0
                assert not math.isfinite(float(stats[3]))  # res_full must be NaN/inf, never 0.0

    def test_planted_fault_single_sphere_singular_resistance_gpu(self, tmp_path: Path) -> None:
        """Live GPU refuses near-singular/redundant J & zero columns; accepts 1e-4 z control."""
        xyz1 = np.zeros((1, 3), dtype=np.float64)
        rad1 = np.array([0.05], dtype=np.float64)
        tan1 = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        grp1 = np.zeros(1, dtype=np.int32)

        cfg = RpyConfig(eta=1.0e-3, fmad=False)
        with DenseRpyMobilityGpu(cfg, cache_dir=tmp_path) as gpu:
            for eps in (0.0, 1.0e-9):
                J_bad = np.array(
                    [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, eps]], dtype=np.float64
                )
                J_aug_bad = np.vstack([J_bad, np.zeros((1, 3), dtype=np.float64)])
                spin_zero = np.zeros((1, 3), dtype=np.float64)
                spin_extra = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

                for prec in ("mixed_ir", "fp64"):
                    with pytest.raises(RpyMobilityError, match="invertibility"):
                        gpu.resistance(xyz1, rad1, J_bad, precision=prec)
                    with pytest.raises(RpyMobilityError, match="invertibility"):
                        gpu.joint_resistance(
                            xyz1, rad1, tan1, J_aug_bad, angular_scale=0.05, precision=prec
                        )
                with pytest.raises(RpyMobilityError, match="invertibility"):
                    gpu.coupled_spin_factors(xyz1, rad1, tan1, J_bad, spin_zero, angular_scale=0.05)
                with pytest.raises(RpyMobilityError, match="invertibility"):
                    gpu.coupled_spin_factors(
                        xyz1, rad1, tan1, J_bad, spin_extra, angular_scale=0.05
                    )

            # Zero-norm column rejected in Python guard AND in direct C ABI (rc == -2)
            J_zcol = np.asfortranarray(
                np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
            )
            with pytest.raises(ValueError, match="zero-norm"):
                gpu.resistance(xyz1, rad1, J_zcol)
            R_buf = np.empty((2, 2), dtype=np.float64, order="F")
            F_buf = np.empty((3, 2), dtype=np.float64, order="F")
            st_buf = np.zeros(3, dtype=np.float64)
            rc_z = gpu._dll.cells_rpy_resistance(
                gpu._ensure_open(),
                1,
                2,
                float(cfg.eta),
                xyz1.ctypes.data_as(ct.POINTER(ct.c_double)),
                rad1.ctypes.data_as(ct.POINTER(ct.c_double)),
                grp1.ctypes.data_as(ct.POINTER(ct.c_int)),
                2,
                1,
                J_zcol.ctypes.data_as(ct.POINTER(ct.c_double)),
                1,
                int(cfg.max_ir_iters),
                float(cfg.ir_tol),
                float(cfg.fallback_tol),
                R_buf.ctypes.data_as(ct.POINTER(ct.c_double)),
                F_buf.ctypes.data_as(ct.POINTER(ct.c_double)),
                st_buf.ctypes.data_as(ct.POINTER(ct.c_double)),
            )
            assert rc_z == -2

            # Well-conditioned 1e-4 z control passes cleanly and is invertible
            J_ok = np.array(
                [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0e-4]], dtype=np.float64
            )
            J_aug_ok = np.vstack([J_ok, np.zeros((1, 3), dtype=np.float64)])
            spin_ok = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
            for prec in ("mixed_ir", "fp64"):
                res = gpu.resistance(xyz1, rad1, J_ok, precision=prec)
                jres = gpu.joint_resistance(
                    xyz1, rad1, tan1, J_aug_ok, angular_scale=0.05, precision=prec
                )
                for R in (res.R, jres.R):
                    inv_err = float(np.max(np.abs(R @ np.linalg.inv(R) - np.eye(R.shape[0]))))
                    assert inv_err < 1.0e-6
            sp = gpu.coupled_spin_factors(xyz1, rad1, tan1, J_ok, spin_ok, angular_scale=0.05)
            for R in (sp["R"], sp["R_bare"]):
                inv_err = float(np.max(np.abs(R @ np.linalg.inv(R) - np.eye(R.shape[0]))))
                assert inv_err < 1.0e-6

    def test_planted_fault_extreme_overlap_per_column_residual_gpu(self, tmp_path: Path) -> None:
        """Live GPU per-column residual never masks bad opposing column behind large easy column."""
        rad2 = np.array([1.0, 1.0], dtype=np.float64)
        tan2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        j_opp = np.array([[1.0], [0.0], [0.0], [-1.0], [0.0], [0.0]], dtype=np.float64)
        j_easy = np.array([[1.0e8], [0.0], [0.0], [1.0e8], [0.0], [0.0]], dtype=np.float64)
        J_comb = np.hstack([j_opp, j_easy])
        J_aug_opp = np.vstack([j_opp, np.zeros((2, 1), dtype=np.float64)])
        J_aug_comb = np.vstack([J_comb, np.zeros((2, 2), dtype=np.float64)])
        spin_opp = np.zeros((2, 1), dtype=np.float64)
        spin_comb = np.zeros((2, 2), dtype=np.float64)
        cuts = np.array([0, 3, 6], dtype=np.int32)

        cfg = RpyConfig(eta=1.0e-3, fmad=False)
        with (
            DenseRpyMobilityCpu(cfg) as cpu,
            DenseRpyMobilityGpu(cfg, cache_dir=tmp_path) as gpu,
        ):
            # 1) Unsolvable extreme overlap (sep = 1e-10): both alone and combined fail closed
            xyz_ext = np.array([[0.0, 0.0, 0.0], [1.0e-10, 0.0, 0.0]], dtype=np.float64)
            for prec in ("mixed_ir", "fp64"):
                with pytest.raises(RpyMobilityError):
                    gpu.resistance(xyz_ext, rad2, j_opp, precision=prec)
                with pytest.raises(RpyMobilityError):
                    gpu.resistance(xyz_ext, rad2, J_comb, precision=prec)
                with pytest.raises(RpyMobilityError):
                    gpu.joint_resistance(
                        xyz_ext, rad2, tan2, J_aug_opp, angular_scale=1.0, precision=prec
                    )
                with pytest.raises(RpyMobilityError):
                    gpu.joint_resistance(
                        xyz_ext, rad2, tan2, J_aug_comb, angular_scale=1.0, precision=prec
                    )
            with pytest.raises(RpyMobilityError):
                gpu.coupled_spin_factors(xyz_ext, rad2, tan2, j_opp, spin_opp, angular_scale=1.0)
            with pytest.raises(RpyMobilityError):
                gpu.coupled_spin_factors(xyz_ext, rad2, tan2, J_comb, spin_comb, angular_scale=1.0)
            with pytest.raises(RpyMobilityError):
                gpu.ordered_block_resolve(xyz_ext, rad2, None, cuts, J_comb, J_comb)

            # 2) FP32-hard / FP64-solvable overlap (sep = 1e-5, 1e-6): mixed_ir MUST NOT mask
            # column 0 behind 1e8*j_easy; triggers FP64 fallback and achieves < 1e-8 on EVERY col.
            for sep in (1.0e-5, 1.0e-6):
                xyz_mod = np.array([[0.0, 0.0, 0.0], [sep, 0.0, 0.0]], dtype=np.float64)
                M_mod = cpu.mobility(xyz_mod, rad2)
                r_cpu_alone = cpu.resistance(xyz_mod, rad2, j_opp)
                for prec in ("mixed_ir", "fp64"):
                    r_g = gpu.resistance(xyz_mod, rad2, J_comb, precision=prec)
                    assert r_g.rel_residual < 1.0e-8
                    if prec == "mixed_ir":
                        assert r_g.used_fp64_fallback is True
                    for col in range(J_comb.shape[1]):
                        col_res = float(
                            np.linalg.norm((M_mod @ r_g.forces - J_comb)[:, col])
                            / np.linalg.norm(J_comb[:, col])
                        )
                        assert col_res < 1.0e-8
                    assert abs(r_g.R[0, 0] - r_cpu_alone.R[0, 0]) / r_cpu_alone.R[0, 0] < 1.0e-10
