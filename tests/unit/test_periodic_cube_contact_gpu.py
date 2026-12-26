"""Unit and guarded live-GPU tests for the periodic cube-contact continuum operator.

Cold CPU runtime: ~2.2 s (Tier 1, < 4 s budget).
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
import tempfile
from pathlib import Path

import numpy as np
import pytest

from cells.execution.cuda_fused.periodic_contact import (
    PeriodicContactError,
    PeriodicCubeContactCpu,
    PeriodicCubeContactGpu,
    PeriodicCubeContactMode,
    PeriodicCubeContactSpec,
    antiderivative_1d,
    audit_periodic_contact_conservation,
    build_gauss_legendre_nodes,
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

    def test_greens_kernel_symmetry_and_periodic_wrap_invariance(self) -> None:
        spec = _base_spec(box_lengths_um=(12.0, 10.0, 8.0), cube_side_um=2.5)
        nodes = build_gauss_legendre_nodes(
            spec.diffusivity_um2_s, spec.dt_s, spec.gl_inner_nodes, spec.gl_outer_nodes
        )
        rng = np.random.default_rng(20261226)
        pts = rng.uniform(0.0, [12.0, 10.0, 8.0], size=(6, 3))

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
        cpp_src += "    return 0;\n}\n"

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
        assert max_err < 1e-15, f"Host C++17 vs Python kernel mismatch: {max_err:.3e}"


# ===========================================================================
# 3. CPU Reference Solver, Conservation, Mode Separation & Checkpointing
# ===========================================================================


class TestPeriodicCubeContactCpu:
    @pytest.mark.parametrize("mode", ["shared", "focal_self", "focal_matched"])
    def test_conservation_and_periodic_invariance_all_modes(self, mode: str) -> None:
        spec = _base_spec(mode=mode, n_bodies=5, k_max=3)
        rng = np.random.default_rng(101 + int(spec.mode_enum))
        box = np.array(spec.box_lengths_um, dtype=np.float64)
        n_steps = 12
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
        spec_b = _base_spec(mode=mode, n_bodies=3, n_chambers=2, k_max=2)
        spec_1 = _base_spec(mode=mode, n_bodies=3, n_chambers=1, k_max=2)
        box = np.array(spec_b.box_lengths_um, dtype=np.float64)
        pos = rng.uniform(0.0, box, size=(8, 2, 3, 3))
        q = rng.uniform(0.1, 1.0, size=(8, 2, 3))

        with (
            PeriodicCubeContactCpu(spec_b) as sb,
            PeriodicCubeContactCpu(spec_1) as s0,
            PeriodicCubeContactCpu(spec_1) as s1,
        ):
            for t in range(8):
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
    def test_spectrum_export_import_zero_ulp_continuation(self, mode: str) -> None:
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
            assert np.array_equal(s_resume.export_spectrum(), ckpt)
            for t in range(5, 10):
                c_full = s_full.step(pos[t], q[t])
                c_res = s_resume.step(pos[t], q[t])
                assert np.array_equal(c_full, c_res)
            assert np.array_equal(s_full.export_spectrum(), s_resume.export_spectrum())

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

        # Planted 1e-6 uM mass-balance fault caught by auditor
        spec2 = _base_spec(mode="shared", n_bodies=2, k_max=2)
        with PeriodicCubeContactCpu(spec2) as s2:
            q_hist = np.array([[0.5, 0.5], [0.4, 0.6]], dtype=np.float64)
            offers = [s2.step(pos, q_hist[t]) for t in range(2)]
            bad_spec = s2.export_spectrum()
            bad_spec[0, 0, 0, 0] += 1e-6 * math.sqrt(spec2.box_volume_um3)
            rep = audit_periodic_contact_conservation(
                spec2,
                spectrum=bad_spec,
                mean_deficit_uM=s2.mean_deficit_uM(),
                withdrawals_history=q_hist,
                offered_history=np.asarray(offers),
            )
            assert not rep.ok
            assert any("mass conservation" in e for e in rep.errors)


# ===========================================================================
# 4. Guarded Live-GPU Integration Tests (Skipped cleanly without CUDA GPU)
# ===========================================================================


_GPU_AVAILABLE = has_cuda_toolchain() and has_cuda_gpu()
_SKIP_GPU = pytest.mark.skipif(
    not _GPU_AVAILABLE,
    reason="Requires CUDA toolkit (nvcc) and visible NVIDIA GPU",
)


@_SKIP_GPU
class TestPeriodicCubeContactGpuLive:
    @pytest.fixture(scope="class")
    def gpu_cache_dir(self, tmp_path_factory: pytest.TempPathFactory) -> Path:
        return tmp_path_factory.mktemp("pcc_gpu_cache")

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
                assert np.array_equal(c_ref, c_res)
            assert np.array_equal(g3.export_spectrum(), g3_ckpt.export_spectrum())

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
