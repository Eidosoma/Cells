"""D147 for composite definitions (D156): the field solver a cells.model.resolved_pump_composite@1 declares.

validation/tissue/field_solver_choice.py decides a composite by its inner model
(cells.model.resolved_pump_composite@1 admits cells.model.resolved_pump_tissue@3 alone, which accepts field solver
versions 2 and 3). On the three free-offset composites of tests/field_solver_fixtures.py
(minimal, release and replacement, the last carrying cells.operator.scheduled_cell_replacement@1 and two
events), without stepping (the runs are test_field_solver_composite_runs.py):
1. a free-offset composite declares version 3 by default and is admitted: it binds the floor
   layout;
2. a held-bath composite is unchanged, and so is every composite world of the crossrev
   injection, volume, division and species sets and D150's fixtures (none has a free offset);
   a composite of any other inner model would stay outside the trigger;
3. "2" reproduces the legacy solver explicitly: the definition as built, and its own layout;
4. a checkpoint (here the start's) does not resume across a change of the declared solver,
   either way, directly or through a saved snapshot: validate_checkpoint refuses the other layout
   and branch_checkpoint the execution change, while the same branch without it is admitted.
"""

import jax
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.state import initialise
from cells.numerics.surface_field import FACTORED_SOLVER_ID, FLOOR_SOLVER_ID, SPARSE_SOLVER_ID
from tests.field_solver_fixtures import (
    minimal,
    refused_across_the_change,
    release,
    replacement,
    with_solver,
)
from validation.tissue import field_solver_choice as choice
from validation.tissue import secreted_species_fixtures as fx

FREE = dict(minimal=minimal, release=release, replacement=replacement)


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("name", sorted(FREE))
def test_a_free_offset_composite_declares_version_3_and_is_admitted(name):
    built = FREE[name]()
    assert built["model"]["id"] == cs.MODEL_ID and choice.in_family(built)
    laws = [op.get("law") or op.get("id") for op in built["model"]["operators"]]
    assert laws == (
        ["cells.operator.scheduled_cell_replacement@1"] if name == "replacement" else []
    )
    assert choice.free_field_offsets(built) == 1
    assert built["execution"]["field_solver"] == FACTORED_SOLVER_ID
    auto = choice.declare(built)
    assert auto["execution"]["field_solver"] == FLOOR_SOLVER_ID
    assert choice.declare(built, "3") == auto
    assert with_solver(auto, FACTORED_SOLVER_ID) == built  # Nothing else differs.
    assert type(initialise(parse_spec(auto)).layout).__name__.endswith("FloorLayout")
    with pytest.raises(ValueError, match="no floor variant"):  # FR-17 stage 1: refused by name.
        choice.declare(with_solver(built, SPARSE_SOLVER_ID))


def held_bath_composites():
    from validation.division import division_crossrev
    from validation.tissue import composite_crossrev as crossrev
    from validation.tissue import secreted_species_crossrev as species

    out = dict(
        secreting_cell=fx.secreting_cell(),
        face_free=fx.face_free(),
        heredity_chain=fx.heredity_chain(secreted=True),
    )
    builders = dict(
        injection=crossrev.injection_worlds,
        volume=crossrev.volume_worlds,
        division=division_crossrev.division_worlds,
        species=species.species_worlds,
    )
    for set_name, build in builders.items():
        for name, value in build().items():
            raw = value if isinstance(value, dict) else next(v for v in value if "model" in v)
            out[f"{set_name}/{name}"] = raw
    return out


HELD = held_bath_composites()


@pytest.mark.parametrize("name", sorted(HELD))
def test_a_held_bath_composite_is_unchanged(name):
    raw = HELD[name]
    assert raw["model"]["id"] == cs.MODEL_ID and choice.in_family(raw)
    assert choice.free_field_offsets(raw) == 0
    assert choice.declare(raw) == raw


def test_a_composite_of_another_inner_model_is_outside_the_trigger():
    other = dict(model=dict(id=cs.MODEL_ID, inner_model="another_model@1"), execution={})
    assert not choice.in_family(other)
    assert choice.solver_for(other) is None  # It keeps what it declares (here nothing).

    # D588 zero-buffer scatter barrier regression: NumPy vs compiled CPU JAX parity
    # on sub-molecule endpoints (`two_exact`, `four_exact`, `four_mixed`) across all
    # four overlapping/buffered total & increment unstage kernels (no XLA stock-first
    # scatter-add fusion). All cases share one (P=4, V=5) shape (1 XLA compile per
    # kernel), padding `two_exact` with two zero-transfer ports on disjoint voxels.
    import warnings

    import jax.numpy as jnp
    import numpy as np

    from cells.numerics import continuum_grid as cg

    v_vox = 1.0
    t_K = 310.0
    bp_d588 = cg.BufferedClosureParams(
        is_general=False,
        is_b4=np.asarray(True),
        lig_idx=np.array([0], dtype=np.int64),
        bind_idx=np.array([1], dtype=np.int64),
        unheld_idx=np.zeros((0,), dtype=np.int64),
        k_mM=np.array([1e-4], dtype=np.float64),
        k_on=np.array([1e8], dtype=np.float64),
        mu_base_prime=np.zeros((1,), dtype=np.float64),
        counts=np.zeros((1, 2, 1), dtype=np.float64),
        present=np.ones((1, 2), dtype=bool),
        log_beta=np.zeros((1, 2), dtype=np.float64),
        comp_l=np.ones((1, 1), dtype=np.float64),
        comp_b=np.ones((1, 1), dtype=np.float64),
        margin_vertices=np.zeros((0, 1), dtype=np.float64),
        step_matrix=np.zeros((0, 0), dtype=np.float64),
        step_from=np.zeros((0,), dtype=np.int64),
        step_ligand=np.zeros((0,), dtype=np.int64),
        step_kon=np.zeros((0,), dtype=np.float64),
        conservation=np.zeros((2, 0), dtype=np.float64),
    )
    jbp_d588 = bp_d588._replace(
        **{k: jnp.asarray(getattr(bp_d588, k)) for k in bp_d588._fields if k != "is_general"}
    )
    tick_d588 = 2.0**-56
    w_d4 = np.ones((4, 1), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for is_inc, is_buf, kern_d588 in (
            (False, False, cg.unstage_ports_overlapping),
            (False, True, cg.unstage_ports_buffered),
            (True, False, cg.unstage_ports_overlapping_increment),
            (True, True, cg.unstage_ports_buffered_increment),
        ):
            def _eval_d588(*a, xp, _k=kern_d588, _b=is_buf):
                extra = ((bp_d588 if xp is np else jbp_d588),) if _b else ()
                return _k(*a, v_vox, t_K, *extra, xp=xp)

            jit_d588 = jax.jit(lambda *a, _fn=_eval_d588: _fn(*a, xp=jnp))
            s_d588 = 2 if is_buf else 1
            stk_d = np.ones((s_d588, 1, 1, 5), dtype=np.float64)
            base_d = (np.zeros(s_d588, dtype=np.float64),) if is_inc else ()
            for ticks_d588 in ((4, 4), (2, 2, 2, 2), (1, 1, 2, 4)):
                n_act = len(ticks_d588)
                for ord_d588 in (list(range(n_act)), list(reversed(range(n_act)))):
                    ends_act = np.array(ticks_d588, dtype=np.float64)[ord_d588] * tick_d588
                    if n_act == 2:
                        idx_d = np.array([[1], [1], [2], [3]], dtype=np.int64)
                        sig_d = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
                        st_row = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
                        fin_row = np.array([ends_act[0], ends_act[1], 1.0, 1.0], dtype=np.float64)
                    else:
                        idx_d = np.ones((4, 1), dtype=np.int64)
                        sig_d = np.full(4, 0.25, dtype=np.float64)
                        st_row = np.full(4, 0.25, dtype=np.float64)
                        fin_row = ends_act
                    st_d = np.vstack((st_row, st_row)) if is_buf else st_row[None, :]
                    fin_d = np.vstack((fin_row, st_row)) if is_buf else fin_row[None, :]
                    chg_d = st_d - fin_d
                    call_args = (
                        stk_d,
                        *base_d,
                        idx_d,
                        w_d4,
                        sig_d,
                        st_d,
                        chg_d if is_inc else fin_d,
                    )
                    expect_ok_d = (not is_inc) or bool(np.all(st_d - chg_d > 0.0))
                    np_res = [np.asarray(x) for x in _eval_d588(*call_args, xp=np)]
                    jx_res = [np.asarray(x) for x in jit_d588(*call_args)]
                    assert bool(np_res[5]) is expect_ok_d
                    assert bool(jx_res[5]) is expect_ok_d
                    assert np.array_equal(np_res[0], jx_res[0])
                    assert np.array_equal(np_res[4], jx_res[4])
                    if expect_ok_d:
                        assert float(np_res[0].ravel()[1]) == 2.0**-53
                        assert float(jx_res[0].ravel()[1]) == 2.0**-53
                        assert np.all(np.isfinite(jx_res[1])) and np.all(jx_res[1] >= 0.0)
                    else:
                        assert np.array_equal(jx_res[0], stk_d)
                        assert not jx_res[4].any()


@pytest.mark.parametrize("name", sorted(FREE))
def test_the_legacy_solver_is_reproduced_explicitly(name):
    built = FREE[name]()
    legacy = choice.declare(built, "2")
    assert legacy == built and choice.solver_for(built, "2") == FACTORED_SOLVER_ID
    assert not type(initialise(parse_spec(legacy)).layout).__name__.endswith("FloorLayout")


@pytest.mark.parametrize("version", [FACTORED_SOLVER_ID, FLOOR_SOLVER_ID, SPARSE_SOLVER_ID])
def test_a_checkpoint_does_not_resume_across_a_solver_change(version, tmp_path):
    raw = with_solver(minimal(), version)
    refused_across_the_change(raw, initialise(parse_spec(raw)), tmp_path / "start")
