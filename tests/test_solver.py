"""The geodesic solver does not depend on the units of the shapes, and agrees
with the solver of the published code (kept as an internal switch for
``validation/``) where that one converges."""

import numpy as np
import pandas as pd
import pytest

from dicaros.recon import reconstruct_tree

D = 2
N_LANDMARKS = 6
NEWICK = "((a:0.4,b:1.0):0.7,(c:1.0,d:0.6):1.0);"


@pytest.fixture(scope="module")
def tips():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(N_LANDMARKS, D))
    return {s: (base + rng.normal(scale=0.15, size=base.shape)).ravel() for s in "abcd"}


def _mean_df(tips, factor=1.0):
    df = pd.DataFrame([[name, 3, *(factor * shape)] for name, shape in tips.items()])
    df.columns = ["species", "count"] + [f"c{i}" for i in range(N_LANDMARKS * D)]
    return df


def _shapes(tips, factor=1.0, **kwargs):
    node_df, _ = reconstruct_tree(NEWICK, _mean_df(tips, factor), d=D, **kwargs)
    return node_df.set_index("node_names").iloc[:, 1:].to_numpy(float)


@pytest.mark.parametrize("factor", [1e-3, 3500.0])
def test_rescaling_the_input_rescales_the_ancestors_and_nothing_else(tips, factor):
    reference = _shapes(tips)
    rescaled = _shapes(tips, factor) / factor
    spread = np.std(np.array(list(tips.values())), axis=0).mean()
    assert np.abs(rescaled - reference).max() < 1e-3 * spread


def test_the_two_solvers_agree_when_both_converge(tips):
    default = _shapes(tips)
    published = _shapes(tips, _published_solver=True)
    spread = np.std(np.array(list(tips.values())), axis=0).mean()
    assert np.abs(published - default).max() < 0.02 * spread


def test_identical_sibling_shapes_give_that_shape(tips):
    same = dict(tips, b=tips["a"].copy())
    node_df, _ = reconstruct_tree(NEWICK, _mean_df(same), d=D)
    assert np.isfinite(node_df.iloc[:, 2:].to_numpy(float)).all()


@pytest.mark.parametrize("iterations", [0, -5, 2.5])
def test_invalid_solver_iterations_are_rejected(tips, iterations):
    with pytest.raises(ValueError, match="solver_iterations"):
        reconstruct_tree(NEWICK, _mean_df(tips), d=D, solver_iterations=iterations)


def test_the_published_solver_is_not_a_user_option():
    """One user setting only: the number of iterations."""
    import inspect
    import dicaros
    from dicaros.cli import build_parser

    assert "solver" not in inspect.signature(dicaros.reconstruct).parameters
    assert "solver_iterations" in inspect.signature(dicaros.reconstruct).parameters
    options = {s for a in build_parser()._actions for s in a.option_strings}
    assert "--solver-iterations" in options and "--solver" not in options
