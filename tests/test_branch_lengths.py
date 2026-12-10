"""Regression tests for how sibling branch lengths place an ancestor.

An ancestor lies on the geodesic between its two children, nearer the child on
the shorter branch. The original code read that position off the integration
grid with an index that became ``-1`` when the shorter branch was under 1% of
the summed sibling branch lengths, which wrapped around to the *far* child:
on ``((a:e,b:1),(c:1,d:1))`` the ancestor of ``a`` and ``b`` sat near ``a`` for
``e = 0.02`` and on ``b`` for ``e = 0.005``.
"""

import dendropy
import numpy as np
import pandas as pd
import pytest

from dicaros.recon import reconstruct_tree

D = 2
N_LANDMARKS = 6


@pytest.fixture(scope="module")
def tips():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(N_LANDMARKS, D))
    return {s: (base + rng.normal(scale=0.15, size=base.shape)).ravel() for s in "abcd"}


def _mean_df(tips):
    df = pd.DataFrame([[name, 3, *shape] for name, shape in tips.items()])
    df.columns = ["species", "count"] + [f"c{i}" for i in range(N_LANDMARKS * D)]
    return df


def _ancestor(tips, newick, of=("a", "b")):
    """Reconstruct and return the shape of the most recent common ancestor of ``of``."""
    node_df, labelled = reconstruct_tree(newick, _mean_df(tips), d=D)
    tree = dendropy.Tree.get(data=labelled, schema="newick", preserve_underscores=True,
                             rooting="force-rooted")
    label = tree.mrca(taxon_labels=list(of)).label
    shape = node_df.set_index("node_names").loc[label].iloc[1:].to_numpy(float)
    assert np.isfinite(node_df.iloc[:, 2:].to_numpy(float)).all()
    return shape


def _dist(x, y):
    return float(np.linalg.norm(x - y))


@pytest.mark.parametrize("e", [0.3, 0.02])
def test_ancestor_is_nearer_the_child_on_the_shorter_branch(tips, e):
    anc = _ancestor(tips, f"((a:{e},b:1.0):1.0,(c:1.0,d:1.0):1.0);")
    assert _dist(anc, tips["a"]) < _dist(anc, tips["b"])


@pytest.mark.parametrize("e", [0.005, 1e-6])
def test_very_short_branch_gives_the_near_child_not_the_far_one(tips, e):
    """Shorter branch under 1% of the sibling sum: the ancestor is the near
    child. It used to be the far child."""
    anc = _ancestor(tips, f"((a:{e},b:1.0):1.0,(c:1.0,d:1.0):1.0);")
    np.testing.assert_allclose(anc, tips["a"], atol=1e-6)
    assert _dist(anc, tips["b"]) > 0.5 * _dist(tips["a"], tips["b"])


def test_ancestor_approaches_the_near_child_as_its_branch_shrinks(tips):
    lengths = [0.5, 0.1, 0.02, 0.005]
    dists = [_dist(_ancestor(tips, f"((a:{e},b:1.0):1.0,(c:1.0,d:1.0):1.0);"), tips["a"])
             for e in lengths]
    assert all(later <= earlier for earlier, later in zip(dists, dists[1:])), dists


@pytest.mark.parametrize("newick", [
    "((a:0.0,b:1.0):1.0,(c:1.0,d:1.0):1.0);",    # zero
    "((a:-0.1,b:1.0):1.0,(c:1.0,d:1.0):1.0);",   # negative
    "((a,b:1.0):1.0,(c:1.0,d:1.0):1.0);",        # missing
])
def test_reconstruction_rejects_branches_that_are_not_strictly_positive(tips, newick):
    with pytest.raises(ValueError, match="strictly positive"):
        reconstruct_tree(newick, _mean_df(tips), d=D)


def test_sibling_order_does_not_matter_for_unequal_branches(tips):
    left = _ancestor(tips, "((a:0.005,b:1.0):1.0,(c:1.0,d:1.0):1.0);")
    right = _ancestor(tips, "((b:1.0,a:0.005):1.0,(c:1.0,d:1.0):1.0);")
    np.testing.assert_allclose(left, right, atol=1e-6)
