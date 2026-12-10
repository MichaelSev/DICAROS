"""Input requirements for the tree: rooted, fully bifurcating, strictly
positive branch lengths."""

import os

import pytest

import dicaros
from dicaros.trees import TreeInputError, load_tree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write(tmp_path, newick, name="tree.nwk"):
    path = tmp_path / name
    path.write_text(newick + "\n")
    return str(path)


def _lengths(tree):
    return [nd.edge.length for nd in tree.preorder_node_iter() if nd is not tree.seed_node]


def _is_bifurcating(tree):
    return all(len(nd.child_nodes()) == 2 for nd in tree.preorder_internal_node_iter())


def test_valid_rooted_tree_is_accepted(tmp_path):
    tree, kept = load_tree(_write(tmp_path, "((a:1.0,b:2.0):0.5,(c:1.0,d:1.0):0.5);"))
    assert sorted(kept) == ["a", "b", "c", "d"]
    assert _is_bifurcating(tree)


def test_length_on_the_root_is_ignored(tmp_path):
    for root_length in ("0.0", "-1.0", "3.5"):
        tree, _ = load_tree(_write(tmp_path, f"((a:1.0,b:2.0):0.5,c:1.0):{root_length};"))
        assert len(tree.leaf_nodes()) == 3


@pytest.mark.parametrize("newick, kind, where", [
    ("((a,b),(c,d));", "missing", "tip 'a'"),
    ("((a:1.0,b:1.0),(c:1.0,d:1.0):1.0);", "1 missing", "the ancestor of 'a' and 'b'"),
    ("((a:0.0,b:1.0):1.0,(c:1.0,d:1.0):1.0);", "1 zero", "tip 'a'"),
    ("((a:1.0,b:1.0):0,(c:1.0,d:1.0):1.0);", "1 zero", "the ancestor of 'a' and 'b'"),
    ("((a:1.0,b:-0.25):1.0,(c:1.0,d:1.0):1.0);", "1 negative", "tip 'b'"),
    ("((a:1.0,b:1.0):-2,(c:1.0,d:1.0):1.0);", "1 negative", "the ancestor of 'a' and 'b'"),
])
def test_branch_lengths_must_be_strictly_positive(tmp_path, newick, kind, where):
    with pytest.raises(TreeInputError) as err:
        load_tree(_write(tmp_path, newick))
    message = str(err.value)
    assert "strictly positive" in message
    assert kind in message
    assert where in message


def test_invalid_branch_is_rejected_even_if_pruning_would_remove_or_absorb_it(tmp_path):
    # Pruning to {a, c, d} merges b's parent branch into a's: -0.5 + 1.0 = 0.5
    # would look valid afterwards. The tree is checked as given.
    path = _write(tmp_path, "(((a:1.0,b:1.0):-0.5,c:1.0):1.0,d:2.0);")
    with pytest.raises(TreeInputError, match="1 negative"):
        load_tree(path, taxa={"a", "c", "d"})
    path = _write(tmp_path, "(((a:1.0,b:0.0):0.5,c:1.0):1.0,d:2.0);")
    with pytest.raises(TreeInputError, match="1 zero"):
        load_tree(path, taxa={"a", "c", "d"})


def test_three_branches_at_the_base_is_treated_as_unrooted(tmp_path):
    with pytest.raises(TreeInputError, match="3 branches at its base"):
        load_tree(_write(tmp_path, "((a:1.0,b:1.0):1.0,c:1.0,d:1.0);"))


def test_tree_declared_unrooted_is_rejected(tmp_path):
    with pytest.raises(TreeInputError, match="declared unrooted"):
        load_tree(_write(tmp_path, "[&U] ((a:1.0,b:1.0):1.0,(c:1.0,d:1.0):1.0);"))


def test_polytomy_is_rejected_not_resolved(tmp_path):
    with pytest.raises(TreeInputError) as err:
        load_tree(_write(tmp_path, "((a:1.0,b:2.0,c:3.0):1.0,d:4.0);"))
    message = str(err.value)
    assert "not fully bifurcating" in message
    assert "the ancestor of 'a' and 'c' (3 tips): 3 descendant branches" in message


def test_polytomy_at_the_root_of_a_tree_declared_rooted_is_rejected(tmp_path):
    with pytest.raises(TreeInputError, match="the root: 3 descendant branches"):
        load_tree(_write(tmp_path, "[&R] ((a:1.0,b:1.0):1.0,c:1.0,d:1.0);"))


def test_polytomy_is_rejected_even_if_pruning_would_remove_it(tmp_path):
    path = _write(tmp_path, "((a:1.0,b:2.0,c:3.0):1.0,d:4.0);")
    with pytest.raises(TreeInputError, match="not fully bifurcating"):
        load_tree(path, taxa={"a", "b", "d"})


def test_pruning_keeps_the_tree_bifurcating_with_positive_lengths(tmp_path):
    path = _write(tmp_path, "(((a:1.0,b:1.0):0.5,c:1.0):1.0,(d:2.0,e:2.0):0.5);")
    tree, kept = load_tree(path, taxa={"a", "c", "d"})
    assert sorted(kept) == ["a", "c", "d"]
    assert _is_bifurcating(tree)
    assert sorted(_lengths(tree)) == [1.0, 1.0, 1.5, 2.5]


@pytest.mark.parametrize("relpath", [
    "data/leaf_2d/tree_581_pruned.nwk",
    "data/guenon_3d/guenon_tree.nex",
])
def test_bundled_trees_meet_the_requirements(relpath):
    path = os.path.join(REPO, relpath)
    if not os.path.exists(path):
        pytest.skip(f"{relpath} not present")
    tree, _ = load_tree(path)
    assert _is_bifurcating(tree)


def test_reconstruct_fails_before_reading_the_landmarks(tmp_path):
    """An invalid tree is reported at once, not after the species means."""
    tree = _write(tmp_path, "((a:1.0,b:0.0):1.0,(c:1.0,d:1.0):1.0);")
    with pytest.raises(dicaros.TreeInputError, match="1 zero"):
        dicaros.reconstruct(landmarks_csv=str(tmp_path / "does_not_exist.csv"),
                            tree_path=tree, d=2, species_col="species", verbose=False)


def test_cli_reports_an_invalid_tree_without_a_traceback(tmp_path, capsys):
    from dicaros.cli import main

    tree = _write(tmp_path, "((a:1.0,b:1.0):1.0,c:1.0,d:1.0);")
    code = main(["--landmarks", str(tmp_path / "x.csv"), "--tree", tree, "--dim", "2",
                 "--species-col", "species", "--output-dir", str(tmp_path / "out"), "--quiet"])
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("dicaros: error:") and "3 branches at its base" in err
