"""Species names: the table and the tree may write a name with spaces or with
underscores ("Papilio glaucus" / "Papilio_glaucus"); they are the same species."""

import warnings

import numpy as np
import pandas as pd
import pytest

import dicaros
from dicaros.io import load_landmarks, standard_species_name
from dicaros.trees import TreeInputError, load_tree

TREE_UNDERSCORES = "((Aa_one:1.0,Aa_two:1.0):1.0,(Bb_one:1.0,Bb_two:1.0):1.0);"
TREE_QUOTED_SPACES = "(('Aa one':1.0,'Aa two':1.0):1.0,('Bb one':1.0,'Bb two':1.0):1.0);"
NAMES = ["Aa_one", "Aa_two", "Bb_one", "Bb_two"]


def _write_tree(tmp_path, newick):
    path = tmp_path / "tree.nwk"
    path.write_text(newick + "\n")
    return str(path)


def _write_table(tmp_path, names, per_species=2, n_landmarks=6):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(n_landmarks, 2))
    rows = []
    for name in names:
        centre = base + rng.normal(scale=0.3, size=base.shape)
        for _ in range(per_species):
            rows.append([name, *(centre + rng.normal(scale=0.05, size=base.shape)).ravel()])
    cols = ["species"] + [f"{ax}{i + 1}" for i in range(n_landmarks) for ax in "xy"]
    path = tmp_path / "landmarks.csv"
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return str(path)


@pytest.mark.parametrize("written, standard", [
    ("Papilio glaucus", "Papilio_glaucus"),
    ("Papilio_glaucus", "Papilio_glaucus"),
    ("  Papilio   glaucus ", "Papilio_glaucus"),
    ("Papilio glaucus canadensis", "Papilio_glaucus_canadensis"),
])
def test_standard_form_writes_spaces_as_underscores(written, standard):
    assert standard_species_name(written) == standard


@pytest.mark.parametrize("newick", [TREE_UNDERSCORES, TREE_QUOTED_SPACES])
@pytest.mark.parametrize("taxa", [NAMES, [n.replace("_", " ") for n in NAMES]])
def test_tree_and_table_names_match_whichever_way_they_are_written(tmp_path, newick, taxa):
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # nothing dropped, nothing pruned
        _, kept = load_tree(_write_tree(tmp_path, newick), taxa=taxa)
    assert sorted(kept) == NAMES


def test_two_tips_with_the_same_name_are_rejected(tmp_path):
    newick = "(('Aa one':1.0,Aa_one:1.0):1.0,(Bb_one:1.0,Bb_two:1.0):1.0);"
    with pytest.raises(TreeInputError, match="Tip names must be unique"):
        load_tree(_write_tree(tmp_path, newick))


def test_one_species_written_two_ways_in_the_table_is_one_species(tmp_path):
    names = ["Aa one", "Aa_one", "Bb one"]
    with pytest.warns(UserWarning, match="written in more than one way"):
        _, species = load_landmarks(_write_table(tmp_path, names), species_col="species", d=2)
    assert sorted(species.unique()) == ["Aa_one", "Bb_one"]
    assert (species == "Aa_one").sum() == 4


def test_reconstruction_with_spaces_in_the_table_and_underscores_in_the_tree(tmp_path):
    csv = _write_table(tmp_path, [n.replace("_", " ") for n in NAMES])
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # no species dropped or pruned
        result = dicaros.reconstruct(
            landmarks_csv=csv, tree_path=_write_tree(tmp_path, TREE_UNDERSCORES),
            d=2, species_col="species", verbose=False,
        )
    assert sorted(result.kept_taxa) == NAMES
    assert set(NAMES) <= set(result.node_shapes["node_names"])
    assert len(result.node_shapes) == 7
    for name in NAMES:
        assert name in result.labelled_newick
