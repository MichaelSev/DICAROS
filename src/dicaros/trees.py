"""Phylogenetic tree loading, normalisation and pruning.

Accepts Newick (``.nwk``, ``.tre``, ``.txt``) and NEXUS (``.nex``, ``.nexus``)
trees. NEXUS ``translate`` tables (integer leaf codes -> taxon names, as in the
10kTrees guenon tree) are resolved so the returned leaf labels are the taxon
names that match the landmark species column.

``dendropy`` does the parsing and pruning; the result is handed to
``hyperiax.from_newick`` as a one-line Newick string.

Input requirements
------------------
The tree is taken as a fixed, known phylogeny. It must be **rooted**, **fully
bifurcating**, and **every branch must have a finite, strictly positive
length**. :func:`load_tree` checks all three on the tree as given (before
pruning) and raises :class:`TreeInputError` otherwise; nothing is repaired or
resolved silently, because rooting a tree, resolving a polytomy and choosing a
branch length are phylogenetic decisions that change the reconstructed
ancestors and belong to the user.

* *Rooting.* Each ancestor is reconstructed from its descendants only, so the
  position of the root changes the result and is taken as given. Tree files do
  not reliably record rootedness; the one visible sign of an unrooted tree --
  three or more branches at the base -- is rejected, as is a tree declared
  unrooted (``[&U]``).
* *Bifurcating.* Every ancestor must have exactly two descendant branches.
  Polytomies (an ancestor with three or more) are rejected.
* *Branch lengths.* Missing, zero and negative lengths are all rejected. A
  length on the root itself is ignored. Lengths are not normalised: only the
  ratio of sibling branch lengths enters the reconstruction, so the units (and
  any overall rescaling of the tree) do not matter, and the tree need not be
  ultrametric.

Pruning the tree to the species present in the data keeps all three properties.

Tip names are put into the same standard form as the species names of the
landmark table (:func:`dicaros.io.standard_species_name`: spaces written as
underscores), so a tree that writes ``Genus_species`` matches a table that
writes ``Genus species``.
"""

from __future__ import annotations

import math
import os
import warnings

import dendropy

from .io import standard_species_name

__all__ = ["load_tree", "newick_for_hyperiax", "validate_tree", "TreeInputError"]

_MAX_LISTED = 5


class TreeInputError(ValueError):
    """The input tree does not meet the requirements (rooted, fully
    bifurcating, strictly positive branch lengths)."""


def _describe(node):
    """Human-readable name for the branch leading to ``node``."""
    if node.is_leaf():
        return f"tip '{node.taxon.label if node.taxon else node.label}'"
    tips = [lf.taxon.label if lf.taxon else str(lf.label) for lf in node.leaf_iter()]
    return f"the ancestor of '{tips[0]}' and '{tips[-1]}' ({len(tips)} tips)"


def validate_tree(tree, source="input tree"):
    """Check that ``tree`` is rooted, fully bifurcating, and has strictly
    positive branch lengths.

    Parameters
    ----------
    tree : dendropy.Tree
        The tree as read from file, before any pruning.
    source : str
        Name used for the tree in error messages (typically the file path).

    Raises
    ------
    TreeInputError
        If the tree is declared unrooted or has three or more branches at its
        base, has any other polytomy, or has any branch whose length is
        missing, non-finite, zero or negative.
    """
    root = tree.seed_node
    n_base = len(root.child_nodes())
    declared_rooted = tree.is_rooted is True and not tree.is_rootedness_undefined
    declared_unrooted = tree.is_rooted is False and not tree.is_rootedness_undefined
    how_to_root = (
        "dicaros reconstructs each ancestor from its descendants, so it needs "
        "a rooted tree and the root position affects the result. Root the tree "
        "(e.g. on an outgroup or at the midpoint) and try again."
    )
    if declared_unrooted:
        raise TreeInputError(f"{source} is declared unrooted ([&U]). {how_to_root}")
    if n_base > 2 and not declared_rooted:
        raise TreeInputError(
            f"{source} has {n_base} branches at its base, which is how an unrooted "
            f"tree is written. {how_to_root}"
        )

    polytomies = [nd for nd in tree.preorder_internal_node_iter()
                  if len(nd.child_nodes()) != 2]
    if polytomies:
        listed = [f"{'the root' if nd is root else _describe(nd)}: "
                  f"{len(nd.child_nodes())} descendant branches"
                  for nd in polytomies[:_MAX_LISTED]]
        more = (f"; and {len(polytomies) - _MAX_LISTED} more"
                if len(polytomies) > _MAX_LISTED else "")
        raise TreeInputError(
            f"{source} is not fully bifurcating: {len(polytomies)} ancestor(s) do not "
            f"have exactly two descendant branches ({'; '.join(listed)}{more}). "
            "dicaros requires a fully bifurcating tree and does not resolve "
            "polytomies itself, because how a polytomy is resolved changes the "
            "reconstructed ancestors. Resolve them first (e.g. ape::multi2di in R) "
            "and give the new branches a positive length."
        )

    bad = {"missing": [], "non-finite": [], "zero": [], "negative": []}
    for node in tree.preorder_node_iter():
        if node is root:
            continue  # a length on the root itself is never used
        length = node.edge.length
        if length is None:
            bad["missing"].append((node, "no length"))
        elif not math.isfinite(length):
            bad["non-finite"].append((node, f"length {length}"))
        elif length == 0:
            bad["zero"].append((node, "length 0"))
        elif length < 0:
            bad["negative"].append((node, f"length {length:g}"))
    n_bad = sum(len(v) for v in bad.values())
    if n_bad:
        counts = ", ".join(f"{len(v)} {k}" for k, v in bad.items() if v)
        listed = [f"{_describe(nd)}: {what}" for v in bad.values() for nd, what in v]
        shown = "; ".join(listed[:_MAX_LISTED])
        more = f"; and {n_bad - _MAX_LISTED} more" if n_bad > _MAX_LISTED else ""
        raise TreeInputError(
            f"{source} has {n_bad} branch(es) without a strictly positive length "
            f"({counts}): {shown}{more}. dicaros requires every branch to have a "
            "finite length greater than zero."
        )


def _schema_for(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".nex", ".nexus"):
        return "nexus"
    return "newick"


def load_tree(path, taxa=None, schema=None):
    """Load a tree and (optionally) prune it to ``taxa``.

    Parameters
    ----------
    path : str
        Path to a Newick or NEXUS tree file.
    taxa : set/sequence of str or None
        If given, prune the tree to the intersection of its leaves and ``taxa``,
        and report leaves/taxa that do not overlap. Names are compared in
        their standard form (spaces and underscores are not distinguished).
    schema : {"newick", "nexus"} or None
        Force a parser; inferred from the extension when ``None``.

    Returns
    -------
    tree : dendropy.Tree
        The (possibly pruned) rooted, bifurcating tree.
    kept : list of str
        Leaf labels retained, in the tree's order and in standard form
        (spaces written as underscores).

    Raises
    ------
    TreeInputError
        If the tree is not rooted, is not fully bifurcating, or has a branch
        whose length is not strictly positive (see :func:`validate_tree`),
        or if two tips have the same name.
    """
    schema = schema or _schema_for(path)
    tree = dendropy.Tree.get(
        path=path,
        schema=schema,
        preserve_underscores=True,  # keep "Genus_species" intact
    )

    # Validate the tree as given: pruning merges branches (summing their
    # lengths), which could otherwise hide an invalid branch.
    validate_tree(tree, source=f"tree '{os.path.basename(path)}'")

    # Tip names in standard form (spaces as underscores), as for the table.
    seen = {}
    for lf in tree.leaf_node_iter():
        if lf.taxon is None:
            continue
        written = lf.taxon.label
        name = standard_species_name(written)
        if name in seen:
            same = written == seen[name]
            raise TreeInputError(
                f"tree '{os.path.basename(path)}' has two tips named "
                + (f"'{written}'" if same else f"'{seen[name]}' and '{written}', which "
                   "are the same name once spaces and underscores are not distinguished")
                + ". Tip names must be unique."
            )
        seen[name] = written
        lf.taxon.label = name
    leaf_labels = set(seen)

    if taxa is not None:
        taxa = {standard_species_name(t) for t in taxa}
        common = leaf_labels & taxa
        if not common:
            raise ValueError(
                "No overlap between tree leaves and dataset species. "
                f"Example tree leaves: {sorted(leaf_labels)[:5]}; "
                f"example species: {sorted(taxa)[:5]}"
            )
        missing_from_tree = taxa - leaf_labels
        missing_from_data = leaf_labels - taxa
        if missing_from_tree:
            warnings.warn(
                f"{len(missing_from_tree)} dataset species are absent from the "
                f"tree and will be dropped: {', '.join(sorted(missing_from_tree))}",
                stacklevel=2,
            )
        if missing_from_data:
            warnings.warn(
                f"{len(missing_from_data)} tree leaves are absent from the "
                f"dataset and will be pruned: {', '.join(sorted(missing_from_data))}",
                stacklevel=2,
            )
        tree.retain_taxa_with_labels(sorted(common))

    # The validated tree is rooted and bifurcating with positive branch lengths,
    # and pruning preserves all three (merged branches sum positive lengths).
    tree.is_rooted = True

    kept = [lf.taxon.label for lf in tree.leaf_node_iter() if lf.taxon]
    return tree, kept


def newick_for_hyperiax(tree):
    """Serialise a dendropy tree to a single-line Newick string suitable for
    ``hyperiax.from_newick``."""
    nwk = tree.as_string(
        schema="newick",
        suppress_rooting=True,
        unquoted_underscores=True,
        suppress_annotations=True,
    )
    return nwk.strip().replace("\n", "")
