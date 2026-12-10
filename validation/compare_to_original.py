"""Compare ``dicaros`` with the original DICAROS code on the butterfly data.

Run ``validation/run_original.py`` first; it leaves ``tips_aligned.csv``,
``nodes_original.csv`` and ``tree.nwk`` in a reference directory. This script
then reconstructs the same tree with the installed ``dicaros`` and compares
every node, matching nodes by their set of descendant tips (the two codes
order and label internal nodes differently).

Two comparisons are made:

``core``
    ``dicaros.recon.reconstruct_tree`` is given exactly the aligned tip shapes
    and the Newick line the original code used. This isolates the
    reconstruction itself (the port to hyperiax 3). Coordinates are compared
    directly.

``pipeline`` (with ``--mean-shapes``)
    ``dicaros.reconstruct`` is run end to end from the published per-species
    mean shapes, so the package's own loading, tree handling and Procrustes
    alignment are included. The package aligns as the original code does
    (same size for every species, same units), so coordinates are again
    compared directly, with no superimposition.

By default the package is run with the search of the published code itself,
which it keeps as an internal switch for this script, so the comparison
isolates everything else (the port, the alignment, the tree handling).
``--solver package`` runs the package as users get it: the same search on
shapes divided by the kernel width. On this dataset both take the same 100
steps for every ancestor, and the results differ by rounding only.

``--device gpu`` runs the package on the GPU instead of the CPU; use ``--tag``
to keep the outputs of different runs apart.

Differences are reported in absolute coordinate units, relative to the node
shape's centroid size, and relative to the spread among the tip shapes (the
mean landmark RMSD between pairs of tips) -- the scale of the biological
signal the reconstruction is meant to resolve.

    python validation/compare_to_original.py --ref outputs/validation \\
        --mean-shapes ../DICAROS-original/Papilnodae_dataset/mean_shapes.csv
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
import sys
import tempfile
import time


def _clades_from_newick(newick):
    """Map every node label of a labelled Newick string to its sorted tip set."""
    import dendropy

    tree = dendropy.Tree.get(data=newick, schema="newick", preserve_underscores=True)
    out = {}
    for nd in tree.postorder_node_iter():
        label = nd.taxon.label if nd.taxon is not None else nd.label
        tips = sorted(lf.taxon.label for lf in nd.leaf_iter())
        out[label] = "|".join(tips)
    return out


def _rmsd(a, b, d):
    """Root-mean-square landmark displacement between two flat shapes."""
    import numpy as np

    diff = (np.asarray(a) - np.asarray(b)).reshape(-1, d)
    return float(np.sqrt((diff ** 2).sum(axis=1).mean()))


def _centroid_size(a, d):
    import numpy as np

    x = np.asarray(a).reshape(-1, d)
    return float(np.linalg.norm(x - x.mean(axis=0)))


def _superimpose(ref, x, d):
    """Similarity-align flat shape ``x`` onto ``ref`` (translation, rotation or
    reflection, scale) and return it flat, in ``ref``'s frame."""
    import numpy as np

    A = np.asarray(ref).reshape(-1, d)
    B = np.asarray(x).reshape(-1, d)
    a0, b0 = A.mean(axis=0), B.mean(axis=0)
    A0, B0 = A - a0, B - b0
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    R = U @ Vt
    s = S.sum() / (B0 ** 2).sum()
    return (s * B0 @ R + a0).ravel()


def _table(dicaros_df, clade_of, original, d, superimpose):
    import numpy as np
    import pandas as pd

    orig = original.set_index("clade")
    coord_cols = [c for c in original.columns if re.fullmatch(r"c\d+", c)]
    rows = []
    for _, row in dicaros_df.iterrows():
        clade = clade_of[row["node_names"]]
        new = row.iloc[2:].to_numpy(float)
        ref = orig.loc[clade, coord_cols].to_numpy(float)
        if superimpose:
            new = _superimpose(ref, new, d)
        n_tips = int(orig.loc[clade, "n_tips"])
        rows.append({
            "clade_size": n_tips,
            "is_tip": n_tips == 1,
            "edge_original": float(orig.loc[clade, "edge"]),
            "edge_dicaros": float(row["edges"]),
            "max_abs_diff": float(np.abs(new - ref).max()),
            "rmsd": _rmsd(new, ref, d),
            "centroid_size": _centroid_size(ref, d),
            "clade": clade,
        })
    return pd.DataFrame(rows)


def _report(name, tab, tip_spread, out_dir):
    import numpy as np

    tab = tab.copy()
    tab["rmsd_rel_centroid_size"] = tab["rmsd"] / tab["centroid_size"]
    tab["rmsd_rel_tip_spread"] = tab["rmsd"] / tip_spread
    path = os.path.join(out_dir, f"compare_{name}.csv")
    tab.to_csv(path, index=False)
    anc = tab[~tab["is_tip"]]
    tips = tab[tab["is_tip"]]
    root = anc.loc[anc["clade_size"].idxmax()]
    print(f"\n[{name}] {len(anc)} ancestors, {len(tips)} tips matched by clade")
    print(f"  tips      : max |coordinate difference| = {tips['max_abs_diff'].max():.3g}")
    print(f"  ancestors : max |coordinate difference| = {anc['max_abs_diff'].max():.3g}")
    print(f"              landmark RMSD  median = {anc['rmsd'].median():.3g}   max = {anc['rmsd'].max():.3g}")
    print(f"              RMSD / centroid size       median = {anc['rmsd_rel_centroid_size'].median():.2e}"
          f"   max = {anc['rmsd_rel_centroid_size'].max():.2e}")
    print(f"              RMSD / spread among tips   median = {anc['rmsd_rel_tip_spread'].median():.2e}"
          f"   max = {anc['rmsd_rel_tip_spread'].max():.2e}")
    print(f"  root      : RMSD = {root['rmsd']:.3g}  ({root['rmsd_rel_tip_spread']:.2e} of the spread among tips)")
    edge_rel = np.abs(anc["edge_dicaros"] - anc["edge_original"]) / np.maximum(anc["edge_original"].abs(), 1e-12)
    non_root = anc["clade_size"] != anc["clade_size"].max()
    if non_root.any():
        print(f"  adjusted branch lengths (non-root ancestors): max relative difference = {edge_rel[non_root].max():.2e}")
    print(f"  wrote {path}")
    return tab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True, help="directory written by run_original.py")
    ap.add_argument("--mean-shapes", default=None,
                    help="published mean_shapes.csv; also run the end-to-end pipeline comparison")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    ap.add_argument("--solver", choices=["published", "package"], default="published",
                    help="'published' (default): the package's internal copy of the "
                         "published search; 'package': the package as users get it")
    ap.add_argument("--solver-iterations", type=int, default=100,
                    help="iteration cap with --solver package")
    ap.add_argument("--no-core", action="store_true", help="skip the core comparison")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                    help="run the package on the CPU (default) or the GPU")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse node tables already written for this tag instead of reconstructing")
    args = ap.parse_args(argv)

    # "cuda" rather than auto-detection, so a missing GPU is an error, not a
    # silent CPU run.
    os.environ["JAX_PLATFORMS"] = "cuda" if args.device == "gpu" else "cpu"
    import numpy as np
    import pandas as pd
    import dicaros
    from dicaros.recon import reconstruct_tree

    d = 2
    ref = os.path.abspath(args.ref)
    tag = f"_{args.tag}" if args.tag else ""
    original = pd.read_csv(os.path.join(ref, "nodes_original.csv"))
    tips = pd.read_csv(os.path.join(ref, "tips_aligned.csv"))
    newick = open(os.path.join(ref, "tree.nwk")).readline().strip()
    import jax
    print(f"dicaros {dicaros.__version__} from {os.path.dirname(dicaros.__file__)}; "
          f"jax {jax.__version__} on {jax.devices()[0]}, x64={jax.config.jax_enable_x64}; "
          f"solver={args.solver}"
          + (f" ({args.solver_iterations} iterations)" if args.solver != "published" else ""))
    published = args.solver == "published"
    solver = dict(solver_iterations=args.solver_iterations, _published_solver=published)

    tip_xy = tips.iloc[:, 2:].to_numpy(float)
    tip_spread = float(np.mean([_rmsd(a, b, d) for a, b in itertools.combinations(tip_xy, 2)]))
    print(f"{len(tips)} tips, {tip_xy.shape[1] // d} landmarks; mean landmark RMSD between pairs of tips "
          f"= {tip_spread:.4g} (centroid size ~ {np.mean([_centroid_size(a, d) for a in tip_xy]):.4g})")

    # --- core: identical aligned tips and tree ------------------------------
    if not args.no_core:
        core_csv = os.path.join(ref, f"nodes_dicaros_core{tag}.csv")
        core_nwk = os.path.join(ref, f"nodes_dicaros_core{tag}.nwk")
        if args.reuse and os.path.exists(core_csv):
            node_df = pd.read_csv(core_csv)
            if os.path.exists(core_nwk):
                labelled = open(core_nwk).readline().strip()
            else:
                # Labels depend on the topology alone, so rebuild them without reconstructing.
                from hyperiax import Topology, Tree, to_newick
                from dicaros.recon import build_tree, relabel_internal_names
                tree = build_tree(newick, tips, d)
                topo = Topology.from_parents(np.asarray(tree.topology.parents),
                                             names=relabel_internal_names(tree.topology))
                labelled = to_newick(Tree(topology=topo, schema=tree.schema, data=tree.data))
            print(f"core reconstruction: reused {core_csv}")
        else:
            t0 = time.time()
            node_df, labelled = reconstruct_tree(newick, tips, d=d, **solver)
            print(f"core reconstruction: {time.time() - t0:.0f}s")
            node_df.to_csv(core_csv, index=False)
        with open(core_nwk, "w") as fh:
            fh.write(labelled + "\n")
        tab = _table(node_df, _clades_from_newick(labelled), original, d, superimpose=False)
        _report(f"core{tag}", tab, tip_spread, ref)

    # --- pipeline: end to end from the published mean shapes ----------------
    if args.mean_shapes:
        # The tree writes "Genus_species" and this table "Genus species";
        # the package matches the two itself.
        means = pd.read_csv(args.mean_shapes)
        with tempfile.TemporaryDirectory() as tmp:
            csv = os.path.join(tmp, "mean_shapes.csv")
            means.drop(columns="count").to_csv(csv, index=False)
            import warnings
            with warnings.catch_warnings():
                # one row per species here, so every tip is a "single specimen"
                warnings.simplefilter("ignore", dicaros.SingleSpecimenWarning)
                # The published search is not a user option of
                # dicaros.reconstruct, so switch it on underneath it.
                import functools
                from unittest import mock
                import dicaros.recon
                inner = functools.partial(dicaros.recon.reconstruct_tree,
                                          _published_solver=published)
                t0 = time.time()
                with mock.patch.object(dicaros.recon, "reconstruct_tree", inner):
                    res = dicaros.reconstruct(
                        landmarks_csv=csv, tree_path=os.path.join(ref, "tree.nwk"), d=d,
                        species_col="species", landmark_regex=r"^[xy]\d+$",
                        mean_method="euclidean", device=args.device, verbose=False,
                        solver_iterations=args.solver_iterations,
                    )
            print(f"\npipeline reconstruction: {time.time() - t0:.0f}s")
        res.node_shapes.to_csv(os.path.join(ref, f"nodes_dicaros_pipeline{tag}.csv"), index=False)
        with open(os.path.join(ref, f"nodes_dicaros_pipeline{tag}.nwk"), "w") as fh:
            fh.write(res.labelled_newick + "\n")
        tab = _table(res.node_shapes, _clades_from_newick(res.labelled_newick), original, d,
                     superimpose=False)
        _report(f"pipeline{tag}", tab, tip_spread, ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
