"""Run the ORIGINAL DICAROS code (Severinsen et al. 2026) on its butterfly data.

This executes the published research code unchanged -- the functions in
``help_functions/DICAROS.py`` and the copy of hyperiax vendored on the branch
``DICAROS-Publication-Systematic-Biology`` -- following the cells of that
branch's ``PhyloMorphoSpace.ipynb`` one for one. The only departure from the
notebook is ``jax.jit(f)`` in place of ``jax.jit(f, device=...)``: the
``device`` argument no longer exists in current JAX, and the notebook selected
the CPU with it anyway.

It writes, into ``--out``:

* ``tips_aligned.csv``   -- the Procrustes-aligned tip shapes the original code
  reconstructs from (``species, count, c0, c1, ...``), so that ``dicaros`` can
  be given exactly the same input;
* ``nodes_original.csv`` -- every node's shape, keyed by its sorted set of
  descendant tips (``clade``), with the adjusted branch length (``edge``);
* ``tree.nwk``           -- the Newick line that was reconstructed on.

The old and new hyperiax cannot be imported into one process, so this script
must be run with the original checkout first on ``sys.path``:

    git worktree add ../DICAROS-original origin/DICAROS-Publication-Systematic-Biology
    python validation/run_original.py --original-root ../DICAROS-original --out outputs/validation
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--original-root", required=True,
                    help="checkout of the DICAROS-Publication-Systematic-Biology branch")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--batch-size", type=int, default=5,
                    help="DependencyTreeExecutor batch size (notebook value: 5)")
    args = ap.parse_args(argv)

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    root = os.path.abspath(args.original_root)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    # The vendored hyperiax and help_functions must shadow anything installed.
    sys.path.insert(0, root)

    import numpy as np
    import pandas as pd
    import jax
    from jax import numpy as jnp

    import hyperiax
    if not os.path.abspath(hyperiax.__file__).startswith(root + os.sep):
        raise SystemExit(f"imported hyperiax from {hyperiax.__file__}, not from {root}")
    from hyperiax.execution import DependencyTreeExecutor
    from hyperiax.models import UpLambda
    from hyperiax.models.functional import pass_up

    from help_functions.DICAROS import fuse_lddmm, fuse_edgelength, find_sigma
    from help_functions.align_shapes import align_shapes

    d = 2
    dataset = os.path.join(root, "Papilnodae_dataset")

    # --- notebook cell 2: tree and data -------------------------------------
    fline = open(os.path.join(dataset, "tree.tree")).readline().rstrip()
    tree = hyperiax.tree.builders.tree_from_newick(fline)
    tree.root.data["edge_length"] = 0
    landmarks = pd.read_csv(os.path.join(dataset, "mean_shapes.csv"))

    # --- cells 5-6: index by species, order as the tree's leaves ------------
    landmarks["species"] = landmarks["species"].str.replace(" ", "_")
    landmarks = landmarks.set_index("species")
    counts = landmarks["count"]
    landmarks = landmarks.drop(columns="count")
    leaf_names = [node.name for node in tree.iter_leaves()]
    landmarks = landmarks.loc[leaf_names]

    # --- cells 7-8: generalised Procrustes alignment of the tip shapes ------
    gpa_landmarks = [row.reshape(-1, d) for row in landmarks.values]
    aligned_shapes, _ = align_shapes(gpa_landmarks, max_iterations=100)
    for i, leaf in enumerate(tree.iter_leaves()):
        leaf.data["value"] = jnp.array(aligned_shapes[i].flatten())

    tips = pd.DataFrame(np.array([np.asarray(a).flatten() for a in aligned_shapes]))
    tips.columns = [f"c{i}" for i in range(tips.shape[1])]
    tips.insert(0, "count", counts.loc[leaf_names].to_numpy())
    tips.insert(0, "species", leaf_names)
    tips.to_csv(os.path.join(out, "tips_aligned.csv"), index=False)
    with open(os.path.join(out, "tree.nwk"), "w") as fh:
        fh.write(fline + "\n")

    # --- cell 11: executors -------------------------------------------------
    fuse_lddmm_j = jax.jit(fuse_lddmm)
    up_momentum = pass_up("value", "sigma", "edge_length")
    exe_momentum = DependencyTreeExecutor(UpLambda(up_momentum, fuse_lddmm_j),
                                          batch_size=args.batch_size)
    fuse_edge_j = jax.jit(fuse_edgelength)
    up_correct_edge = pass_up("edge_length")
    exe_edge = DependencyTreeExecutor(UpLambda(up_correct_edge, fuse_edge_j),
                                      batch_size=args.batch_size)

    # --- cell 12: adjusted branch lengths, kernel width ---------------------
    tree = exe_edge.up(tree)
    sigma = np.mean([find_sigma(node["value"]) for node in tree.iter_leaves()])
    for node in tree.iter_bfs():
        node["sigma"] = jnp.array([sigma] * d)

    # --- cell 13: reconstruction --------------------------------------------
    t0 = time.time()
    tree = exe_momentum.up(tree)
    elapsed = time.time() - t0

    # --- collect every node, keyed by its descendant tips -------------------
    def clade(node):
        if not node.children:
            return [node.name]
        names = []
        for child in node.children:
            names.extend(clade(child))
        return names

    rows = []
    for node in tree.iter_bfs():
        tipset = sorted(clade(node))
        rows.append(["|".join(tipset), len(tipset), float(np.asarray(node["edge_length"]).ravel()[0])]
                    + np.asarray(node["value"], dtype=float).ravel().tolist())
    nodes = pd.DataFrame(rows)
    nodes.columns = ["clade", "n_tips", "edge"] + [f"c{i}" for i in range(nodes.shape[1] - 3)]
    nodes.to_csv(os.path.join(out, "nodes_original.csv"), index=False)

    print(f"original code: {len(leaf_names)} tips, {len(nodes) - len(leaf_names)} ancestors, "
          f"sigma={sigma:.6f}, x64={jax.config.jax_enable_x64}, jax={jax.__version__}, "
          f"reconstruction {elapsed:.0f}s")
    print(f"wrote {out}/tips_aligned.csv, nodes_original.csv, tree.nwk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
