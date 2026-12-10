"""DICAROS ancestral-shape reconstruction on a phylogeny (hyperiax >= 3.0).

The reconstruction is a single bottom-up (leaves -> root) pass over the tree.
At each internal node the two child shapes are fused on the LDDMM landmark
manifold: the shorter child branch defines a base point, the geodesic ``Log``
toward the other child gives a momentum (contrast), and the Hamiltonian
geodesic is integrated to a point along the branch proportional to the relative
branch lengths. The fused estimate becomes the node's shape and the pass
continues toward the root.

Ported from Michael Lind Severinsen's ``help_functions/shape_reconstruction.py``,
with two changes to the numerics:

* *Very short branches.* When the shorter sibling branch is less than
  1/``N_STEPS`` of the summed sibling branch lengths, the original code indexed
  the geodesic at ``-1`` and so returned the far child instead of the near one;
  such a node now takes the near child's shape (see ``_dicaros``).
* *Geodesic solver.* The momentum that carries one child shape onto the other
  is found by an iterative search. The original search stops on an absolute
  tolerance, so the reconstructed ancestors depended (by a few percent of the
  differences among the tip shapes) on the size of the coordinate values --
  on whether the same shapes were given in pixels, millimetres or at unit
  size. The search is now run on the shapes divided by the kernel width,
  which removes that dependence: multiplying every input shape by a constant
  multiplies every reconstructed shape by the same constant. On the published
  butterfly data both searches take the same 100 steps and the ancestors
  agree to rounding. The original search is kept, unchanged, as an internal
  switch (``_published_solver=True``) that ``validation/`` uses to reproduce
  the published code; it is not a user option.

The traversal now uses the hyperiax 3.0 sweep
API (``hyperiax.up`` + segment-based ``Children`` views) instead of the pre-3.0
``UpLambda``/``OrderedExecutor``. Because DICAROS fuses *both* siblings together
(it is not a per-child reduction), the sweep reshapes the flat children block
into per-parent pairs ``(P, 2, *trailing)`` and ``vmap``s the original
pairwise fuse over parents. Trees are required to be strictly bifurcating, so
every parent contributes exactly two children to that block.

Everything imports ``jax`` / ``jaxgeometry`` / ``hyperiax`` lazily inside
functions so the rest of the package (IO, alignment, Euclidean means) works
without them.

DICAROS = Diffeomorphic Independent Contrasts for Ancestral Reconstruction of
Shapes (Severinsen et al., Systematic Biology 2026; doi:10.1093/sysbio/syag019).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "find_sigma",
    "build_tree",
    "run_reconstruction",
    "reconstruct_tree",
    "extract_node_table",
    "relabel_internal_names",
]


# Number of integration steps along each sibling-to-sibling geodesic. The
# ancestor is read off this grid, so its position along the geodesic is
# resolved to 1/N_STEPS of the summed sibling branch lengths.
N_STEPS = 100

# Iteration cap of the search for the momentum between two sibling shapes. 100
# is the setting of the published code.
SOLVER_ITERATIONS = 100
# The search stops before the cap once the gradient of its loss (the mean
# squared distance to the second shape, in units of the kernel width) falls
# below this.
SOLVER_GTOL = 1e-7


def find_sigma(landmark_row, d):
    """Mean nearest-neighbour distance among the landmarks of one shape.

    Used to set the LDDMM kernel width so the kernel matches the data scale.
    """
    arr = np.asarray(landmark_row, dtype=float).reshape(-1, d)
    distances = np.linalg.norm(arr[:, None] - arr, axis=2)
    np.fill_diagonal(distances, np.inf)
    return float(np.mean(np.min(distances, axis=1)))


# --- hyperiax 3.0 sweeps ------------------------------------------------------

def _check_solver_iterations(solver_iterations):
    if int(solver_iterations) != solver_iterations or solver_iterations < 1:
        raise ValueError(f"solver_iterations must be a positive integer, got {solver_iterations!r}")


def _build_sweeps(d, solver_iterations=SOLVER_ITERATIONS, _published_solver=False):
    """Construct the edge-length and DICAROS up-sweeps for dimension ``d``.

    The geodesic between two sibling shapes is found by the search of the
    published code (BFGS on the mean squared distance between the end of the
    geodesic and the second shape), run on the shapes divided
    by the kernel width. The kernel width is measured from the shapes
    themselves (:func:`find_sigma`), so the search sees the same numbers --
    and takes the same steps and stops at the same point -- whatever units the
    input is in; the result is multiplied back. ``solver_iterations`` caps the
    search.

    ``_published_solver=True`` is an internal switch for ``validation/``: it
    runs the search of the published code itself (``jaxgeometry``'s ``Log``,
    always at most 100 iterations) directly on the input coordinates. Its
    stopping tolerance is an absolute number, so small coordinate values stop
    it early and its result depends on the units of the input.

    Heavy deps (jax, jaxgeometry, hyperiax) are imported here so importing
    :mod:`dicaros.recon` stays cheap.
    """
    _check_solver_iterations(solver_iterations)
    import jax
    import jax.numpy as jnp
    from jax.scipy.optimize import minimize
    from hyperiax import up
    from jaxgeometry.manifolds.landmarks import landmarks
    from jaxgeometry.Riemannian import metric, Log
    from jaxgeometry.dynamics import Hamiltonian, flow_differential
    from jaxgeometry.utils import dts

    def _geodesic_published(child_coords1, child_coords2, kernel_sigma, dim):
        """States after each of ``N_STEPS`` steps, momentum, flow differentials."""
        n_lm = jnp.shape(child_coords1)[0] // dim
        M = landmarks(n_lm, k_sigma=kernel_sigma * jnp.eye(dim), m=dim)
        metric.initialize(M)
        q = M.coords(jnp.array(child_coords1))
        v = (jnp.array(child_coords2), [0])
        Hamiltonian.initialize(M)
        Log.initialize(M, f=M.Exp_Hamiltonian)
        p = M.Log(q, v)[0]
        (_, qps, _) = M.Hamiltonian_dynamics(q, p, dts(n_steps=N_STEPS))
        flow_differential.initialize(M)
        _, dphis, _ = M.flow_differential(qps, dts(n_steps=N_STEPS))
        return qps[:, 0], p, dphis

    def _geodesic_scale_independent(child_coords1, child_coords2, kernel_sigma, dim):
        """Same quantities, found in coordinates divided by the kernel width.

        With positions ``q = sigma * a`` the kernel of width ``sigma`` in ``q``
        is the kernel of width 1 in ``a``, the momentum is ``p = sigma * v``
        and the flow differential is unchanged, so the problem is solved once
        in ``a`` and mapped back. The loss and the search are those of the
        published solver; only the units they work in are fixed. The kernel is
        isotropic (one width for every axis), as everywhere in this package."""
        n_lm = jnp.shape(child_coords1)[0] // dim
        sigma = kernel_sigma[0]
        M = landmarks(n_lm, k_sigma=jnp.eye(dim, dtype=kernel_sigma.dtype), m=dim)
        metric.initialize(M)
        Hamiltonian.initialize(M)
        a = jnp.array(child_coords1) / sigma
        b = jnp.array(child_coords2) / sigma
        q = M.coords(a)

        def mean_sq_distance(v):
            return jnp.sum(jnp.square(M.Exp_Hamiltonian(q, v)[0] - b)) / a.shape[0]

        v = minimize(mean_sq_distance, jnp.zeros_like(a), method="BFGS",
                     options={"maxiter": int(solver_iterations), "gtol": SOLVER_GTOL}).x
        (_, qps, _) = M.Hamiltonian_dynamics(q, v, dts(n_steps=N_STEPS))
        flow_differential.initialize(M)
        _, dphis, _ = M.flow_differential(qps, dts(n_steps=N_STEPS))
        return qps[:, 0] * sigma, v * sigma, dphis

    _geodesic = _geodesic_published if _published_solver else _geodesic_scale_independent

    # --- per-parent pairwise fuse ---
    def _dicaros(child_coords1, child_coords2, kernel_sigma, step, dim):
        """Geodesic from child 1 (the base shape) toward child 2, read off at
        grid point ``step`` of ``N_STEPS``, i.e. at ``t = step / N_STEPS``."""
        n_lm = jnp.shape(child_coords1)[0] // dim
        states, p, dphis = _geodesic(child_coords1, child_coords2, kernel_sigma, dim)
        # The integrator returns the state *after* each step, so states[i]
        # is the geodesic at t = (i + 1) / N_STEPS and t = 0 is not in it.
        # Prepend the base shape (with the identity flow differential) so that
        # ``step`` indexes t = step / N_STEPS directly. Indexing the raw path
        # with ``step - 1`` -- as the original code did -- wraps around to the
        # far end of the geodesic (the *other* child) whenever step == 0.
        path = jnp.concatenate([jnp.array(child_coords1)[None], states])
        dphis = jnp.concatenate(
            [jnp.tile(jnp.eye(dim, dtype=dphis.dtype), (n_lm, 1, 1))[None], dphis]
        )
        return path[step], p, dphis[step]

    def _grid_step(base_edge, edge_sum):
        """Grid point for the ancestor: the base child's share of the summed
        sibling branch lengths, rounded down to the 1/N_STEPS grid. A share
        below 1/N_STEPS gives step 0 -- the ancestor is the base shape."""
        step = jnp.floor(base_edge / edge_sum * N_STEPS).astype(int)[0]
        return jnp.clip(step, 0, N_STEPS)

    def _pair_fuse(child_coords_pair, child_edge_length_pair, kernel_sigma_pair):
        """Fuse one parent's two children. Shapes per parent:
        child_coords_pair (2, l_dim), child_edge_length_pair (2, 1),
        kernel_sigma_pair (2, d). Returns (value, p, phi).

        The child on the shorter branch is the base shape; on a tie it is the
        first child, as in the original code."""
        dim = kernel_sigma_pair.shape[1]
        edge_sum = child_edge_length_pair.sum()

        def from_left(_):
            step = _grid_step(child_edge_length_pair[0], edge_sum)
            return _dicaros(child_coords_pair[0, :], child_coords_pair[1, :],
                            kernel_sigma_pair[0, :], step, dim)

        def from_right(_):
            step = _grid_step(child_edge_length_pair[1], edge_sum)
            return _dicaros(child_coords_pair[1, :], child_coords_pair[0, :],
                            kernel_sigma_pair[0, :], step, dim)

        return jax.lax.cond(
            (child_edge_length_pair[0] <= child_edge_length_pair[1])[0],
            from_left, from_right, operand=None,
        )

    @up(reads_children=("value", "sigma", "edge_length"),
        writes=("value", "p_adj", "phi"))
    def dicaros_sweep(node, children, params):
        # Flat children block for this level: (2P, *trailing), grouped by parent
        # (BFS keeps siblings contiguous; the tree is binary so each parent has
        # exactly two children). Reshape to per-parent pairs and vmap the fuse.
        cv = children.value.flat                       # (2P, l_dim)
        ce = children.edge_length.flat                 # (2P,)
        cs = children.sigma.flat                       # (2P, d)
        P = cv.shape[0] // 2
        cv = cv.reshape(P, 2, cv.shape[-1])
        ce = ce.reshape(P, 2, 1)
        cs = cs.reshape(P, 2, cs.shape[-1])
        qps, p, dphis = jax.vmap(_pair_fuse, in_axes=(0, 0, 0))(cv, ce, cs)
        p_adj = p / ce.sum(axis=1)                      # divide by sum of child edges
        return {"value": qps, "p_adj": p_adj, "phi": dphis}

    @up(reads=("edge_length",), reads_children=("edge_length",),
        writes=("edge_length",))
    def edge_sweep(node, children, params):
        # parent_edge += prod(child_edges) / sum(child_edges)
        prod = children.edge_length.prod(0)
        s = children.edge_length.sum(0)
        return {"edge_length": node.edge_length + prod / s}

    return edge_sweep, dicaros_sweep


# --- tree setup ---------------------------------------------------------------

def build_tree(newick, mean_df, d):
    """Read the Newick string into a hyperiax Tree, attach DICAROS fields, and
    seed the leaves with the per-species mean shapes.

    Parameters
    ----------
    newick : str
        Newick string (one line); branch lengths become ``edge_length``.
    mean_df : pandas.DataFrame
        Columns ``[species, count, c0, c1, ...]`` (output of
        :func:`dicaros.mean.species_means`).
    d : int
        Landmark dimension.

    Returns
    -------
    tree : hyperiax Tree
    """
    import jax.numpy as jnp
    from hyperiax import from_newick

    mean_species = mean_df.iloc[:, 0].to_numpy()
    mean_shapes = mean_df.iloc[:, 2:]
    l_dim = int(mean_shapes.shape[1])
    n_lm = l_dim // d

    sigma = float(np.mean([find_sigma(row, d) for _, row in mean_shapes.iterrows()]))

    tree = from_newick(
        newick,
        schema={
            "value": (l_dim,),
            "sigma": (d,),
            "p_adj": (l_dim,),
            "phi": (n_lm, d, d),
        },
    )
    topo = tree.topology

    if not (topo.max_degree == 2 and topo.equal_degree):
        raise ValueError(
            "DICAROS requires a strictly bifurcating tree; got max_degree="
            f"{topo.max_degree}, equal_degree={topo.equal_degree}. Resolve "
            "polytomies before reconstruction."
        )

    n = topo.size
    # Last line of defence for callers that bypass dicaros.trees.load_tree:
    # every sibling pair is weighted by its branch lengths, so each non-root
    # branch must be finite and strictly positive (a missing length reads as 0).
    edges = np.asarray(tree["edge_length"], dtype=float).reshape(n, -1)[:, 0]
    non_root = np.asarray(topo.parents) != np.arange(n)
    invalid = non_root & ~(np.isfinite(edges) & (edges > 0))
    if invalid.any():
        names = [topo.names[i] or f"internal node {i}" for i in np.where(invalid)[0][:5]]
        raise ValueError(
            f"{int(invalid.sum())} branch(es) do not have a finite, strictly positive "
            f"length (missing lengths read as 0), e.g. above: {', '.join(names)}. "
            "DICAROS requires strictly positive branch lengths."
        )

    tree = tree.set(sigma=jnp.tile(jnp.array([sigma] * d), (n, 1)))

    # Seed leaves (in ascending node order) with the matching species means.
    leaf_names = [topo.names[i] for i in range(n) if bool(topo.is_leaf[i])]
    idx = np.array([np.where(mean_species == name)[0][0] for name in leaf_names])
    reordered = jnp.asarray(mean_shapes.iloc[idx, :].to_numpy(), dtype=float)
    tree = tree.at[np.asarray(topo.is_leaf)].set(value=reordered)
    return tree


def run_reconstruction(tree, d, solver_iterations=SOLVER_ITERATIONS,
                       _published_solver=False):
    """Run the two bottom-up sweeps (edge-length fusion, then DICAROS).

    ``solver_iterations`` is described in :func:`_build_sweeps`."""
    edge_sweep, dicaros_sweep = _build_sweeps(d, solver_iterations, _published_solver)
    tree = edge_sweep(tree)
    tree = dicaros_sweep(tree)
    return tree


def relabel_internal_names(topo, prefix="xx_"):
    """Return a names tuple with every internal node renamed ``prefix + i``
    (in node/BFS order), leaf names kept."""
    names = list(topo.names) if topo.names is not None else [""] * topo.size
    i = 0
    for k in range(topo.size):
        if not bool(topo.is_leaf[k]):
            names[k] = f"{prefix}{i}"
            i += 1
    return tuple(names)


def extract_node_table(tree, d, scale=1.0):
    """Collect per-node reconstructed shapes into a DataFrame.

    Returns columns ``[node_names, edges, c0, c1, ...]`` for *all* nodes
    (tips + internal), in node (BFS) order. Internal nodes are labelled
    ``xx_0, xx_1, ...``. ``scale`` multiplies coordinates only.
    """
    import pandas as pd

    topo = tree.topology
    names = relabel_internal_names(topo)
    shapes = np.asarray(tree["value"]) * float(scale)
    edges = np.asarray(tree["edge_length"])

    df = pd.DataFrame(shapes)
    df.insert(0, "node_names", list(names))
    df.insert(1, "edges", edges)
    return df, names


def reconstruct_tree(newick, mean_df, d, scale=1.0, internal_prefix="xx_",
                     solver_iterations=SOLVER_ITERATIONS, _published_solver=False):
    """End-to-end reconstruction from a Newick string + species means.

    Parameters
    ----------
    solver_iterations : int
        Iteration cap of the search for the geodesic between sibling shapes
        (default 100, the setting of the published method).
    _published_solver : bool
        Internal, for ``validation/`` only: run the search of the published
        code unchanged (see :func:`_build_sweeps`).

    Returns
    -------
    node_df : pandas.DataFrame
        Reconstructed shapes for all nodes (tips + internal).
    labelled_newick : str
        The tree with internal nodes labelled ``xx_i``.
    """
    from hyperiax import Topology, Tree, to_newick

    _check_solver_iterations(solver_iterations)
    tree = build_tree(newick, mean_df, d)
    tree = run_reconstruction(tree, d, solver_iterations=solver_iterations,
                              _published_solver=_published_solver)

    node_df, names = extract_node_table(tree, d, scale=scale)
    if internal_prefix != "xx_":
        names = relabel_internal_names(tree.topology, prefix=internal_prefix)
        node_df["node_names"] = list(names)

    # Rebuild the topology with the new (labelled) names for Newick output.
    labelled_topo = Topology.from_parents(np.asarray(tree.topology.parents), names=names)
    labelled_tree = Tree(topology=labelled_topo, schema=tree.schema, data=tree.data)
    labelled_newick = to_newick(labelled_tree)
    return node_df, labelled_newick
