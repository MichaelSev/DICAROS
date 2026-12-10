"""Procrustes alignment utilities.

Two alignment modes are supported, mirroring the original pipeline:

* **Full Generalised Procrustes Analysis (GPA)** -- every landmark contributes
  to the fit (``align_shapes`` with ``idxs=None``). This is the alignment of
  the published DICAROS code (Severinsen et al. 2026), ported operation for
  operation: every shape is centred, rotated (or reflected) onto the running
  mean, and given **the same size as every other shape**. Coordinates stay in
  the units of the input; see :func:`align_shapes` for the common size.
* **Anchored alignment** -- only a chosen subset of landmarks (``idxs``) drives
  the rotation/scale fit, which is then applied to the whole shape
  (``align_shapes`` with an ``idxs`` list). Useful when a few homologous
  landmarks should define the common frame (e.g. wing hinge points).

The low-level :func:`procrustes_with_transform` is a port of
``scipy.spatial.procrustes`` that additionally returns the rotation matrix and
scale factor, originally adapted by Michael Lind Severinsen.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes

# Passes of full GPA and its stopping tolerance on the change of the mean
# shape: the values used for the published butterfly reconstruction.
GPA_ITERATIONS = 100
GPA_TOLERANCE = 1e-4

__all__ = [
    "procrustes_with_transform",
    "align_shapes",
    "to_nd",
    "to_flat",
]


def to_nd(shapes, d):
    """Reshape ``(n_shapes, n_landmarks * d)`` (or a single flat shape) to
    ``(n_shapes, n_landmarks, d)``; an array already in that form is returned
    unchanged."""
    arr = np.asarray(shapes, dtype=float)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 1:
        arr = arr[None, :]
    n_shapes = arr.shape[0]
    n_landmarks = arr.shape[1] // d
    return arr.reshape(n_shapes, n_landmarks, d)


def to_flat(shapes_nd):
    """Reshape ``(n_shapes, n_landmarks, d)`` back to ``(n_shapes, n_landmarks*d)``."""
    arr = np.asarray(shapes_nd, dtype=float)
    return arr.reshape(arr.shape[0], -1)


def procrustes_with_transform(data1, data2):
    r"""Procrustes analysis returning the transform.

    Standardises ``data1`` and ``data2`` (centre + unit Frobenius norm), then
    finds the rotation ``R`` and scale ``s`` that best map ``data2`` onto
    ``data1`` minimising :math:`\sum (data1 - data2 R^T s)^2`.

    Returns
    -------
    mtx1, mtx2 : ndarray
        Standardised ``data1`` and the transformed ``data2``.
    disparity : float
        Sum of squared pointwise differences.
    R : ndarray
        Optimal orthogonal transform (rotation, possibly with reflection).
    s : float
        Optimal scale factor.
    """
    mtx1 = np.array(data1, dtype=np.float64, copy=True)
    mtx2 = np.array(data2, dtype=np.float64, copy=True)

    if mtx1.ndim != 2 or mtx2.ndim != 2:
        raise ValueError("Input matrices must be two-dimensional")
    if mtx1.shape != mtx2.shape:
        raise ValueError("Input matrices must be of same shape")
    if mtx1.size == 0:
        raise ValueError("Input matrices must be >0 rows and >0 cols")

    mtx1 -= np.mean(mtx1, 0)
    mtx2 -= np.mean(mtx2, 0)

    norm1 = np.linalg.norm(mtx1)
    norm2 = np.linalg.norm(mtx2)
    if norm1 == 0 or norm2 == 0:
        raise ValueError("Input matrices must contain >1 unique points")

    mtx1 /= norm1
    mtx2 /= norm2

    R, s = orthogonal_procrustes(mtx1, mtx2)
    mtx2 = np.dot(mtx2, R.T) * s
    disparity = np.sum(np.square(mtx1 - mtx2))
    return mtx1, mtx2, disparity, R, s


def _fit_to_reference(reference, shape):
    """Rotate (or reflect) the centred ``shape`` onto the centred ``reference``
    and rescale it to the reference's size."""
    U, _, Vt = np.linalg.svd(shape.T @ reference)
    rotated = shape @ (U @ Vt)
    return rotated * np.sqrt(np.sum(reference ** 2) / np.sum(rotated ** 2))


def _gpa_full(landmarks_nd, n_iter=GPA_ITERATIONS, tolerance=GPA_TOLERANCE):
    """Full GPA as in the published DICAROS code (``help_functions/
    align_shapes.py``): each pass centres every shape, rotates it onto the mean
    of the current shapes and gives it that mean's size. Returns
    ``(aligned (n, k, d), reference (k, d))``.

    After any pass all shapes have exactly the same size. The mean of
    equal-sized shapes is smaller than they are, so that common size decreases
    by a constant factor per pass while the shapes themselves settle within a
    few passes; ``n_iter`` therefore fixes the output scale.
    """
    aligned = np.array(landmarks_nd, dtype=float, copy=True)
    mean_shape = new_mean = aligned.mean(axis=0)
    for _ in range(n_iter):
        mean_shape = aligned.mean(axis=0)
        reference = mean_shape - mean_shape.mean(axis=0)
        aligned = np.array([_fit_to_reference(reference, shape - shape.mean(axis=0))
                            for shape in aligned])
        new_mean = aligned.mean(axis=0)
        if np.sum(np.abs(new_mean - mean_shape)) < tolerance:
            break
    return aligned + mean_shape.mean(axis=0), new_mean


def _gpa_anchored(landmarks_nd, idxs, n_iter=2):
    """Anchored GPA: only ``idxs`` landmarks drive the rotation/scale fit; the
    resulting transform is applied to the full shape. Returns
    ``(aligned (n, k, d), reference (k, d))``."""
    idxs = np.asarray(idxs, dtype=int)
    reference = np.mean(landmarks_nd, axis=0)
    aligned = np.copy(landmarks_nd)
    for _ in range(n_iter):
        new_aligned = []
        for shape in aligned:
            anchors_shape = shape[idxs, :]
            anchors_ref = reference[idxs, :]
            _, _, _, R, s = procrustes_with_transform(anchors_ref, anchors_shape)
            shape_center = np.mean(anchors_shape, axis=0)
            ref_center = np.mean(anchors_ref, axis=0)
            transformed = np.dot(shape - shape_center, R.T) * s + ref_center
            new_aligned.append(transformed)
        aligned = np.array(new_aligned)
        reference = np.mean(aligned, axis=0)
    return aligned, reference


def align_shapes(shapes, d, idxs=None, n_iter=None):
    """Align a set of shapes by Procrustes superimposition.

    Parameters
    ----------
    shapes : array_like
        ``(n_shapes, n_landmarks*d)`` flat coords, ``(n_shapes, n_landmarks, d)``
        already reshaped, or a single shape.
    d : int
        Landmark dimension (2 or 3).
    idxs : sequence of int or None
        If ``None``, full GPA on every landmark. Otherwise, anchor the fit on
        these landmark indices only.
    n_iter : int or None
        Number of passes. Defaults to 100 (full GPA, the value used for the
        published butterfly reconstruction) or 2 (anchored).

    Returns
    -------
    aligned : ndarray
        ``(n_shapes, n_landmarks, d)`` aligned shapes.
    reference : ndarray
        ``(n_landmarks, d)`` mean reference shape.

    Notes
    -----
    With full GPA every aligned shape has the same size (root summed squared
    distance of its landmarks from their centroid), so size differences between
    shapes are removed. That common size is in the units of the input: the size
    of the mean of the input shapes, reduced by a constant factor at each pass
    (see :func:`_gpa_full`). A single shape is only centred.
    """
    landmarks_nd = to_nd(shapes, d)
    if idxs is None:
        return _gpa_full(landmarks_nd, n_iter=GPA_ITERATIONS if n_iter is None else n_iter)
    return _gpa_anchored(landmarks_nd, idxs, n_iter=2 if n_iter is None else n_iter)
