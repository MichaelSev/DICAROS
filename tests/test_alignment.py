"""Full GPA follows the published DICAROS alignment: every shape ends up the
same size, in the units of the input."""

import numpy as np
import pytest

from dicaros.align import align_shapes
from dicaros.mean import species_means

D = 2
N_LANDMARKS = 8


def _size(shape):
    return float(np.linalg.norm(shape - shape.mean(axis=0)))


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


@pytest.fixture(scope="module")
def shapes():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(N_LANDMARKS, D))
    out = []
    for _ in range(7):
        shape = base + rng.normal(scale=0.2, size=base.shape)
        # arbitrary size, orientation and position for every shape
        out.append(rng.uniform(0.5, 20.0) * shape @ _rotation(rng.uniform(0, 2 * np.pi))
                   + rng.normal(scale=5.0, size=D))
    return np.array(out)


def test_every_aligned_shape_has_the_same_size(shapes):
    aligned, _ = align_shapes(shapes.reshape(len(shapes), -1), D)
    sizes = np.array([_size(a) for a in aligned])
    np.testing.assert_allclose(sizes, sizes[0], rtol=1e-12)


def test_size_position_and_orientation_of_the_inputs_are_removed():
    rng = np.random.default_rng(4)
    base = rng.normal(size=(N_LANDMARKS, D))
    copies = np.array([k * base @ _rotation(a) + t
                       for k, a, t in [(1.0, 0.0, 0.0), (7.5, 1.1, 3.0), (0.2, -2.0, -40.0)]])
    aligned, _ = align_shapes(copies, D)
    np.testing.assert_allclose(aligned[1], aligned[0], atol=1e-9)
    np.testing.assert_allclose(aligned[2], aligned[0], atol=1e-9)


def test_aligned_shapes_stay_in_the_units_of_the_input(shapes):
    """Multiplying the input by a constant multiplies the output by it."""
    small, _ = align_shapes(shapes, D, n_iter=5)
    large, _ = align_shapes(1000.0 * shapes, D, n_iter=5)
    np.testing.assert_allclose(large, 1000.0 * small, rtol=1e-9, atol=1e-9)


def test_a_single_shape_is_only_centred(shapes):
    aligned, _ = align_shapes(shapes[:1], D)
    np.testing.assert_allclose(aligned[0], shapes[0] - shapes[0].mean(axis=0), atol=1e-9)


def test_species_means_all_have_the_same_size(shapes):
    rng = np.random.default_rng(5)
    rows, species = [], []
    for i, shape in enumerate(shapes[:4]):
        for _ in range(1 if i == 3 else 3):          # one single-specimen species
            rows.append((shape + rng.normal(scale=0.05, size=shape.shape)).ravel())
            species.append(f"sp{i}")
    with pytest.warns(UserWarning):
        means = species_means(np.array(rows), species, d=D)
    sizes = [_size(row.reshape(-1, D)) for row in means.iloc[:, 2:].to_numpy(float)]
    np.testing.assert_allclose(sizes, sizes[0], rtol=1e-12)
