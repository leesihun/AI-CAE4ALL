"""Banded SDF decoding (`decode_sdf_grid_banded`) gives the dense Marching Cubes surface."""

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from general_modules.descriptor_proxy import MockDecoder, box_sdf  # noqa: E402
from general_modules.mesh_extraction import (  # noqa: E402
    _coarse_indices, decode_sdf_grid, decode_sdf_grid_banded, sdf_grid_to_mesh,
)


class _FieldDecoder(nn.Module):
    """decode_flat(z, pts[1, N, 3]) -> fn(pts)[1, N]; the latent is ignored."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def decode_flat(self, z_flat, query_points):
        return self.fn(query_points)


def _bracket_like(points):
    """Union of a thin plate and a lug with a bore: thin walls and a hole, like a bracket."""
    plate = box_sdf(points - torch.tensor([0.0, 0.0, -0.6]), [0.85, 0.5, 0.06])
    lug = box_sdf(points - torch.tensor([0.0, 0.0, 0.0]), [0.15, 0.3, 0.6])
    bore = 0.12 - torch.sqrt(points[..., 0] ** 2 + points[..., 2] ** 2)  # cylinder along y, removed
    return torch.maximum(torch.minimum(plate, lug), bore)


def _same_mesh(a, b):
    ma, mb = sdf_grid_to_mesh(a, keep_largest=True), sdf_grid_to_mesh(b, keep_largest=True)
    assert ma is not None and mb is not None
    assert len(ma.faces) == len(mb.faces)
    np.testing.assert_array_equal(ma.faces, mb.faces)
    np.testing.assert_allclose(ma.vertices, mb.vertices, atol=1e-6)


@pytest.mark.parametrize('resolution,stride', [(64, 5), (65, 4), (96, 5), (127, 4)])
def test_sphere_surface_is_the_dense_surface(resolution, stride):
    z = torch.zeros(1, 8)
    z[0, 0] = 0.63
    vae = MockDecoder(8)
    dense = decode_sdf_grid(vae, z, resolution=resolution)
    banded, stats = decode_sdf_grid_banded(vae, z, resolution=resolution, stride=stride,
                                           return_stats=True)
    assert stats['fraction'] < 1.0
    np.testing.assert_array_equal(np.sign(banded), np.sign(dense))
    _same_mesh(dense, banded)


@pytest.mark.parametrize('scale', [1.0, 1.3])
def test_thin_walls_and_a_steeper_than_distance_field(scale):
    """Thin plate + bore, and the same field scaled 1.3x (|grad| > 1, as a learned SDF can be)."""
    vae = _FieldDecoder(lambda p: scale * _bracket_like(p))
    z = torch.zeros(1, 1)
    dense = decode_sdf_grid(vae, z, resolution=96)
    banded, stats = decode_sdf_grid_banded(vae, z, resolution=96, stride=5, return_stats=True)
    assert stats['fraction'] < 0.6
    np.testing.assert_array_equal(np.sign(banded), np.sign(dense))
    _same_mesh(dense, banded)


def test_256_stride_5_saves_most_evaluations():
    """The search grid: R = 256, R - 1 = 255 = 5 * 51, equal blocks."""
    assert len(_coarse_indices(256, 5)) == 52
    z = torch.zeros(1, 8)
    z[0, 0] = 0.6
    _, stats = decode_sdf_grid_banded(MockDecoder(8), z, resolution=256, stride=5,
                                      return_stats=True)
    assert stats['fraction'] < 0.25


def test_stride_one_is_the_dense_path():
    z = torch.zeros(1, 8)
    z[0, 0] = 0.5
    vae = MockDecoder(8)
    np.testing.assert_array_equal(decode_sdf_grid_banded(vae, z, resolution=32, stride=1),
                                  decode_sdf_grid(vae, z, resolution=32))
