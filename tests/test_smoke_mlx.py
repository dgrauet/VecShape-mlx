"""Torch-free checks of the MLX port: shapes, dtype policy and a small end-to-end decode."""

import mlx.core as mx
import numpy as np
import pytest

from vecshape.models.decoder_mlx import ShapeVAEDecoder
from vecshape.models.vecset_dit_mlx import Attention, VecSetDiT
from vecshape.pipeline_mlx import Generator
from vecshape.schedulers.velocity_prediction_sampler_mlx import sample_velocity
from vecshape.utils.mesh_mlx import Mesh, SurfaceGrid, _batches

DIT = dict(latent_dim=8, width=48, context_width=20, heads=4, depth=5, mlp_ratio=2)


def half(model):
    """The reference's policy: Linear weights in float16, normalization weights in float32."""
    from mlx import nn

    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.set_dtype(mx.float16)
    return model


def test_attention_unpack_interleaves_streams_inside_each_head():
    attention = Attention(8, 2, 8, 1e-6)
    query, key, value = (mx.arange(8, dtype=mx.float32)[None, None] + offset for offset in (0, 100, 200))
    q, k, v = attention.unpack(query, key, value)
    assert q.shape == k.shape == v.shape == (1, 1, 2, 4)
    # Head 0 takes the first 12 of the 24 concatenated features: all of the query and half of the key.
    assert np.array(q[0, 0]).tolist() == [[0, 1, 2, 3], [104, 105, 106, 107]]
    assert np.array(k[0, 0]).tolist() == [[4, 5, 6, 7], [200, 201, 202, 203]]
    assert np.array(v[0, 0]).tolist() == [[100, 101, 102, 103], [204, 205, 206, 207]]


def test_denoiser_dtypes_follow_autocast():
    model = half(VecSetDiT(**DIT))
    x, cond = mx.random.normal((2, 9, 8)), mx.random.normal((2, 5, 20))
    out = model(x, mx.array([0.5, 0.5]), cond)
    assert out.shape == (2, 9, 8)
    assert out.dtype == mx.float16


def test_sampler_keeps_the_model_dtype():
    model = half(VecSetDiT(**DIT))
    latents = Generator().manual_seed(0).randn((1, 9, 8), mx.float32)
    cond = mx.concatenate((mx.random.normal((1, 5, 20)), mx.zeros((1, 5, 20))))
    out = sample_velocity(model, latents, cond, steps=3, guidance_scale=5.0, training_timesteps=1000)
    assert out.shape == (1, 9, 8)
    assert out.dtype == mx.float16
    assert np.isfinite(np.array(out.astype(mx.float32))).all()


def test_generator_is_reproducible():
    first = Generator().manual_seed(7).randn((1, 4, 8), mx.float32)
    second = Generator().manual_seed(7).randn((1, 4, 8), mx.float32)
    assert np.array_equal(np.array(first), np.array(second))


def test_batches_respect_the_budget():
    assert list(_batches([4, 4, 4, 9, 1], 9)) == [[4, 4], [4], [9], [1]]


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_grid_sampling_and_mesh_extraction(dtype):
    mx.random.seed(0)
    decoder = ShapeVAEDecoder(
        latent_dim=8, width=48, heads=4, depth=2, mlp_ratio=2, num_frequencies=4, coarse_stride=7, fine_stride=3
    )
    if dtype == mx.float16:
        half(decoder)
    features = decoder(mx.random.normal((1, 40, 8)).astype(dtype))
    assert features.dtype == dtype
    grid = SurfaceGrid(
        resolution=64, min_resolution=15, tiles_per_axis=4, query_budget=300, spatial_bins=3, bounds=1.01,
        band_width=0.95, iso_level=0.0,
    )
    volume = grid.sample(decoder.field, features)
    assert volume.shape == (61, 61, 61)
    assert volume.dtype == (np.float16 if dtype == mx.float16 else np.float32)
    assert np.isfinite(volume).all() and np.abs(volume).max() <= 1
    if (volume > 0).any() and (volume < 0).any():
        mesh = grid.extract(volume).clean()
        assert isinstance(mesh, Mesh) and len(mesh.faces) > 0


def test_save_obj(tmp_path):
    mesh = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), np.array([[0, 1, 2]]))
    mesh.save_obj(tmp_path / "mesh.obj")
    assert (tmp_path / "mesh.obj").read_text().splitlines() == ["v 0 0 0", "v 1 0 0", "v 0 1 0", "f 1 2 3"]
