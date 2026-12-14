"""The denoiser, the decoder, the field, the sampler and the grid against the reference (float32, CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import mlx.core as mx  # noqa: E402
from _reference import import_reference  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from vecshape.models import checkpoint_mlx, decoder_mlx, vecset_dit_mlx  # noqa: E402
from vecshape.schedulers.velocity_prediction_sampler_mlx import sample_velocity  # noqa: E402
from vecshape.utils import mesh_mlx  # noqa: E402

ref_dit = import_reference("models.vecset_dit")
ref_decoder = import_reference("models.decoder")
ref_sampler = import_reference("schedulers.velocity_prediction_sampler")
ref_mesh = import_reference("utils.mesh")

DIT = dict(latent_dim=8, width=48, context_width=20, heads=4, depth=5, mlp_ratio=2)
DECODER = dict(
    latent_dim=8, width=48, heads=4, depth=3, mlp_ratio=2, num_frequencies=4, key_divisor=3, coarse_stride=7,
    fine_stride=3,
)


def build(reference_type, port_type, config, tmp_path, seed=0, scale=0.3, dtype=None):
    torch.manual_seed(seed)
    reference = reference_type(**config).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.copy_(torch.randn_like(parameter) * scale + (1.0 if parameter.ndim == 1 else 0.0))
    path = tmp_path / "model.safetensors"
    save_file(reference.state_dict(), path)
    return reference, checkpoint_mlx.load_model(port_type, config, path, dtype)


def array(tensor):
    return mx.array(tensor.numpy())


@pytest.mark.parametrize("depth", [5, 6])
@pytest.mark.parametrize("batch", [1, 2])
def test_vecset_dit(tmp_path, depth, batch):
    reference, port = build(ref_dit.VecSetDiT, vecset_dit_mlx.VecSetDiT, dict(DIT, depth=depth), tmp_path)
    torch.manual_seed(1)
    x, time, cond = torch.randn(batch, 37, 8), torch.rand(batch), torch.randn(batch, 11, 20)
    with torch.no_grad():
        expected = reference(x, time, cond).numpy()
    actual = np.array(port(array(x), array(time), array(cond)))
    assert expected.shape == actual.shape
    assert np.abs(expected - actual).max() < 1e-4 * max(1.0, np.abs(expected).max())


def test_state_dict_names_cover_the_reference(tmp_path):
    for reference_type, port_type, config in (
        (ref_dit.VecSetDiT, vecset_dit_mlx.VecSetDiT, DIT),
        (ref_decoder.ShapeVAEDecoder, decoder_mlx.ShapeVAEDecoder, DECODER),
    ):
        reference = reference_type(**config)
        assert set(checkpoint_mlx._state_dict_keys(port_type(**config))) == set(reference.state_dict())


def test_pack_prefix_and_dtype_policy(tmp_path):
    """An mlx-forge pack prefixes the names with the file stem; Linear weights take the dtype, norms stay FP32."""
    reference = ref_dit.VecSetDiT(**DIT)
    path = tmp_path / "dit.safetensors"
    save_file({f"dit.{name}": value for name, value in reference.state_dict().items()}, path)
    port = checkpoint_mlx.load_model(vecset_dit_mlx.VecSetDiT, DIT, path, mx.float16)
    assert port.layers[0].self_attn.query.weight.dtype == mx.float16
    assert port.layers[0].norm0.weight.dtype == mx.float32
    assert port.layers[0].self_attn.query_norm.weight.dtype == mx.float32
    out = port(mx.random.normal((2, 9, 8)), mx.array([0.1, 0.1], dtype=mx.float16), mx.random.normal((2, 5, 20)))
    assert out.dtype == mx.float16


def test_shape_vae_decoder_and_field(tmp_path):
    reference, port = build(ref_decoder.ShapeVAEDecoder, decoder_mlx.ShapeVAEDecoder, DECODER, tmp_path, scale=0.2)
    torch.manual_seed(2)
    latents = torch.randn(1, 40, 8)
    with torch.no_grad():
        features = reference(latents)
        actual_features = port(array(latents))
        assert np.abs(features.numpy() - np.array(actual_features)).max() < 1e-4 * features.abs().max().item()
        # Coarse call: a batch of tiles, one region each.
        xyz = torch.rand(3, 50, 3) * 2 - 1
        expected = reference.field(xyz, features.expand(3, -1, -1)).numpy()
        actual = np.array(port.field(array(xyz), mx.broadcast_to(array(features), (3, 40, 48))))
        assert expected.shape == actual.shape == (3, 50)
        assert np.abs(expected - actual).max() < 1e-4 * max(1.0, np.abs(expected).max())
        # Fine call: one batch split into regions of different sizes.
        xyz = torch.rand(1, 60, 3) * 2 - 1
        expected = reference.field(xyz, features, [7, 30, 1, 22]).numpy()
        actual = np.array(port.field(array(xyz), array(features), [7, 30, 1, 22]))
        assert np.abs(expected - actual).max() < 1e-4 * max(1.0, np.abs(expected).max())


def test_attend_region_float16_mean_does_not_overflow():
    """Correlations whose float16 sum over the sampled queries exceeds the float16 range."""
    generator = np.random.default_rng(0)
    queries = generator.standard_normal((1, 600, 2, 16), dtype=np.float32)
    keys = generator.standard_normal((1, 30, 2, 16), dtype=np.float32)
    # A common component makes every correlation large and positive; the keys differ in rank only.
    queries[..., 0] = 30.0
    keys[..., 0] = 30.0 + np.arange(30, dtype=np.float32)[None, :, None]
    values = generator.standard_normal((1, 30, 2, 16), dtype=np.float32)
    expected = ref_decoder.attend_region(
        torch.from_numpy(queries).half(), torch.from_numpy(keys).half(), torch.from_numpy(values).half(), 3, 3
    )
    assert torch.isfinite(expected).all()
    actual = decoder_mlx.attend_region(
        mx.array(queries).astype(mx.float16), mx.array(keys).astype(mx.float16), mx.array(values).astype(mx.float16),
        3, 3,
    )
    np.testing.assert_allclose(np.array(actual.astype(mx.float32)), expected.float().numpy(), atol=5e-2)


@pytest.mark.parametrize("steps, guidance_scale", [(1, 5.0), (4, 5.0), (7, 0.0), (10, 2.5)])
def test_sample_velocity(tmp_path, steps, guidance_scale):
    reference, port = build(ref_dit.VecSetDiT, vecset_dit_mlx.VecSetDiT, DIT, tmp_path, scale=0.1)
    torch.manual_seed(3)
    latents, cond = torch.randn(1, 21, 8), torch.randn(2, 6, 20)
    with torch.no_grad():
        expected = ref_sampler.sample_velocity(
            reference, latents, cond, steps=steps, guidance_scale=guidance_scale, training_timesteps=1000
        ).numpy()
    actual = sample_velocity(
        port, array(latents), array(cond), steps=steps, guidance_scale=guidance_scale, training_timesteps=1000
    )
    assert np.abs(expected - np.array(actual)).max() < 2e-4 * max(1.0, np.abs(expected).max())


@pytest.mark.parametrize("size", [5, 64, 127, 253])
def test_interpolate_nearest(size):
    grid = torch.randn(size, size, size)
    scale_factor = (2 * size - 1) / size
    expected = torch.nn.functional.interpolate(grid[None, None], scale_factor=scale_factor, mode="nearest")[0, 0]
    actual = mesh_mlx._interpolate_nearest(grid.numpy(), scale_factor)
    assert actual.shape == (2 * size - 1,) * 3
    assert np.array_equal(expected.numpy(), actual)


@pytest.mark.parametrize("radius", [1, 2])
def test_dilate_and_surface_band(radius):
    torch.manual_seed(radius)
    grid = torch.randn(17, 17, 17).tanh() * 1.2
    band = ref_mesh._surface_band(grid, 0.0, 0.95)
    assert np.array_equal(band.numpy(), mesh_mlx._surface_band(grid.numpy(), 0.0, 0.95))
    mask = torch.rand(23, 23, 23) > 0.97
    expected = ref_mesh._dilate(mask.float(), radius) > 0
    assert np.array_equal(expected.numpy(), mesh_mlx._dilate(mask.numpy(), radius))


@pytest.mark.parametrize("resolution, min_resolution", [(64, 15), (48, 20), (32, 30)])
def test_surface_grid(tmp_path, resolution, min_resolution):
    """Coarse lattice, the refinement levels (bins, regions, batches) and the extracted mesh."""
    reference, port = build(ref_decoder.ShapeVAEDecoder, decoder_mlx.ShapeVAEDecoder, DECODER, tmp_path, scale=0.2)
    options = dict(
        resolution=resolution, min_resolution=min_resolution, tiles_per_axis=4, query_budget=300, spatial_bins=3,
        bounds=1.01, band_width=0.95, iso_level=0.0,
    )
    torch.manual_seed(4)
    latents = torch.randn(1, 40, 8)
    with torch.no_grad():
        features = reference(latents)
        expected = ref_mesh.SurfaceGrid(**options).sample(reference.field, features).numpy()
    grid = mesh_mlx.SurfaceGrid(**options)
    actual = grid.sample(port.field, array(features))
    assert expected.shape == actual.shape
    assert np.abs(expected - actual).max() < 2e-4
    if (expected > 0).any() and (expected < 0).any():
        reference_mesh = ref_mesh.SurfaceGrid(**options).extract(torch.from_numpy(actual))
        mesh = grid.extract(actual)
        assert np.array_equal(reference_mesh.faces, mesh.faces)
        assert np.array_equal(reference_mesh.vertices, mesh.vertices)
        cleaned, reference_cleaned = mesh.clean(), reference_mesh.clean()
        assert np.array_equal(cleaned.faces, reference_cleaned.faces)
