"""Image preparation and the DINOv2 feature extractor against the reference (float32, CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

import mlx.core as mx  # noqa: E402
from _reference import import_reference  # noqa: E402
from PIL import Image  # noqa: E402

from vecshape.models import image_encoder_mlx  # noqa: E402
from vecshape.utils.image_mlx import prepare_image  # noqa: E402

ref_image = import_reference("utils.image")
ref_encoder = import_reference("models.image_encoder")


def cutout(width, height, seed=0, empty=False):
    rng = np.random.default_rng(seed)
    rgba = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
    yy, xx = np.mgrid[:height, :width]
    inside = ((xx - width * 0.45) / (width * 0.3)) ** 2 + ((yy - height * 0.55) / (height * 0.35)) ** 2 < 1
    rgba[..., 3] = np.where(inside, rgba[..., 3] | 1, 0)
    if empty:
        rgba[..., 3] = 0
    return Image.fromarray(rgba, "RGBA")


def remover(image):
    """Deterministic stand-in for the segmenter: the test is about the code around it."""
    rgba = image.convert("RGBA")
    alpha = np.zeros((image.height, image.width), dtype=np.uint8)
    alpha[image.height // 5 : -image.height // 4, image.width // 3 : -image.width // 6] = 200
    rgba.putalpha(Image.fromarray(alpha))
    return rgba


@pytest.mark.parametrize("size, empty", [((300, 200), False), ((200, 333), False), ((64, 48), True)])
@pytest.mark.parametrize("source", ["pil", "png", "rgb", "jpg"])
def test_prepare_image(tmp_path, size, empty, source):
    image = cutout(*size, empty=empty)
    config = {"canvas_size": 256}
    if source == "png":
        image.save(tmp_path / "image.png")
        image = tmp_path / "image.png"
    elif source == "rgb":
        image = image.convert("RGB")
    elif source == "jpg":
        image.convert("RGB").save(tmp_path / "image.jpg")
        image = tmp_path / "image.jpg"
    expected = ref_image.prepare_image(image, "cpu", config, remover).numpy()
    actual = np.array(prepare_image(image, config, remover))
    assert expected.shape == actual.shape == (1, 3, 256, 256)
    assert np.array_equal(expected, actual)


@pytest.fixture(scope="module")
def tiny_dinov2(tmp_path_factory):
    from transformers import Dinov2Config, Dinov2Model

    config = Dinov2Config(
        hidden_size=64, num_hidden_layers=3, num_attention_heads=4, mlp_ratio=4, patch_size=14, image_size=56,
    )
    torch.manual_seed(0)
    model = Dinov2Model(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.1 + (1.0 if parameter.ndim == 1 else 0.0))
    path = tmp_path_factory.mktemp("dinov2")
    model.save_pretrained(path)
    return path


@pytest.mark.parametrize("source", [56, 200, 131])
def test_dinov2_feature_extractor(tiny_dinov2, source):
    """Antialiased resize, normalization, the backbone and the zero unconditional tokens."""
    pixels = np.random.default_rng(1).random((1, 3, source, source), dtype=np.float32)
    reference = ref_encoder.DINOv2FeatureExtractor(tiny_dinov2, None, 56, True)
    with torch.inference_mode():
        expected = reference(torch.from_numpy(pixels)).numpy()
    port = image_encoder_mlx.DINOv2FeatureExtractor(tiny_dinov2, None, 56, True, mx.float32)
    actual = port(mx.array(pixels))
    assert actual.dtype == mx.float32
    assert expected.shape == actual.shape == (2, 17, 64)
    assert np.abs(expected - np.array(actual)).max() < 2e-4 * max(1.0, np.abs(expected).max())
    assert not np.array(actual[1]).any()


def test_dinov2_autocast_dtypes(tiny_dinov2):
    """Under autocast the Linear layers run in float16, the residual stream and the output in float32."""
    port = image_encoder_mlx.DINOv2FeatureExtractor(tiny_dinov2, None, 56, True, mx.float16)
    block = port.backbone.blocks[0]
    assert block.attn.qkv.weight.dtype == mx.float16
    assert block.norm1.weight.dtype == mx.float32
    assert block.attn(block.norm1(mx.zeros((1, 17, 64)))).dtype == mx.float16
    assert port(mx.random.uniform(shape=(1, 3, 56, 56))).dtype == mx.float32
