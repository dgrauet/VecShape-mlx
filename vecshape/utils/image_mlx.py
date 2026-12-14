"""Prepare the foreground image used for conditioning."""

from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BackgroundRemover:
    """Foreground segmentation used for reference images."""

    def __init__(self, config, local_files_only=False):
        # MLX: BiRefNet is the community port shipped in mlx-vlm. It reads the original checkpoint
        # of "ZhengPeng7/BiRefNet", the model the reference loads with
        # AutoModelForImageSegmentation(trust_remote_code=True).
        from huggingface_hub import hf_hub_download
        from mlx_vlm.models.idol.birefnet import BiRefNet

        path = hf_hub_download(
            "ZhengPeng7/BiRefNet", "model.safetensors", revision=config.get("mask_revision"),
            local_files_only=local_files_only,
        )
        self.model = BiRefNet()
        weights = self.model.sanitize(mx.load(path))
        # The checkpoint also holds the training-only supervision heads, which inference never runs.
        names = {name for name, _ in tree_flatten(self.model.parameters())}
        if names - weights.keys():
            raise ValueError(f"BiRefNet checkpoint misses {sorted(names - weights.keys())[:5]}")
        self.model.load_weights([(name, weights[name]) for name in names])
        self.model.eval()
        mx.eval(self.model.parameters())
        self.mask_size = config.get("mask_size", 1024)

    def transform(self, rgb):
        # torchvision Resize((mask_size, mask_size)), ToTensor and Normalize on a PIL image.
        pixels = np.asarray(rgb.resize((self.mask_size, self.mask_size), Image.BILINEAR), dtype=np.uint8)
        pixels = pixels.astype(np.float32) / 255
        return mx.array((pixels - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32))

    def __call__(self, image):
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        # MLX: channels-last batch.
        batch = self.transform(rgb)[None]
        # MLX: the reference runs this pass under torch.autocast(float16), a per-op mix of float16
        # and float32 that MLX cannot reproduce; the model runs in float32 here.
        # The mlx-vlm model applies the final sigmoid itself.
        alpha = np.array(self.model(batch)[0, :, :, 0].astype(mx.float32))
        mx.clear_cache()
        # torchvision ToPILImage: mul(255).byte()
        mask = Image.fromarray((alpha * np.float32(255)).astype(np.uint8)).resize(rgb.size)
        rgb.putalpha(mask)
        return rgb


def prepare_image(source, config, remove_background):
    if isinstance(source, Image.Image):
        if source.mode in ("RGBA", "LA") or "transparency" in source.info:
            pixels = cv2.cvtColor(np.asarray(source.convert("RGBA")), cv2.COLOR_RGBA2BGRA)
        else:
            pixels = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        pixels = cv2.imread(str(Path(source)), cv2.IMREAD_UNCHANGED)
        if pixels is None:
            raise ValueError(f"Cannot read image: {source}")
    if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4):
        raise ValueError("Expected an RGB or RGBA image")
    if pixels.shape[-1] == 3:
        if pixels.dtype != np.uint8:
            raise ValueError("RGB foreground segmentation requires an 8-bit image")
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        # The original RGB input path kept the segmenter's RGB channel order here.
        pixels = np.asarray(remove_background(Image.fromarray(rgb)))

    alpha = pixels[..., 3]
    rows, cols = np.nonzero(alpha.astype(np.uint8, copy=False))
    if rows.size >= 0.001 * alpha.size:
        pixels = pixels[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    coverage = pixels[..., 3:] / 255.0
    composite = (255 * (1 - coverage) + pixels[..., :3] * coverage).astype(pixels.dtype)
    rgb = Image.fromarray(cv2.cvtColor(composite.astype(np.uint8, copy=False), cv2.COLOR_BGR2RGB))
    side = max(rgb.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    canvas_size = config.get("canvas_size", 1024)
    image = canvas.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)
    # torchvision ToTensor on a PIL image: [1, 3, H, W] float32 in [0, 1].
    return mx.array(np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32) / 255)[None]
