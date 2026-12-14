import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx import nn

# MLX: the DINOv2 ViT and the antialiased resize are the community ports shipped in mlx-vlm.
# `Model` stands for transformers' `Dinov2Model` and reads the original Hugging Face checkpoint.
from mlx_vlm.models.dinov2 import Model, ModelConfig
from mlx_vlm.models.interpolate import resize_bilinear_nhwc

from ..utils.image_mlx import IMAGENET_MEAN, IMAGENET_STD
from .vecset_dit_mlx import LayerNorm, Linear


class DINOv2FeatureExtractor(nn.Module):
    def __init__(self, model_name_or_path, revision, image_size, local_files_only, dtype=mx.float16):
        """MLX: `dtype` is the autocast dtype of the reference pipeline (no autocast in MLX)."""
        super().__init__()
        self.image_size = image_size
        path = Path(model_name_or_path).expanduser()
        if not path.is_dir():
            path = Path(
                snapshot_download(
                    str(model_name_or_path), allow_patterns=["config.json", "model.safetensors"],
                    revision=revision, local_files_only=local_files_only,
                )
            )
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.backbone = Model(ModelConfig.from_dict(config))
        self.backbone.load_weights(list(self.backbone.sanitize(mx.load(str(path / "model.safetensors"))).items()))
        # MLX: autocast emulation. Under torch.autocast the float32 backbone runs its convolution and
        # Linear layers in the autocast dtype, its LayerNorms in float32, and keeps a float32
        # residual stream (the float32 layer scales promote every branch back).
        width, eps = config["hidden_size"], config.get("layer_norm_eps", 1e-6)
        modules = [self.backbone, *self.backbone.blocks]
        for module in modules:
            for name in ("norm", "norm1", "norm2"):
                if name in module:
                    norm = LayerNorm(width, eps=eps)
                    norm.weight, norm.bias = module[name].weight, module[name].bias
                    setattr(module, name, norm)
        for block in self.backbone.blocks:
            for parent, name in ((block.attn, "qkv"), (block.attn, "proj"), (block.mlp, "fc1"), (block.mlp, "fc2")):
                source = parent[name]
                linear = Linear(source.weight.shape[1], source.weight.shape[0])
                linear.weight, linear.bias = source.weight.astype(dtype), source.bias.astype(dtype)
                setattr(parent, name, linear)
        projection = self.backbone.patch_embed.proj
        projection.weight, projection.bias = projection.weight.astype(dtype), projection.bias.astype(dtype)
        self.eval()
        mx.eval(self.parameters())

    def __call__(self, image):
        # MLX: convolutions are channels-last.
        pixels = image.transpose(0, 2, 3, 1)
        pixels = resize_bilinear_nhwc(pixels, (self.image_size, self.image_size), antialias=True)
        pixels = (pixels - mx.array(IMAGENET_MEAN, dtype=pixels.dtype)) / mx.array(IMAGENET_STD, dtype=pixels.dtype)
        pixels = pixels.astype(self.backbone.patch_embed.proj.weight.dtype)
        cond = self.backbone(pixels)["last_hidden_state"].astype(image.dtype)
        uncond = mx.zeros_like(cond)
        cond = mx.concatenate((cond, uncond), axis=0)
        mx.eval(cond)
        return cond
