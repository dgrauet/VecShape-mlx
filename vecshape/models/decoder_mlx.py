"""Decode shape tokens into shape features and query their signed scalar field."""

# Region attention is adapted from FlashVDM and modified for VecShape inference.
# Source: https://github.com/Tencent-Hunyuan/FlashVDM/blob/main/flashvdm_decoder/attention_processors.py
# See NOTICE for the full FlashVDM license, attribution and scope.
# This file was changed from vecshape/models/decoder.py: it is its port to Apple MLX.

import math

import mlx.core as mx
import numpy as np
from mlx import nn

from .vecset_dit_mlx import MLP, LayerNorm, Linear, flash_attn_func


class FourierEmbedder(nn.Module):
    """Encode coordinates with sine and cosine features at the selected frequencies."""

    def __init__(
        self, num_freqs=6, logspace=True, input_dim=3, include_input=True, include_pi=True
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.out_dim = self.get_dims(input_dim)
        if logspace:
            frequencies = np.exp2(np.arange(num_freqs, dtype=np.float32))
        else:
            frequencies = np.linspace(1.0, 2.0 ** (num_freqs - 1), num_freqs, dtype=np.float32)
        if include_pi:
            frequencies = frequencies * np.float32(math.pi)
        # MLX: a non-persistent buffer; the underscore keeps it out of the parameters.
        self._frequencies = mx.array(frequencies)

    def get_dims(self, input_dim):
        features_per_dim = 2 * self.num_freqs + int(self.include_input or self.num_freqs == 0)
        return input_dim * features_per_dim

    def __call__(self, x):
        if self.num_freqs == 0:
            return x
        angles = mx.multiply(mx.expand_dims(x, -1), self._frequencies).flatten(-2)
        features = [mx.sin(angles), mx.cos(angles)]
        if self.include_input:
            features.insert(0, x)
        return mx.concatenate(features, axis=-1)


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, ratio=4, eps=1e-6):
        super().__init__()
        self.heads = heads
        self.attention_norm = LayerNorm(width, eps=eps)
        self.packed = Linear(width, 3 * width, bias=False)
        self.query_norm = LayerNorm(width // heads, eps=eps)
        self.key_norm = LayerNorm(width // heads, eps=eps)
        self.output = Linear(width, width)
        self.ff_norm = LayerNorm(width, eps=eps)
        self.ff = MLP(width, ratio)

    def __call__(self, shape_features):
        projections = self.packed(self.attention_norm(shape_features))
        projections = projections.reshape(*projections.shape[:-1], self.heads, -1)
        query, key, value = mx.split(projections, 3, axis=-1)
        attended = flash_attn_func(
            self.query_norm(query).astype(value.dtype), self.key_norm(key).astype(value.dtype), value
        )
        shape_features = shape_features + self.output(attended.flatten(2))
        return shape_features + self.ff(self.ff_norm(shape_features))


def attend_region(queries, keys, values, stride, divisor):
    # Each spatial region selects shape features independently for every attention head.
    # MLX: torch.autocast runs this matmul in the autocast dtype (the dtype of `values`).
    correlations = queries[:, ::stride].transpose(0, 2, 1, 3).astype(values.dtype) @ keys.transpose(
        0, 2, 3, 1
    ).astype(values.dtype)
    # MLX: mx.topk returns values only; the indices of the largest means come from an argsort.
    count = max(1, keys.shape[1] // divisor)
    # MLX: torch accumulates a float16 mean in float32 and rounds the result; a float16 sum of the
    # correlations overflows to inf here, which would make the selection arbitrary.
    means = correlations.astype(mx.float32).mean(axis=2).astype(correlations.dtype)
    ranks = mx.argsort(-means, axis=-1)[..., :count]
    selected = mx.broadcast_to(
        mx.expand_dims(ranks.transpose(0, 2, 1), -1), (*ranks.transpose(0, 2, 1).shape, keys.shape[-1])
    )
    keys = mx.take_along_axis(keys, selected, axis=1).astype(values.dtype)
    values = mx.take_along_axis(values, selected, axis=1)
    return flash_attn_func(queries.astype(values.dtype), keys, values)


class GeoDecoder(nn.Module):
    def __init__(
        self,
        width,
        heads,
        ratio=4,
        eps=1e-6,
        num_frequencies=8,
        readout_eps=1e-5,
        key_divisor=3,
        coarse_stride=100,
        fine_stride=50,
    ):
        super().__init__()
        self.heads = heads
        self.fourier_embedder = FourierEmbedder(num_freqs=num_frequencies, include_pi=False)
        self.key_divisor = key_divisor
        self.coarse_stride = coarse_stride
        self.fine_stride = fine_stride
        self.coordinate_input = Linear(self.fourier_embedder.out_dim, width)
        self.coordinate_norm = LayerNorm(width, eps=eps)
        self.norm0 = LayerNorm(width, eps=eps)
        self.query = Linear(width, width, bias=False)
        self.key_value = Linear(width, 2 * width, bias=False)
        self.query_norm = LayerNorm(width // heads, eps=eps)
        self.key_norm = LayerNorm(width // heads, eps=eps)
        self.output = Linear(width, width)
        self.norm1 = LayerNorm(width, eps=eps)
        self.ff = MLP(width, ratio)
        self.outlayer = nn.Sequential(LayerNorm(width, eps=readout_eps), Linear(width, 1))

    def __call__(self, xyz, shape_features, region_sizes=None, chunk_size=10000):
        features = self.coordinate_input(self.fourier_embedder(xyz).astype(shape_features.dtype))
        query = self.query(self.coordinate_norm(features))
        query = query.reshape(*query.shape[:-1], self.heads, -1)
        key_value = self.key_value(self.norm0(shape_features))
        key, value = mx.split(key_value.reshape(*key_value.shape[:-1], self.heads, -1), 2, axis=-1)
        query = self.query_norm(query)
        key = self.key_norm(key)
        if region_sizes is None:
            attended = attend_region(query, key, value, self.coarse_stride, self.key_divisor)
        else:
            attended = mx.concatenate([
                attend_region(part, key, value, self.fine_stride, self.key_divisor)
                for part in mx.split(query, np.cumsum(region_sizes)[:-1].tolist(), axis=1)
            ], axis=1)
        del query, key, value
        features = features + self.output(attended.flatten(2))
        del attended
        # MLX: inference only. The reference's no-grad branch applies the GELU of `ff` in place,
        # chunk by chunk, to reuse one buffer; the function is elementwise, so `ff` is applied whole.
        features = features + self.ff(self.norm1(features))
        return self.outlayer(features).squeeze(-1)


class ShapeVAEDecoder(nn.Module):
    def __init__(self, latent_dim, width, heads, depth, mlp_ratio=4, norm_eps=1e-6, **field_options):
        super().__init__()
        if width % heads:
            raise ValueError("Decoder width must be divisible by heads")
        self.x_embedder = Linear(latent_dim, width)
        self.transformer = nn.Sequential(*(DecoderBlock(width, heads, mlp_ratio, norm_eps) for _ in range(depth)))
        self.field = GeoDecoder(width, heads, mlp_ratio, norm_eps, **field_options)

    def __call__(self, latents):
        return self.transformer(self.x_embedder(latents))
