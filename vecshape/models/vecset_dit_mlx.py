"""Image-conditioned diffusion transformer for vecset shape tokens."""

import math

import mlx.core as mx
from mlx import nn


def flash_attn_func(q, k, v):
    """q [B, N, H, D], k and v [B, M, H, D] -> [B, N, H, D].

    MLX: flash_attn is a CUDA extension; same attention, same 1/sqrt(D) scale.
    """
    out = mx.fast.scaled_dot_product_attention(
        q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3), scale=q.shape[-1] ** -0.5
    )
    return out.transpose(0, 2, 1, 3)


class Linear(nn.Linear):
    """MLX: nn.Linear as it runs under torch.autocast: the input is cast to the weight dtype."""

    def __call__(self, x):
        return super().__call__(x.astype(self.weight.dtype))


class LayerNorm(nn.Module):
    """MLX: nn.LayerNorm as it runs under torch.autocast: computed and returned in float32."""

    def __init__(self, dims, eps):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.bias = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.layer_norm(
            x.astype(mx.float32), self.weight.astype(mx.float32), self.bias.astype(mx.float32), self.eps
        )


class RMSNorm(nn.Module):
    """MLX: nn.RMSNorm as it runs under torch.autocast: computed and returned in float32."""

    def __init__(self, dims, eps):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.eps)


class MLP(nn.Sequential):
    def __init__(self, width, ratio):
        hidden = int(width * ratio)
        super().__init__(Linear(width, hidden), nn.GELU(), Linear(hidden, width))


class Timesteps(nn.Module):
    def __init__(
        self, num_channels: int, downscale_freq_shift: float = 0.0, scale: int = 1, max_period: int = 10000
    ):
        super().__init__()
        self.num_channels = num_channels
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale
        self.max_period = max_period

    def __call__(self, timesteps):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
        embedding_dim = self.num_channels
        half_dim = embedding_dim // 2
        exponent = -math.log(self.max_period) * mx.arange(start=0, stop=half_dim, dtype=mx.float32)
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = mx.exp(exponent)
        emb = timesteps[:, None].astype(mx.float32) * emb[None, :]
        emb = self.scale * emb
        emb = mx.concatenate([mx.sin(emb), mx.cos(emb)], axis=-1)
        if embedding_dim % 2 == 1:
            emb = mx.pad(emb, ((0, 0), (0, 1)))
        return emb


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size, frequency_embedding_size, max_period=10000):
        super().__init__()
        self.mlp = nn.Sequential(
            Linear(hidden_size, frequency_embedding_size, bias=True),
            nn.GELU(),
            Linear(frequency_embedding_size, hidden_size, bias=True),
        )
        self.time_embed = Timesteps(hidden_size, max_period=max_period)

    def __call__(self, t):
        t_freq = self.time_embed(t).astype(self.mlp.layers[0].weight.dtype)
        t = self.mlp(t_freq)
        t = mx.expand_dims(t, axis=1)
        return t


class Attention(nn.Module):
    def __init__(self, width, heads, context_width, eps):
        super().__init__()
        self.heads = heads
        self.channels = width // heads
        self.query = Linear(width, width, bias=False)
        self.key = Linear(context_width, width, bias=False)
        self.value = Linear(context_width, width, bias=False)
        self.query_norm = RMSNorm(self.channels, eps=eps)
        self.key_norm = RMSNorm(self.channels, eps=eps)
        self.output = Linear(width, width)

    def unpack(self, *projections):
        # This checkpoint interleaves streams inside each head after concatenation.
        packed = mx.concatenate(projections, axis=-1)
        packed = packed.reshape(*packed.shape[:-1], self.heads, -1)
        return mx.split(packed, packed.shape[-1] // self.channels, axis=-1)

    def __call__(self, x, c=None):
        query = self.query(x)
        if c is None:
            query, key, value = self.unpack(query, self.key(x), self.value(x))
        else:
            query = query.reshape(*query.shape[:-1], self.heads, self.channels)
            key, value = self.unpack(self.key(c), self.value(c))
        query = self.query_norm(query).astype(value.dtype)
        key = self.key_norm(key).astype(value.dtype)
        return self.output(flash_attn_func(query, key, value).flatten(2))


class VecSetDiTBlock(nn.Module):
    def __init__(self, width, heads, context_width, ratio, eps, skip_connection):
        super().__init__()
        self.skip_linear = None
        if skip_connection:
            self.skip_linear = Linear(width * 2, width)
            self.skip_norm = LayerNorm(width, eps=eps)
        self.norm0 = LayerNorm(width, eps=eps)
        self.norm1 = LayerNorm(width, eps=eps)
        self.norm2 = LayerNorm(width, eps=eps)
        self.self_attn = Attention(width, heads, width, eps)
        self.cross_attn = Attention(width, heads, context_width, eps)
        self.ff = MLP(width, ratio)

    def __call__(self, x, c, skip_value=None):
        if self.skip_linear is not None:
            x = self.skip_linear(mx.concatenate((skip_value, x), axis=-1))
            x = self.skip_norm(x)
        x = x + self.self_attn(self.norm0(x))
        x = x + self.cross_attn(self.norm1(x), c)
        return x + self.ff(self.norm2(x))


class VecSetDiT(nn.Module):
    def __init__(
        self, latent_dim, width, context_width, heads, depth, mlp_ratio, norm_eps=1e-6, time_period=10000
    ):
        super().__init__()
        if width % heads or width % 2:
            raise ValueError("DiT width must be even and divisible by heads")
        self.latent_dim = latent_dim
        self.midpoint = depth // 2
        self.x_embedder = Linear(latent_dim, width)
        self.t_embedder = TimestepEmbedder(width, int(width * mlp_ratio), max_period=time_period)
        self.layers = [
            VecSetDiTBlock(width, heads, context_width, mlp_ratio, norm_eps, skip_connection=i > self.midpoint)
            for i in range(depth)
        ]
        self.output_norm = LayerNorm(width, eps=norm_eps)
        self.out_proj = Linear(width, latent_dim)
        # MLX: set by the loader in low-RAM mode (checkpoint_mlx.BlockStreamer).
        self._streamer = None

    def __call__(self, x, time, condition):
        t = self.t_embedder(time)
        x = mx.concatenate((t, self.x_embedder(x)), axis=1)
        skip_value_list = []
        for index, layer in enumerate(self.layers):
            skip_value = skip_value_list.pop() if index > self.midpoint else None
            x = layer(x, condition, skip_value=skip_value)
            # MLX: evaluate block by block (lazy graph, Metal command-buffer budget).
            mx.eval(x)
            # MLX: low-RAM mode frees the weights of the block; they are read again at the next forward.
            if self._streamer is not None:
                self._streamer.release(index)
            if index < self.midpoint:
                skip_value_list.append(x)
        return self.out_proj(self.output_norm(x)[:, 1:])
