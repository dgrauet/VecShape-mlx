try:
    from .decoder import ShapeVAEDecoder
    from .vecset_dit import VecSetDiT
except ModuleNotFoundError as error:
    # MLX: the Apple-Silicon install has no torch or flash_attn; use the *_mlx modules.
    if error.name not in ("torch", "flash_attn"):
        raise

__all__ = ["VecSetDiT", "ShapeVAEDecoder"]
