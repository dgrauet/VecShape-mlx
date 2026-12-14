try:
    from .pipeline import VecShapePipeline
    from .utils.mesh import Mesh
except ImportError as error:
    # MLX: the Apple-Silicon install has no torch or flash_attn (vecshape.models then exports
    # nothing); use vecshape.pipeline_mlx.
    if error.name not in ("torch", "torchvision", "flash_attn", "vecshape.models"):
        raise

__all__ = ["Mesh", "VecShapePipeline"]
