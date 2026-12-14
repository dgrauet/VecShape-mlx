try:
    from .velocity_prediction_sampler import sample_velocity
except ModuleNotFoundError as error:
    # MLX: the Apple-Silicon install has no torch; use .velocity_prediction_sampler_mlx.
    if error.name != "torch":
        raise

__all__ = ["sample_velocity"]
