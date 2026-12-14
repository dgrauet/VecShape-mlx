import mlx.core as mx
import numpy as np
from tqdm import tqdm


def sample_velocity(model, latents, cond, *, steps, guidance_scale, training_timesteps):
    """Euler sampling with image-conditioned tokens first in the CFG batch."""
    sigmas = np.linspace(0, 1, steps).astype(np.float32)
    timesteps = sigmas * np.float32(training_timesteps)
    delta_sigmas = np.concatenate((sigmas[1:], np.ones(1, dtype=np.float32))) - sigmas
    use_cfg = guidance_scale > 0
    if not use_cfg:
        cond = cond[:1]
    for t, dt in tqdm(zip(timesteps, delta_sigmas), total=steps, desc="Sampling VecShape"):
        model_input = mx.concatenate((latents, latents)) if use_cfg else latents
        # MLX: the float32 scalars enter as Python floats, which take the dtype of the array they
        # meet, as torch's 0-d tensors do (a float32 MLX array would promote the float16 latents).
        timestep = mx.full((len(model_input),), float(t), dtype=latents.dtype) / training_timesteps
        velocity = model(model_input, timestep, cond)
        if use_cfg:
            v_cond, v_uncond = mx.split(velocity, 2)
            velocity = v_uncond + guidance_scale * (v_cond - v_uncond)
        latents = (latents.astype(mx.float32) + float(dt) * velocity).astype(velocity.dtype)
        # MLX: evaluate step by step (lazy graph).
        mx.eval(latents)
    return latents
