"""Single-image Stage 1 inference from a Hugging Face model repository."""

from os import environ
from pathlib import Path

import mlx.core as mx
from huggingface_hub import constants, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from .models.checkpoint_mlx import load_model, read_config
from .models.decoder_mlx import ShapeVAEDecoder
from .models.image_encoder_mlx import DINOv2FeatureExtractor
from .models.vecset_dit_mlx import VecSetDiT
from .schedulers.velocity_prediction_sampler_mlx import sample_velocity
from .utils.image_mlx import BackgroundRemover, prepare_image
from .utils.mesh_mlx import Mesh, SurfaceGrid

# MLX: the converted weights (mlx-forge pack). The upstream repository layout
# ("wushuang98/VecShape", FP32 safetensors) loads as well.
DEFAULT_MODEL_ID = "dgrauet/vecshape-mlx"
# MLX: the dtype of the reference's torch.autocast("cuda", torch.float16).
AUTOCAST_DTYPE = mx.float16
# MLX: bound on the allocator's buffer cache in low-RAM mode.
CACHE_LIMIT = 2 * 2**30


class Generator:
    """MLX: stands for torch.Generator. It does not draw the numbers torch draws from the same seed."""

    def __init__(self):
        self.key = None

    def manual_seed(self, seed):
        self.key = mx.random.key(seed)
        return self

    def randn(self, shape, dtype):
        if self.key is None:
            return mx.random.normal(shape).astype(dtype)
        self.key, key = mx.random.split(self.key)
        return mx.random.normal(shape, key=key).astype(dtype)


class VecShapePipeline:
    def __init__(self, repo, *, revision, local_files_only, dtype=AUTOCAST_DTYPE, low_ram=False):
        local = Path(repo).expanduser()
        self.repo = local if local.is_dir() else str(repo)
        self.revision = revision
        self.local_files_only = local_files_only or constants.HF_HUB_OFFLINE
        # MLX: no autocast context; the autocast dtype is a property of the pipeline.
        self.dtype = dtype
        # MLX: no counterpart in the reference. Streams the DiT blocks from the disk, bounds the buffer
        # cache and drops the image models once the image is encoded. The arithmetic is unchanged.
        self.low_ram = low_ram
        try:
            config = self._read_config("config.json")
        except (FileNotFoundError, EntryNotFoundError):
            config = {}
        index = self._read_config(config.get("model_index", "model_index.json"))
        dit_dir, vae_dir = index["dit"], index["vae_decoder"]
        # MLX: an mlx-forge pack keeps `<component>.safetensors` and `<component>_config.json` at
        # its root and lists them under "components"; upstream uses `<component>/` folders.
        if "components" in config:
            files = {name: (f"{name}_config.json", f"{name}.safetensors") for name in (dit_dir, vae_dir)}
        else:
            files = {name: (f"{name}/config.json", f"{name}/model.safetensors") for name in (dit_dir, vae_dir)}
        vae = self._read_config(files[vae_dir][0])
        # Linear weights in the autocast dtype, normalization weights in FP32 (as the reference casts them).
        self.dit = load_model(
            VecSetDiT, self._read_config(files[dit_dir][0]), self._model_file(files[dit_dir][1]), dtype,
            low_ram=low_ram,
        )
        # MLX: the reference keeps the decoder in FP32 and lets autocast cast its Linear weights on
        # every call; they are cast once here.
        self.decoder = load_model(ShapeVAEDecoder, vae["architecture"], self._model_file(files[vae_dir][1]), dtype)
        self.grid = SurfaceGrid(**vae["mesh"])
        self.latent_scale = vae["latent_scale"]
        self.latent_shift = vae["latent_shift"]
        self.sampling = index["sampling"]
        self.vision = index["conditioning"]
        self.image_encoder = None
        self._remover = None

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path=None, *, revision=None,
        local_files_only=False, low_ram=False,
    ):
        """Load from a Hugging Face model ID or a directory with per-component safetensors."""
        if pretrained_model_name_or_path is None:
            pretrained_model_name_or_path = environ.get("VECSHAPE_MLX_WEIGHTS_DIR", DEFAULT_MODEL_ID)
        return cls(
            pretrained_model_name_or_path, revision=revision, local_files_only=local_files_only, low_ram=low_ram
        )

    def _model_file(self, filename):
        if isinstance(self.repo, Path):
            return self.repo / filename
        return Path(hf_hub_download(
            self.repo, filename, revision=self.revision, local_files_only=self.local_files_only
        ))

    def _read_config(self, filename):
        return read_config(self._model_file(filename))

    def to(self, device):
        """MLX: unified memory, nothing to move. Kept so reference call sites run unchanged."""
        return self

    def remove_background(self, image):
        """Return the full-size RGBA foreground used for image conditioning."""
        if self._remover is None:
            self._remover = BackgroundRemover(self.vision, local_files_only=self.local_files_only)
        return self._remover(image)

    def __call__(
        self, image, *, num_latents=None, num_inference_steps=None, guidance_scale=None, seed=None,
        target_faces=None, generator=None,
    ) -> Mesh:
        """MLX: `generator` supplies the initial noise (`randn(shape, dtype)`); `seed` builds one."""
        if num_latents is None:
            num_latents = self.sampling["num_latents"]
        if num_inference_steps is None:
            num_inference_steps = self.sampling["steps"]
        if guidance_scale is None:
            guidance_scale = self.sampling["guidance_scale"]
        if type(num_latents) is not int or num_latents < 1:
            raise ValueError("num_latents must be a positive integer")
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        if target_faces is not None and (not isinstance(target_faces, int) or target_faces < 10000):
            raise ValueError("target_faces must be an integer of at least 10000")
        if self.low_ram:
            mx.set_cache_limit(CACHE_LIMIT)
        if self.image_encoder is None:
            self.image_encoder = DINOv2FeatureExtractor(
                self.vision["model"], self.vision.get("revision"), self.vision["image_size"], self.local_files_only,
                self.dtype,
            )
        if generator is None:
            generator = Generator()
            if seed is not None:
                generator.manual_seed(seed)
        pixels = prepare_image(image, self.vision, self.remove_background)
        cond = self.image_encoder(pixels)
        if self.low_ram:
            # MLX: the image models are loaded again for the next image.
            self.image_encoder = self._remover = None
            mx.clear_cache()
        shape = (1, num_latents, self.dit.latent_dim)
        latents = generator.randn(shape, mx.float32)
        latents = sample_velocity(
            self.dit, latents, cond, steps=num_inference_steps, guidance_scale=guidance_scale,
            training_timesteps=self.sampling["training_timesteps"],
        )
        shape_features = self.decoder((1.0 / self.latent_scale) * latents + self.latent_shift)
        mx.eval(shape_features)
        # MLX: release the buffers of the sampling loop before the grid queries.
        mx.clear_cache()
        volume = self.grid.sample(self.decoder.field, shape_features)
        mesh = self.grid.extract(volume)
        return mesh.clean(target_faces)
