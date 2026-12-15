# VecShape

VecShape generates a 3D mesh from a single image.

## Install

Install from the VecShape source directory using Python 3.12 and CUDA 13.0.

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install packaging ninja wheel psutil
pip install --no-build-isolation 'flash-attn>=2.7,<3'
pip install -e .
```

## Inference

```python
from vecshape import VecShapePipeline

pipeline = VecShapePipeline.from_pretrained("wushuang98/VecShape").to("cuda")
mesh = pipeline(
    image="input.png",
    num_latents=4096,
    num_inference_steps=50,
    guidance_scale=5.0,
)
mesh.save_obj("output.obj")
```

`from_pretrained` also accepts a local model directory. The pipeline uses BiRefNet to segment RGB images and uses the supplied alpha channel for RGBA images. Adjust `num_latents` to choose the latent count. Mesh simplification is disabled by default.

## Apple Silicon (MLX)

This fork adds an MLX port for Apple-Silicon Macs, next to the PyTorch code (`*_mlx.py` files, upstream files untouched). It needs neither PyTorch, CUDA nor flash-attn.

```bash
pip install -r requirements_mlx.txt
```

```python
from vecshape.pipeline_mlx import VecShapePipeline

pipeline = VecShapePipeline.from_pretrained()  # dgrauet/vecshape-mlx
mesh = pipeline(image="input.png", seed=0)
mesh.save_obj("output.obj")
```

`from_pretrained` also accepts a local directory (the MLX pack or the upstream layout), and `VECSHAPE_MLX_WEIGHTS_DIR` overrides the default. The arguments of the call are those of the reference pipeline. `from_pretrained(..., low_ram=True)` streams the DiT blocks from the disk and bounds the buffer cache: same result, a third of the memory during sampling. A seed does not reproduce the mesh PyTorch generates from the same seed. To use the package from another project without the PyTorch dependencies of `setup.py`: `pip install --no-deps git+https://github.com/dgrauet/VecShape-mlx.git`.

[MLX.md](MLX.md) lists every difference from the reference and what was measured against it.

## Acknowledgements

We thank [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet), [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), and [FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM) for sharing their work.
