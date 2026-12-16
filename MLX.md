# MLX port notes

The MLX port mirrors the PyTorch reference file by file: every `*_mlx.py` sits next to the upstream file it ports and keeps its classes, methods and call order. This page lists what is ported, every place where the port differs from the reference, and what was measured against the reference.

## Scope

| Reference unit | MLX counterpart | Checked against |
| --- | --- | --- |
| `vecshape/pipeline.py` `VecShapePipeline` | `pipeline_mlx.py` | pipeline gate (below) |
| `vecshape/schedulers/velocity_prediction_sampler.py` `sample_velocity` | `velocity_prediction_sampler_mlx.py` | reference function |
| `vecshape/models/vecset_dit.py` `VecSetDiT`, blocks, attention, timestep embedding | `vecset_dit_mlx.py` | reference classes, random weights; released weights in the gate |
| `flash_attn.flash_attn_func` (CUDA extension) | `mx.fast.scaled_dot_product_attention` in `vecset_dit_mlx.py` | reference classes over a torch stand-in for flash_attn |
| `vecshape/models/decoder.py` `ShapeVAEDecoder`, `GeoDecoder`, `attend_region` | `decoder_mlx.py` | reference classes |
| `vecshape/models/checkpoint.py` `load_model` | `checkpoint_mlx.py` | strict load of every tensor |
| `vecshape/models/image_encoder.py` `DINOv2FeatureExtractor` | `image_encoder_mlx.py` | reference class |
| `transformers.Dinov2Model` | mlx-vlm `mlx_vlm.models.dinov2.Model` | transformers class, random weights; released weights in the gate |
| torchvision `resize(antialias=True)` | mlx-vlm `resize_bilinear_nhwc(antialias=True)` | reference class |
| `vecshape/utils/image.py` `prepare_image` | `image_mlx.py` (same cv2 / PIL calls) | reference function, exact |
| `vecshape/utils/image.py` `BackgroundRemover` (BiRefNet, remote code) | `image_mlx.py` over mlx-vlm `BiRefNet` | reference class in float32, 3 images (see Not verified) |
| `vecshape/utils/mesh.py` `SurfaceGrid`, `Mesh` | `mesh_mlx.py` (numpy bookkeeping, MLX field queries) | reference class |

## Deviations from the reference

Each one is marked in the code with a comment starting with `MLX:`.

**No such op in MLX**

- `flash_attn_func` → `mx.fast.scaled_dot_product_attention`, same `1/sqrt(D)` scale.
- `topk(...).indices` in `attend_region` → the first indices of a descending argsort. On an exact tie the selected keys may differ.
- `F.max_pool3d` on 0/1 masks → a separable boolean dilation; `F.interpolate(mode="nearest")` → torch's index rule in numpy (checked bit for bit at the sizes the pipeline uses).
- The lattice bookkeeping of `SurfaceGrid` (masks, `where`, bins, sort, scatter) runs in numpy on the CPU.
- `labels.sort()` → a stable argsort. torch leaves the order of equal labels to the device, and that order decides which points of a region sample the keys (every `fine_stride`-th); torch's CPU sort gives the stable order, a CUDA run may not.
- The in-place, chunked GELU of the no-grad branch of `GeoDecoder.forward` → `ff` applied whole (elementwise function; the training branch is not ported).
- `nn.Sequential` parameter names (`ff.0.weight`) are mapped to MLX's `ff.layers.0.weight` at load time.
- `torch.Generator` → `pipeline_mlx.Generator` (MLX key splitting). **A seed does not give the noise torch gives**, so a seed does not reproduce the reference's mesh.

**No autocast in MLX**

The reference runs the encoder, the denoiser, the decoder and the field under `torch.autocast("cuda", float16)`. The port makes the same casts explicitly:

- `Linear` casts its input to its weight dtype; `LayerNorm` and `RMSNorm` compute and return float32. Residual streams then promote as in torch: the DiT stream is float16 up to the midpoint and float32 after the first `skip_norm`; the decoder stream stays float16.
- The decoder checkpoint is float32 and autocast casts its Linear weights on every call; the port casts them once at load.
- `attend_region`: the key-selection matmul runs in the autocast dtype, as autocast makes it. The mean of the correlations that ranks the keys is accumulated in float32 and rounded to float16, as torch's `mean` does; a float16 accumulation overflows to `inf` on the released weights (correlations near 1000, up to 200 sampled queries) and loses whole regions of the surface.
- DINOv2: the patch convolution and the Linear layers run in float16, the LayerNorms and the residual stream in float32. The attention softmax runs in float16 inside `scaled_dot_product_attention`, where autocast runs it in float32.
- Sampler: the float32 timestep and step size enter MLX expressions as Python floats (a float32 MLX array, 0-d included, would promote the float16 latents, which torch's 0-d tensors do not).
- `BackgroundRemover`: the reference runs BiRefNet under `torch.autocast(float16)`, a per-op mix MLX cannot reproduce; the MLX model runs in float32.

**Framework constraints**

- `mx.eval` after each DiT block, each sampling step and each batch of field queries (lazy graph, Metal command-buffer budget).
- No device moves: `VecShapePipeline.to()` is a no-op, the models are not offloaded between phases, and `_active` has no counterpart.

**Low-RAM mode**

`VecShapePipeline.from_pretrained(..., low_ram=True)` has no counterpart in the reference. It changes where the weights live, not the arithmetic: `checkpoint_mlx.BlockStreamer` gives each DiT block new lazy weights as soon as its output is evaluated, so the block is freed and read again from the disk at the next forward; the allocator's buffer cache is bounded to 2 GB; the image encoder and the background remover are dropped once the image is encoded and loaded again for the next image.

**Weights and models**

- The default model is the mlx-forge pack (`<component>.safetensors` + `<component>_config.json` at the root); the upstream layout loads too.
- DINOv2 and BiRefNet are the mlx-vlm ports, reading the original checkpoints (`facebook/dinov2-large`, `ZhengPeng7/BiRefNet`).

## Validation

The oracle is always the reference code, executed: the upstream Python runs unmodified on the CPU (`tests/parity/_reference.py`), with `flash_attn` replaced by a stand-in on torch's `scaled_dot_product_attention` and nothing else changed.

### Unit level (`pytest tests`, 53 tests, float32, random weights unless noted)

| Unit | Result |
| --- | --- |
| `VecSetDiT` forward, depth 5 and 6 (odd and even midpoint), batch 1 and 2 | max abs < 1e-4 × output scale |
| State-dict names, pack prefix, Linear / norm dtype policy | every reference key covered, strict |
| `ShapeVAEDecoder` and `GeoDecoder` field, coarse and region branches | max abs < 1e-4 × output scale |
| `attend_region` in float16 with correlations whose float16 sum overflows | max abs < 5e-2 against the reference in float16 on the CPU (regression test of the mean accumulation; 3.8 without it) |
| `sample_velocity`, 4 settings (with and without CFG) | max abs < 2e-4 × output scale |
| `_interpolate_nearest` at the sizes of the pipeline (5, 64, 127, 253) | bit-identical |
| dilation and surface band | identical masks |
| `SurfaceGrid.sample`, 3 configurations, `extract` and `Mesh.clean` | volume max abs < 2e-4; identical vertices and faces from the same volume |
| `prepare_image`, 12 cases (RGB / RGBA / grey, sizes, empty alpha) with a stand-in remover | bit-identical |
| `DINOv2FeatureExtractor`, small random DINOv2, 3 source sizes | max abs < 2e-4 × output scale |

### Pipeline level (`tests/parity/compare_pipeline_pytorch.py`)

Reference pipeline and MLX pipeline on the same RGBA cut-out, the same injected noise, the released weights, at the production settings: 4096 latents, 50 steps, guidance 5.0, grid 505³. The reference runs on the CPU in float32 (autocast disabled). Relative error is `‖mlx − ref‖ / ‖ref‖`.

**Each unit on the reference's recorded inputs** (`--teacher-forced`: no error carried from one step to the next)

| Unit | MLX float32 | MLX float16 (as shipped) |
| --- | --- | --- |
| Image tokens (DINOv2-large, released weights) | 7.1e-6 | 2.7e-3 |
| Denoiser forward (float32: forwards 0, 10, 20, 25, 30, 35, 40, 45, 49; float16: 0, 25, 49) | 1.1e-6 to 1.9e-5 | 8.1e-4, 7.2e-3, 1.9e-3 |
| Decoder (shape features) | 1.7e-6 | 2.2e-3 |
| Volume 505³ from the reference's shape features | sign agreement 0.999995, mean abs 1.1e-5 | sign agreement 0.999969, mean abs 8.8e-5 |
| Mesh from that volume | 1,703,322 vs 1,703,292 vertices; nearest-vertex distance mean 0.001 cell, max 1.6 | 1,703,181 vs 1,703,292 vertices; mean 0.007 cell, max 3.9 |

**Free-running pipelines** (each side feeds its own outputs back)

| MLX dtype | Forward 0 | Forward 10 | Forward 20 | Forward 30 | Forward 49 | Volume sign agreement | Mesh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32 | 1.2e-6 | 4.6e-6 | 3.3e-3 | 2.2e-1 | 1.4e-1 | 0.9955 | 1,702,256 vs 1,703,292 vertices; nearest-vertex distance mean 0.58 cell, max 15 |
| float16 (as shipped) | 8.2e-4 | 1.7e-3 | 3.7e-2 | 3.7e-1 | 2.1e-1 | 0.9918 | 1,692,912 vs 1,703,292 vertices; mean 1.0 cell, max 31 |

**The two pipelines do not stay on the same trajectory, even in float32.** The sampling amplifies differences: the latents entering the denoiser differ by 1e-7 after the first step and by 11% after the last (float32), growing by a factor 1.5 to 4 per step between forwards 14 and 25, without a jump at any step. The reference behaves the same way: fed the latents the MLX float32 run reached at forward 25 (5.0e-3 from its own), the reference denoiser returns an output 5.5e-2 from its own, and 5.5e-4 from the MLX output. So the same noise gives a mesh of the same shape within about one grid cell on average (cell = 1/250 of the bounding box side), not the same mesh to float precision. What a float16 CUDA run of the reference would give on this noise was not measured.

The grid in float16 was also compared with the reference under `torch.autocast("cpu", float16)` on the same shape features, at grid resolution 256 (253³): sign agreement 0.999974, mean abs 4.6e-5 (the reference's own float16 vs float32: 0.999974, 8.2e-5).

### Not verified

- The reference on CUDA in float16 (its production device and dtype), and `flash_attn` itself.
- The float16 grid against the reference's float16 at the production resolution (505³): 253³ only. The float16 denoiser against the reference in float16: compared with the float32 reference only.
- `BackgroundRemover` against the reference under its float16 autocast. Against the reference in float32 on the CPU, on `54.jpg`, `69.webp` and `75.jpg` of Direct3D-V3: RGB identical, alpha within 1/255, less than 0.3% of the pixels differing. The gate itself starts from an RGBA cut-out.
- One image, one noise draw. `num_latents` other than 4096, guidance 0 at production size, `target_faces` (the same `pyfqmr` call on both sides).
- CUDA's order of equal labels in `labels.sort()` and exact ties in `topk`.

## Performance

M2 Pro, 32 GB, MLX 0.32.5, float16 pack, production settings: 18.7 s per sampling step (15.5 min for 50), 19 min for the whole call including decoding and the 505³ grid, MLX peak memory 18.0 GB. The float32 mode of the gate script needs about 32 GB and swaps on this machine.

Low-RAM mode, same machine and settings, measured inside the Direct3D-V3 MLX pipeline on `assets/input_imgs/54.jpg` of that repository (process footprint sampled every 10 s, short spikes missed): 4.1 GB instead of 13.0 GB during sampling, 11.0 GB instead of 25.6 GB during the grid queries and meshing, at the same 18.7 s per step. The final Direct3D-V3 mesh of the two runs is identical, bit for bit. `tests/test_low_ram_mlx.py` asserts bit-identical DiT forwards on a small random model. Not measured: the coarse mesh compared on its own, a machine with less memory.
