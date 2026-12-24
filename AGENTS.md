# AGENTS.md

Fork of [DreamTechAI/VecShape](https://github.com/DreamTechAI/VecShape) adding native Apple MLX inference (Apple Silicon): one image → DINOv2 tokens → VecSetDiT flow sampling → shape VAE decoder → hierarchical field queries → mesh. VecShape is the Stage 1 coarse-mesh generator of Direct3D-V3 (`dgrauet/Direct3D-V3-mlx`).

## Iso-upstream rule (hard constraint)

- **Never modify upstream PyTorch files.** MLX code lives in additive `*_mlx.py` files next to the upstream file they mirror, with the same classes, methods and call order. `tests/test_mirror_mlx.py` checks the mirror mechanically (`ast`).
- Every difference from the reference is an op substitution or a deviation marked with a comment starting with `MLX:` that gives its reason. `MLX.md` lists them all. An unmarked difference is a bug, including the ones that look like improvements.
- Reference quirks are ported as they execute.
- **The runtime dtype policy is part of the port.** The reference runs every phase under `torch.autocast("cuda", float16)`: DiT Linear weights are float16, norm weights float32, the decoder is float32 and autocast casts it per call. MLX has no autocast, so `vecset_dit_mlx.Linear` casts its input to the weight dtype and `LayerNorm`/`RMSNorm` compute and return float32; residual streams then promote exactly as in torch (the DiT stream turns float32 after the first `skip_norm`). Do not "simplify" these casts.
- Upstream files touched: `README.md` (MLX section), `.gitignore` (appended entries) and the three `__init__.py` of `vecshape`, `vecshape/models`, `vecshape/schedulers` (tolerate an install without torch / flash_attn).
- `vecshape/models/decoder_mlx.py` and `vecshape/utils/mesh_mlx.py` derive from FlashVDM-licensed code (see `NOTICE`); keep their header notices.

## Layout

- `vecshape/pipeline_mlx.py`, `vecshape/models/*_mlx.py`, `vecshape/schedulers/*_mlx.py`, `vecshape/utils/*_mlx.py`: the port.
- `flash_attn_func` → `mx.fast.scaled_dot_product_attention` (`vecset_dit_mlx.flash_attn_func`).
- DINOv2 (`mlx_vlm.models.dinov2`), the antialiased resize and BiRefNet are **reused from mlx-vlm**, reading the original Hugging Face checkpoints; do not re-port them.
- The grid bookkeeping of `mesh_mlx.py` is numpy; only the field queries run in MLX.
- `low_ram` (`checkpoint_mlx.BlockStreamer`) streams the DiT blocks from the disk. It must never change the output: `tests/test_low_ram_mlx.py` asserts bit-identical forwards.

## Weights

- Converted by mlx-forge (recipe `vecshape`): `dgrauet/vecshape-mlx` — override with `VECSHAPE_MLX_WEIGHTS_DIR`. Tensor names are the upstream `state_dict` names behind a component prefix (`dit.`, `vae_decoder.`). The upstream layout (`dit/model.safetensors`, FP32) loads too.

## Tests

```bash
# Unit + parity suites (~20 s). Parity tests skip themselves without PyTorch.
.venv/bin/python -m pytest -q tests
```

- `.venv` is a uv-managed Python 3.12 env (`uv pip install --python .venv/bin/python -r requirements_mlx.txt -r requirements_parity.txt`); it has no pip.
- `tests/parity/_reference.py` runs the **unmodified reference** on the CPU in float32 with a `flash_attn` stand-in. Expected values are never derived by hand.
- `tests/parity/compare_pipeline_pytorch.py` is the pipeline gate (same image, same injected noise, every denoiser forward, the volume and the mesh recorded). Needs the weights and ~25 GB of RAM; run manually. Results live in `MLX.md`.
- The upstream `.gitignore` ignores `/docs/`, hence `MLX.md` at the root. Only `docs/adr/` is tracked.

## Workflow

- Commit messages follow Conventional Commits. All repo content is written in English.
- `upstream` remote is fetch-only (push URL disabled).
- Run `pre-commit install` once per clone, otherwise the secret scan does not run at commit time. gitleaks covers every file; the whitespace hooks only see the port files (`files` pattern in `.pre-commit-config.yaml`), so extend the pattern when a port file has a new kind of path.

## CI and the macOS runner budget

GitHub's macOS runners are scarce (jobs can queue for hours), so the macOS jobs in
`.github/workflows/ci.yml` are a final check, not the development loop: run the full
local gate before pushing and push a pull request once it is ready, not every commit.
They run on pull requests that change code, and with the full matrix on release PRs,
weekly and on demand (`gh workflow run CI`); they are skipped on draft PRs, docs-only
changes and pushes to `main`. Policy: `.github/scripts/ci-plan.sh`.

The repository owner can replace the macOS job of a pull request by a local run: when the
head commit carries a successful `local/macos (default)` status from the owner's account,
the plan job skips it. The status comes from [mac-gate](https://github.com/dgrauet/mac-gate),
run before pushing, and is tied to the commit: each new push needs a new run. Contributors
have nothing to do: without the status, the macOS job runs as usual. The weekly run always
uses GitHub's runners.
