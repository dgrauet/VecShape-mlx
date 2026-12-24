# Changelog

All notable changes of the MLX port are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The port has no version numbers of its own: changes are listed under Unreleased.

## [Unreleased]

### Added

- Native Apple MLX inference path (`VecShapePipeline` in `vecshape/pipeline_mlx.py`), from one
  image to a mesh. [MLX.md](MLX.md) lists the deviations from the PyTorch reference and the
  parity measurements.
- Low-RAM mode (`low_ram=True`) that streams the DiT blocks from the disk, with bit-identical
  forwards.

### Changed

- The upstream package `__init__.py` files tolerate an install without torch or flash_attn.
