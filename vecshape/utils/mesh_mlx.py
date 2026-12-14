"""Evaluate the decoder on a nested lattice and extract its zero isosurface."""

# Grid evaluation is adapted from FlashVDM and modified for VecShape inference.
# Source: https://github.com/Tencent-Hunyuan/FlashVDM/blob/main/flashvdm_decoder/volume_decoders.py
# See NOTICE for the full FlashVDM license, attribution and scope.
# This file was changed from vecshape/utils/mesh.py: it is its port to Apple MLX.

# MLX: the lattice bookkeeping (masks, indices, sorting, scatter) runs in numpy on the CPU;
# only the field queries run in MLX.

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import trimesh
from skimage.measure import marching_cubes


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def clean(self, target_faces=None):
        """Optionally simplify to the target face count, then reverse triangle winding."""
        vertices = self.vertices.astype(np.float64)
        faces = self.faces
        if target_faces is not None and len(faces) > target_faces:
            import pyfqmr

            simplifier = pyfqmr.Simplify()
            simplifier.setMesh(vertices, faces)
            simplifier.simplify_mesh(
                target_count=target_faces, aggressiveness=5, preserve_border=True, verbose=False
            )
            vertices, faces, _ = simplifier.getMesh()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces[:, [2, 1, 0]])
        return Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))

    def save_obj(self, path):
        with Path(path).open("w", encoding="ascii") as stream:
            # Nine significant digits round-trip any float32 vertex.
            np.savetxt(stream, self.vertices, fmt="v %.9g %.9g %.9g")
            np.savetxt(stream, self.faces + 1, fmt="f %d %d %d")


def _narrow(array, axis, start, length):
    index = [slice(None)] * array.ndim
    index[axis] = slice(start, start + length)
    return array[tuple(index)]


def _surface_band(grid, level, width):
    scalar = grid.dtype.type
    sign = np.sign(grid + scalar(level))
    band = np.abs(grid) < scalar(width)
    for axis in range(3):
        length = grid.shape[axis] - 1
        crossing = _narrow(sign, axis, 0, length) != _narrow(sign, axis, 1, length)
        _narrow(band, axis, 0, length)[...] |= crossing
        _narrow(band, axis, 1, length)[...] |= crossing
    return band


def _dilate(mask, radius):
    # MLX: F.max_pool3d of a 0/1 mask with a (2 * radius + 1) window, as a separable boolean dilation.
    for axis in range(3):
        dilated = mask.copy()
        for shift in range(1, radius + 1):
            length = mask.shape[axis] - shift
            _narrow(dilated, axis, shift, length)[...] |= _narrow(mask, axis, 0, length)
            _narrow(dilated, axis, 0, length)[...] |= _narrow(mask, axis, shift, length)
        mask = dilated
    return mask


def _interpolate_nearest(grid, scale_factor):
    """F.interpolate(mode="nearest", scale_factor=...) of a cubic grid.

    MLX: torch's index rule, floorf(dst * float(1 / scale_factor)) clamped to the last source index.
    """
    size = int(np.floor(float(grid.shape[0]) * scale_factor))
    scale = np.float32(1.0 / scale_factor)
    source = np.minimum(np.floor(np.arange(size, dtype=np.float32) * scale).astype(np.int64), grid.shape[0] - 1)
    return grid[np.ix_(source, source, source)]


def _batches(counts, budget):
    batch = []
    size = 0
    for count in counts:
        if batch and size + count >= budget:
            yield batch
            batch, size = [], 0
        batch.append(count)
        size += count
    if batch:
        yield batch


def _numpy(values, dtype):
    # MLX: numpy has no bfloat16 and reads float16/float32 buffers directly.
    return np.array(values.astype(mx.float32)).astype(dtype, copy=False)


@dataclass
class SurfaceGrid:
    resolution: int
    min_resolution: int
    tiles_per_axis: int
    query_budget: int
    spatial_bins: int
    bounds: float
    band_width: float
    iso_level: float

    def _coarse(self, field, shape_features, tile):
        n = self.tiles_per_axis
        side = n * tile
        axis = np.linspace(-self.bounds, self.bounds, side, dtype=np.float32)
        axis = mx.array(axis).astype(shape_features.dtype)
        xyz = mx.stack(mx.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        blocks = xyz.reshape(n, tile, n, tile, n, tile, 3).transpose(0, 2, 4, 1, 3, 5, 6)
        blocks = blocks.reshape(n**3, tile**3, 3)
        step = max(1, self.query_budget // tile**3)
        values = []
        for start in range(0, len(blocks), step):
            batch = blocks[start : start + step]
            value = field(
                batch, mx.broadcast_to(shape_features, (len(batch), *shape_features.shape[1:])),
                chunk_size=self.query_budget,
            )
            # MLX: evaluate batch by batch (lazy graph).
            mx.eval(value)
            values.append(value)
        values = mx.concatenate(values)
        ordered = values.reshape(n, n, n, tile, tile, tile).transpose(0, 3, 1, 4, 2, 5)
        grid = mx.tanh(ordered.reshape(side, side, side))
        dtype = np.float16 if grid.dtype == mx.float16 else np.float32
        return _numpy(grid, dtype)

    def _refine(self, grid, field, shape_features, final):
        size = 2 * grid.shape[0] - 1
        band = _surface_band(grid, self.iso_level, self.band_width)
        seeds = np.zeros((size, size, size), dtype=bool)
        seeds[::2, ::2, ::2] = band if final else _dilate(band, 1)
        selected = np.nonzero(_dilate(seeds, 2 if final else 1))
        del band, seeds
        result = _interpolate_nearest(grid, size / grid.shape[0]).astype(grid.dtype)
        if not selected[0].size:
            return result
        # torch promotes the int64 indices times a Python float to float32.
        xyz = np.stack(selected, axis=-1).astype(np.float32) * np.float32(2 * self.bounds / (size - 1)) - np.float32(
            self.bounds
        )
        low = xyz.min(axis=0)
        span = np.maximum(xyz.max(axis=0) - low, np.finfo(xyz.dtype).tiny)
        n = self.spatial_bins
        bins = np.floor((xyz - low) / span * np.float32(n - 0.001)).astype(np.int64)
        labels = (bins[:, 0] * n + bins[:, 1]) * n + bins[:, 2]
        # MLX: stable sort. torch.sort leaves the order of equal labels to the device; the order of
        # the points inside a region decides which of them sample the keys (every `fine_stride`-th).
        order = np.argsort(labels, kind="stable")
        counts = np.unique(labels, return_counts=True)[1].tolist()
        points = xyz[order][None]
        del xyz, bins, labels
        values = np.empty(order.size, dtype=grid.dtype)
        batches = []
        offset = 0
        for batch in _batches(counts, self.query_budget):
            end = offset + sum(batch)
            batches.append((offset, end, batch))
            offset = end
        # Evaluate larger batches first so smaller batches can reuse their allocations.
        for start, end, batch in sorted(batches, key=lambda item: item[1] - item[0], reverse=True):
            value = mx.tanh(
                field(mx.array(points[:, start:end]), shape_features, batch, chunk_size=self.query_budget)[0]
            )
            values[order[start:end]] = _numpy(value, grid.dtype)
        result[selected] = values
        return result

    def sample(self, field, shape_features):
        coarse = self.resolution
        depth = 0
        if min(self.resolution, self.min_resolution, self.tiles_per_axis, self.query_budget, self.spatial_bins) < 1:
            raise ValueError("Grid dimensions and query budget must be positive")
        while coarse // 2 >= self.min_resolution:
            coarse //= 2
            depth += 1
        tile = round(coarse / self.tiles_per_axis)
        if tile * self.tiles_per_axis < 2:
            raise ValueError("The coarse lattice must contain at least two points per axis")
        grid = self._coarse(field, shape_features, tile)
        for level in range(depth):
            grid = self._refine(grid, field, shape_features, final=level + 1 == depth)
        return grid

    def extract(self, grid):
        volume = (-grid).astype(np.float32)
        vertices, faces, _, _ = marching_cubes(volume, level=self.iso_level, method="lewiner")
        # The checkpoint's coordinate system uses the nominal resolution, including the endpoint.
        vertices = vertices.astype(np.float64) / (self.resolution + 1) * (2 * self.bounds) - self.bounds
        return Mesh(vertices.astype(np.float32), np.ascontiguousarray(faces))
