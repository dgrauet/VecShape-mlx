import json
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _state_dict_keys(module, prefix="", path=""):
    """Map the reference state_dict names to the MLX parameter paths."""
    keys = {}

    def visit(value, name, where):
        if isinstance(value, mx.array):
            keys[name] = where
        elif isinstance(value, nn.Module):
            keys.update(_state_dict_keys(value, f"{name}.", f"{where}."))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{name}.{index}", f"{where}.{index}")

    for attribute, value in module.items():
        if attribute.startswith("_"):
            continue
        if isinstance(module, nn.Sequential) and attribute == "layers":
            # MLX: nn.Sequential keeps its modules under `.layers`; torch names them `seq.0`, `seq.1`.
            for index, item in enumerate(value):
                visit(item, f"{prefix}{index}", f"{path}layers.{index}")
        else:
            visit(value, f"{prefix}{attribute}", f"{path}{attribute}")
    return keys


class BlockStreamer:
    """MLX: low-RAM mode, no counterpart in the reference. Keeps the weights of one block in memory.

    `mx.load` maps a checkpoint lazily: a tensor is read when a forward pass first needs it, and then
    stays in memory. `release` gives a block new lazy arrays once its output is evaluated, so its
    weights are freed and read again from the disk at the next forward. The arithmetic is unchanged.
    """

    def __init__(self, blocks, read):
        self.blocks = blocks
        # `read()` maps the checkpoint again: {block index: [(parameter path in the block, array)]}.
        self.read = read
        self._pending = {}

    def release(self, index):
        if index not in self._pending:
            self._pending = self.read()
        self.blocks[index].update(tree_unflatten(self._pending.pop(index)))


def load_model(model_type, config, path, dtype=None, *, low_ram=False):
    """MLX: `dtype` casts the Linear weights, as the reference pipeline or autocast does.

    MLX: `low_ram` streams the blocks of a model that has some (`VecSetDiT.layers`), see BlockStreamer.
    """
    model = model_type(**config)
    keys = _state_dict_keys(model)
    # MLX: mx.load maps the file lazily. The upstream checkpoint and the mlx-forge pack hold the
    # same tensor names and layouts; the pack prefixes them with its component name (the file stem).
    weights = archive = mx.load(str(path))
    prefix = f"{Path(path).stem}."
    if all(prefix + key in weights for key in keys):
        weights = {name.removeprefix(prefix): value for name, value in weights.items()}
    if weights.keys() != keys.keys():
        missing, unexpected = sorted(keys.keys() - weights.keys()), sorted(weights.keys() - keys.keys())
        raise ValueError(f"Checkpoint {path}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.load_weights([(keys[name], value) for name, value in weights.items()], strict=True)
    if dtype is not None:
        for module in model.modules():
            if isinstance(module, nn.Linear):
                module.set_dtype(dtype)
    model.eval()
    if low_ram and hasattr(model, "_streamer"):
        dtypes = {name: value.dtype for name, value in tree_flatten(model.parameters())}
        stored = {where: (prefix + name if prefix + name in archive else name) for name, where in keys.items()}

        def read():
            tensors = mx.load(str(path))
            blocks = {index: [] for index in range(len(model.layers))}
            for where, name in stored.items():
                head, _, tail = where.partition(".")
                if head == "layers":
                    index, _, inner = tail.partition(".")
                    blocks[int(index)].append((inner, tensors[name].astype(dtypes[where])))
            return blocks

        model._streamer = BlockStreamer(model.layers, read)
        mx.eval({name: value for name, value in model.parameters().items() if name != "layers"})
    else:
        mx.eval(model.parameters())
    return model
