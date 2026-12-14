import json
from pathlib import Path

import mlx.core as mx
from mlx import nn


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


def load_model(model_type, config, path, dtype=None):
    """MLX: `dtype` casts the Linear weights, as the reference pipeline or autocast does."""
    model = model_type(**config)
    keys = _state_dict_keys(model)
    # MLX: mx.load maps the file lazily. The upstream checkpoint and the mlx-forge pack hold the
    # same tensor names and layouts; the pack prefixes them with its component name (the file stem).
    weights = mx.load(str(path))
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
    mx.eval(model.parameters())
    return model
