"""Low-RAM mode: the DiT blocks are streamed from the checkpoint and the output does not change."""

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from vecshape.models.checkpoint_mlx import _state_dict_keys, load_model
from vecshape.models.vecset_dit_mlx import VecSetDiT

DIT = dict(latent_dim=8, width=48, context_width=20, heads=4, depth=5, mlp_ratio=2)


def checkpoint(tmp_path):
    """A random DiT saved under the reference's tensor names, behind the prefix of an mlx-forge pack."""
    mx.random.seed(0)
    model = VecSetDiT(**DIT)
    parameters = dict(tree_flatten(model.parameters()))
    path = tmp_path / "dit.safetensors"
    mx.save_safetensors(str(path), {f"dit.{name}": parameters[where] for name, where in _state_dict_keys(model).items()})
    return path


def forwards(model):
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal((2, 9, 8)).astype(np.float32))
    cond = mx.array(rng.standard_normal((2, 5, 20)).astype(np.float32))
    return [np.array(model(x, mx.array([t, t]), cond).astype(mx.float32)) for t in (0.2, 0.7)]


def test_streamed_blocks_give_the_same_output(tmp_path):
    path = checkpoint(tmp_path)
    expected = forwards(load_model(VecSetDiT, DIT, path, mx.float16))
    streamed = load_model(VecSetDiT, DIT, path, mx.float16, low_ram=True)
    for reference, output in zip(expected, forwards(streamed)):
        np.testing.assert_array_equal(output, reference)


def test_blocks_are_released_after_use(tmp_path):
    path = checkpoint(tmp_path)
    resident = load_model(VecSetDiT, DIT, path, mx.float16)
    streamed = load_model(VecSetDiT, DIT, path, mx.float16, low_ram=True)
    # The old arrays are kept alive, so that a new array cannot take the identity of a freed one.
    before = [dict(tree_flatten(layer.parameters())) for layer in streamed.layers]
    forwards(streamed)
    for index, (layer, old) in enumerate(zip(streamed.layers, before)):
        parameters = dict(tree_flatten(layer.parameters()))
        assert all(parameters[name] is not value for name, value in old.items())
        # The new arrays hold what the resident model holds, in the same dtypes.
        for name, value in tree_flatten(resident.layers[index].parameters()):
            assert parameters[name].dtype == value.dtype
            assert mx.array_equal(parameters[name], value)
