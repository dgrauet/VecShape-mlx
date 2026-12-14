"""Every `*_mlx.py` file mirrors the upstream file next to it.

Parsed with `ast`, no import: each class, method and function of the upstream file must
exist in the port under the same name, in the same order (`forward` becomes `__call__`).
The port may hold extra definitions (the ports of library code).
"""

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAIRS = [
    "vecshape/pipeline",
    "vecshape/models/checkpoint",
    "vecshape/models/decoder",
    "vecshape/models/image_encoder",
    "vecshape/models/vecset_dit",
    "vecshape/schedulers/velocity_prediction_sampler",
    "vecshape/utils/image",
    "vecshape/utils/mesh",
]
# The reference's context manager that moves a module to the GPU under autocast has no MLX counterpart.
ABSENT = {"vecshape/pipeline": {"_active"}}


def outline(path):
    names = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            names.append(node.name)
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    names.append(f"{node.name}.{'__call__' if item.name == 'forward' else item.name}")
    return names


@pytest.mark.parametrize("stem", PAIRS)
def test_port_mirrors_upstream(stem):
    upstream = [name for name in outline(REPO / f"{stem}.py") if name not in ABSENT.get(stem, ())]
    port = outline(REPO / f"{stem}_mlx.py")
    missing = [name for name in upstream if name not in port]
    assert not missing, f"{stem}_mlx.py misses {missing}"
    order = [name for name in port if name in upstream]
    assert order == upstream, f"{stem}_mlx.py does not keep the upstream order"
