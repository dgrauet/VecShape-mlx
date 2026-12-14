"""Run the unmodified PyTorch reference on the CPU.

Upstream files are never edited. This module registers a stand-in for flash_attn (a CUDA-only
extension) built on torch's own scaled_dot_product_attention, and nothing else. The reference
classes then run as they are, in float32 on the CPU.
"""

import importlib
import importlib.machinery
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def flash_attn_func(q, k, v):
    """q [B, N, H, D], k and v [B, M, H, D] -> [B, N, H, D], flash_attn's default 1/sqrt(D) scale."""
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def install_flash_attn():
    if "flash_attn" in sys.modules:
        return
    try:
        # transformers probes flash_attn when it is first imported; let it do so before the stand-in exists.
        import transformers.activations  # noqa: F401
    except ImportError:
        pass
    module = types.ModuleType("flash_attn")
    module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    module.flash_attn_func = flash_attn_func
    sys.modules["flash_attn"] = module


install_flash_attn()


def import_reference(name):
    """Import a module of the reference package, e.g. import_reference("models.vecset_dit")."""
    install_flash_attn()
    return importlib.import_module(f"vecshape.{name}")
