# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused NPU elementwise ops for Cosmos3."""

from __future__ import annotations

import os
from functools import cache

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_SWIGLU_BLOCK = 4096

if HAS_TRITON:

    @triton.jit
    def _swiglu_kernel(gate, up, output, BLOCK: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(gate + offsets).to(tl.float32)
        u = tl.load(up + offsets).to(tl.float32)
        # Preserve the bf16 rounding point of F.silu(gate) before multiplying.
        activated = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(output + offsets, activated * u)


@cache
def _swiglu_fused_enabled() -> bool:
    """Whether Cosmos3 MLP uses the fused NPU SiLU*gate kernel."""
    return os.environ.get("COSMOS3_SWIGLU_FUSED", "1") != "0"


def swiglu_inplace(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Compute ``F.silu(gate) * up`` into ``gate`` on NPU; return False to fall back."""
    if not HAS_TRITON or not _swiglu_fused_enabled():
        return False
    if gate.device.type != "npu" or gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        return False
    if gate.shape != up.shape or gate.dim() < 2 or gate.numel() == 0:
        return False
    if gate.requires_grad or up.requires_grad or torch.compiler.is_compiling():
        return False
    if gate.numel() % _SWIGLU_BLOCK or not gate.is_contiguous() or not up.is_contiguous():
        return False
    import torch_npu

    if torch_npu.get_npu_format(gate) != 2 or torch_npu.get_npu_format(up) != 2:
        return False
    _swiglu_kernel[(gate.numel() // _SWIGLU_BLOCK,)](gate, up, gate, _SWIGLU_BLOCK)
    return True
