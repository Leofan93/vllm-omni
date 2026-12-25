# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Triton-Ascend merge for Cosmos3 maskless attention passes.

One kernel reads each covered pass row's bf16/fp16 output and FP32 LSE, applies
the NATTEN sigmoid/lerp recurrence against the FP32 accumulator and writes both
accumulators back.  On NPU this replaces gather + cast + lerp + logaddexp +
copy with a single pass over the accumulator span.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit(do_not_specialize=["lo", "span"])
    def _merge_span_kernel(
        ACC,
        ACC_LSE,
        OUT,
        LSE,
        INV,
        MASK,
        RESULT,
        lo,
        span,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BR: tl.constexpr,
        SEED: tl.constexpr,
        IDENTITY: tl.constexpr,
        HAS_MASK: tl.constexpr,
        FINAL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        r = pid * BR + tl.arange(0, BR)
        rv = r < span
        if IDENTITY:
            pass_row = r
        else:
            pass_row = tl.load(INV + r, rv, other=0)
        gen_row = lo + r
        covered = rv
        if HAS_MASK:
            covered = covered & (tl.load(MASK + r, rv, other=0) != 0)
        h = tl.arange(0, HEADS)
        d = tl.arange(0, DIM)
        out_offs = (pass_row[:, None, None] * HEADS + h[None, :, None]) * DIM + d[None, None, :]
        acc_offs = (gen_row[:, None, None] * HEADS + h[None, :, None]) * DIM + d[None, None, :]
        m3 = covered[:, None, None]
        m2 = covered[:, None]
        lse_off = pass_row[:, None] * HEADS + h[None, :]
        acc_lse_off = gen_row[:, None] * HEADS + h[None, :]
        merged = tl.load(OUT + out_offs, m3, other=0).to(tl.float32)
        lse_val = tl.load(LSE + lse_off, m2, other=0)
        if SEED:
            tl.store(ACC_LSE + acc_lse_off, lse_val, m2)
        else:
            prior_lse = tl.load(ACC_LSE + acc_lse_off, m2, other=0)
            prior = tl.load(ACC + acc_offs, m3, other=0)
            weight = tl.sigmoid(lse_val - prior_lse)
            merged = prior + weight[:, :, None] * (merged - prior)
            # Same stable formula as torch.logaddexp on NPU (bitwise equal).
            lse_new = tl.maximum(prior_lse, lse_val) + tl.log(1.0 + tl.exp(-tl.abs(prior_lse - lse_val)))
            tl.store(ACC_LSE + acc_lse_off, lse_new, m2)
        tl.store(ACC + acc_offs, merged, m3)
        if FINAL:
            tl.store(RESULT + acc_offs, merged.to(RESULT.dtype.element_ty), m3)


def _pow2(value: int, cap: int) -> int:
    out = 1
    while out * 2 <= min(value, cap):
        out *= 2
    return out


def npu_merge_span(
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    inv: torch.Tensor | None,
    mask: torch.Tensor | None,
    lo: int,
    span: int,
    *,
    identity: bool,
    seed: bool,
    result: torch.Tensor | None = None,
) -> bool:
    """Apply one pass into ``acc[lo:lo+span]`` in place; return False if unsupported."""
    if not HAS_TRITON or acc.device.type != "npu":
        return False
    if acc.dtype != torch.float32 or acc_lse.dtype != torch.float32 or lse.dtype != torch.float32:
        return False
    if out.dtype not in (torch.bfloat16, torch.float16):
        return False
    if acc.ndim != 3 or out.ndim != 3 or acc_lse.ndim != 2 or lse.ndim != 2:
        return False
    if out.shape[1:] != acc.shape[1:] or acc_lse.shape != acc.shape[:2] or lse.shape != out.shape[:2]:
        return False
    heads, dim = int(acc.shape[1]), int(acc.shape[2])
    if heads <= 0 or heads > 32 or (heads & (heads - 1)) != 0:
        return False
    if dim <= 0 or dim > 256 or (dim & (dim - 1)) != 0:
        return False
    if (
        span <= 0
        or not acc.is_contiguous()
        or not acc_lse.is_contiguous()
        or not out.is_contiguous()
        or not lse.is_contiguous()
    ):
        return False
    if not identity:
        if inv is None or inv.dtype != torch.int64 or inv.numel() != span or not inv.is_contiguous():
            return False
    if mask is not None:
        if mask.dtype != torch.bool or mask.numel() != span or not mask.is_contiguous():
            return False
    if result is not None and (result.shape != acc.shape or result.dtype != out.dtype or not result.is_contiguous()):
        return False
    br = _pow2(8192 // (heads * dim), 8)
    grid = (triton.cdiv(span, br),)
    _merge_span_kernel[grid](
        acc,
        acc_lse,
        out,
        lse,
        inv if inv is not None else acc,
        mask if mask is not None else acc,
        result if result is not None else acc,
        int(lo),
        int(span),
        heads,
        dim,
        br,
        seed,
        identity,
        mask is not None,
        result is not None,
    )
    return True
