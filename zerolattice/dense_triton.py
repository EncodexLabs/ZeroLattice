"""Raw JIT Blackwell sm_120/sm_121 dense NVFP4 & FP8 E4M3 GEMV kernels (all tile args tl.constexpr)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_e2m1_reg(code4_i32):
    sign_neg = (code4_i32 & 8) != 0
    m = code4_i32 & 7
    exp = m >> 1
    man = m & 1
    man_f = man.to(tl.float32) * 0.5
    pow2 = (1 << tl.maximum(exp - 1, 0)).to(tl.float32)
    mag = tl.where(exp == 0, man_f, (1.0 + man_f) * pow2)
    return tl.where(sign_neg, -mag, mag)


@triton.jit
def _nvfp4_reg_multi_gemv_kernel(
    x_ptr, w_ptr, sc_ptr, gs_ptr, y_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    n_bytes: tl.constexpr = in_f // 2
    n_sc: tl.constexpr = in_f // 16
    gs = tl.load(gs_ptr)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    BLOCK_B: tl.constexpr = BLOCK_K // 2
    b_ar = tl.arange(0, BLOCK_B)
    for b0 in range(0, n_bytes, BLOCK_B):
        bo = b0 + b_ar
        b_mask = bo < n_bytes
        xe = tl.load(x_ptr + (bo << 1), mask=b_mask, other=0.0).to(tl.float32)
        xo = tl.load(x_ptr + (bo << 1) + 1, mask=b_mask, other=0.0).to(tl.float32)
        bv = tl.load(w_ptr + rows[:, None] * n_bytes + bo[None, :], mask=r_mask[:, None] & b_mask[None, :], other=0).to(tl.int32)
        w_lo = _decode_e2m1_reg(bv & 0x0F)
        w_hi = _decode_e2m1_reg((bv >> 4) & 0x0F)
        sv = tl.load(sc_ptr + rows[:, None] * n_sc + (bo[None, :] >> 3), mask=r_mask[:, None] & b_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum((xe[None, :] * w_lo + xo[None, :] * w_hi) * sv, axis=1)
    tl.store(y_ptr + rows, (acc * gs).to(tl.bfloat16), mask=r_mask)


def nvfp4_reg_gemv(x_1d: torch.Tensor, pay_1d: torch.Tensor, sc_1d: torch.Tensor, gs_0d: torch.Tensor, out_f: int, in_f: int) -> torch.Tensor:
    y = torch.empty((out_f,), device=x_1d.device, dtype=torch.bfloat16)
    BLOCK_M = 8
    _nvfp4_reg_multi_gemv_kernel[(triton.cdiv(out_f, BLOCK_M),)](
        x_1d, pay_1d, sc_1d, gs_0d, y, out_f=out_f, in_f=in_f, BLOCK_M=BLOCK_M, BLOCK_K=512, num_warps=4,
    )
    return y


@triton.jit
def _fp8_gemv_multi_kernel(
    x_ptr, w_ptr, sc_ptr, y_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, in_f, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs < in_f
        xv = tl.load(x_ptr + offs, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + rows[:, None] * in_f + offs[None, :], mask=r_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(xv[None, :] * wv, axis=1)
    rs = tl.load(sc_ptr + rows, mask=r_mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + rows, (acc * rs).to(tl.bfloat16), mask=r_mask)


def fp8_gemv_bs1(x_1d: torch.Tensor, w_fp8: torch.Tensor, row_scale: torch.Tensor, out_f: int, in_f: int) -> torch.Tensor:
    y = torch.empty((out_f,), device=x_1d.device, dtype=torch.bfloat16)
    BLOCK_M = 8
    _fp8_gemv_multi_kernel[(triton.cdiv(out_f, BLOCK_M),)](
        x_1d.contiguous(), w_fp8, row_scale, y, out_f=out_f, in_f=in_f, BLOCK_M=BLOCK_M, BLOCK_K=256, num_warps=4,
    )
    return y
