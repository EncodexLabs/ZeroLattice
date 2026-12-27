"""Triton kernels for Mistral 5 Nano: exact GDP FP32 recurrence, DSA FP8 indexer & sparse MQA, and MXFP4 decode."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Exact Gated DeltaProduct (GDP) Recurrent Kernel (Prefill & 1-Token Decode)
# ---------------------------------------------------------------------------
@triton.jit
def _gdp_recurrent_fwd_kernel(
    q_ptr,       # [T, H, 128] bf16/fp32
    k_ptr,       # [T, H, NH, 128] bf16/fp32
    v_ptr,       # [T, H, NH, 64] bf16/fp32
    g_ptr,       # [T, H] fp32 (log decay)
    beta_ptr,    # [T, H, NH] fp32 (sigmoid weights)
    s_ptr,       # [H, 64, 128] fp32 (in-place state update)
    o_ptr,       # [T, H, 64] bf16
    T,
    sq_t, sq_h,
    sk_t, sk_h, sk_j,
    sv_t, sv_h, sv_j,
    sg_t, sb_t, sb_h, sb_j,
    so_t, so_h,
    scale,
    H: tl.constexpr,
    NH: tl.constexpr,
    BK: tl.constexpr,  # 128
    BV: tl.constexpr,  # 32 (2 CTAs per head covers V=64!)
):
    iv = tl.program_id(0)
    ih = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_v = iv * BV + tl.arange(0, BV)

    s_base = s_ptr + ih * (64 * BK) + offs_v[:, None] * BK + offs_k[None, :]
    b_h = tl.load(s_base).to(tl.float32)  # [BV, BK]

    for t in range(0, T):
        # Decay applied ONLY once per token before Householder update j=0!
        b_g = tl.load(g_ptr + t * sg_t + ih).to(tl.float32)
        b_h = b_h * tl.exp(b_g)

        for j in tl.static_range(NH):
            k_vec = tl.load(k_ptr + t * sk_t + ih * sk_h + j * sk_j + offs_k).to(tl.float32)
            k_norm = tl.sqrt(tl.sum(k_vec * k_vec) + 1e-6)
            k_vec = k_vec / k_norm
            v_vec = tl.load(v_ptr + t * sv_t + ih * sv_h + j * sv_j + offs_v).to(tl.float32)
            b_beta = tl.load(beta_ptr + t * sb_t + ih * sb_h + j * sb_j).to(tl.float32)
            proj = tl.sum(b_h * k_vec[None, :], axis=1)
            delta = (v_vec - proj) * b_beta
            b_h = b_h + delta[:, None] * k_vec[None, :]

        q_vec = tl.load(q_ptr + t * sq_t + ih * sq_h + offs_k).to(tl.float32)
        q_norm = tl.sqrt(tl.sum(q_vec * q_vec) + 1e-6)
        q_vec = (q_vec / q_norm) * scale
        o_vec = tl.sum(b_h * q_vec[None, :], axis=1)
        tl.store(o_ptr + t * so_t + ih * so_h + offs_v, o_vec.to(o_ptr.dtype.element_ty))

    tl.store(s_base, b_h)


def gdp_recurrent_triton(
    q: torch.Tensor,      # [T, 24, 128]
    k: torch.Tensor,      # [T, 24, 3, 128]
    v: torch.Tensor,      # [T, 24, 3, 64]
    g: torch.Tensor,      # [T, 24] fp32
    beta: torch.Tensor,   # [T, 24, 3] fp32
    state: torch.Tensor,  # [24, 64, 128] fp32 (updated in-place!)
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, K = q.shape
    NH = k.shape[2]
    V = v.shape[3]
    assert K == 128 and V == 64 and state.dtype == torch.float32
    if out is None:
        out = torch.empty((T, H, V), dtype=q.dtype, device=q.device)
    if T == 0:
        return out
    # Defensive unit-inner-stride guard (prevents transposed conv1d.T / F.silu stride corruption!)
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if g.stride(-1) != 1:
        g = g.contiguous()
    if beta.stride(-1) != 1:
        beta = beta.contiguous()
    bv = 4 if T >= 512 else 32
    grid = (V // bv, H)  # 384 CTAs for T>=512 saturates all 170 RTX 5090 SMs!
    _gdp_recurrent_fwd_kernel[grid](
        q, k, v, g, beta, state, out,
        T,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        g.stride(0), beta.stride(0), beta.stride(1), beta.stride(2),
        out.stride(0), out.stride(1),
        float(K ** -0.5),
        H=H, NH=NH, BK=128, BV=bv,
        num_warps=2 if bv <= 8 else 4,
    )
    return out


# ---------------------------------------------------------------------------
# 2. DSA Lightning Indexer FP8 Quant + Causal ReLU MQA Logits + Top-2048
# ---------------------------------------------------------------------------
@triton.jit
def _dsa_ue8m0_quant_128(x):
    """Quantize [128] float32 vector to FP8 E4M3 with upward power-of-2 UE8M0 scale (amax_floor=1e-10)."""
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-10)
    scale = amax * (1.0 / 448.0)
    bits = (scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    s_pow2 = bits.to(tl.float32, bitcast=True)
    inv_s = tl.where(s_pow2 == 0.0, 0.0, 1.0 / s_pow2)
    q_f8 = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    return q_f8, s_pow2


@triton.jit
def _dsa_indexer_score_1tok_kernel(
    q_f8_ptr,      # [4, 128] float8_e4m3fn
    wq_ptr,        # [4] fp32 (already multiplied by q_scale * 128^-0.5 * 4^-0.5)
    k_f8_ptr,      # [max_len, 128] float8_e4m3fn
    k_sc_ptr,      # [max_len] fp32
    scores_ptr,    # [cap_len] fp32
    seq_len_arg,   # scalar int OR 1-element int32 GPU ptr when IS_SEQ_PTR=True
    cap_len,       # int: total slots covered by grid (slots [seq_len..cap_len) written -inf!)
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    IS_SEQ_PTR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    n_offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    sl = tl.load(seq_len_arg) if IS_SEQ_PTR else seq_len_arg
    n_cap = n_offs < cap_len
    n_valid = n_offs < sl
    d_offs = tl.arange(0, D)

    k = tl.load(k_f8_ptr + n_offs[:, None] * D + d_offs[None, :], mask=n_valid[:, None], other=0.0).to(tl.float32)
    ks = tl.load(k_sc_ptr + n_offs, mask=n_valid, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for h in tl.static_range(4):
        qh = tl.load(q_f8_ptr + h * D + d_offs).to(tl.float32)
        wh = tl.load(wq_ptr + h).to(tl.float32)
        dot = tl.sum(k * qh[None, :], axis=1)
        acc = acc + wh * tl.maximum(dot, 0.0)
    scores = tl.where(n_valid, acc * ks, -float("inf"))
    tl.store(scores_ptr + n_offs, scores, mask=n_cap)


def dsa_indexer_quant_fp8(
    q_idx: torch.Tensor,   # [T, 4, 128]
    k_idx: torch.Tensor,   # [T, 128]
    w_idx: torch.Tensor,   # [T, 4] fp32 already scaled by 128^-0.5 * 4^-0.5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact upward-pow2 UE8M0 FP8 quant for DSA indexer Q & K."""
    qf = q_idx.float()
    qa = qf.abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    qb = ((qa.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    q_f8 = (qf / qb.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    wq = w_idx.float() * qb

    kf = k_idx.float()
    ka = kf.abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    kb = ((ka.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    k_f8 = (kf / kb.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q_f8, wq, k_f8, kb


def dsa_fp8_kv_quant(
    k: torch.Tensor,  # [T, 256]
    v: torch.Tensor,  # [T, 256]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp8_ds_mla 528-byte-per-token quant: per-128 upward power-of-2 E4M3."""
    def _q128(x: torch.Tensor):
        xf = x.float().reshape(x.shape[0], 2, 128)
        am = xf.abs().amax(dim=-1) / 448.0
        sb = ((am.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
        inv = torch.where(sb == 0.0, torch.zeros_like(sb), 1.0 / sb)
        qf = (xf * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return qf.reshape(x.shape[0], 256), sb

    kf8, ks = _q128(k)
    vf8, vs = _q128(v)
    return kf8, ks, vf8, vs


def dsa_fp8_kv_dequant(
    kf8: torch.Tensor,  # [S, 256] fp8
    ks: torch.Tensor,   # [S, 2] fp32
    vf8: torch.Tensor,  # [S, 256] fp8
    vs: torch.Tensor,   # [S, 2] fp32
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    kd = (kf8.float().reshape(-1, 2, 128) * ks.unsqueeze(-1)).reshape(-1, 256).to(out_dtype)
    vd = (vf8.float().reshape(-1, 2, 128) * vs.unsqueeze(-1)).reshape(-1, 256).to(out_dtype)
    return kd, vd


@triton.jit
def _dsa_sparse_mqa_decode_kernel(
    q_ptr,       # [16, 256] bf16
    k_ptr,       # [max_len, 256] bf16 OR float8_e4m3fn
    ks_ptr,      # [max_len, 2] fp32 (only used when IS_FP8=True)
    v_ptr,       # [max_len, 256] bf16 OR float8_e4m3fn
    vs_ptr,      # [max_len, 2] fp32 (only used when IS_FP8=True)
    idx_ptr,     # [K_SEL] int32 (-1 masked)
    o_ptr,       # [16, 256] bf16
    seq_len_arg, # scalar int OR 1-element int32 GPU ptr when IS_SEQ_PTR=True
    sm_scale_log2,
    K_SEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_SEQ_PTR: tl.constexpr = False,
):
    """Exact 16-head NoPE Sparse-MQA decode (D=256) reading fp8_ds_mla or BF16 selected rows."""
    h_offs = tl.arange(0, 16)
    d_lo = tl.arange(0, 128)
    d_hi = 128 + d_lo
    sl = tl.load(seq_len_arg) if IS_SEQ_PTR else seq_len_arg

    q_lo = tl.load(q_ptr + h_offs[:, None] * D + d_lo[None, :]).to(tl.float32)
    q_hi = tl.load(q_ptr + h_offs[:, None] * D + d_hi[None, :]).to(tl.float32)

    e_max = tl.full((16,), -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros((16,), dtype=tl.float32)
    acc_lo = tl.zeros((16, 128), dtype=tl.float32)
    acc_hi = tl.zeros((16, 128), dtype=tl.float32)

    for start in range(0, K_SEL, BLOCK_N):
        n_offs = start + tl.arange(0, BLOCK_N)
        idxs = tl.load(idx_ptr + n_offs, mask=n_offs < K_SEL, other=-1)
        valid = (n_offs < K_SEL) & (idxs >= 0) & (idxs < sl)
        safe_idx = tl.where(valid, idxs, 0).to(tl.int64)

        k_lo = tl.load(k_ptr + safe_idx[:, None] * D + d_lo[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        k_hi = tl.load(k_ptr + safe_idx[:, None] * D + d_hi[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        if IS_FP8:
            ks0 = tl.load(ks_ptr + safe_idx * 2 + 0, mask=valid, other=0.0).to(tl.float32)
            ks1 = tl.load(ks_ptr + safe_idx * 2 + 1, mask=valid, other=0.0).to(tl.float32)
            k_lo = k_lo * ks0[:, None]
            k_hi = k_hi * ks1[:, None]

        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * sm_scale_log2
        qk = tl.where(valid[None, :], qk, -float("inf"))
        t_max = tl.max(qk, axis=1)
        n_max = tl.maximum(e_max, t_max)
        s_max = tl.where(n_max == -float("inf"), 0.0, n_max)
        re = tl.exp2(e_max - s_max)
        p = tl.where(valid[None, :], tl.exp2(qk - s_max[:, None]), 0.0)
        e_sum = e_sum * re + tl.sum(p, axis=1)

        v_lo = tl.load(v_ptr + safe_idx[:, None] * D + d_lo[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        v_hi = tl.load(v_ptr + safe_idx[:, None] * D + d_hi[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        if IS_FP8:
            vs0 = tl.load(vs_ptr + safe_idx * 2 + 0, mask=valid, other=0.0).to(tl.float32)
            vs1 = tl.load(vs_ptr + safe_idx * 2 + 1, mask=valid, other=0.0).to(tl.float32)
            v_lo = v_lo * vs0[:, None]
            v_hi = v_hi * vs1[:, None]

        acc_lo = acc_lo * re[:, None] + tl.dot(p, v_lo)
        acc_hi = acc_hi * re[:, None] + tl.dot(p, v_hi)
        e_max = n_max

    inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
    tl.store(o_ptr + h_offs[:, None] * D + d_lo[None, :], (acc_lo * inv_sum[:, None]).to(o_ptr.dtype.element_ty))
    tl.store(o_ptr + h_offs[:, None] * D + d_hi[None, :], (acc_hi * inv_sum[:, None]).to(o_ptr.dtype.element_ty))


def dsa_sparse_mqa_decode_fp8(
    q: torch.Tensor,         # [16, 256] bf16
    k_f8: torch.Tensor,      # [max_len, 256] fp8
    k_sc: torch.Tensor,      # [max_len, 2] fp32
    v_f8: torch.Tensor,      # [max_len, 256] fp8
    v_sc: torch.Tensor,      # [max_len, 2] fp32
    topk_idx: torch.Tensor,  # [K_SEL] int32
    seq_len: int | torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty((16, 256), dtype=q.dtype, device=q.device)
    k_sel = int(topk_idx.shape[0])
    sm_scale_log2 = (256.0 ** -0.5) * 1.4426950408889634
    _dsa_sparse_mqa_decode_kernel[(1,)](
        q, k_f8, k_sc, v_f8, v_sc, topk_idx, out,
        seq_len, sm_scale_log2,
        K_SEL=k_sel, BLOCK_N=64, D=256, IS_FP8=True,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Pure-Register Native MXFP4 GEMV (Zero Global LUT, Exact E2M1 + UE8M0!)
# ---------------------------------------------------------------------------
@triton.jit
def _decode_e2m1_reg(code4):
    neg = (code4 & 8) != 0
    m = code4 & 7
    exp = m >> 1
    man = m & 1
    man_f = man.to(tl.float32) * 0.5
    pow2 = (1 << tl.maximum(exp - 1, 0)).to(tl.float32)
    mag = tl.where(exp == 0, man_f, (1.0 + man_f) * pow2)
    return tl.where(neg, -mag, mag)


@triton.jit
def _mxfp4_expert_gemv_kernel(
    x_ptr,       # [in_f] bf16/fp32
    w_ptr,       # [E, out_f, in_f//2] uint8
    s_ptr,       # [E, out_f, in_f//32] uint8 (UE8M0)
    e_id_ptr,    # scalar int64 OR [slots] int64
    y_ptr,       # [slots, out_f] bf16/fp32
    out_f,
    in_f: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_B: tl.constexpr,  # bytes per step (16 bytes = 32 weights = 1 UE8M0 scale!)
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    e_id = tl.load(e_id_ptr + slot).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    if e_id >= 512:
        tl.store(y_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=y_ptr.dtype.element_ty), mask=r_mask)
        return

    in_b = in_f // 2
    in_s = in_f // 32
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    b_offs = tl.arange(0, BLOCK_B)
    for b0 in range(0, in_b, BLOCK_B):
        bb = b0 + b_offs
        x_lo = tl.load(x_ptr + bb * 2).to(tl.float32)
        x_hi = tl.load(x_ptr + bb * 2 + 1).to(tl.float32)
        # Scale index for each byte (16 bytes per UE8M0 scale)
        sc_idx = bb >> 4
        for mi in tl.static_range(BLOCK_M):
            r = pid_m * BLOCK_M + mi
            if r < out_f:
                raw = tl.load(w_ptr + (e_id * out_f + r) * in_b + bb).to(tl.int32)
                w_lo = _decode_e2m1_reg(raw & 0x0F)
                w_hi = _decode_e2m1_reg((raw >> 4) & 0x0F)
                su8 = tl.load(s_ptr + (e_id * out_f + r) * in_s + sc_idx).to(tl.int32)
                # Exact UE8M0 -> float32 (su8==0 -> 2^-127)
                sf = tl.where(su8 == 0, 5.877471754111438e-39, (su8 << 23).to(tl.float32, bitcast=True))
                dot = tl.sum((x_lo * w_lo + x_hi * w_hi) * sf)
                acc = tl.where(tl.arange(0, BLOCK_M) == mi, acc + dot, acc)
    tl.store(y_ptr + slot * out_f + rows, acc.to(y_ptr.dtype.element_ty), mask=r_mask)


def mxfp4_experts_gemv_bs1(
    x: torch.Tensor,          # [in_f] or [1, in_f]
    w_u8: torch.Tensor,       # [E, out_f, in_f//2] uint8
    s_u8: torch.Tensor,       # [E, out_f, in_f//32] uint8
    exp_ids: torch.Tensor,    # [K] int64/int32 (sentinel >= 512 skips)
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    xf = x.reshape(-1)
    k = int(exp_ids.shape[0])
    out_f = int(w_u8.shape[1])
    in_f = int(w_u8.shape[2]) * 2
    y = torch.empty((k, out_f), dtype=out_dtype, device=x.device)
    bm = 4
    grid = (triton.cdiv(out_f, bm), k)
    _mxfp4_expert_gemv_kernel[grid](
        xf, w_u8, s_u8, exp_ids, y,
        out_f, in_f=in_f,
        BLOCK_M=bm, BLOCK_B=128 if in_f >= 1024 else 64,
        num_warps=4,
    )
    return y
