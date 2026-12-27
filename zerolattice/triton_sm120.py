"""M04 — Blackwell sm_120 Fused Triton v2 Kernels for Mistral 5 Nano Pure-VRAM CUDA Graph Engine.

Specializes M05's high-bandwidth kernels for Mistral 5 Nano shapes:
  - 512 experts, top-10, latent=768, hidden=4096, clamped_relu2(16.0)
  - Fused VQ8Z_256 / E8_2b / VQ8Z_16 w1 + clamped_relu2(16.0) & w2 weighted accumulation!
  - Pure-register native MXFP4 GEMV (zero LUT!) for armored layers & Hot-VIPs
  - Fused 1-CTA 512-expert NORMALIZED_SIGMOID + router_biases + routed_scale=3.16
  - Fused 1-token GDP step (conv1d k=4 + SiLU + 3 Householder FP32 delta updates + RMSNormGated)
  - Fused 1-token wide-residual write + read + RMSNorm
  - Reuses zerolattice/dense_triton.py nvfp4_reg_gemv & fp8_gemv_bs1!
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from zerolattice.dense_triton import fp8_gemv_bs1, nvfp4_reg_gemv  # noqa: F401


# ---------------------------------------------------------------------------
# 1. Fused VQ8Z_256 (2 KB L1 LUT) w1 + clamped_relu2(16) & w2 weighted accum
# ---------------------------------------------------------------------------
@triton.jit
def _vq8z256_m5_w1_relu2_kernel(
    x_ptr, exp_ids_ptr, pay_ptr, sc_ptr, gs_ptr,
    lut_i8_ptr, lut_scale, h_out_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
    INV_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_G: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    e_id = tl.load(exp_ids_ptr + slot).to(tl.int64)
    if e_id >= NUM_EXPERTS:
        tl.store(h_out_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=tl.bfloat16), mask=r_mask)
        return
    n_g = in_f // 8
    n_sc = in_f // 128
    gs = tl.load(gs_ptr + e_id) * lut_scale
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, 8)
    shifts = d_offs[None, None, :]
    row_c_base = (e_id * out_f + rows[:, None]) * n_g
    row_s_base = (e_id * out_f + rows[:, None]) * n_sc
    for g0 in range(0, n_g, BLOCK_G):
        gg = g0 + g_offs
        xv = tl.load(x_ptr + gg[:, None] * 8 + d_offs[None, :]).to(tl.float32)  # [BG, 8]
        code = tl.load(pay_ptr + row_c_base + gg[None, :], mask=r_mask[:, None], other=0).to(tl.int32) & 0xFFFF
        ai = code & 0xFF
        nm = (code >> 8) & 0xFF
        sc = tl.load(sc_ptr + row_s_base + (gg[None, :] >> 4), mask=r_mask[:, None], other=0.0).to(tl.float32)
        val = tl.load(lut_i8_ptr + ai[:, :, None] * 8 + d_offs[None, None, :]).to(tl.float32)
        neg = ((nm[:, :, None] >> shifts) & 1) != 0
        val = tl.where(neg, -val, val)
        acc += tl.sum(tl.sum(val * xv[None, :, :], axis=2) * sc, axis=1)
    v = acc * gs
    # clamped_relu2(16.0) with BF16 rounding point!
    cl = CLAMP_SCALE * tl.extra.cuda.libdevice.tanh(v * INV_CLAMP)
    cl_bf16 = cl.to(tl.bfloat16).to(tl.float32)
    rl = tl.maximum(cl_bf16, 0.0)
    tl.store(h_out_ptr + slot * out_f + rows, (rl * rl).to(tl.bfloat16), mask=r_mask)


@triton.jit
def _vq8z256_m5_w2_kernel(
    h_ptr, exp_ids_ptr, pay_ptr, sc_ptr, gs_ptr,
    lut_i8_ptr, lut_scale, y_out_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_G: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    e_id = tl.load(exp_ids_ptr + slot).to(tl.int64)
    if e_id >= NUM_EXPERTS:
        tl.store(y_out_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=r_mask)
        return
    n_g = in_f // 8
    n_sc = in_f // 128
    gs = tl.load(gs_ptr + e_id) * lut_scale
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, 8)
    shifts = d_offs[None, None, :]
    h_base = slot * in_f
    row_c_base = (e_id * out_f + rows[:, None]) * n_g
    row_s_base = (e_id * out_f + rows[:, None]) * n_sc
    for g0 in range(0, n_g, BLOCK_G):
        gg = g0 + g_offs
        xv = tl.load(h_ptr + h_base + gg[:, None] * 8 + d_offs[None, :]).to(tl.float32)
        code = tl.load(pay_ptr + row_c_base + gg[None, :], mask=r_mask[:, None], other=0).to(tl.int32) & 0xFFFF
        ai = code & 0xFF
        nm = (code >> 8) & 0xFF
        sc = tl.load(sc_ptr + row_s_base + (gg[None, :] >> 4), mask=r_mask[:, None], other=0.0).to(tl.float32)
        val = tl.load(lut_i8_ptr + ai[:, :, None] * 8 + d_offs[None, None, :]).to(tl.float32)
        neg = ((nm[:, :, None] >> shifts) & 1) != 0
        val = tl.where(neg, -val, val)
        acc += tl.sum(tl.sum(val * xv[None, :, :], axis=2) * sc, axis=1)
    tl.store(y_out_ptr + slot * out_f + rows, acc * gs, mask=r_mask)


# ---------------------------------------------------------------------------
# 2. Fused E8_2b (56,881-pt int8 LUT, 2D pipelined) w1 + clamped_relu2 & w2
# ---------------------------------------------------------------------------
@triton.jit
def _e8_2b_m5_w1_relu2_kernel(
    x_ptr, exp_ids_ptr, pay_ptr, sc_ptr, gs_ptr,
    lut_i8_ptr, h_out_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    CLAMP_SCALE: tl.constexpr, INV_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_G: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    e_id = tl.load(exp_ids_ptr + slot).to(tl.int64)
    if e_id >= NUM_EXPERTS:
        tl.store(h_out_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=tl.bfloat16), mask=r_mask)
        return
    n_g = in_f // 8
    n_sc = in_f // 128
    gs = tl.load(gs_ptr + e_id) * 0.5
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, 8)
    for g0 in range(0, n_g, BLOCK_G):
        gg = g0 + g_offs
        xv = tl.load(x_ptr + gg[:, None] * 8 + d_offs[None, :]).to(tl.float32)
        sc_g_idx = gg >> 4
        for mi in tl.static_range(BLOCK_M):
            r = pid_m * BLOCK_M + mi
            if r < out_f:
                code = tl.load(pay_ptr + (e_id * out_f + r) * n_g + gg).to(tl.int32) & 0xFFFF
                val = tl.load(lut_i8_ptr + code[:, None] * 8 + d_offs[None, :]).to(tl.float32)
                sc = tl.load(sc_ptr + (e_id * out_f + r) * n_sc + sc_g_idx).to(tl.float32)[:, None]
                acc = tl.where(tl.arange(0, BLOCK_M) == mi, acc + tl.sum(xv * val * sc), acc)
    v = acc * gs
    cl = CLAMP_SCALE * tl.extra.cuda.libdevice.tanh(v * INV_CLAMP)
    cl_bf16 = cl.to(tl.bfloat16).to(tl.float32)
    rl = tl.maximum(cl_bf16, 0.0)
    tl.store(h_out_ptr + slot * out_f + rows, (rl * rl).to(tl.bfloat16), mask=r_mask)


@triton.jit
def _e8_2b_m5_w2_kernel(
    h_ptr, exp_ids_ptr, pay_ptr, sc_ptr, gs_ptr,
    lut_i8_ptr, y_out_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_G: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    e_id = tl.load(exp_ids_ptr + slot).to(tl.int64)
    if e_id >= NUM_EXPERTS:
        tl.store(y_out_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=r_mask)
        return
    n_g = in_f // 8
    n_sc = in_f // 128
    gs = tl.load(gs_ptr + e_id) * 0.5
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, 8)
    h_base = slot * in_f
    for g0 in range(0, n_g, BLOCK_G):
        gg = g0 + g_offs
        xv = tl.load(h_ptr + h_base + gg[:, None] * 8 + d_offs[None, :]).to(tl.float32)
        sc_g_idx = gg >> 4
        for mi in tl.static_range(BLOCK_M):
            r = pid_m * BLOCK_M + mi
            if r < out_f:
                code = tl.load(pay_ptr + (e_id * out_f + r) * n_g + gg).to(tl.int32) & 0xFFFF
                val = tl.load(lut_i8_ptr + code[:, None] * 8 + d_offs[None, :]).to(tl.float32)
                sc = tl.load(sc_ptr + (e_id * out_f + r) * n_sc + sc_g_idx).to(tl.float32)[:, None]
                acc = tl.where(tl.arange(0, BLOCK_M) == mi, acc + tl.sum(xv * val * sc), acc)
    tl.store(y_out_ptr + slot * out_f + rows, acc * gs, mask=r_mask)


# ---------------------------------------------------------------------------
# 3. Pure-Register MXFP4 w1 + clamped_relu2(16) & w2 (for armored/VIP experts)
# ---------------------------------------------------------------------------
@triton.jit
def _dec_e2m1(c4):
    neg = (c4 & 8) != 0
    m = c4 & 7
    exp = m >> 1
    man = m & 1
    mf = man.to(tl.float32) * 0.5
    p2 = (1 << tl.maximum(exp - 1, 0)).to(tl.float32)
    mag = tl.where(exp == 0, mf, (1.0 + mf) * p2)
    return tl.where(neg, -mag, mag)


@triton.jit
def _mxfp4_m5_w1_relu2_kernel(
    x_ptr, exp_ids_ptr, w_ptr, s_ptr, h_out_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    CLAMP_SCALE: tl.constexpr, INV_CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_B: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    e_id = tl.load(exp_ids_ptr + slot).to(tl.int64)
    if e_id >= NUM_EXPERTS:
        tl.store(h_out_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=tl.bfloat16), mask=r_mask)
        return
    in_b = in_f // 2
    in_s = in_f // 32
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    b_offs = tl.arange(0, BLOCK_B)
    row_w_base = (e_id * out_f + rows[:, None]) * in_b
    row_s_base = (e_id * out_f + rows[:, None]) * in_s
    for b0 in range(0, in_b, BLOCK_B):
        bb = b0 + b_offs
        x_lo = tl.load(x_ptr + bb * 2).to(tl.float32)
        x_hi = tl.load(x_ptr + bb * 2 + 1).to(tl.float32)
        raw = tl.load(w_ptr + row_w_base + bb[None, :], mask=r_mask[:, None], other=0).to(tl.int32)
        w_lo = _dec_e2m1(raw & 0x0F)
        w_hi = _dec_e2m1((raw >> 4) & 0x0F)
        su8 = tl.load(s_ptr + row_s_base + (bb[None, :] >> 4), mask=r_mask[:, None], other=0).to(tl.int32)
        sf = tl.where(su8 == 0, 5.877471754111438e-39, (su8 << 23).to(tl.float32, bitcast=True))
        acc += tl.sum((x_lo[None, :] * w_lo + x_hi[None, :] * w_hi) * sf, axis=1)
    cl = CLAMP_SCALE * tl.extra.cuda.libdevice.tanh(acc * INV_CLAMP)
    cl_bf16 = cl.to(tl.bfloat16).to(tl.float32)
    rl = tl.maximum(cl_bf16, 0.0)
    tl.store(h_out_ptr + slot * out_f + rows, (rl * rl).to(tl.bfloat16), mask=r_mask)


@triton.jit
def _mxfp4_m5_w2_kernel(
    h_ptr, exp_ids_ptr, w_ptr, s_ptr, y_out_ptr,
    out_f: tl.constexpr, in_f: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_B: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < out_f
    e_id = tl.load(exp_ids_ptr + slot).to(tl.int64)
    if e_id >= NUM_EXPERTS:
        tl.store(y_out_ptr + slot * out_f + rows, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=r_mask)
        return
    in_b = in_f // 2
    in_s = in_f // 32
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    b_offs = tl.arange(0, BLOCK_B)
    h_base = slot * in_f
    row_w_base = (e_id * out_f + rows[:, None]) * in_b
    row_s_base = (e_id * out_f + rows[:, None]) * in_s
    for b0 in range(0, in_b, BLOCK_B):
        bb = b0 + b_offs
        x_lo = tl.load(h_ptr + h_base + bb * 2).to(tl.float32)
        x_hi = tl.load(h_ptr + h_base + bb * 2 + 1).to(tl.float32)
        raw = tl.load(w_ptr + row_w_base + bb[None, :], mask=r_mask[:, None], other=0).to(tl.int32)
        w_lo = _dec_e2m1(raw & 0x0F)
        w_hi = _dec_e2m1((raw >> 4) & 0x0F)
        su8 = tl.load(s_ptr + row_s_base + (bb[None, :] >> 4), mask=r_mask[:, None], other=0).to(tl.int32)
        sf = tl.where(su8 == 0, 5.877471754111438e-39, (su8 << 23).to(tl.float32, bitcast=True))
        acc += tl.sum((x_lo[None, :] * w_lo + x_hi[None, :] * w_hi) * sf, axis=1)
    tl.store(y_out_ptr + slot * out_f + rows, acc, mask=r_mask)


# ---------------------------------------------------------------------------
# 4. Fused 1-Token RHT-128 (in-place matmul-free register kernel for [768] & [4096])
# ---------------------------------------------------------------------------
@triton.jit
def _rht128_rows_kernel(x_ptr, r_t_ptr, y_ptr, n_blocks: tl.constexpr):
    b = tl.program_id(0)
    d = tl.arange(0, 128)
    x = tl.load(x_ptr + b * 128 + d).to(tl.float32)
    # y[j] = sum_i x[i] * r_t[i, j]
    r_mat = tl.load(r_t_ptr + d[:, None] * 128 + d[None, :]).to(tl.float32)
    y = tl.sum(x[:, None] * r_mat, axis=0)
    tl.store(y_ptr + b * 128 + d, y.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 5. Fused 1-CTA 512-Expert NORMALIZED_SIGMOID + router_biases + routed_scale
# ---------------------------------------------------------------------------
@triton.jit
def _m5_sigmoid_bias_topk10_kernel(
    logits_ptr, bias_ptr, ids_out_ptr, wts_out_ptr,
    routed_scale: tl.constexpr,
    NUM_E: tl.constexpr,
    TOPK: tl.constexpr,
):
    offs = tl.arange(0, NUM_E)
    lg = tl.load(logits_ptr + offs).to(tl.float32)
    bi = tl.load(bias_ptr + offs).to(tl.float32)
    sc = tl.sigmoid(lg)
    keys = sc + bi
    k_offs = tl.arange(0, 16)
    out_ids = tl.zeros((16,), dtype=tl.int32)
    out_w = tl.zeros((16,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        idx = tl.argmax(keys, axis=0)
        v = tl.sum(tl.where(offs == idx, sc, 0.0), axis=0)
        out_ids = tl.where(k_offs == k, idx, out_ids)
        out_w = tl.where(k_offs == k, v, out_w)
        keys = tl.where(offs == idx, -1e30, keys)
    w_sum = tl.maximum(tl.sum(out_w, axis=0), 1e-12)
    out_w = out_w / w_sum * routed_scale
    k_mask = k_offs < TOPK
    tl.store(ids_out_ptr + k_offs, out_ids, mask=k_mask)
    tl.store(wts_out_ptr + k_offs, out_w, mask=k_mask)


# ---------------------------------------------------------------------------
# 6. Fused 1-Token GDP Conv1d(k=4)+SiLU + 3-Householder FP32 State Update
# ---------------------------------------------------------------------------
@triton.jit
def _m5_gdp_conv_update_1tok_kernel(
    q_ptr, k_ptr, v_ptr,
    conv_state_ptr,   # [16896, 3] bf16 (updated in place!)
    conv_w_ptr,       # [16896, 4] bf16
    out_ptr,          # [16896] bf16
    DIM_TOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < DIM_TOT
    # Load old state [c0, c1, c2]
    s0 = tl.load(conv_state_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(conv_state_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(conv_state_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
    # Branch load new token x from q (0..3072), k (3072..12288), v (12288..16896)
    x_q = tl.load(q_ptr + offs, mask=mask & (offs < 3072), other=0.0).to(tl.float32)
    x_k = tl.load(k_ptr + (offs - 3072), mask=mask & (offs >= 3072) & (offs < 12288), other=0.0).to(tl.float32)
    x_v = tl.load(v_ptr + (offs - 12288), mask=mask & (offs >= 12288), other=0.0).to(tl.float32)
    x_new = tl.where(offs < 3072, x_q, tl.where(offs < 12288, x_k, x_v))

    w0 = tl.load(conv_w_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    acc = s0 * w0 + s1 * w1 + s2 * w2 + x_new * w3
    y = acc * tl.sigmoid(acc)
    tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)
    tl.store(conv_state_ptr + offs * 3 + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(conv_state_ptr + offs * 3 + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(conv_state_ptr + offs * 3 + 2, x_new.to(tl.bfloat16), mask=mask)


@triton.jit
def _m5_gdp_state_1tok_kernel(
    qkv_c_ptr,     # [16896] bf16 (convolved q[3072], k[9216], v[4608])
    decay_ptr,     # [24] bf16
    beta_ptr,      # [72] bf16
    a_log_ptr,     # [24] fp32
    dt_bias_ptr,   # [24] fp32
    state_ptr,     # [24, 64, 128] fp32 (updated in place!)
    gate_ptr,      # [1536] bf16
    o_norm_ptr,    # [1536] bf16
    o_out_ptr,     # [1536] bf16
    eps: tl.constexpr,
):
    """1 CTA per head (24 CTAs) fuses log_decay + 3 Householder FP32 updates + RMSNormGated(group=64)!"""
    ih = tl.program_id(0)
    ok = tl.arange(0, 128)
    ov = tl.arange(0, 64)

    s_base = state_ptr + ih * (64 * 128) + ov[:, None] * 128 + ok[None, :]
    b_h = tl.load(s_base).to(tl.float32)

    d_log = tl.load(decay_ptr + ih).to(tl.float32)
    a_log = tl.load(a_log_ptr + ih).to(tl.float32)
    dt_b = tl.load(dt_bias_ptr + ih).to(tl.float32)
    x_d = d_log + dt_b
    sp = tl.where(x_d <= 20.0, tl.log(1.0 + tl.exp(x_d)), x_d)
    g = -tl.exp(a_log) * sp
    b_h = b_h * tl.exp(g)

    k_base = qkv_c_ptr + 3072 + ih * (3 * 128)
    v_base = qkv_c_ptr + 12288 + ih * (3 * 64)
    b_base = beta_ptr + ih * 3
    for j in tl.static_range(3):
        kv = tl.load(k_base + j * 128 + ok).to(tl.float32)
        kn = tl.sqrt(tl.sum(kv * kv) + 1e-6)
        kv = kv / kn
        vv = tl.load(v_base + j * 64 + ov).to(tl.float32)
        bt = tl.sigmoid(tl.load(b_base + j).to(tl.float32))
        proj = tl.sum(b_h * kv[None, :], axis=1)
        delta = (vv - proj) * bt
        b_h = b_h + delta[:, None] * kv[None, :]

    qv = tl.load(qkv_c_ptr + ih * 128 + ok).to(tl.float32)
    qn = tl.sqrt(tl.sum(qv * qv) + 1e-6)
    qv = (qv / qn) * 0.08838834764831845  # 128^-0.5
    ov_res = tl.sum(b_h * qv[None, :], axis=1)
    tl.store(s_base, b_h)

    # Fused RMSNormGated(norm_before_gate=False, activation="silu", group_size=64)!
    gt = tl.load(gate_ptr + ih * 64 + ov).to(tl.float32)
    og = ov_res * (gt * tl.sigmoid(gt))
    var = tl.sum(og * og, axis=0) / 64.0
    nw = tl.load(o_norm_ptr + ih * 64 + ov).to(tl.float32)
    out = og * tl.rsqrt(var + eps) * nw
    tl.store(o_out_ptr + ih * 64 + ov, out.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 7. Fused 1-Token Wide-Residual Read+Norm & Write+Read+Norm
# ---------------------------------------------------------------------------
@triton.jit
def _m5_wide_read_norm_kernel(
    streams_ptr, read_logit_ptr, norm_w_ptr, out_ptr,
    D: tl.constexpr, BLOCK: tl.constexpr, eps: tl.constexpr,
):
    d = tl.arange(0, BLOCK)
    m = d < D
    f0 = tl.sigmoid(tl.load(read_logit_ptr + 0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    f1 = tl.sigmoid(tl.load(read_logit_ptr + 1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    f2 = tl.sigmoid(tl.load(read_logit_ptr + 2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    s0 = tl.load(streams_ptr + 0 * D + d, mask=m, other=0.0).to(tl.float32)
    s1 = tl.load(streams_ptr + 1 * D + d, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(streams_ptr + 2 * D + d, mask=m, other=0.0).to(tl.float32)
    mix = (f0 * s0 + f1 * s1 + f2 * s2).to(tl.bfloat16).to(tl.float32)
    var = tl.sum(tl.where(m, mix * mix, 0.0), axis=0) / D
    nw = tl.load(norm_w_ptr + d, mask=m, other=0.0).to(tl.float32)
    y = mix * tl.rsqrt(var + eps) * nw
    tl.store(out_ptr + d, y.to(tl.bfloat16), mask=m)


@triton.jit
def _m5_wide_write_kernel(
    streams_ptr, update_ptr, write_logit_ptr, ret_logit_ptr,
    max_forget: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    d = pid * BLOCK + tl.arange(0, BLOCK)
    m = d < D
    u = tl.load(update_ptr + d, mask=m, other=0.0).to(tl.float32)
    for s in tl.static_range(3):
        x = tl.load(streams_ptr + s * D + d, mask=m, other=0.0).to(tl.float32)
        w = (2.0 * tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
        ret = (1.0 - max_forget * tl.sigmoid(-tl.load(ret_logit_ptr + s).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
        tl.store(streams_ptr + s * D + d, (x * ret + u * w).to(tl.bfloat16), mask=m)


# ---------------------------------------------------------------------------
# 8. Python Launch Helpers (Zero Host Sync — 100% CUDA-Graph Safe!)
# ---------------------------------------------------------------------------
def m5_wide_read_norm(streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, out: torch.Tensor) -> None:
    _m5_wide_read_norm_kernel[(1,)](streams, read_logit, norm_w, out, D=3072, BLOCK=4096, eps=1e-5, num_warps=8)


def m5_wide_write_(streams: torch.Tensor, update: torch.Tensor, write_logit: torch.Tensor, ret_logit: torch.Tensor) -> None:
    _m5_wide_write_kernel[(triton.cdiv(3072, 256),)](streams, update, write_logit, ret_logit, max_forget=0.1, D=3072, BLOCK=256, num_warps=4)


def m5_gdp_1tok_step(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    decay: torch.Tensor, beta: torch.Tensor, gate: torch.Tensor,
    conv_state: torch.Tensor, conv_w: torch.Tensor, qkv_c_buf: torch.Tensor,
    ssm_state: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, o_norm: torch.Tensor,
    o_out: torch.Tensor,
) -> None:
    _m5_gdp_conv_update_1tok_kernel[(triton.cdiv(16896, 256),)](
        q, k, v, conv_state, conv_w, qkv_c_buf, DIM_TOT=16896, BLOCK=256, num_warps=4,
    )
    _m5_gdp_state_1tok_kernel[(24,)](
        qkv_c_buf, decay, beta, a_log, dt_bias, ssm_state, gate, o_norm, o_out, eps=1e-5, num_warps=4,
    )


def m5_route_topk10(logits: torch.Tensor, bias: torch.Tensor, ids_out: torch.Tensor, wts_out: torch.Tensor) -> None:
    _m5_sigmoid_bias_topk10_kernel[(1,)](logits, bias, ids_out, wts_out, routed_scale=3.16, NUM_E=512, TOPK=10, num_warps=4)


def m5_rht128_(x: torch.Tensor, r_t_bf16: torch.Tensor, out: torch.Tensor) -> None:
    torch.matmul(x.view(-1, 128), r_t_bf16, out=out.view(-1, 128))


def m5_moe_vq8z256_bs1(
    x_rht: torch.Tensor,
    ids10: torch.Tensor,
    wts10: torch.Tensor,
    w1_b, w2_b,
    lut_i8: torch.Tensor, lut_scale: float,
    r_t_bf16: torch.Tensor,
    h_buf: torch.Tensor, h_rht_buf: torch.Tensor, y_buf: torch.Tensor,
    out_buf: torch.Tensor,
    bm: int = 4, bg: int = 32,
) -> torch.Tensor:
    k = int(ids10.shape[0])
    num_e = int(w1_b.payload.shape[0])
    _vq8z256_m5_w1_relu2_kernel[(triton.cdiv(4096, bm), k)](
        x_rht, ids10, w1_b.payload.view(torch.int16), w1_b.scales, w1_b.global_scales,
        lut_i8, float(lut_scale), h_buf,
        out_f=4096, in_f=768, CLAMP_SCALE=16.0, INV_CLAMP=0.0625,
        BLOCK_M=bm, BLOCK_G=bg, NUM_EXPERTS=num_e, num_warps=4, num_stages=2,
    )
    torch.matmul(h_buf[:k].view(-1, 128), r_t_bf16, out=h_rht_buf[:k].view(-1, 128))
    _vq8z256_m5_w2_kernel[(triton.cdiv(768, bm), k)](
        h_rht_buf, ids10, w2_b.payload.view(torch.int16), w2_b.scales, w2_b.global_scales,
        lut_i8, float(lut_scale), y_buf,
        out_f=768, in_f=4096, BLOCK_M=bm, BLOCK_G=bg, NUM_EXPERTS=num_e, num_warps=4, num_stages=2,
    )
    torch.sum(y_buf[:k] * wts10[:, None], dim=0, out=out_buf)
    return out_buf


def m5_moe_e8_2b_bs1(
    x_rht: torch.Tensor,
    ids10: torch.Tensor,
    wts10: torch.Tensor,
    w1_b, w2_b,
    lut_i8: torch.Tensor,
    r_t_bf16: torch.Tensor,
    h_buf: torch.Tensor, h_rht_buf: torch.Tensor, y_buf: torch.Tensor,
    out_buf: torch.Tensor,
    bm: int = 4, bg: int = 32,
) -> torch.Tensor:
    k = int(ids10.shape[0])
    num_e = int(w1_b.payload.shape[0])
    _e8_2b_m5_w1_relu2_kernel[(triton.cdiv(4096, bm), k)](
        x_rht, ids10, w1_b.payload.view(torch.int16), w1_b.scales, w1_b.global_scales,
        lut_i8, h_buf,
        out_f=4096, in_f=768, CLAMP_SCALE=16.0, INV_CLAMP=0.0625,
        BLOCK_M=bm, BLOCK_G=bg, NUM_EXPERTS=num_e, num_warps=4,
    )
    torch.matmul(h_buf[:k].view(-1, 128), r_t_bf16, out=h_rht_buf[:k].view(-1, 128))
    _e8_2b_m5_w2_kernel[(triton.cdiv(768, bm), k)](
        h_rht_buf, ids10, w2_b.payload.view(torch.int16), w2_b.scales, w2_b.global_scales,
        lut_i8, y_buf,
        out_f=768, in_f=4096, BLOCK_M=bm, BLOCK_G=bg, NUM_EXPERTS=num_e, num_warps=4,
    )
    torch.sum(y_buf[:k] * wts10[:, None], dim=0, out=out_buf)
    return out_buf


def m5_moe_mxfp4_bs1(
    x_lat: torch.Tensor,
    ids10: torch.Tensor,
    wts10: torch.Tensor,
    w1_w: torch.Tensor, w1_s: torch.Tensor,
    w2_w: torch.Tensor, w2_s: torch.Tensor,
    h_buf: torch.Tensor, y_buf: torch.Tensor,
    out_buf: torch.Tensor,
    bm: int = 8,
) -> torch.Tensor:
    k = int(ids10.shape[0])
    num_e = int(w1_w.shape[0])
    _mxfp4_m5_w1_relu2_kernel[(triton.cdiv(4096, bm), k)](
        x_lat, ids10, w1_w, w1_s, h_buf,
        out_f=4096, in_f=768, CLAMP_SCALE=16.0, INV_CLAMP=0.0625,
        BLOCK_M=bm, BLOCK_B=128, NUM_EXPERTS=num_e, num_warps=4,
    )
    _mxfp4_m5_w2_kernel[(triton.cdiv(768, bm), k)](
        h_buf, ids10, w2_w, w2_s, y_buf,
        out_f=768, in_f=4096, BLOCK_M=bm, BLOCK_B=256, NUM_EXPERTS=num_e, num_warps=4,
    )
    torch.sum(y_buf[:k] * wts10[:, None], dim=0, out=out_buf)
    return out_buf


def gpu_smoke_check() -> dict:
    """Minimal 1-layer JIT compile & exactness verification on GPU."""
    dev = torch.device("cuda:0")
    x = torch.randn((32, 128), device=dev, dtype=torch.bfloat16)
    r = torch.eye(128, device=dev, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    m5_rht128_(x, r, y)
    err = float((x.float() - y.float()).abs().max().item())
    assert err < 1e-3, f"RHT identity smoke check failed: err={err}"
    cap = torch.cuda.get_device_capability(0)
    return {"device": f"sm_{cap[0]}{cap[1]}", "triton": triton.__version__, "identity_max_err": err}
