"""Exact native MXFP4 2-tier (gpu + stream) PyTorch/Triton implementation of Mistral 5 Nano."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from zerolattice.config_m5 import (
    BLOCK_SPECS,
    CLAMP_SCALE,
    DIM,
    DSA_HEAD_DIM,
    DSA_IDX_DIM,
    DSA_IDX_HEADS,
    DSA_IDX_NORM_EPS,
    DSA_Q_HEADS,
    DSA_TOPK,
    GDP_CONV_DIM,
    GDP_CONV_K,
    GDP_HOUSEHOLDER,
    GDP_K_DIM,
    GDP_O_DIM,
    GDP_QK_DIM,
    GDP_QK_HEADS,
    GDP_Q_DIM,
    GDP_V_DIM,
    GDP_V_DIM_TOT,
    GDP_V_HEADS,
    MOE_HIDDEN_DIM,
    MOE_LATENT_DIM,
    MOE_NUM_EXPERTS,
    MOE_ROUTED_SCALE,
    MOE_TOP_K,
    NORM_EPS,
    NUM_BLOCKS,
    VOCAB_SIZE,
    WIDE_MAX_FORGET,
    WIDE_NUM_STREAMS,
    BlockSpec,
    clamped_relu2,
    dequantize_mxfp4_e8m0,
    rms_norm,
    rms_norm_gated,
)
from zerolattice.kernels_m5 import (
    dsa_fp8_kv_dequant,
    dsa_fp8_kv_quant,
    dsa_indexer_quant_fp8,
    dsa_sparse_mqa_decode_fp8,
    gdp_recurrent_triton,
    mxfp4_experts_gemv_bs1,
)
RawSafetensorsStoreM5 = Any  # type: ignore


@dataclass
class M5Cache:
    """Exact hybrid cache: 32 GDP conv+FP32 states (~26 MiB) + 8 DSA fp8_ds_mla & indexer caches."""

    gdp_conv: dict[int, torch.Tensor] = field(default_factory=dict)
    gdp_ssm: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_kf8: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_ks: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_vf8: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_vs: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_idx_kf8: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_idx_ks: dict[int, torch.Tensor] = field(default_factory=dict)
    dsa_len: dict[int, int] = field(default_factory=dict)
    seq_len: int = 0
    max_len: int = 4096

    @classmethod
    def allocate(cls, device: torch.device | str, max_len: int = 4096) -> "M5Cache":
        dev = torch.device(device)
        c = cls(max_len=max_len)
        for s in BLOCK_SPECS:
            if s.is_gdp:
                c.gdp_conv[s.block_idx] = torch.zeros((GDP_CONV_DIM, GDP_CONV_K - 1), dtype=torch.bfloat16, device=dev)
                c.gdp_ssm[s.block_idx] = torch.zeros((GDP_V_HEADS, GDP_V_DIM, GDP_QK_DIM), dtype=torch.float32, device=dev)
            else:
                c.dsa_kf8[s.block_idx] = torch.empty((max_len, DSA_HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
                c.dsa_ks[s.block_idx] = torch.empty((max_len, 2), dtype=torch.float32, device=dev)
                c.dsa_vf8[s.block_idx] = torch.empty((max_len, DSA_HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
                c.dsa_vs[s.block_idx] = torch.empty((max_len, 2), dtype=torch.float32, device=dev)
                c.dsa_idx_kf8[s.block_idx] = torch.empty((max_len, DSA_IDX_DIM), dtype=torch.float8_e4m3fn, device=dev)
                c.dsa_idx_ks[s.block_idx] = torch.empty((max_len,), dtype=torch.float32, device=dev)
                c.dsa_len[s.block_idx] = 0
        return c

    def reset(self) -> None:
        for t in self.gdp_conv.values():
            t.zero_()
        for t in self.gdp_ssm.values():
            t.zero_()
        for k in self.dsa_len:
            self.dsa_len[k] = 0
        self.seq_len = 0

    def ensure_capacity(self, needed: int) -> None:
        if needed <= self.max_len:
            return
        new_cap = max(needed, int(self.max_len * 1.5))
        for bi in list(self.dsa_len.keys()):
            old_n = self.dsa_len[bi]
            dev = self.dsa_kf8[bi].device
            for d, shape, dt in (
                (self.dsa_kf8, (new_cap, DSA_HEAD_DIM), torch.float8_e4m3fn),
                (self.dsa_ks, (new_cap, 2), torch.float32),
                (self.dsa_vf8, (new_cap, DSA_HEAD_DIM), torch.float8_e4m3fn),
                (self.dsa_vs, (new_cap, 2), torch.float32),
                (self.dsa_idx_kf8, (new_cap, DSA_IDX_DIM), torch.float8_e4m3fn),
                (self.dsa_idx_ks, (new_cap,), torch.float32),
            ):
                nb = torch.empty(shape, dtype=dt, device=dev)
                if old_n > 0:
                    nb[:old_n].copy_(d[bi][:old_n])
                d[bi] = nb
        self.max_len = new_cap


class WideResConn(nn.Module):
    def __init__(self, read_logit: torch.Tensor, write_logit: torch.Tensor | None = None, retention_logit: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("read_logit", read_logit.to(torch.float32).contiguous())
        if write_logit is not None and retention_logit is not None:
            self.register_buffer("write_logit", write_logit.to(torch.float32).contiguous())
            self.register_buffer("retention_logit", retention_logit.to(torch.float32).contiguous())
        else:
            self.write_logit = None
            self.retention_logit = None

    def read_normed(self, streams: torch.Tensor, norm_w: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
        # Match WideResidualReadout: bf16 factors @ streams
        # streams: [T, 3, 3072]
        f = torch.sigmoid(self.read_logit.float()).to(streams.dtype)
        mixed = torch.einsum("s,tsd->td", f, streams)
        return rms_norm(mixed.to(norm_w.dtype), norm_w, eps=eps)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        assert self.write_logit is not None and self.retention_logit is not None
        w = (2.0 * torch.sigmoid(self.write_logit.float())).to(streams.dtype).view(1, WIDE_NUM_STREAMS, 1)
        ret = (1.0 - WIDE_MAX_FORGET * torch.sigmoid(-self.retention_logit.float())).to(streams.dtype).view(1, WIDE_NUM_STREAMS, 1)
        return torch.addcmul(streams * ret, update.to(streams.dtype).unsqueeze(1), w)


def run_embed(embed_mod: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Safe embedding lookup supporting nn.Embedding and FP8Embedding (Trap #23 uint8 view!)."""
    if hasattr(embed_mod, "weight_fp8") and hasattr(embed_mod, "row_scale"):
        w = F.embedding(ids, embed_mod.weight_fp8.view(torch.uint8)).view(torch.float8_e4m3fn).to(torch.bfloat16)
        s = F.embedding(ids, embed_mod.row_scale.unsqueeze(-1)).to(torch.bfloat16)
        return w * s
    return embed_mod(ids)


def run_lm_head_fp32(lm_head: nn.Module, hf: torch.Tensor, chunk_rows: int = 16384) -> torch.Tensor:
    """FP32 lm_head honoring unemb_logits_in_fp32=true without 1.5 GiB FP8 dequant spikes.

    - nn.Linear: exact F.linear(hf.float(), lm_head.weight.float())
    - FP8Linear:
        * T==1 inference: fp8_gemv_bs1 (0 MB temp!) -> .float()
        * T>1 or autograd: chunks of 16384 rows (~192 MiB buffer, 8x smaller than 65536 non-inplace!)
    """
    if isinstance(lm_head, nn.Linear):
        return F.linear(hf.float(), lm_head.weight.float())
    if hasattr(lm_head, "weight_fp8") and hasattr(lm_head, "row_scale"):
        if hf.shape[0] == 1 and not torch.is_grad_enabled():
            from zerolattice.dense_triton import fp8_gemv_bs1
            y = fp8_gemv_bs1(
                hf[0].to(torch.bfloat16),
                lm_head.weight_fp8,
                lm_head.row_scale,
                lm_head.out_features,
                lm_head.in_features,
            )
            return y.float().unsqueeze(0)
        hf_f = hf.float()
        out_f = int(lm_head.out_features)
        chunks = []
        use_ckpt = torch.is_grad_enabled() and hf_f.requires_grad
        for s in range(0, out_f, chunk_rows):
            e = min(out_f, s + chunk_rows)
            if use_ckpt:
                from torch.utils.checkpoint import checkpoint as _gc
                def _ck(x_in: torch.Tensor, _s: int = s, _e: int = e) -> torch.Tensor:
                    wc = lm_head.weight_fp8[_s:_e].float() * lm_head.row_scale[_s:_e].unsqueeze(-1)
                    return F.linear(x_in, wc)
                chunks.append(_gc(_ck, hf_f, use_reentrant=False))
            else:
                wc = lm_head.weight_fp8[s:e].float()
                wc.mul_(lm_head.row_scale[s:e].unsqueeze(-1))
                chunks.append(F.linear(hf_f, wc))
                del wc
        return torch.cat(chunks, dim=-1)
    return lm_head(hf).float()


def _lin(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Always call mod(x) so PyTorch forward hooks fire on nn.Linear too (xray_m5 & ldlq_m5 Hessians!).
    return mod(x)


def _make_linear_from_store(store: RawSafetensorsStoreM5, key: str, dev: torch.device) -> nn.Linear:
    w = store.load_tensor(key, device=dev, dtype=torch.bfloat16)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
    lin.weight.data.copy_(w)
    lin.weight.requires_grad_(False)
    return lin


class Mistral5GDP(nn.Module):
    def __init__(self, spec: BlockSpec, store: RawSafetensorsStoreM5, dev: torch.device):
        super().__init__()
        p = f"layers.{spec.mixer_sublayer}.attention"
        self.block_idx = spec.block_idx
        self.wq = _make_linear_from_store(store, f"{p}.wq.weight", dev)
        self.wk = _make_linear_from_store(store, f"{p}.wk.weight", dev)
        self.wv = _make_linear_from_store(store, f"{p}.wv.weight", dev)
        self.wo_gate = _make_linear_from_store(store, f"{p}.wo_gate.weight", dev)
        self.wo = _make_linear_from_store(store, f"{p}.wo.weight", dev)
        self.w_decay = _make_linear_from_store(store, f"{p}.w_decay.weight", dev)
        self.w_beta = _make_linear_from_store(store, f"{p}.w_beta.weight", dev)
        self.register_buffer("q_conv1d", store.load_tensor(f"{p}.q_conv1d.weight", device=dev, dtype=torch.bfloat16))
        self.register_buffer("k_conv1d", store.load_tensor(f"{p}.k_conv1d.weight", device=dev, dtype=torch.bfloat16))
        self.register_buffer("v_conv1d", store.load_tensor(f"{p}.v_conv1d.weight", device=dev, dtype=torch.bfloat16))
        self.register_buffer("o_norm", store.load_tensor(f"{p}.o_norm.weight", device=dev, dtype=torch.bfloat16))
        self.register_buffer("A_log", store.load_tensor(f"{p}.decay.A_log", device=dev, dtype=torch.float32))
        self.register_buffer("dt_bias", store.load_tensor(f"{p}.decay.dt_bias", device=dev, dtype=torch.float32))
        self.use_triton_gdp = True
        self.prefill_scratch: Any = None

    def forward(self, h: torch.Tensor, cache: M5Cache | None = None) -> torch.Tensor:
        T = h.shape[0]
        if self.prefill_scratch is not None and T > 1 and h.is_cuda and not torch.is_grad_enabled():
            from zerolattice.prefill_m5 import fast_nvfp4_linear
            q = fast_nvfp4_linear(self.wq, h, self.prefill_scratch)
            k = fast_nvfp4_linear(self.wk, h, self.prefill_scratch)
            v = fast_nvfp4_linear(self.wv, h, self.prefill_scratch)
            gate = fast_nvfp4_linear(self.wo_gate, h, self.prefill_scratch)
        else:
            q = _lin(self.wq, h)
            k = _lin(self.wk, h)
            v = _lin(self.wv, h)
            gate = _lin(self.wo_gate, h)
        decay = F.linear(h, self.w_decay.weight)
        beta_logits = F.linear(h, self.w_beta.weight)

        qkv = torch.cat((q, k, v), dim=-1)  # [T, 16896]
        conv_w = torch.cat((self.q_conv1d, self.k_conv1d, self.v_conv1d), dim=0)  # [16896, 4]
        if cache is not None:
            cs = cache.gdp_conv[self.block_idx]  # [16896, 3]
            qkv_t = torch.cat((cs, qkv.T), dim=1)  # [16896, 3 + T]
            cs.copy_(qkv_t[:, -(GDP_CONV_K - 1) :])
        else:
            pad = torch.zeros((GDP_CONV_DIM, GDP_CONV_K - 1), dtype=qkv.dtype, device=qkv.device)
            qkv_t = torch.cat((pad, qkv.T), dim=1)
        # Depthwise conv1d + SiLU (exact match to causal_conv1d_fn/update with bias=None, activation="silu")
        qkv_c = F.conv1d(qkv_t.unsqueeze(0), conv_w.unsqueeze(1), groups=GDP_CONV_DIM)[0].T  # [T, 16896]
        qkv_c = F.silu(qkv_c).contiguous()

        qc, kc, vc = qkv_c.split([GDP_Q_DIM, GDP_K_DIM, GDP_V_DIM_TOT], dim=-1)
        qt = qc.view(T, GDP_QK_HEADS, GDP_QK_DIM)
        kt = kc.view(T, GDP_QK_HEADS, GDP_HOUSEHOLDER, GDP_QK_DIM)
        vt = vc.view(T, GDP_V_HEADS, GDP_HOUSEHOLDER, GDP_V_DIM)
        g = -torch.exp(self.A_log.float()) * F.softplus(decay.float() + self.dt_bias.float())  # [T, 24]
        beta = torch.sigmoid(beta_logits.float()).view(T, GDP_V_HEADS, GDP_HOUSEHOLDER)

        if cache is not None:
            state = cache.gdp_ssm[self.block_idx]
        else:
            state = torch.zeros((GDP_V_HEADS, GDP_V_DIM, GDP_QK_DIM), dtype=torch.float32, device=h.device)

        if self.use_triton_gdp and h.is_cuda:
            out_h = gdp_recurrent_triton(qt, kt, vt, g, beta, state)
        else:
            # Pure FP32 reference loop (parity check anchor!)
            out_h = torch.empty((T, GDP_V_HEADS, GDP_V_DIM), dtype=h.dtype, device=h.device)
            sc = GDP_QK_DIM ** -0.5
            for t in range(T):
                state.mul_(torch.exp(g[t])[:, None, None])
                for j in range(GDP_HOUSEHOLDER):
                    kj = kt[t, :, j].float()
                    kj = kj / torch.sqrt((kj * kj).sum(dim=-1, keepdim=True) + 1e-6)
                    vj = vt[t, :, j].float()
                    proj = torch.einsum("hvk,hk->hv", state, kj)
                    delta = (vj - proj) * beta[t, :, j, None]
                    state.add_(delta[:, :, None] * kj[:, None, :])
                qq = qt[t].float()
                qq = (qq / torch.sqrt((qq * qq).sum(dim=-1, keepdim=True) + 1e-6)) * sc
                out_h[t] = torch.einsum("hvk,hk->hv", state, qq).to(h.dtype)

        o_flat = out_h.reshape(T, GDP_O_DIM)
        o_normed = rms_norm_gated(o_flat, gate, self.o_norm, group_size=GDP_V_DIM, eps=NORM_EPS)
        if self.prefill_scratch is not None and T > 1 and h.is_cuda and not torch.is_grad_enabled():
            from zerolattice.prefill_m5 import fast_nvfp4_linear
            return fast_nvfp4_linear(self.wo, o_normed, self.prefill_scratch)
        return _lin(self.wo, o_normed)


class Mistral5DSA(nn.Module):
    def __init__(self, spec: BlockSpec, store: RawSafetensorsStoreM5, dev: torch.device):
        super().__init__()
        p = f"layers.{spec.mixer_sublayer}.attention"
        self.block_idx = spec.block_idx
        self.wq = _make_linear_from_store(store, f"{p}.wq.weight", dev)
        self.wk = _make_linear_from_store(store, f"{p}.wk.weight", dev)
        self.wv = _make_linear_from_store(store, f"{p}.wv.weight", dev)
        self.wo = _make_linear_from_store(store, f"{p}.wo.weight", dev)
        # Lightning Indexer (kept BF16/FP32 — tiny ~4 MB per layer)
        ip = f"{p}.indexer"
        self.register_buffer("q_in_ln_w", store.load_tensor(f"{ip}.q_input_norm.weight", device=dev, dtype=torch.bfloat16))
        self.register_buffer("q_in_ln_b", store.load_tensor(f"{ip}.q_input_norm.bias", device=dev, dtype=torch.bfloat16))
        self.idx_wq_b = _make_linear_from_store(store, f"{ip}.wq_b.weight", dev)
        self.idx_wk = _make_linear_from_store(store, f"{ip}.wk.weight", dev)
        self.idx_wproj = _make_linear_from_store(store, f"{ip}.weights_proj.weight", dev)
        self.register_buffer("k_ln_w", store.load_tensor(f"{ip}.k_norm.weight", device=dev, dtype=torch.bfloat16))
        self.register_buffer("k_ln_b", store.load_tensor(f"{ip}.k_norm.bias", device=dev, dtype=torch.bfloat16))
        self.idx_scale = (DSA_IDX_DIM ** -0.5) * (DSA_IDX_HEADS ** -0.5)
        self.attn_scale = DSA_HEAD_DIM ** -0.5
        self.use_fp8_kv = True

    def _compute_idx_q_k_w(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = h.shape[0]
        qn = F.layer_norm(h, (DIM,), self.q_in_ln_w, self.q_in_ln_b, eps=DSA_IDX_NORM_EPS)
        q_idx = F.linear(qn, self.idx_wq_b.weight).view(T, DSA_IDX_HEADS, DSA_IDX_DIM)
        k_raw = F.linear(h, self.idx_wk.weight)
        k_idx = F.layer_norm(k_raw, (DSA_IDX_DIM,), self.k_ln_w, self.k_ln_b, eps=DSA_IDX_NORM_EPS)
        w_idx = F.linear(h, self.idx_wproj.weight).float() * self.idx_scale
        return dsa_indexer_quant_fp8(q_idx, k_idx, w_idx)

    def forward(self, h: torch.Tensor, cache: M5Cache | None = None) -> torch.Tensor:
        T = h.shape[0]
        q = _lin(self.wq, h).view(T, DSA_Q_HEADS, DSA_HEAD_DIM)
        k = _lin(self.wk, h)  # [T, 256]
        v = _lin(self.wv, h)  # [T, 256]

        q_if8, w_i, k_if8, k_is = self._compute_idx_q_k_w(h)
        if self.use_fp8_kv:
            kf8, ks, vf8, vs = dsa_fp8_kv_quant(k, v)
        else:
            kf8, ks, vf8, vs = k, None, v, None

        if cache is not None:
            start = cache.dsa_len[self.block_idx]
            end = start + T
            cache.ensure_capacity(end)
            if self.use_fp8_kv:
                cache.dsa_kf8[self.block_idx][start:end].copy_(kf8)
                cache.dsa_ks[self.block_idx][start:end].copy_(ks)
                cache.dsa_vf8[self.block_idx][start:end].copy_(vf8)
                cache.dsa_vs[self.block_idx][start:end].copy_(vs)
                kf8_all = cache.dsa_kf8[self.block_idx][:end]
                ks_all = cache.dsa_ks[self.block_idx][:end]
                vf8_all = cache.dsa_vf8[self.block_idx][:end]
                vs_all = cache.dsa_vs[self.block_idx][:end]
            else:
                raise RuntimeError("M5Cache expects use_fp8_kv=True")
            cache.dsa_idx_kf8[self.block_idx][start:end].copy_(k_if8)
            cache.dsa_idx_ks[self.block_idx][start:end].copy_(k_is)
            ki_f8_all = cache.dsa_idx_kf8[self.block_idx][:end]
            ki_s_all = cache.dsa_idx_ks[self.block_idx][:end]
            cache.dsa_len[self.block_idx] = end
        else:
            start = 0
            end = T
            kf8_all, ks_all, vf8_all, vs_all = kf8, ks, vf8, vs
            ki_f8_all, ki_s_all = k_if8, k_is

        # Fast path: when end <= 2048, every causal token fits in top-2048 -> exact dense causal SDPA!
        if end <= DSA_TOPK:
            if self.use_fp8_kv:
                kd, vd = dsa_fp8_kv_dequant(kf8_all, ks_all, vf8_all, vs_all, out_dtype=q.dtype)
            else:
                kd, vd = kf8_all, vf8_all
            # q: [1, 16, T, 256], kd/vd: [1, 16, end, 256] (expand single KV head without copy)
            q_s = q.transpose(0, 1).unsqueeze(0)
            k_s = kd.unsqueeze(0).unsqueeze(0).expand(1, DSA_Q_HEADS, end, DSA_HEAD_DIM)
            v_s = vd.unsqueeze(0).unsqueeze(0).expand(1, DSA_Q_HEADS, end, DSA_HEAD_DIM)
            if T == 1:
                ao = F.scaled_dot_product_attention(q_s, k_s, v_s, scale=self.attn_scale)
            elif start == 0:
                ao = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, scale=self.attn_scale)
            else:
                pos_q = torch.arange(start, end, device=h.device)[:, None]
                pos_k = torch.arange(end, device=h.device)[None, :]
                mask = pos_k <= pos_q
                ao = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=mask, scale=self.attn_scale)
            return _lin(self.wo, ao[0].transpose(0, 1).reshape(T, DSA_Q_HEADS * DSA_HEAD_DIM))

        # Sparse path (end > 2048): exact Lightning Indexer ReLU MQA scoring -> top-2048!
        if T == 1 and self.use_fp8_kv and h.is_cuda:
            # Fast single-token decode via Triton kernel
            ki_f = ki_f8_all.float()
            dots = torch.matmul(q_if8[0].float(), ki_f.T)  # [4, end]
            scores = (w_i[0, :, None] * F.relu(dots)).sum(dim=0) * ki_s_all  # [end]
            _, topk_idx = torch.topk(scores, k=DSA_TOPK, dim=0)
            ao = dsa_sparse_mqa_decode_fp8(q[0], kf8_all, ks_all, vf8_all, vs_all, topk_idx.to(torch.int32), end)
            return _lin(self.wo, ao.reshape(1, DSA_Q_HEADS * DSA_HEAD_DIM))

        # Chunked prefill sparse attention (memory-bounded, on-demand FP8 KV dequant only on selected rows!)
        ki_f = ki_f8_all.float()  # [end, 128]
        out_all = torch.empty((T, DSA_Q_HEADS, DSA_HEAD_DIM), dtype=q.dtype, device=h.device)
        ch = 64
        for t0 in range(0, T, ch):
            t1 = min(T, t0 + ch)
            max_k = start + t1
            if max_k <= DSA_TOPK:
                if self.use_fp8_kv:
                    kd_sub, vd_sub = dsa_fp8_kv_dequant(
                        kf8_all[:max_k], ks_all[:max_k], vf8_all[:max_k], vs_all[:max_k], out_dtype=q.dtype
                    )
                else:
                    kd_sub, vd_sub = kf8_all[:max_k], vf8_all[:max_k]
                pos_q = torch.arange(start + t0, start + t1, device=h.device)[:, None]
                pos_k = torch.arange(max_k, device=h.device)[None, :]
                mask = pos_k <= pos_q
                q_s = q[t0:t1].transpose(0, 1).unsqueeze(0)
                k_s = kd_sub.unsqueeze(0).unsqueeze(0).expand(1, DSA_Q_HEADS, max_k, DSA_HEAD_DIM)
                v_s = vd_sub.unsqueeze(0).unsqueeze(0).expand(1, DSA_Q_HEADS, max_k, DSA_HEAD_DIM)
                ao = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=mask, scale=self.attn_scale)
                out_all[t0:t1] = ao[0].transpose(0, 1)
                del kd_sub, vd_sub
                continue
            # Compute causal indexer scores for [t0:t1] against [0:max_k] (keep temp <= 32 MiB)
            qc = q_if8[t0:t1].float()       # [c, 4, 128]
            wc = w_i[t0:t1]                 # [c, 4]
            kc_sub = ki_f[:max_k]           # [max_k, 128]
            sc_sub = ki_s_all[:max_k]       # [max_k]
            scores = torch.zeros((t1 - t0, max_k), dtype=torch.float32, device=h.device)
            for ih in range(DSA_IDX_HEADS):
                d = torch.matmul(qc[:, ih, :], kc_sub.T)
                d.relu_()
                d.mul_(wc[:, ih : ih + 1])
                scores.add_(d)
                del d
            scores.mul_(sc_sub.unsqueeze(0))
            pos_q = torch.arange(start + t0, start + t1, device=h.device)[:, None]
            pos_k = torch.arange(max_k, device=h.device)[None, :]
            scores.masked_fill_(pos_k > pos_q, -float("inf"))
            topk_idx = torch.topk(scores, k=DSA_TOPK, dim=-1).indices  # [c, 2048]
            del scores
            # Vectorized sub-batched FlashAttention over selected top-2048 KV rows (sub=16 -> 16 MiB K/V!)
            for i0 in range(0, t1 - t0, 16):
                i1 = min(t1 - t0, i0 + 16)
                sel = topk_idx[i0:i1]  # [b, 2048]
                b_sz = int(sel.shape[0])
                if self.use_fp8_kv:
                    sel_flat = sel.reshape(-1)
                    ksel, vsel = dsa_fp8_kv_dequant(
                        kf8_all.view(torch.uint8)[sel_flat].view(torch.float8_e4m3fn),
                        ks_all[sel_flat],
                        vf8_all.view(torch.uint8)[sel_flat].view(torch.float8_e4m3fn),
                        vs_all[sel_flat],
                        out_dtype=q.dtype,
                    )
                    ksel = ksel.reshape(b_sz, DSA_TOPK, DSA_HEAD_DIM)
                    vsel = vsel.reshape(b_sz, DSA_TOPK, DSA_HEAD_DIM)
                else:
                    ksel = kf8_all[sel]
                    vsel = vf8_all[sel]
                qq = q[t0 + i0 : t0 + i1].unsqueeze(2)  # [b, 16, 1, 256]
                ao = F.scaled_dot_product_attention(
                    qq,
                    ksel.unsqueeze(1).expand(-1, DSA_Q_HEADS, -1, -1),
                    vsel.unsqueeze(1).expand(-1, DSA_Q_HEADS, -1, -1),
                    scale=self.attn_scale,
                )
                out_all[t0 + i0 : t0 + i1] = ao.squeeze(2)
                del ksel, vsel
        del ki_f
        return _lin(self.wo, out_all.reshape(T, DSA_Q_HEADS * DSA_HEAD_DIM))


class Mistral5DenseFFN(nn.Module):
    def __init__(self, spec: BlockSpec, store: RawSafetensorsStoreM5, dev: torch.device):
        super().__init__()
        assert spec.ffn_sublayer is not None
        p = f"layers.{spec.ffn_sublayer}.ffn.ffn"
        self.w1 = _make_linear_from_store(store, f"{p}.w1.weight", dev)
        self.w2 = _make_linear_from_store(store, f"{p}.w2.weight", dev)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return _lin(self.w2, clamped_relu2(_lin(self.w1, h), CLAMP_SCALE))


class Mistral5MXFP4Experts(nn.Module):
    """Exact native MXFP4 512-expert pool: 'gpu' (~1.59 GiB) or 'stream' (~0 GiB VRAM)."""

    def __init__(self, spec: BlockSpec, tier: str, store: RawSafetensorsStoreM5, dev: torch.device):
        super().__init__()
        assert spec.ffn_sublayer is not None
        assert tier in ("gpu", "stream")
        self.block_idx = spec.block_idx
        self.ffn_sublayer = spec.ffn_sublayer
        self.tier = tier
        self.store = store
        self.use_triton_mxfp4_bs1 = True
        self._zero_id_t = torch.zeros((1,), dtype=torch.int64, device=dev)
        if tier == "gpu":
            w1w, w1s, w2w, w2s = store.load_block_experts_mxfp4_packed(spec.block_idx, device=dev)
            self.register_buffer("w1_w", w1w, persistent=False)
            self.register_buffer("w1_s", w1s, persistent=False)
            self.register_buffer("w2_w", w2w, persistent=False)
            self.register_buffer("w2_s", w2s, persistent=False)

    def forward(self, x_lat: torch.Tensor, top_ids: torch.Tensor, top_wts: torch.Tensor) -> torch.Tensor:
        # x_lat: [T, 768], top_ids: [T, 10], top_wts: [T, 10] fp32
        T = x_lat.shape[0]
        dt = x_lat.dtype
        out = torch.zeros((T, MOE_LATENT_DIM), dtype=torch.float32, device=x_lat.device)
        if T == 1:
            if self.use_triton_mxfp4_bs1 and x_lat.is_cuda:
                if self.tier == "gpu":
                    eids = top_ids[0].to(torch.int64)
                    h = clamped_relu2(
                        mxfp4_experts_gemv_bs1(x_lat[0], self.w1_w, self.w1_s, eids, dt),
                        CLAMP_SCALE,
                    )
                    acc = out[0]
                    wts = top_wts[0]
                    for pos in range(eids.shape[0]):
                        yk = mxfp4_experts_gemv_bs1(h[pos], self.w2_w, self.w2_s, eids[pos : pos + 1], torch.float32)[0]
                        acc.add_(yk * wts[pos])
                    return out.to(dt)
                # stream tier: use Triton MXFP4 GEMV directly on staged uint8 buffers (avoids BF16 dequant alloc!)
                ids = top_ids[0].tolist()
                wts = top_wts[0]
                acc = out[0]
                for pos, e in enumerate(ids):
                    if e >= MOE_NUM_EXPERTS:
                        continue
                    w1w, w1s, w2w, w2s = self.store.load_expert_mxfp4_to_staging(self.ffn_sublayer, e)
                    h1 = clamped_relu2(
                        mxfp4_experts_gemv_bs1(x_lat[0], w1w.unsqueeze(0), w1s.unsqueeze(0), self._zero_id_t, dt)[0],
                        CLAMP_SCALE,
                    )
                    yk = mxfp4_experts_gemv_bs1(h1, w2w.unsqueeze(0), w2s.unsqueeze(0), self._zero_id_t, torch.float32)[0]
                    acc.add_(yk * wts[pos])
                return out.to(dt)
            ids = top_ids[0].tolist()
            wts = top_wts[0]
            x = x_lat
            for pos, e in enumerate(ids):
                if e >= MOE_NUM_EXPERTS:
                    continue
                if self.tier == "gpu":
                    w1 = dequantize_mxfp4_e8m0(self.w1_w[e], self.w1_s[e], out_dtype=dt)
                    w2 = dequantize_mxfp4_e8m0(self.w2_w[e], self.w2_s[e], out_dtype=dt)
                else:
                    w1w, w1s, w2w, w2s = self.store.load_expert_mxfp4_to_staging(self.ffn_sublayer, e)
                    w1 = dequantize_mxfp4_e8m0(w1w, w1s, out_dtype=dt)
                    w2 = dequantize_mxfp4_e8m0(w2w, w2s, out_dtype=dt)
                h = clamped_relu2(F.linear(x, w1), CLAMP_SCALE)
                out.add_(F.linear(h, w2).float() * wts[pos])
            return out.to(dt)

        # Prefill: group tokens by hit expert
        ids_cpu = top_ids.detach().cpu()
        hit_map: dict[int, tuple[list[int], list[int]]] = {}
        for t in range(T):
            for k in range(top_ids.shape[1]):
                e = int(ids_cpu[t, k])
                if e >= MOE_NUM_EXPERTS:
                    continue
                if e not in hit_map:
                    hit_map[e] = ([], [])
                hit_map[e][0].append(t)
                hit_map[e][1].append(k)

        for e, (ts, ks) in hit_map.items():
            ti = torch.tensor(ts, dtype=torch.long, device=x_lat.device)
            ki = torch.tensor(ks, dtype=torch.long, device=x_lat.device)
            if self.tier == "gpu":
                w1 = dequantize_mxfp4_e8m0(self.w1_w[e], self.w1_s[e], out_dtype=dt)
                w2 = dequantize_mxfp4_e8m0(self.w2_w[e], self.w2_s[e], out_dtype=dt)
            else:
                w1w, w1s, w2w, w2s = self.store.load_expert_mxfp4_to_staging(self.ffn_sublayer, e)
                w1 = dequantize_mxfp4_e8m0(w1w, w1s, out_dtype=dt)
                w2 = dequantize_mxfp4_e8m0(w2w, w2s, out_dtype=dt)
            h = clamped_relu2(F.linear(x_lat[ti], w1), CLAMP_SCALE)
            y = F.linear(h, w2).float() * top_wts[ti, ki, None]
            out.index_add_(0, ti, y)
        return out.to(dt)


def sigmoid_bias_route(
    shortcut: torch.Tensor,
    gate_w: torch.Tensor,
    router_biases: torch.Tensor,
    top_k: int = MOE_TOP_K,
    routed_scale: float = MOE_ROUTED_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to Mistral reference NORMALIZED_SIGMOID + router_bias_space='score'."""
    logits = F.linear(shortcut.float(), gate_w.float())
    scores = torch.sigmoid(logits)
    keys = scores + router_biases.float().unsqueeze(0)
    top_ids = torch.topk(keys, k=top_k, dim=-1).indices
    top_wts = scores.gather(1, top_ids)
    top_wts = top_wts / top_wts.sum(dim=-1, keepdim=True).clamp_min(1e-12) * routed_scale
    return top_ids, top_wts


class Mistral5LatentMoE(nn.Module):
    def __init__(self, spec: BlockSpec, tier: str, store: RawSafetensorsStoreM5, dev: torch.device):
        super().__init__()
        assert spec.ffn_sublayer is not None
        p = f"layers.{spec.ffn_sublayer}"
        self.register_buffer("shortcut_norm", store.load_tensor(f"{p}.shortcut_moe_pre_norm.weight", device=dev, dtype=torch.bfloat16))
        self.shortcut_conn = WideResConn(store.load_tensor(f"{p}.shortcut_moe_reader.read_logit", device=dev, dtype=torch.float32))
        self.gate = _make_linear_from_store(store, f"{p}.gate.weight", dev)
        self.register_buffer("router_biases", store.load_tensor(f"{p}.router_biases", device=dev, dtype=torch.float32))
        self.routed_expert_down_proj = _make_linear_from_store(store, f"{p}.routed_expert_down_proj.weight", dev)
        self.register_buffer("routed_expert_norm", store.load_tensor(f"{p}.routed_expert_norm.weight", device=dev, dtype=torch.bfloat16))
        self.routed_expert_up_proj = _make_linear_from_store(store, f"{p}.routed_expert_up_proj.weight", dev)
        self.shared_w1 = _make_linear_from_store(store, f"{p}.shared_experts.w1.weight", dev)
        self.shared_w2 = _make_linear_from_store(store, f"{p}.shared_experts.w2.weight", dev)
        self.experts = Mistral5MXFP4Experts(spec, tier, store, dev)
        self.last_top_ids: torch.Tensor | None = None
        self.last_top_wts: torch.Tensor | None = None

    def routed_forward(self, streams_pre_mixer: torch.Tensor, capture_router: bool = False) -> torch.Tensor:
        shortcut = self.shortcut_conn.read_normed(streams_pre_mixer, self.shortcut_norm)
        top_ids, top_wts = sigmoid_bias_route(shortcut, self.gate.weight, self.router_biases)
        if capture_router:
            self.last_top_ids = top_ids.detach()
            self.last_top_wts = top_wts.detach()
        x_lat = _lin(self.routed_expert_down_proj, shortcut)
        r_lat = self.experts(x_lat, top_ids, top_wts)
        r_lat = rms_norm(r_lat, self.routed_expert_norm)
        return _lin(self.routed_expert_up_proj, r_lat)

    def shared_forward(self, ffn_in: torch.Tensor) -> torch.Tensor:
        return _lin(self.shared_w2, clamped_relu2(_lin(self.shared_w1, ffn_in), CLAMP_SCALE))


class Mistral5DecoderBlock(nn.Module):
    def __init__(self, spec: BlockSpec, moe_tier: str, store: RawSafetensorsStoreM5, dev: torch.device):
        super().__init__()
        self.spec = spec
        mp = f"layers.{spec.mixer_sublayer}"
        self.attn_norm = store.load_tensor(f"{mp}.attention_norm.weight", device=dev, dtype=torch.bfloat16)
        self.register_buffer("_attn_norm_buf", self.attn_norm)
        self.attn_conn = WideResConn(
            store.load_tensor(f"{mp}.attention_connection.reader.read_logit", device=dev, dtype=torch.float32),
            store.load_tensor(f"{mp}.attention_connection.writer.write_logit", device=dev, dtype=torch.float32),
            store.load_tensor(f"{mp}.attention_connection.writer.discount.retention_logit", device=dev, dtype=torch.float32),
        )
        self.mixer: Mistral5GDP | Mistral5DSA = Mistral5GDP(spec, store, dev) if spec.is_gdp else Mistral5DSA(spec, store, dev)

        self.ffn_conn: WideResConn | None = None
        self.mlp: Mistral5DenseFFN | Mistral5LatentMoE | None = None
        if spec.ffn_sublayer is not None:
            fp = f"layers.{spec.ffn_sublayer}"
            self.register_buffer("ffn_norm", store.load_tensor(f"{fp}.ffn_norm.weight", device=dev, dtype=torch.bfloat16))
            self.ffn_conn = WideResConn(
                store.load_tensor(f"{fp}.ffn_connection.reader.read_logit", device=dev, dtype=torch.float32),
                store.load_tensor(f"{fp}.ffn_connection.writer.write_logit", device=dev, dtype=torch.float32),
                store.load_tensor(f"{fp}.ffn_connection.writer.discount.retention_logit", device=dev, dtype=torch.float32),
            )
            if spec.is_moe:
                self.mlp = Mistral5LatentMoE(spec, moe_tier, store, dev)
            else:
                self.mlp = Mistral5DenseFFN(spec, store, dev)
        else:
            self.ffn_norm = None

    def forward(
        self,
        streams: torch.Tensor,
        cache: M5Cache | None = None,
        capture_router: bool = False,
    ) -> torch.Tensor:
        # CRITICAL: shortcut_moe_pos1=True -> routed MoE reads pre-mixer residual streams!
        routed_out = None
        if isinstance(self.mlp, Mistral5LatentMoE):
            routed_out = self.mlp.routed_forward(streams, capture_router=capture_router)

        mixer_in = self.attn_conn.read_normed(streams, self._attn_norm_buf)
        mixer_out = self.mixer(mixer_in, cache=cache)
        streams = self.attn_conn.write(streams, mixer_out)

        if self.mlp is not None:
            assert self.ffn_conn is not None and self.ffn_norm is not None
            ffn_in = self.ffn_conn.read_normed(streams, self.ffn_norm)
            if isinstance(self.mlp, Mistral5LatentMoE):
                shared_out = self.mlp.shared_forward(ffn_in)
                assert routed_out is not None
                update = routed_out + shared_out
            else:
                update = self.mlp(ffn_in)
            streams = self.ffn_conn.write(streams, update)
        return streams


class Mistral5NanoModel(nn.Module):
    """Complete text-only Mistral 5 Nano (40 blocks) with exact MXFP4 2-tier (gpu + stream) loading."""

    def __init__(
        self,
        model_dir: Path | str,
        n_gpu_moe_layers: int = 10,
        device: str = "cuda:0",
    ):
        super().__init__()
        self.model_dir = Path(model_dir)
        self.dev = torch.device(device)
        self.store = RawSafetensorsStoreM5(model_dir, device=device, include_mtp=False)

        self.embed_tokens = nn.Embedding(VOCAB_SIZE, DIM, device=self.dev, dtype=torch.bfloat16)
        self.embed_tokens.weight.data.copy_(self.store.load_tensor("tok_embeddings.weight", device=self.dev, dtype=torch.bfloat16))
        self.embed_tokens.weight.requires_grad_(False)

        self.blocks = nn.ModuleList()
        moe_seen = 0
        for spec in BLOCK_SPECS:
            tier = "gpu" if (spec.is_moe and moe_seen < n_gpu_moe_layers) else "stream"
            if spec.is_moe:
                moe_seen += 1
            self.blocks.append(Mistral5DecoderBlock(spec, tier, self.store, self.dev))

        self.final_readout = WideResConn(self.store.load_tensor("wide_residual_readout.read_logit", device=self.dev, dtype=torch.float32))
        self.register_buffer("norm", self.store.load_tensor("norm.weight", device=self.dev, dtype=torch.bfloat16))
        self.lm_head = _make_linear_from_store(self.store, "output.weight", self.dev)
        self.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: M5Cache | None = None,
        logits_to_keep: int | None = None,
        output_router_ids: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        # Accept [1, T] or [T]
        ids = input_ids.reshape(-1)
        x = run_embed(self.embed_tokens, ids)  # [T, 3072]
        streams = x.unsqueeze(1).expand(-1, WIDE_NUM_STREAMS, -1).contiguous()

        for blk in self.blocks:
            streams = blk(streams, cache=cache, capture_router=output_router_ids)

        if cache is not None:
            cache.seq_len += int(ids.shape[0])

        if logits_to_keep == 0:
            logits = None
        else:
            if logits_to_keep is not None and logits_to_keep > 0:
                streams_tail = streams[-logits_to_keep:]
            else:
                streams_tail = streams
            hf = self.final_readout.read_normed(streams_tail, self.norm)
            # unemb_logits_in_fp32 = true (exact match to Mistral 5 Nano params.json, chunked/GEMV for FP8!)
            logits = run_lm_head_fp32(self.lm_head, hf).unsqueeze(0)  # [1, L, 262144] fp32

        rtr = None
        if output_router_ids:
            rtr = []
            for blk in self.blocks:
                if isinstance(blk.mlp, Mistral5LatentMoE):
                    assert blk.mlp.last_top_ids is not None and blk.mlp.last_top_wts is not None
                    rtr.append((blk.mlp.last_top_ids, blk.mlp.last_top_wts))
        return logits, rtr

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        eos_token_ids: tuple[int, ...] = (2,),
        cache: M5Cache | None = None,
    ) -> tuple[list[int], float, float]:
        """Exact greedy autoregressive generation returning (new_token_ids, prefill_s, decode_s)."""
        ids = input_ids.reshape(-1)
        if cache is None:
            cache = M5Cache.allocate(self.dev, max_len=int(ids.shape[0]) + max_new_tokens + 64)
        else:
            cache.reset()
            cache.ensure_capacity(int(ids.shape[0]) + max_new_tokens + 64)
        torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        logits, _ = self.forward(ids, cache=cache, logits_to_keep=1)
        next_tok = int(torch.argmax(logits[0, -1]).item())
        t1.record()
        torch.cuda.synchronize()
        prefill_s = t0.elapsed_time(t1) / 1000.0

        gen: list[int] = [next_tok]
        if next_tok in eos_token_ids or max_new_tokens <= 1:
            return gen, prefill_s, 0.0

        td0 = torch.cuda.Event(enable_timing=True)
        td1 = torch.cuda.Event(enable_timing=True)
        td0.record()
        step_tok = torch.empty((1,), dtype=torch.long, device=self.dev)
        for _ in range(max_new_tokens - 1):
            step_tok[0] = next_tok
            lg, _ = self.forward(step_tok, cache=cache, logits_to_keep=1)
            next_tok = int(torch.argmax(lg[0, -1]).item())
            gen.append(next_tok)
            if next_tok in eos_token_ids:
                break
        td1.record()
        torch.cuda.synchronize()
        decode_s = td0.elapsed_time(td1) / 1000.0
        return gen, prefill_s, decode_s
