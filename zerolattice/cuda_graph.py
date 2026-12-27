"""M04 — Zero-Sync Static-Buffer Full-40-Block Blackwell sm_120 CUDA Graph Decode Engine for Mistral 5 Nano.

100% pure-VRAM residency, ZERO host offload, ZERO RawSafetensorsStore!
Captures ALL 40 blocks (32 GDP + 8 DSA sparse-MQA + 4 dense FFN + 28 shortcut latent MoE) +
wide-residual readout + final norm + lm_head (FP8/FP32) + argmax into ONE torch.cuda.CUDAGraph!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from zerolattice.runtime_codec import RuntimeTables  # noqa: E402
from zerolattice.runtime_codec import FP8Embedding, FP8Linear, NVFP4Linear  # noqa: E402
from zerolattice.dense_triton import fp8_gemv_bs1, nvfp4_reg_gemv  # noqa: E402
from zerolattice.config_m5 import (  # noqa: E402
    BLOCK_SPECS,
    CLAMP_SCALE,
    DIM,
    DSA_BLOCKS,
    DSA_HEAD_DIM,
    DSA_IDX_DIM,
    DSA_IDX_HEADS,
    DSA_IDX_NORM_EPS,
    DSA_Q_HEADS,
    DSA_TOPK,
    GDP_BLOCKS,
    GDP_CONV_DIM,
    GDP_CONV_K,
    GDP_O_DIM,
    GDP_QK_DIM,
    GDP_V_DIM,
    GDP_V_HEADS,
    MOE_BLOCKS,
    MOE_HIDDEN_DIM,
    MOE_LATENT_DIM,
    MOE_NUM_EXPERTS,
    MOE_TOP_K,
    NUM_BLOCKS,
    VOCAB_SIZE,
    WIDE_NUM_STREAMS,
    clamped_relu2,
)
from zerolattice.kernels_m5 import (  # noqa: E402
    _dsa_indexer_score_1tok_kernel,
    _dsa_sparse_mqa_decode_kernel,
    dsa_fp8_kv_quant,
    dsa_indexer_quant_fp8,
)
from zerolattice.model_m5 import M5Cache, Mistral5NanoModel, run_embed, run_lm_head_fp32  # noqa: E402
from zerolattice.quant_m5 import M5PackedExperts, honest_m5_bytes  # noqa: E402
from zerolattice.tokenizer_m5 import Mistral5Tokenizer  # noqa: E402
from zerolattice.triton_sm120 import (  # noqa: E402
    m5_gdp_1tok_step,
    m5_moe_e8_2b_bs1,
    m5_moe_mxfp4_bs1,
    m5_moe_vq8z256_bs1,
    m5_rht128_,
    m5_route_topk10,
    m5_wide_read_norm,
    m5_wide_write_,
)
import triton  # noqa: E402

RESULTS_DIR = ROOT / "results"


def _lin_bs1(mod: nn.Module, x_1d: torch.Tensor) -> torch.Tensor:
    if isinstance(mod, NVFP4Linear):
        return nvfp4_reg_gemv(x_1d, mod.payload[0], mod.scales[0], mod.global_scales[0], mod.out_features, mod.in_features)
    if isinstance(mod, FP8Linear):
        return fp8_gemv_bs1(x_1d, mod.weight_fp8, mod.row_scale, mod.out_features, mod.in_features)
    return F.linear(x_1d, mod.weight, mod.bias)


class M5CUDAGraphDecoder:
    """Zero-sync static-buffer full-40-block CUDA Graph decode engine (100% pure GPU VRAM!)."""

    def __init__(
        self,
        model: Mistral5NanoModel,
        tables: RuntimeTables,
        vq_tables: Any,
        device: torch.device,
        *,
        max_ctx_len: int = 131072,
        chunk_prefill: bool = True,
        prefill_chunk_size: int = 4096,
        prefill_pool_mib: float = 54.0,
    ):
        self.model = model
        self.tables = tables
        self.vq = vq_tables or tables
        self.dev = device
        self.max_ctx_len = int(max_ctx_len)
        self.chunk_prefill = bool(chunk_prefill)
        self.prefill_chunk_size = int(prefill_chunk_size)
        self._prefill_pool_mib = float(prefill_pool_mib)
        self._prefill_scratch = None
        if self.chunk_prefill:
            self.set_chunk_prefill(True, chunk_size=self.prefill_chunk_size)

        # Pin permanent LUTs & RHT matrix on self (Trap #25!)
        self.rht_t_bf16 = tables.rht_128_t_bf16.to(torch.bfloat16).contiguous()
        self.e8_lut_i8 = tables.e8_5_y_i8.contiguous()
        self.gvq256_i8, self.gvq256_sc, _, _, _ = self.vq.lookup("gaussvq8z_256")
        self.gvq256_i8 = self.gvq256_i8.contiguous()

        # Static wide residual & scratch buffers
        self.streams = torch.zeros((WIDE_NUM_STREAMS, DIM), dtype=torch.bfloat16, device=device)
        self.x_norm = torch.empty((DIM,), dtype=torch.bfloat16, device=device)
        self.shortcut_norm = torch.empty((DIM,), dtype=torch.bfloat16, device=device)
        self.x_lat_rht = torch.empty((MOE_LATENT_DIM,), dtype=torch.bfloat16, device=device)
        self.qkv_c_buf = torch.empty((GDP_CONV_DIM,), dtype=torch.bfloat16, device=device)
        self.gdp_o_buf = torch.empty((GDP_O_DIM,), dtype=torch.bfloat16, device=device)

        # Static MoE scratch (10 active slots max!)
        self.ids10 = torch.zeros((MOE_TOP_K,), dtype=torch.int32, device=device)
        self.wts10 = torch.zeros((MOE_TOP_K,), dtype=torch.float32, device=device)
        self.v_ids = torch.zeros((MOE_TOP_K,), dtype=torch.int32, device=device)
        self.c_ids = torch.zeros((MOE_TOP_K,), dtype=torch.int32, device=device)
        self.v_wts = torch.zeros((MOE_TOP_K,), dtype=torch.float32, device=device)
        self.c_wts = torch.zeros((MOE_TOP_K,), dtype=torch.float32, device=device)
        self.moe_h_buf = torch.empty((MOE_TOP_K, MOE_HIDDEN_DIM), dtype=torch.bfloat16, device=device)
        self.moe_hrht_buf = torch.empty((MOE_TOP_K, MOE_HIDDEN_DIM), dtype=torch.bfloat16, device=device)
        self.moe_y_buf = torch.empty((MOE_TOP_K, MOE_LATENT_DIM), dtype=torch.float32, device=device)
        self.moe_out_a = torch.empty((MOE_LATENT_DIM,), dtype=torch.float32, device=device)
        self.moe_out_b = torch.empty((MOE_LATENT_DIM,), dtype=torch.float32, device=device)
        self.sentinel_512 = torch.full((MOE_TOP_K,), MOE_NUM_EXPERTS, dtype=torch.int32, device=device)
        self.zero_f32_10 = torch.zeros((MOE_TOP_K,), dtype=torch.float32, device=device)

        # Pre-allocate static GDP conv+FP32 states (32L ~= 26 MiB!)
        self.gdp_conv: dict[int, torch.Tensor] = {}
        self.gdp_ssm: dict[int, torch.Tensor] = {}
        self.conv_w_cat: dict[int, torch.Tensor] = {}
        for bi in GDP_BLOCKS:
            mx = model.blocks[bi].mixer
            self.gdp_conv[bi] = torch.zeros((GDP_CONV_DIM, GDP_CONV_K - 1), dtype=torch.bfloat16, device=device)
            self.gdp_ssm[bi] = torch.zeros((GDP_V_HEADS, GDP_V_DIM, GDP_QK_DIM), dtype=torch.float32, device=device)
            self.conv_w_cat[bi] = torch.cat((mx.q_conv1d, mx.k_conv1d, mx.v_conv1d), dim=0).contiguous()

        # Pre-allocate static DSA fp8_ds_mla + indexer K caches up to max_ctx_len (8L = 0.645 GiB @ 128k!)
        self.dsa_kf8: dict[int, torch.Tensor] = {}
        self.dsa_ks: dict[int, torch.Tensor] = {}
        self.dsa_vf8: dict[int, torch.Tensor] = {}
        self.dsa_vs: dict[int, torch.Tensor] = {}
        self.dsa_idx_kf8: dict[int, torch.Tensor] = {}
        self.dsa_idx_ks: dict[int, torch.Tensor] = {}
        for bi in DSA_BLOCKS:
            self.dsa_kf8[bi] = torch.zeros((max_ctx_len, DSA_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
            self.dsa_ks[bi] = torch.zeros((max_ctx_len, 2), dtype=torch.float32, device=device)
            self.dsa_vf8[bi] = torch.zeros((max_ctx_len, DSA_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
            self.dsa_vs[bi] = torch.zeros((max_ctx_len, 2), dtype=torch.float32, device=device)
            self.dsa_idx_kf8[bi] = torch.zeros((max_ctx_len, DSA_IDX_DIM), dtype=torch.float8_e4m3fn, device=device)
            self.dsa_idx_ks[bi] = torch.zeros((max_ctx_len,), dtype=torch.float32, device=device)

        # Static DSA decode scratch (CUDA-graph-safe fixed seq_len buffer!)
        self.dsa_scores_buf = torch.empty((max_ctx_len,), dtype=torch.float32, device=device)
        self.dsa_ao_buf = torch.empty((DSA_Q_HEADS, DSA_HEAD_DIM), dtype=torch.bfloat16, device=device)
        self.dsa_topk_idx = torch.empty((DSA_TOPK,), dtype=torch.int32, device=device)
        self.dsa_sm_scale_log2 = (DSA_HEAD_DIM ** -0.5) * 1.4426950408889634

        # Static IO buffers
        self.tok_buf = torch.zeros((1,), dtype=torch.long, device=device)
        self.pos_buf = torch.zeros((1,), dtype=torch.long, device=device)  # current write pos (seq_len = pos+1)
        self.seq_len_buf = torch.zeros((1,), dtype=torch.int32, device=device)  # GPU int32 ptr for Triton DSA!
        self.idx_range_2048 = torch.arange(DSA_TOPK, device=device, dtype=torch.int32)
        self.logits_buf = torch.empty((VOCAB_SIZE,), dtype=torch.float32, device=device)
        self.next_tok_buf = torch.zeros((1,), dtype=torch.long, device=device)
        # Pre-allocate shared CUDA Graph memory pool to avoid duplicate pools across buckets!
        self._graph_pool = torch.cuda.graph_pool_handle()
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def warmup(self, bucket: int = 2048) -> None:
        """Sequential single-threaded Triton JIT compile & CUDA-Graph capture before serving."""
        self._ensure_graph(min(int(bucket), self.max_ctx_len))
        torch.cuda.synchronize()

    def set_chunk_prefill(self, enabled: bool, chunk_size: int = 4096, prefill_cfg: dict[str, Any] | None = None) -> None:
        """Toggle Stage 0.5 fused grouped-MoE Triton chunked prefill cleanly (zero decode impact!)."""
        self.chunk_prefill = bool(enabled)
        self.prefill_chunk_size = int(chunk_size)
        if enabled:
            if self._prefill_scratch is None:
                from zerolattice.prefill_m5 import M5PrefillScratch
                self._prefill_scratch = M5PrefillScratch(self.dev, pool_mib=self._prefill_pool_mib)
            cfg = dict(prefill_cfg if prefill_cfg is not None else {"use_2tile_w1": True, "bm_vq": 32, "bt_vq": 32, "bm_mx": 32, "bt_mx": 32})
            for blk in self.model.blocks:
                if blk.spec.is_gdp:
                    blk.mixer.prefill_scratch = self._prefill_scratch
                if blk.spec.is_moe and blk.mlp is not None:
                    blk.mlp.experts.prefill_scratch = self._prefill_scratch
                    blk.mlp.experts.prefill_cfg = cfg
        else:
            for blk in self.model.blocks:
                if blk.spec.is_gdp:
                    blk.mixer.prefill_scratch = None
                if blk.spec.is_moe and blk.mlp is not None:
                    blk.mlp.experts.prefill_scratch = None
                    blk.mlp.experts.prefill_cfg = {}
            self._prefill_scratch = None

    def _dsa_step_static(self, bi: int, mx, hn: torch.Tensor, cap_len: int) -> torch.Tensor:
        """Pure-GPU 1-token DSA append & sparse-MQA decode (graph-safe for fixed bucket cap_len!)."""
        q = _lin_bs1(mx.wq, hn).view(DSA_Q_HEADS, DSA_HEAD_DIM)
        k = _lin_bs1(mx.wk, hn).view(1, DSA_HEAD_DIM)
        v = _lin_bs1(mx.wv, hn).view(1, DSA_HEAD_DIM)
        # Quantize K, V
        kf8, ks, vf8, vs = dsa_fp8_kv_quant(k, v)
        # Indexer Q, K, w
        qn = F.layer_norm(hn.unsqueeze(0), (DIM,), mx.q_in_ln_w, mx.q_in_ln_b, eps=DSA_IDX_NORM_EPS)
        q_idx = F.linear(qn, mx.idx_wq_b.weight).view(1, DSA_IDX_HEADS, DSA_IDX_DIM)
        k_idx = F.layer_norm(F.linear(hn.unsqueeze(0), mx.idx_wk.weight), (DSA_IDX_DIM,), mx.k_ln_w, mx.k_ln_b, eps=DSA_IDX_NORM_EPS)
        w_idx = F.linear(hn.unsqueeze(0), mx.idx_wproj.weight).float() * mx.idx_scale
        q_if8, w_i, k_if8, k_is = dsa_indexer_quant_fp8(q_idx, k_idx, w_idx)

        # Scatter into static caches at pos_buf (zero host sync!)
        self.dsa_kf8[bi].view(torch.uint8).index_copy_(0, self.pos_buf, kf8.view(torch.uint8))
        self.dsa_ks[bi].index_copy_(0, self.pos_buf, ks)
        self.dsa_vf8[bi].view(torch.uint8).index_copy_(0, self.pos_buf, vf8.view(torch.uint8))
        self.dsa_vs[bi].index_copy_(0, self.pos_buf, vs)
        self.dsa_idx_kf8[bi].view(torch.uint8).index_copy_(0, self.pos_buf, k_if8.view(torch.uint8))
        self.dsa_idx_ks[bi].index_copy_(0, self.pos_buf, k_is)

        if cap_len <= DSA_TOPK:
            # All tokens <= cap_len fit in top-2048! Run masked attention over [0..cap_len) with GPU seq_len_buf ptr
            idx_range = self.idx_range_2048[:cap_len]
            _dsa_sparse_mqa_decode_kernel[(1,)](
                q, self.dsa_kf8[bi], self.dsa_ks[bi], self.dsa_vf8[bi], self.dsa_vs[bi],
                idx_range, self.dsa_ao_buf, self.seq_len_buf, self.dsa_sm_scale_log2,
                K_SEL=cap_len, BLOCK_N=64, D=DSA_HEAD_DIM, IS_FP8=True, IS_SEQ_PTR=True, num_warps=4,
            )
        else:
            # Score [0..cap_len): kernel writes -inf for all slots [seq_len..cap_len) so topk never picks future/stale slots!
            _dsa_indexer_score_1tok_kernel[(triton.cdiv(cap_len, 256),)](
                q_if8[0], w_i[0], self.dsa_idx_kf8[bi], self.dsa_idx_ks[bi],
                self.dsa_scores_buf, self.seq_len_buf, cap_len, BLOCK_N=256, D=DSA_IDX_DIM, IS_SEQ_PTR=True, num_warps=4,
            )
            sc_view = self.dsa_scores_buf[:cap_len]
            _, tk = torch.topk(sc_view, k=DSA_TOPK, dim=0)
            self.dsa_topk_idx.copy_(tk.to(torch.int32))
            _dsa_sparse_mqa_decode_kernel[(1,)](
                q, self.dsa_kf8[bi], self.dsa_ks[bi], self.dsa_vf8[bi], self.dsa_vs[bi],
                self.dsa_topk_idx, self.dsa_ao_buf, self.seq_len_buf, self.dsa_sm_scale_log2,
                K_SEL=DSA_TOPK, BLOCK_N=64, D=DSA_HEAD_DIM, IS_FP8=True, IS_SEQ_PTR=True, num_warps=4,
            )
        return _lin_bs1(mx.wo, self.dsa_ao_buf.reshape(DSA_Q_HEADS * DSA_HEAD_DIM))

    def _run_moe_experts_static(self, em: M5PackedExperts, x_lat: torch.Tensor, ids10: torch.Tensor, wts10: torch.Tensor) -> torch.Tensor:
        if em.mode == "mxfp4_full":
            m5_moe_mxfp4_bs1(x_lat, ids10, wts10, em.mxfp4_w1_w, em.mxfp4_w1_s, em.mxfp4_w2_w, em.mxfp4_w2_s, self.moe_h_buf, self.moe_y_buf, self.moe_out_a)
            return self.moe_out_a.to(torch.bfloat16)
        m5_rht128_(x_lat, self.rht_t_bf16, self.x_lat_rht)
        if em.mode == "packed_full":
            fmt = em.w1_b.fmt
            if fmt == "gaussvq8z_256":
                m5_moe_vq8z256_bs1(self.x_lat_rht, ids10, wts10, em.w1_b, em.w2_b, self.gvq256_i8, self.gvq256_sc, self.rht_t_bf16, self.moe_h_buf, self.moe_hrht_buf, self.moe_y_buf, self.moe_out_a)
            elif fmt == "e8_2b":
                m5_moe_e8_2b_bs1(self.x_lat_rht, ids10, wts10, em.w1_b, em.w2_b, self.e8_lut_i8, self.rht_t_bf16, self.moe_h_buf, self.moe_hrht_buf, self.moe_y_buf, self.moe_out_a)
            else:
                raise NotImplementedError(f"CUDA Graph MoE fmt={fmt!r}")
            return self.moe_out_a.to(torch.bfloat16)
        # vip_mxfp4_cold_packed (zero-sync 2-batch split!)
        safe_e = ids10.clamp(max=MOE_NUM_EXPERTS - 1).long()
        is_v = em.slot_is_vip[safe_e]
        loc = em.slot_local_id[safe_e]
        torch.where(is_v, loc, self.sentinel_512, out=self.v_ids)
        torch.where(~is_v, loc, self.sentinel_512, out=self.c_ids)
        torch.where(is_v, wts10, self.zero_f32_10, out=self.v_wts)
        torch.where(~is_v, wts10, self.zero_f32_10, out=self.c_wts)
        m5_moe_mxfp4_bs1(x_lat, self.v_ids, self.v_wts, em.vip_w1_w, em.vip_w1_s, em.vip_w2_w, em.vip_w2_s, self.moe_h_buf, self.moe_y_buf, self.moe_out_a)
        fmt = em.cold_w1_b.fmt
        if fmt == "gaussvq8z_256":
            m5_moe_vq8z256_bs1(self.x_lat_rht, self.c_ids, self.c_wts, em.cold_w1_b, em.cold_w2_b, self.gvq256_i8, self.gvq256_sc, self.rht_t_bf16, self.moe_h_buf, self.moe_hrht_buf, self.moe_y_buf, self.moe_out_b)
        elif fmt == "e8_2b":
            m5_moe_e8_2b_bs1(self.x_lat_rht, self.c_ids, self.c_wts, em.cold_w1_b, em.cold_w2_b, self.e8_lut_i8, self.rht_t_bf16, self.moe_h_buf, self.moe_hrht_buf, self.moe_y_buf, self.moe_out_b)
        else:
            raise NotImplementedError(f"CUDA Graph cold MoE fmt={fmt!r}")
        return (self.moe_out_a + self.moe_out_b).to(torch.bfloat16)

    def _step_fn(self, cap_len: int) -> None:
        m = self.model
        self.seq_len_buf.copy_((self.pos_buf + 1).to(torch.int32))
        emb = run_embed(m.embed_tokens, self.tok_buf)[0]  # [3072] bf16
        self.streams[0].copy_(emb)
        self.streams[1].copy_(emb)
        self.streams[2].copy_(emb)

        for blk in m.blocks:
            s = blk.spec
            bi = s.block_idx
            routed_out = None
            if s.is_moe:
                ml = blk.mlp
                m5_wide_read_norm(self.streams, ml.shortcut_conn.read_logit, ml.shortcut_norm, self.shortcut_norm)
                r_lg = F.linear(self.shortcut_norm.float(), ml.gate.weight.float())
                m5_route_topk10(r_lg, ml.router_biases, self.ids10, self.wts10)
                x_lat = _lin_bs1(ml.routed_expert_down_proj, self.shortcut_norm)
                r_lat = self._run_moe_experts_static(ml.experts, x_lat, self.ids10, self.wts10)
                rf = r_lat.float()
                rv = rf.pow(2).mean()
                r_normed = (rf * torch.rsqrt(rv + 1e-5)).to(torch.bfloat16) * ml.routed_expert_norm
                routed_out = _lin_bs1(ml.routed_expert_up_proj, r_normed)

            # Mixer
            m5_wide_read_norm(self.streams, blk.attn_conn.read_logit, blk._attn_norm_buf, self.x_norm)
            mx = blk.mixer
            if s.is_gdp:
                q = _lin_bs1(mx.wq, self.x_norm)
                k = _lin_bs1(mx.wk, self.x_norm)
                v = _lin_bs1(mx.wv, self.x_norm)
                gate = _lin_bs1(mx.wo_gate, self.x_norm)
                dec = F.linear(self.x_norm, mx.w_decay.weight)
                bt = F.linear(self.x_norm, mx.w_beta.weight)
                m5_gdp_1tok_step(
                    q, k, v, dec, bt, gate,
                    self.gdp_conv[bi], self.conv_w_cat[bi], self.qkv_c_buf,
                    self.gdp_ssm[bi], mx.A_log, mx.dt_bias, mx.o_norm, self.gdp_o_buf,
                )
                mx_out = _lin_bs1(mx.wo, self.gdp_o_buf)
            else:
                mx_out = self._dsa_step_static(bi, mx, self.x_norm, cap_len)
            m5_wide_write_(self.streams, mx_out, blk.attn_conn.write_logit, blk.attn_conn.retention_logit)

            if blk.mlp is not None:
                m5_wide_read_norm(self.streams, blk.ffn_conn.read_logit, blk.ffn_norm, self.x_norm)
                if s.is_moe:
                    sh_h = clamped_relu2(_lin_bs1(blk.mlp.shared_w1, self.x_norm), CLAMP_SCALE)
                    sh_out = _lin_bs1(blk.mlp.shared_w2, sh_h)
                    upd = sh_out + routed_out
                else:
                    dh = clamped_relu2(_lin_bs1(blk.mlp.w1, self.x_norm), CLAMP_SCALE)
                    upd = _lin_bs1(blk.mlp.w2, dh)
                m5_wide_write_(self.streams, upd, blk.ffn_conn.write_logit, blk.ffn_conn.retention_logit)

        m5_wide_read_norm(self.streams, m.final_readout.read_logit, m.norm, self.x_norm)
        if isinstance(m.lm_head, nn.Linear):
            lg = F.linear(self.x_norm.float(), m.lm_head.weight.float())
        else:
            lg = _lin_bs1(m.lm_head, self.x_norm).float()
        self.logits_buf.copy_(lg)
        self.next_tok_buf.copy_(torch.argmax(lg, dim=-1, keepdim=True))
        self.pos_buf.add_(1)
        self.tok_buf.copy_(self.next_tok_buf)

    def _pick_bucket(self, needed: int) -> int:
        for b in (2048, 34816, self.max_ctx_len):
            if needed <= b and b <= self.max_ctx_len:
                return b
        return self.max_ctx_len

    def _ensure_graph(self, cap_len: int) -> torch.cuda.CUDAGraph:
        if cap_len in self.graphs:
            return self.graphs[cap_len]
        saved_conv = {bi: t.clone() for bi, t in self.gdp_conv.items()}
        saved_ssm = {bi: t.clone() for bi, t in self.gdp_ssm.items()}
        saved_pos = self.pos_buf.clone()
        saved_tok = self.tok_buf.clone()
        for _ in range(3):
            self._step_fn(cap_len)
        torch.cuda.synchronize()
        for bi in GDP_BLOCKS:
            self.gdp_conv[bi].copy_(saved_conv[bi])
            self.gdp_ssm[bi].copy_(saved_ssm[bi])
        self.pos_buf.copy_(saved_pos)
        self.tok_buf.copy_(saved_tok)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            self._step_fn(cap_len)
        torch.cuda.synchronize()
        for bi in GDP_BLOCKS:
            self.gdp_conv[bi].copy_(saved_conv[bi])
            self.gdp_ssm[bi].copy_(saved_ssm[bi])
        self.pos_buf.copy_(saved_pos)
        self.tok_buf.copy_(saved_tok)
        self.graphs[cap_len] = g
        return g

    def _prefill_into_static(self, ids: torch.Tensor) -> torch.Tensor:
        """Chunked zero-spike prefill directly into static GDP & DSA caches (logits_to_keep=1!)."""
        T = int(ids.shape[0])
        # Build lightweight M5Cache view pointing straight at our static buffers!
        c = M5Cache(max_len=self.max_ctx_len)
        c.gdp_conv = self.gdp_conv
        c.gdp_ssm = self.gdp_ssm
        c.dsa_kf8 = self.dsa_kf8
        c.dsa_ks = self.dsa_ks
        c.dsa_vf8 = self.dsa_vf8
        c.dsa_vs = self.dsa_vs
        c.dsa_idx_kf8 = self.dsa_idx_kf8
        c.dsa_idx_ks = self.dsa_idx_ks
        c.dsa_len = {bi: 0 for bi in DSA_BLOCKS}
        c.reset()
        # Zero dsa_idx_ks once so unwritten slots never enter topk
        for bi in DSA_BLOCKS:
            self.dsa_idx_ks[bi].zero_()

        chunk = self.prefill_chunk_size if self.chunk_prefill else 256
        lg_last = None
        with torch.inference_mode():
            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                keep = 1 if e == T else 0
                lg, _ = self.model(ids[s:e], cache=c, logits_to_keep=keep)
                if lg is not None:
                    lg_last = lg[0, -1]
        if T >= 4096:
            torch.cuda.empty_cache()
        assert lg_last is not None
        return lg_last

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        eos_token_ids: tuple[int, ...] = (2,),
    ) -> tuple[list[int], float, float]:
        ids = input_ids.reshape(-1).to(self.dev)
        T = int(ids.shape[0])
        cap_len = self._pick_bucket(T + max_new_tokens + 4)
        g = self._ensure_graph(cap_len)

        torch.cuda.synchronize()
        tp0 = torch.cuda.Event(enable_timing=True)
        tp1 = torch.cuda.Event(enable_timing=True)
        tp0.record()
        lg0 = self._prefill_into_static(ids)
        first_tok = int(torch.argmax(lg0).item())
        tp1.record()
        torch.cuda.synchronize()
        prefill_s = tp0.elapsed_time(tp1) / 1000.0

        gen = [first_tok]
        if first_tok in eos_token_ids or max_new_tokens <= 1:
            return gen, prefill_s, 0.0

        self.tok_buf.fill_(first_tok)
        self.pos_buf.fill_(T)
        td0 = torch.cuda.Event(enable_timing=True)
        td1 = torch.cuda.Event(enable_timing=True)
        td0.record()
        for _ in range(max_new_tokens - 1):
            g.replay()
            nt = int(self.next_tok_buf.item())
            gen.append(nt)
            if nt in eos_token_ids:
                break
        td1.record()
        torch.cuda.synchronize()
        decode_s = td0.elapsed_time(td1) / 1000.0
        return gen, prefill_s, decode_s

    @torch.inference_mode()
    def generate_sampled(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 4096,
        eos_token_ids: tuple[int, ...] = (2,),
        temperature: float = 1.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 20261226,
        think_budget: int | None = None,
        think_open_id: int = 34,
        think_close_id: int = 35,
    ) -> tuple[list[int], float, float, bool]:
        """CUDA-Graph generation with official Mistral sampling (temp/top_p/min_p) and soft-close thinking budget."""
        ids = input_ids.reshape(-1).to(self.dev)
        T = int(ids.shape[0])
        cap_len = self._pick_bucket(T + max_new_tokens + 4)
        g = self._ensure_graph(cap_len)
        gen_rng = torch.Generator(device=self.dev)
        gen_rng.manual_seed(int(seed))

        def _sample(lg_1d: torch.Tensor) -> int:
            return _sample_logits(lg_1d, temperature=temperature, top_p=top_p, min_p=min_p, gen_rng=gen_rng)

        torch.cuda.synchronize()
        tp0 = torch.cuda.Event(enable_timing=True)
        tp1 = torch.cuda.Event(enable_timing=True)
        tp0.record()
        lg0 = self._prefill_into_static(ids)
        first_tok = _sample(lg0)
        tp1.record()
        torch.cuda.synchronize()
        prefill_s = tp0.elapsed_time(tp1) / 1000.0

        gen = [first_tok]
        in_think = (first_tok == think_open_id)
        closed_forced = False
        if first_tok in eos_token_ids or max_new_tokens <= 1:
            return gen, prefill_s, 0.0, closed_forced

        td0 = torch.cuda.Event(enable_timing=True)
        td1 = torch.cuda.Event(enable_timing=True)
        td0.record()
        for step_i in range(max_new_tokens - 1):
            self.tok_buf.fill_(gen[-1])
            self.pos_buf.fill_(T + step_i)
            g.replay()
            if think_budget is not None and in_think and not closed_forced and (step_i + 1) >= int(think_budget):
                nt = think_close_id
                in_think = False
                closed_forced = True
            else:
                nt = _sample(self.logits_buf)
                if nt == think_open_id:
                    in_think = True
                elif nt == think_close_id:
                    in_think = False
            gen.append(nt)
            if nt in eos_token_ids:
                break
        td1.record()
        torch.cuda.synchronize()
        decode_s = td0.elapsed_time(td1) / 1000.0
        return gen, prefill_s, decode_s, closed_forced

    @torch.inference_mode()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 4096,
        eos_token_ids: tuple[int, ...] = (2,),
        temperature: float = 1.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 20261226,
        think_budget: int | None = None,
        think_open_id: int = 34,
        think_close_id: int = 35,
    ):
        """Yield generated token IDs live from the CUDA Graph decoder for true SSE streaming."""
        ids = input_ids.reshape(-1).to(self.dev)
        T = int(ids.shape[0])
        cap_len = self._pick_bucket(T + max_new_tokens + 4)
        g = self._ensure_graph(cap_len)
        gen_rng = torch.Generator(device=self.dev)
        gen_rng.manual_seed(int(seed))

        lg0 = self._prefill_into_static(ids)
        first_tok = _sample_logits(lg0, temperature=temperature, top_p=top_p, min_p=min_p, gen_rng=gen_rng)
        yield first_tok

        in_think = (first_tok == think_open_id)
        closed_forced = False
        if first_tok in eos_token_ids or max_new_tokens <= 1:
            return

        prev_tok = first_tok
        for step_i in range(max_new_tokens - 1):
            self.tok_buf.fill_(prev_tok)
            self.pos_buf.fill_(T + step_i)
            g.replay()
            if think_budget is not None and in_think and not closed_forced and (step_i + 1) >= int(think_budget):
                nt = think_close_id
                in_think = False
                closed_forced = True
            else:
                nt = _sample_logits(self.logits_buf, temperature=temperature, top_p=top_p, min_p=min_p, gen_rng=gen_rng)
                if nt == think_open_id:
                    in_think = True
                elif nt == think_close_id:
                    in_think = False
            yield nt
            prev_tok = nt
            if nt in eos_token_ids:
                break

    @torch.inference_mode()
    def verify_replay_16t(self, prompt_ids: torch.Tensor, n_steps: int = 16) -> dict[str, Any]:
        """Exact 16-step forced-token CUDA Graph replay parity vs eager PyTorch reference."""
        ids = prompt_ids.reshape(-1).to(self.dev)
        T = int(ids.shape[0])
        # Reference eager run
        c_ref = M5Cache.allocate(self.dev, max_len=T + n_steps + 16)
        lg_pre_ref, _ = self.model(ids, cache=c_ref, logits_to_keep=1)
        toks_ref = [int(torch.argmax(lg_pre_ref[0, -1]).item())]
        ref_lgs = []
        for _ in range(n_steps):
            lg_r, _ = self.model(torch.tensor([toks_ref[-1]], device=self.dev), cache=c_ref, logits_to_keep=1)
            ref_lgs.append(lg_r[0, -1].float().clone())
            toks_ref.append(int(torch.argmax(lg_r[0, -1]).item()))

        # Graph replay run forced on exact same teacher-step tokens!
        cap_len = self._pick_bucket(T + n_steps + 4)
        g = self._ensure_graph(cap_len)
        self._prefill_into_static(ids)
        coss = []
        top1_match = 0
        for s in range(n_steps):
            self.tok_buf.fill_(toks_ref[s])
            self.pos_buf.fill_(T + s)
            g.replay()
            lg_g = self.logits_buf.float()
            c_s = float(F.cosine_similarity(lg_g, ref_lgs[s], dim=0).item())
            coss.append(c_s)
            if int(torch.argmax(lg_g).item()) == int(torch.argmax(ref_lgs[s]).item()):
                top1_match += 1
        del c_ref, ref_lgs
        torch.cuda.empty_cache()
        return {
            "steps": n_steps,
            "mean_cos": round(float(sum(coss) / len(coss)), 6),
            "min_cos": round(float(min(coss)), 6),
            "top1_match": f"{top1_match}/{n_steps}",
            "top1_agree": round(top1_match / n_steps, 4),
        }


def _sample_logits(
    lg_1d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    min_p: float,
    gen_rng: torch.Generator,
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(lg_1d).item())
    x = lg_1d.float() / float(temperature)
    if min_p > 0.0:
        probs = torch.softmax(x, dim=-1)
        pmax = probs.max()
        x = torch.where(probs >= (float(min_p) * pmax), x, torch.full_like(x, -float("inf")))
    if 0.0 < top_p < 1.0:
        sorted_x, sorted_idx = torch.sort(x, descending=True)
        sp = torch.softmax(sorted_x, dim=-1)
        cs = torch.cumsum(sp, dim=-1)
        mask = (cs - sp) > float(top_p)
        mask[0] = False
        sorted_x = sorted_x.masked_fill(mask, -float("inf"))
        probs_f = torch.softmax(sorted_x, dim=-1)
        pick = int(torch.multinomial(probs_f, num_samples=1, generator=gen_rng).item())
        return int(sorted_idx[pick].item())
    probs_f = torch.softmax(x, dim=-1)
    return int(torch.multinomial(probs_f, num_samples=1, generator=gen_rng).item())


def select_graph_bucket(needed_tokens: int, max_ctx: int = 131072) -> int:
    for b in (2048, 34816, max_ctx):
        if needed_tokens <= b and b <= max_ctx:
            return b
    return max_ctx
