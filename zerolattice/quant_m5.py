"""Pure-VRAM quantized MoE expert pool and honest byte accounting for Encodex ZeroLattice."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from zerolattice.config_m5 import (
    CLAMP_SCALE,
    MOE_HIDDEN_DIM,
    MOE_LATENT_DIM,
    MOE_NUM_EXPERTS,
    clamped_relu2,
    dequantize_mxfp4_e8m0,
)
from zerolattice.runtime_codec import (
    FP8Embedding,
    FP8Linear,
    NVFP4Linear,
    PackedTensorBatch,
    RuntimeTables,
    apply_rht_128,
    unpack_vq8z256_idx,
)


def pb_bytes(pb: PackedTensorBatch | None) -> int:
    if pb is None:
        return 0
    return int(
        pb.payload.numel() * pb.payload.element_size()
        + pb.scales.numel() * pb.scales.element_size()
        + pb.global_scales.numel() * pb.global_scales.element_size()
    )


class M5PackedExperts(nn.Module):
    """512-expert pool: uniform gaussvq8z_256, native mxfp4, or Hot-VIP mxfp4 + cold gaussvq8z_256."""

    def __init__(
        self,
        *,
        w1_b: PackedTensorBatch | None = None,
        w2_b: PackedTensorBatch | None = None,
        mxfp4_w1_w: torch.Tensor | None = None,
        mxfp4_w1_s: torch.Tensor | None = None,
        mxfp4_w2_w: torch.Tensor | None = None,
        mxfp4_w2_s: torch.Tensor | None = None,
        vip_ids: list[int] | None = None,
        vip_w1_w: torch.Tensor | None = None,
        vip_w1_s: torch.Tensor | None = None,
        vip_w2_w: torch.Tensor | None = None,
        vip_w2_s: torch.Tensor | None = None,
        cold_w1_b: PackedTensorBatch | None = None,
        cold_w2_b: PackedTensorBatch | None = None,
        tables: RuntimeTables,
        device: torch.device,
    ):
        super().__init__()
        self.tables = tables
        self.vq = tables
        self.dev = device
        self.w1_b = w1_b
        self.w2_b = w2_b
        self.cold_w1_b = cold_w1_b
        self.cold_w2_b = cold_w2_b
        self.vip_ids = list(vip_ids) if vip_ids is not None else []
        self.adaptive_top_p: float | None = None
        self.prefill_scratch: Any = None
        self.prefill_cfg: dict[str, Any] = {}

        if mxfp4_w1_w is not None:
            self.mode = "mxfp4_full"
            self.register_buffer("mxfp4_w1_w", mxfp4_w1_w.contiguous(), persistent=False)
            self.register_buffer("mxfp4_w1_s", mxfp4_w1_s.contiguous(), persistent=False)
            self.register_buffer("mxfp4_w2_w", mxfp4_w2_w.contiguous(), persistent=False)
            self.register_buffer("mxfp4_w2_s", mxfp4_w2_s.contiguous(), persistent=False)
        elif vip_w1_w is not None and cold_w1_b is not None:
            self.mode = "vip_mxfp4_cold_packed"
            self.register_buffer("vip_w1_w", vip_w1_w.contiguous(), persistent=False)
            self.register_buffer("vip_w1_s", vip_w1_s.contiguous(), persistent=False)
            self.register_buffer("vip_w2_w", vip_w2_w.contiguous(), persistent=False)
            self.register_buffer("vip_w2_s", vip_w2_s.contiguous(), persistent=False)
            is_vip = torch.zeros((MOE_NUM_EXPERTS,), dtype=torch.bool, device=device)
            loc_id = torch.zeros((MOE_NUM_EXPERTS,), dtype=torch.int32, device=device)
            vset = set(self.vip_ids)
            vc = cc = 0
            for e in range(MOE_NUM_EXPERTS):
                if e in vset:
                    is_vip[e] = True
                    loc_id[e] = vc
                    vc += 1
                else:
                    loc_id[e] = cc
                    cc += 1
            self.register_buffer("slot_is_vip", is_vip, persistent=False)
            self.register_buffer("slot_local_id", loc_id, persistent=False)
        elif w1_b is not None and w2_b is not None:
            self.mode = "packed_full"
        else:
            raise ValueError("Invalid M5PackedExperts arguments")

    def used_formats(self) -> set[str]:
        if self.mode == "mxfp4_full":
            return {"mxfp4"}
        if self.mode == "packed_full":
            assert self.w1_b is not None and self.w2_b is not None
            return {self.w1_b.fmt, self.w2_b.fmt}
        assert self.cold_w1_b is not None and self.cold_w2_b is not None
        return {"mxfp4", self.cold_w1_b.fmt, self.cold_w2_b.fmt}

    def data_bytes(self) -> int:
        tot = 0
        if self.mode == "mxfp4_full":
            for n in ("mxfp4_w1_w", "mxfp4_w1_s", "mxfp4_w2_w", "mxfp4_w2_s"):
                t = getattr(self, n)
                tot += int(t.numel() * t.element_size())
        elif self.mode == "packed_full":
            tot += pb_bytes(self.w1_b) + pb_bytes(self.w2_b)
        else:
            for n in ("vip_w1_w", "vip_w1_s", "vip_w2_w", "vip_w2_s", "slot_is_vip", "slot_local_id"):
                t = getattr(self, n)
                tot += int(t.numel() * t.element_size())
            tot += pb_bytes(self.cold_w1_b) + pb_bytes(self.cold_w2_b)
        return tot

    def forward(self, x_lat: torch.Tensor, top_ids: torch.Tensor, top_wts: torch.Tensor) -> torch.Tensor:
        T = x_lat.shape[0]
        dt = x_lat.dtype
        use_rht = "gaussvq8z_256" in self.used_formats()
        x_rht_all = apply_rht_128(x_lat, self.tables.rht_128_t_bf16) if use_rht else None
        if x_lat.is_cuda and self.prefill_scratch is not None and T > 1:
            from zerolattice.prefill_m5 import moe_grouped_triton_forward
            return moe_grouped_triton_forward(self, x_lat, x_rht_all, top_ids, top_wts, self.prefill_scratch, **self.prefill_cfg)
        # Reference eager fallback (used when chunk_prefill=False or T==1 outside CUDA Graph)
        out = torch.zeros((T, MOE_LATENT_DIM), dtype=torch.float32, device=x_lat.device)
        rht_t = self.tables.rht_128_t_bf16.to(dt)
        ids_cpu = top_ids.detach().cpu()
        hit_map: dict[int, tuple[list[int], list[int]]] = {}
        for t in range(T):
            for k in range(top_ids.shape[1]):
                e = int(ids_cpu[t, k])
                if e < MOE_NUM_EXPERTS and float(top_wts[t, k].detach().item()) != 0.0:
                    hit_map.setdefault(e, ([], []))
                    hit_map[e][0].append(t)
                    hit_map[e][1].append(k)
        for e, (ts, ks) in hit_map.items():
            ti = torch.tensor(ts, dtype=torch.long, device=x_lat.device)
            ki = torch.tensor(ks, dtype=torch.long, device=x_lat.device)
            if self.mode == "mxfp4_full":
                w1 = dequantize_mxfp4_e8m0(self.mxfp4_w1_w[e], self.mxfp4_w1_s[e], out_dtype=dt)
                w2 = dequantize_mxfp4_e8m0(self.mxfp4_w2_w[e], self.mxfp4_w2_s[e], out_dtype=dt)
                h = clamped_relu2(F.linear(x_lat[ti], w1), CLAMP_SCALE)
                y = F.linear(h, w2)
            elif self.mode == "packed_full":
                assert self.w1_b is not None and self.w2_b is not None and x_rht_all is not None
                it = torch.tensor([e], device=x_lat.device, dtype=torch.long)
                w1 = unpack_vq8z256_idx(self.w1_b, it, self.tables, dtype=dt)[0]
                w2 = unpack_vq8z256_idx(self.w2_b, it, self.tables, dtype=dt)[0]
                h = clamped_relu2(F.linear(x_rht_all[ti], w1), CLAMP_SCALE)
                y = F.linear(apply_rht_128(h, rht_t), w2)
            else:
                loc = int(self.slot_local_id[e].item())
                if bool(self.slot_is_vip[e].item()):
                    w1 = dequantize_mxfp4_e8m0(self.vip_w1_w[loc], self.vip_w1_s[loc], out_dtype=dt)
                    w2 = dequantize_mxfp4_e8m0(self.vip_w2_w[loc], self.vip_w2_s[loc], out_dtype=dt)
                    h = clamped_relu2(F.linear(x_lat[ti], w1), CLAMP_SCALE)
                    y = F.linear(h, w2)
                else:
                    assert self.cold_w1_b is not None and self.cold_w2_b is not None and x_rht_all is not None
                    it = torch.tensor([loc], device=x_lat.device, dtype=torch.long)
                    w1 = unpack_vq8z256_idx(self.cold_w1_b, it, self.tables, dtype=dt)[0]
                    w2 = unpack_vq8z256_idx(self.cold_w2_b, it, self.tables, dtype=dt)[0]
                    h = clamped_relu2(F.linear(x_rht_all[ti], w1), CLAMP_SCALE)
                    y = F.linear(apply_rht_128(h, rht_t), w2)
            out.index_add_(0, ti, y.float() * top_wts[ti, ki, None].float())
        return out.to(dt)


def honest_m5_bytes(model: nn.Module, tables: RuntimeTables, _vq: Any = None) -> dict[str, Any]:
    moe_b = dense_mixer_b = dense_ffn_b = shared_b = latent_proj_b = embed_b = lm_head_b = aux_bf16_b = 0
    used_fmts: set[str] = set()

    def _mb(m: nn.Module | None) -> int:
        if m is None:
            return 0
        if isinstance(m, (FP8Linear, NVFP4Linear, FP8Embedding)):
            return m.data_bytes()
        tot = sum(int(p.numel() * p.element_size()) for p in m.parameters(recurse=False))
        tot += sum(int(b.numel() * b.element_size()) for b in m.buffers(recurse=False))
        return tot

    embed_b += _mb(model.embed_tokens)
    lm_head_b += _mb(model.lm_head)
    aux_bf16_b += _mb(model.final_readout) + int(model.norm.numel() * model.norm.element_size())
    for blk in model.blocks:
        aux_bf16_b += _mb(blk.attn_conn) + int(blk._attn_norm_buf.numel() * blk._attn_norm_buf.element_size())
        mx = blk.mixer
        attrs = ("wq", "wk", "wv", "wo_gate", "wo") if blk.spec.is_gdp else ("wq", "wk", "wv", "wo")
        for a in attrs:
            dense_mixer_b += _mb(getattr(mx, a))
        aux_attrs = ("w_decay", "w_beta", "q_conv1d", "k_conv1d", "v_conv1d", "o_norm", "A_log", "dt_bias") if blk.spec.is_gdp else ("idx_wq_b", "idx_wk", "idx_wproj", "q_in_ln_w", "q_in_ln_b", "k_ln_w", "k_ln_b")
        for a in aux_attrs:
            obj = getattr(mx, a)
            aux_bf16_b += _mb(obj) if isinstance(obj, nn.Module) else int(obj.numel() * obj.element_size())
        if blk.mlp is not None:
            aux_bf16_b += _mb(blk.ffn_conn) + int(blk.ffn_norm.numel() * blk.ffn_norm.element_size())
            if blk.spec.is_moe:
                aux_bf16_b += _mb(blk.mlp.shortcut_conn) + int(blk.mlp.shortcut_norm.numel() * blk.mlp.shortcut_norm.element_size())
                aux_bf16_b += _mb(blk.mlp.gate) + int(blk.mlp.router_biases.numel() * blk.mlp.router_biases.element_size()) + int(blk.mlp.routed_expert_norm.numel() * blk.mlp.routed_expert_norm.element_size())
                latent_proj_b += _mb(blk.mlp.routed_expert_down_proj) + _mb(blk.mlp.routed_expert_up_proj)
                shared_b += _mb(blk.mlp.shared_w1) + _mb(blk.mlp.shared_w2)
                moe_b += blk.mlp.experts.data_bytes()
                used_fmts.update(blk.mlp.experts.used_formats())
            else:
                dense_ffn_b += _mb(blk.mlp.w1) + _mb(blk.mlp.w2)
    lut_b = tables.lut_bytes_for("gaussvq8z_256") + int(tables.rht_128_t_bf16.numel() * tables.rht_128_t_bf16.element_size())
    total_b = moe_b + dense_mixer_b + dense_ffn_b + shared_b + latent_proj_b + embed_b + lm_head_b + aux_bf16_b + lut_b
    routed_params = 28 * MOE_NUM_EXPERTS * (MOE_HIDDEN_DIM * MOE_LATENT_DIM + MOE_LATENT_DIM * MOE_HIDDEN_DIM)
    return {
        "total_bytes": total_b,
        "total_gb": round(total_b / 1e9, 4),
        "total_gib": round(total_b / 1024**3, 4),
        "moe_bpw_exact": round((moe_b * 8.0) / routed_params, 4),
        "used_formats": sorted(used_fmts),
    }
