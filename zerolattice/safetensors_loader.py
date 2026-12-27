"""Pure Sharded SafeTensors Loader for Encodex ZeroLattice (ZERO .pt/.bin pickle files!)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from zerolattice.config_m5 import BLOCK_SPECS, MOE_HIDDEN_DIM, MOE_LATENT_DIM
from zerolattice.model_m5 import (
    Mistral5DSA,
    Mistral5DecoderBlock,
    Mistral5DenseFFN,
    Mistral5GDP,
    Mistral5LatentMoE,
    Mistral5NanoModel,
    WideResConn,
)
from zerolattice.quant_m5 import M5PackedExperts
from zerolattice.runtime_codec import (
    FP8Embedding,
    FP8Linear,
    NVFP4Linear,
    PackedTensorBatch,
    RuntimeTables,
)


class _ShardedTensorReader:
    """Lazy single-handle safetensors shard reader using model.safetensors.index.json.

    Keeps at most ONE shard mmap open at a time so Windows/WDDM hosts with small pagefiles
    never accumulate 25+ GiB of concurrent file-mapping commit charge alongside GPU VRAM.
    """

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._cur_shard: str | None = None
        self._cur_handle: Any = None

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, device: torch.device) -> torch.Tensor:
        shard = self.weight_map[key]
        if self._cur_shard != shard:
            self._cur_handle = None
            self._cur_shard = None
            gc.collect()
            self._cur_handle = safe_open(str(self.model_dir / shard), framework="pt", device="cpu")
            self._cur_shard = shard
        t_cpu = self._cur_handle.get_tensor(key)
        t_out = t_cpu.to(device=device, non_blocking=False).contiguous()
        del t_cpu
        return t_out

    def close(self) -> None:
        self._cur_handle = None
        self._cur_shard = None
        gc.collect()


def _load_linear(r: _ShardedTensorReader, prefix: str, tables: RuntimeTables, dev: torch.device) -> nn.Module:
    if r.has(f"{prefix}.global_scale"):
        pay = r.get(f"{prefix}.qweight", dev)
        sc = r.get(f"{prefix}.scales", dev)
        gs = r.get(f"{prefix}.global_scale", dev)
        # Infer (out_f, in_f) directly from NVFP4 payload bytes & scales!
        # payload: [1, out_f * in_f // 2] uint8; scales: [1, out_f * in_f // 16]
        raise RuntimeError(f"Expected explicit shape for NVFP4 linear {prefix}")
    if r.has(f"{prefix}.qweight"):
        w8 = r.get(f"{prefix}.qweight", dev)
        rs = r.get(f"{prefix}.scales", dev)
        return FP8Linear(w8, rs)
    w = r.get(f"{prefix}.weight", dev)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=w.dtype)
    lin.weight.data.copy_(w)
    lin.weight.requires_grad_(False)
    return lin


def _load_proj(r: _ShardedTensorReader, prefix: str, out_f: int, in_f: int, tables: RuntimeTables, dev: torch.device) -> nn.Module:
    if r.has(f"{prefix}.global_scale"):
        return NVFP4Linear(
            r.get(f"{prefix}.qweight", dev),
            r.get(f"{prefix}.scales", dev),
            r.get(f"{prefix}.global_scale", dev),
            out_f, in_f, tables,
        )
    if r.has(f"{prefix}.qweight"):
        return FP8Linear(r.get(f"{prefix}.qweight", dev), r.get(f"{prefix}.scales", dev))
    w = r.get(f"{prefix}.weight", dev)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=w.dtype)
    lin.weight.data.copy_(w)
    lin.weight.requires_grad_(False)
    return lin


def _load_pb(r: _ShardedTensorReader, prefix: str, out_f: int, in_f: int, dev: torch.device) -> PackedTensorBatch:
    pay_k = f"{prefix}.qweight" if r.has(f"{prefix}.qweight") else f"{prefix}.payload"
    gs_k = f"{prefix}.global_scale" if r.has(f"{prefix}.global_scale") else f"{prefix}.global_scales"
    return PackedTensorBatch(
        "gaussvq8z_256",
        out_f,
        in_f,
        r.get(pay_k, dev),
        r.get(f"{prefix}.scales", dev),
        r.get(gs_k, dev),
    )


def load_safetensors_model(model_dir: str | Path, device: str | torch.device = "cuda:0") -> tuple[Mistral5NanoModel, RuntimeTables, dict[str, Any]]:
    """Load ZeroLattice Mistral 5 Nano purely from sharded .safetensors onto GPU (zero host offload)."""
    d = Path(model_dir)
    bad = list(d.glob("*.pt")) + list(d.glob("*.pth")) + list(d.glob("*.bin"))
    if bad:
        raise RuntimeError(f"Refusing to load pickle files in SafeTensors model dir: {[b.name for b in bad]}")
    dev = torch.device(device)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    r = _ShardedTensorReader(d)
    try:
        cb_i8 = r.get("zerolattice.gaussvq8z_256.lut", dev)
        cb_sc = float(r.get("zerolattice.gaussvq8z_256.lut_scale", torch.device("cpu")).item())
        rht_t = r.get("zerolattice.rht_128_t_bf16", dev) if r.has("zerolattice.rht_128_t_bf16") else None
        tables = RuntimeTables(dev, gvq256_i8=cb_i8, gvq256_sc=cb_sc, rht_128_t_bf16=rht_t)

        model = nn.Module.__new__(Mistral5NanoModel)
        nn.Module.__init__(model)
        model.model_dir = d
        model.dev = dev
        model.store = None  # Strictly 0 disk/host store!

        if r.has("model.embed_tokens.qweight"):
            model.embed_tokens = FP8Embedding(r.get("model.embed_tokens.qweight", dev), r.get("model.embed_tokens.scales", dev))
        else:
            ew = r.get("model.embed_tokens.weight", dev)
            model.embed_tokens = nn.Embedding.from_pretrained(ew, freeze=True)
        model.lm_head = _load_proj(r, "model.lm_head", 262144, 3072, tables, dev)
        model.final_readout = WideResConn(r.get("model.final_read_logit", dev))
        model.register_buffer("norm", r.get("model.norm", dev))

        blocks = nn.ModuleList()
        for s in BLOCK_SPECS:
            bi = s.block_idx
            bp = f"model.blocks.{bi}"
            blk = Mistral5DecoderBlock.__new__(Mistral5DecoderBlock)
            nn.Module.__init__(blk)
            blk.spec = s
            an = r.get(f"{bp}.attn_norm", dev)
            blk.attn_norm = an
            blk.register_buffer("_attn_norm_buf", an)
            blk.attn_conn = WideResConn(
                r.get(f"{bp}.attn_read_logit", dev),
                r.get(f"{bp}.attn_write_logit", dev),
                r.get(f"{bp}.attn_ret_logit", dev),
            )
            mp = f"{bp}.mixer"
            if s.is_gdp:
                mx = Mistral5GDP.__new__(Mistral5GDP)
                nn.Module.__init__(mx)
                mx.block_idx = bi
                mx.use_triton_gdp = True
                mx.prefill_scratch = None
                mx.wq = _load_proj(r, f"{mp}.wq", 3072, 3072, tables, dev)
                mx.wk = _load_proj(r, f"{mp}.wk", 9216, 3072, tables, dev)
                mx.wv = _load_proj(r, f"{mp}.wv", 4608, 3072, tables, dev)
                mx.wo_gate = _load_proj(r, f"{mp}.wo_gate", 1536, 3072, tables, dev)
                mx.wo = _load_proj(r, f"{mp}.wo", 3072, 1536, tables, dev)
                for a in ("w_decay", "w_beta"):
                    w = r.get(f"{mp}.{a}", dev)
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=w.dtype)
                    lin.weight.data.copy_(w)
                    lin.weight.requires_grad_(False)
                    setattr(mx, a, lin)
                for a in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm", "A_log", "dt_bias"):
                    mx.register_buffer(a, r.get(f"{mp}.{a}", dev))
            else:
                mx = Mistral5DSA.__new__(Mistral5DSA)
                nn.Module.__init__(mx)
                mx.block_idx = bi
                mx.idx_scale = (128.0 ** -0.5) * (4.0 ** -0.5)
                mx.attn_scale = 256.0 ** -0.5
                mx.use_fp8_kv = True
                mx.wq = _load_proj(r, f"{mp}.wq", 4096, 3072, tables, dev)
                mx.wk = _load_proj(r, f"{mp}.wk", 256, 3072, tables, dev)
                mx.wv = _load_proj(r, f"{mp}.wv", 256, 3072, tables, dev)
                mx.wo = _load_proj(r, f"{mp}.wo", 3072, 4096, tables, dev)
                for a in ("q_in_ln_w", "q_in_ln_b", "k_ln_w", "k_ln_b"):
                    mx.register_buffer(a, r.get(f"{mp}.{a}", dev))
                for a in ("idx_wq_b", "idx_wk", "idx_wproj"):
                    w = r.get(f"{mp}.{a}", dev)
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=w.dtype)
                    lin.weight.data.copy_(w)
                    lin.weight.requires_grad_(False)
                    setattr(mx, a, lin)
            blk.mixer = mx

            blk.ffn_conn = None
            blk.mlp = None
            if s.ffn_sublayer is not None:
                blk.register_buffer("ffn_norm", r.get(f"{bp}.ffn_norm", dev))
                blk.ffn_conn = WideResConn(
                    r.get(f"{bp}.ffn_read_logit", dev),
                    r.get(f"{bp}.ffn_write_logit", dev),
                    r.get(f"{bp}.ffn_ret_logit", dev),
                )
                mlp_p = f"{bp}.mlp"
                if s.is_dense_ffn:
                    ml = Mistral5DenseFFN.__new__(Mistral5DenseFFN)
                    nn.Module.__init__(ml)
                    ml.w1 = _load_proj(r, f"{mlp_p}.w1", 12288, 3072, tables, dev)
                    ml.w2 = _load_proj(r, f"{mlp_p}.w2", 3072, 12288, tables, dev)
                    blk.mlp = ml
                else:
                    ml = Mistral5LatentMoE.__new__(Mistral5LatentMoE)
                    nn.Module.__init__(ml)
                    ml.register_buffer("shortcut_norm", r.get(f"{mlp_p}.shortcut_norm", dev))
                    ml.shortcut_conn = WideResConn(r.get(f"{mlp_p}.shortcut_read_logit", dev))
                    gw = r.get(f"{mlp_p}.gate", dev)
                    gl = nn.Linear(gw.shape[1], gw.shape[0], bias=False, device=dev, dtype=gw.dtype)
                    gl.weight.data.copy_(gw)
                    gl.weight.requires_grad_(False)
                    ml.gate = gl
                    ml.register_buffer("router_biases", r.get(f"{mlp_p}.router_biases", dev))
                    ml.register_buffer("routed_expert_norm", r.get(f"{mlp_p}.routed_expert_norm", dev))
                    ml.routed_expert_down_proj = _load_proj(r, f"{mlp_p}.routed_expert_down_proj", 768, 3072, tables, dev)
                    ml.routed_expert_up_proj = _load_proj(r, f"{mlp_p}.routed_expert_up_proj", 3072, 768, tables, dev)
                    ml.shared_w1 = _load_proj(r, f"{mlp_p}.shared_w1", 4096, 3072, tables, dev)
                    ml.shared_w2 = _load_proj(r, f"{mlp_p}.shared_w2", 3072, 4096, tables, dev)
                    ml.last_top_ids = None
                    ml.last_top_wts = None

                    ep = f"{mlp_p}.experts"
                    if r.has(f"{ep}.w1_w"):
                        em = M5PackedExperts(
                            mxfp4_w1_w=r.get(f"{ep}.w1_w", dev), mxfp4_w1_s=r.get(f"{ep}.w1_s", dev),
                            mxfp4_w2_w=r.get(f"{ep}.w2_w", dev), mxfp4_w2_s=r.get(f"{ep}.w2_s", dev),
                            tables=tables, device=dev,
                        )
                    elif r.has(f"{ep}.vip_ids"):
                        vids = r.get(f"{ep}.vip_ids", torch.device("cpu")).tolist()
                        em = M5PackedExperts(
                            vip_ids=vids,
                            vip_w1_w=r.get(f"{ep}.vip_w1_w", dev), vip_w1_s=r.get(f"{ep}.vip_w1_s", dev),
                            vip_w2_w=r.get(f"{ep}.vip_w2_w", dev), vip_w2_s=r.get(f"{ep}.vip_w2_s", dev),
                            cold_w1_b=_load_pb(r, f"{ep}.cold_w1_b", MOE_HIDDEN_DIM, MOE_LATENT_DIM, dev),
                            cold_w2_b=_load_pb(r, f"{ep}.cold_w2_b", MOE_LATENT_DIM, MOE_HIDDEN_DIM, dev),
                            tables=tables, device=dev,
                        )
                    else:
                        em = M5PackedExperts(
                            w1_b=_load_pb(r, f"{ep}.w1_b", MOE_HIDDEN_DIM, MOE_LATENT_DIM, dev),
                            w2_b=_load_pb(r, f"{ep}.w2_b", MOE_LATENT_DIM, MOE_HIDDEN_DIM, dev),
                            tables=tables, device=dev,
                        )
                    ml.experts = em
                    blk.mlp = ml
            else:
                blk.ffn_norm = None
            blocks.append(blk)

        model.blocks = blocks
        model.eval()
        return model, tables, cfg
    finally:
        r.close()
