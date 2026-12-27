"""Exact Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) architecture spec & MXFP4 codec."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

# Verified directly from mistralai/NemoChonk-Nano-95B-A7B-Preview params.json & safetensors headers
DIM = 3072
VOCAB_SIZE = 262144
NORM_EPS = 1e-5
MAX_POS = 1048576
HYBRID_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
NUM_SUBLAYERS = 72
NUM_BLOCKS = 40
WIDE_NUM_STREAMS = 3
WIDE_MAX_FORGET = 0.1
CLAMP_SCALE = 16.0
DENSE_FFN_DIM = 12288

# Gated DeltaProduct (32 layers)
GDP_QK_HEADS = 24
GDP_V_HEADS = 24
GDP_QK_DIM = 128
GDP_V_DIM = 64
GDP_CONV_K = 4
GDP_HOUSEHOLDER = 3
GDP_Q_DIM = GDP_QK_HEADS * GDP_QK_DIM                        # 3072
GDP_K_DIM = GDP_QK_HEADS * GDP_HOUSEHOLDER * GDP_QK_DIM      # 9216
GDP_V_DIM_TOT = GDP_V_HEADS * GDP_HOUSEHOLDER * GDP_V_DIM    # 4608
GDP_O_DIM = GDP_V_HEADS * GDP_V_DIM                          # 1536
GDP_CONV_DIM = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM_TOT         # 16896

# DSA Sparse MQA (8 layers, NoPE)
DSA_Q_HEADS = 16
DSA_KV_HEADS = 1
DSA_HEAD_DIM = 256
DSA_TOPK = 2048
DSA_IDX_HEADS = 4
DSA_IDX_DIM = 128
DSA_IDX_NORM_EPS = 1e-6

# Shortcut Latent MoE (28 layers)
MOE_NUM_EXPERTS = 512
MOE_TOP_K = 10
MOE_LATENT_DIM = 768
MOE_HIDDEN_DIM = 4096
MOE_ROUTED_SCALE = 3.16
MOE_SHARED_DIM = 4096

# MXFP4 E2M1 exact lookup table (sign in bit 3, even element in low nibble)
MXFP4_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
MXFP4_BLOCK_SIZE = 32

LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
EXPERT_KEY_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
SKIP_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_type: str        # "gdp" | "dsa"
    ffn_type: str          # "none" | "dense" | "moe"
    mixer_sublayer: int
    ffn_sublayer: int | None
    has_indexer: bool

    @property
    def is_gdp(self) -> bool:
        return self.mixer_type == "gdp"

    @property
    def is_dsa(self) -> bool:
        return self.mixer_type == "dsa"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def is_dense_ffn(self) -> bool:
        return self.ffn_type == "dense"


def parse_block_specs(pattern: str = HYBRID_PATTERN) -> tuple[list[BlockSpec], list[int]]:
    """Return (40 BlockSpecs, 72-entry sublayer->block map) matching Mistral's layer_pattern.py."""
    mixers: list[str] = []
    ffns: list[str] = []
    mixer_si: list[int] = []
    ffn_si: list[int | None] = []
    sub_to_blk: list[int] = []
    blk = -1
    for si, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blk += 1
            mixers.append("gdp" if ch == "M" else "dsa")
            ffns.append("none")
            mixer_si.append(si)
            ffn_si.append(None)
        elif ch in ("-", "E") and ffns and ffns[-1] == "none":
            ffns[-1] = "dense" if ch == "-" else "moe"
            # shortcut_moe_pos1=True fuses MoE weights into the preceding mixer's sublayer index!
            # Dense FFNs ("-") remain separate sublayers (1, 3, 69, 71).
            ffn_si[-1] = si if ch == "-" else mixer_si[-1]
        else:
            raise ValueError(f"Invalid hybrid pattern char {ch!r} at {si}")
        sub_to_blk.append(blk)

    specs = [
        BlockSpec(
            block_idx=i,
            mixer_type=mixers[i],
            ffn_type=ffns[i],
            mixer_sublayer=mixer_si[i],
            ffn_sublayer=ffn_si[i],
            has_indexer=(mixers[i] == "dsa"),
        )
        for i in range(len(mixers))
    ]
    return specs, sub_to_blk


BLOCK_SPECS, SUBLAYER_TO_BLOCK = parse_block_specs()
GDP_BLOCKS = [s.block_idx for s in BLOCK_SPECS if s.is_gdp]
DSA_BLOCKS = [s.block_idx for s in BLOCK_SPECS if s.is_dsa]
MOE_BLOCKS = [s.block_idx for s in BLOCK_SPECS if s.is_moe]
DENSE_BLOCKS = [s.block_idx for s in BLOCK_SPECS if s.is_dense_ffn]
NONE_FFN_BLOCKS = [s.block_idx for s in BLOCK_SPECS if s.ffn_type == "none"]


def verify_params_json(model_dir: Path | str) -> dict:
    p = json.loads((Path(model_dir) / "params.json").read_text(encoding="utf-8"))
    assert p["dim"] == DIM
    assert p["vocab_size"] == VOCAB_SIZE
    assert p["hybrid_layer_pattern"] == HYBRID_PATTERN
    assert p["moe"]["num_experts"] == MOE_NUM_EXPERTS
    assert p["moe"]["num_experts_per_tok"] == MOE_TOP_K
    assert p["moe"]["expert_latent_dim"] == MOE_LATENT_DIM
    assert p["moe"]["expert_hidden_dim"] == MOE_HIDDEN_DIM
    assert abs(float(p["moe"]["routed_scale"]) - MOE_ROUTED_SCALE) < 1e-6
    assert p["moe"]["renorm_strategy"] == "NORMALIZED_SIGMOID"
    assert p["moe"]["router_bias_space"] == "score"
    assert p["moe"]["shortcut_moe_pos1"] is True
    assert p["moe"]["expert_latent_rms_norm"] is True
    assert p["gdp"]["n_qk_heads"] == GDP_QK_HEADS
    assert p["gdp"]["num_householder"] == GDP_HOUSEHOLDER
    assert p["dsa"]["topk"] == DSA_TOPK
    assert p["nope"] == "nope"
    assert p["ffn_type"] == "squared_relu"
    assert abs(float(p["squared_relu_tanh_clamp_scale"]) - CLAMP_SCALE) < 1e-6
    return p


_LUT_CACHE: dict[str, torch.Tensor] = {}


def get_e2m1_lut(device: torch.device | str) -> torch.Tensor:
    key = str(torch.device(device))
    t = _LUT_CACHE.get(key)
    if t is None:
        t = torch.tensor(MXFP4_E2M1_VALUES, dtype=torch.float32, device=device)
        _LUT_CACHE[key] = t
    return t


def ue8m0_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact IEEE UE8M0 uint8 -> float32 (matching torch.float8_e8m0fnu.float())."""
    if hasattr(torch, "float8_e8m0fnu"):
        return scale_u8.view(torch.float8_e8m0fnu).float()
    s = scale_u8.to(torch.int32)
    return torch.where(s == 0, torch.full_like(s, 2.0**-127, dtype=torch.float32), ((s << 23).view(torch.float32)))


def dequantize_mxfp4_e8m0(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact match to Mistral vLLM reference mxfp4_utils.dequantize_mxfp4_e8m0.

    weight_u8: [..., K // 2] uint8 (even col in low nibble, odd col in high nibble)
    scale_u8:  [..., K // 32] uint8 (UE8M0 exponent per 32 unpacked elements)
    """
    raw = weight_u8.view(torch.uint8)
    lut = get_e2m1_lut(raw.device)
    lo = lut[(raw & 0x0F).to(torch.int64)]
    hi = lut[(raw >> 4).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*scale_u8.shape, MXFP4_BLOCK_SIZE)
    vals = vals * ue8m0_to_f32(scale_u8).unsqueeze(-1)
    return vals.reshape(*raw.shape[:-1], -1).to(out_dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = CLAMP_SCALE) -> torch.Tensor:
    """Exact match to Mistral reference moe.clamped_relu2 (BF16 rounding point preserved)."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    clamped = clamped.to(x.dtype)
    return torch.relu(clamped).square()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(v + eps)).to(weight.dtype) * weight


def rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int = GDP_V_DIM,
    eps: float = NORM_EPS,
) -> torch.Tensor:
    """Exact match to RMSNormGated(norm_before_gate=False, activation='silu', group_size=64)."""
    xg = x.float() * torch.nn.functional.silu(gate.float())
    orig = xg.shape
    xg = xg.reshape(*orig[:-1], orig[-1] // group_size, group_size)
    v = xg.pow(2).mean(dim=-1, keepdim=True)
    out = (xg * torch.rsqrt(v + eps)).reshape(orig) * weight.float()
    return out.to(weight.dtype)
