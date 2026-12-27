"""Compact, dependency-free runtime codec, RHT-128, and quantized dense module wrappers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zerolattice.codebooks import build_gaussvq8z_256_i8

RHT_SEED = 20260401


def sylvester_hadamard(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dim must be a power of 2, got {n}")
    h = torch.ones((1, 1), device=device, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(n))).to(dtype=dtype)


def make_rht_matrix(dim: int = 128, seed: int = RHT_SEED, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = sylvester_hadamard(dim, device=device, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64) * 2 - 1).to(device=device, dtype=torch.float32)
    return (h * signs.unsqueeze(0)).to(dtype=dtype).contiguous()


def apply_rht_128(x: torch.Tensor, rht_t_bf16: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    return torch.matmul(x.reshape(-1, 128), rht_t_bf16.to(x.dtype)).reshape(orig)


@dataclass
class PackedTensorBatch:
    fmt: str
    out_features: int
    in_features: int
    payload: torch.Tensor
    scales: torch.Tensor
    global_scales: torch.Tensor


class RuntimeTables:
    """Minimal pure-GPU LUT & RHT container for zero-offload inference (2 KB VQ8Z LUT + 32 KB RHT-128)."""

    def __init__(
        self,
        device: torch.device,
        gvq256_i8: torch.Tensor | None = None,
        gvq256_sc: float | None = None,
        rht_128_t_bf16: torch.Tensor | None = None,
    ):
        self.device = device
        if rht_128_t_bf16 is not None:
            self.rht_128_t_bf16 = rht_128_t_bf16.to(device=device, dtype=torch.bfloat16).contiguous()
        else:
            r = make_rht_matrix(128, seed=RHT_SEED, device=device, dtype=torch.float32)
            self.rht_128_t_bf16 = r.T.to(torch.bfloat16).contiguous()
        if gvq256_i8 is not None and gvq256_sc is not None:
            self.gvq256_i8 = gvq256_i8.to(device=device, dtype=torch.int8).contiguous()
            self.gvq256_sc = float(gvq256_sc)
        else:
            cb_np, sc = build_gaussvq8z_256_i8()
            self.gvq256_i8 = torch.from_numpy(cb_np).to(device=device, dtype=torch.int8).contiguous()
            self.gvq256_sc = float(sc)
        e2m1_pos = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        self.nvfp4_lut = torch.tensor(e2m1_pos + [-v for v in e2m1_pos], device=device, dtype=torch.float32)
        self.e8_5_y_i8 = torch.zeros((1, 8), dtype=torch.int8, device=device)

    def lookup(self, fmt: str) -> tuple[torch.Tensor, float, None, None, None]:
        if fmt != "gaussvq8z_256":
            raise NotImplementedError(f"RuntimeTables only embeds gaussvq8z_256; got {fmt!r}")
        return self.gvq256_i8, self.gvq256_sc, None, None, None

    def lut_bytes_for(self, fmt: str) -> int:
        if fmt == "gaussvq8z_256":
            return int(self.gvq256_i8.numel() * self.gvq256_i8.element_size())
        return 0


def unpack_vq8z256_idx(pb: PackedTensorBatch, idx: torch.Tensor, tables: RuntimeTables, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    dev = pb.payload.device
    sel_c = pb.payload[idx].to(torch.int32) & 0xFFFF
    sel_s = pb.scales[idx].to(torch.float32)
    sel_g = pb.global_scales[idx].to(torch.float32) * float(tables.gvq256_sc)
    ai = sel_c & 0xFF
    nm = (sel_c >> 8) & 0xFF
    vals = tables.gvq256_i8[ai].to(torch.float32)
    shifts = torch.arange(8, device=dev, dtype=torch.int32)
    neg = ((nm.unsqueeze(-1) >> shifts) & 1) != 0
    vals = torch.where(neg, -vals, vals).reshape(idx.numel(), pb.out_features, pb.in_features // 128, 128)
    vals = vals * sel_s.reshape(idx.numel(), pb.out_features, pb.in_features // 128, 1)
    vals = vals * sel_g.reshape(idx.numel(), 1, 1, 1)
    return vals.reshape(idx.numel(), pb.out_features, pb.in_features).to(dtype)


def unpack_nvfp4_linear(payload: torch.Tensor, scales: torch.Tensor, global_scales: torch.Tensor, out_f: int, in_f: int, lut: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    raw = payload[0].view(torch.uint8)
    lo = lut[(raw & 0x0F).to(torch.int64)]
    hi = lut[(raw >> 4).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(out_f, in_f // 16, 16)
    vals = vals * scales[0].to(torch.float32).reshape(out_f, in_f // 16, 1) * global_scales[0].to(torch.float32)
    return vals.reshape(out_f, in_f).to(dtype)


class FP8Linear(nn.Module):
    def __init__(self, weight_fp8: torch.Tensor, row_scale: torch.Tensor):
        super().__init__()
        self.out_features = int(weight_fp8.shape[0])
        self.in_features = int(weight_fp8.shape[1])
        self.bias = None
        self.register_buffer("weight_fp8", weight_fp8.contiguous())
        self.register_buffer("row_scale", row_scale.contiguous())

    def data_bytes(self) -> int:
        return int(self.weight_fp8.numel() * self.weight_fp8.element_size() + self.row_scale.numel() * self.row_scale.element_size())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        dt = x.dtype
        w = self.weight_fp8.to(dt) * self.row_scale.to(dt).unsqueeze(-1)
        return F.linear(x.reshape(-1, self.in_features), w, None).reshape(*orig[:-1], self.out_features)


class NVFP4Linear(nn.Module):
    def __init__(self, payload: torch.Tensor, scales: torch.Tensor, global_scales: torch.Tensor, out_features: int, in_features: int, tables: RuntimeTables):
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.tables = tables
        self.bias = None
        self.register_buffer("payload", payload.contiguous())
        self.register_buffer("scales", scales.contiguous())
        self.register_buffer("global_scales", global_scales.contiguous())

    def data_bytes(self) -> int:
        return int(
            self.payload.numel() * self.payload.element_size()
            + self.scales.numel() * self.scales.element_size()
            + self.global_scales.numel() * self.global_scales.element_size()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        w = unpack_nvfp4_linear(self.payload, self.scales, self.global_scales, self.out_features, self.in_features, self.tables.nvfp4_lut, dtype=x.dtype)
        return F.linear(x.reshape(-1, self.in_features), w, None).reshape(*orig[:-1], self.out_features)


class FP8Embedding(nn.Module):
    def __init__(self, weight_fp8: torch.Tensor, row_scale: torch.Tensor):
        super().__init__()
        self.num_embeddings = int(weight_fp8.shape[0])
        self.embedding_dim = int(weight_fp8.shape[1])
        self.register_buffer("weight_fp8", weight_fp8.contiguous())
        self.register_buffer("row_scale", row_scale.contiguous())

    def data_bytes(self) -> int:
        return int(self.weight_fp8.numel() * self.weight_fp8.element_size() + self.row_scale.numel() * self.row_scale.element_size())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w = F.embedding(input_ids, self.weight_fp8).to(torch.bfloat16)
        s = F.embedding(input_ids, self.row_scale.unsqueeze(-1)).to(torch.bfloat16)
        return w * s
