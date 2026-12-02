# SPDX-License-Identifier: Apache-2.0
"""Tandem compressed all-reduce (experimental, VLLM_TANDEM_CAR=int8|fp8).

Two-rank prefill all-reduces on PCIe boards are link-bound (epyc 2x RTX PRO
6000: ~36 GB/s each way with both directions busy). Here every rank
quantizes its bf16 partial to 8 bits with one f32 scale per G values of a
row, the ranks all-gather the 8-bit partials (about half the bytes of a bf16
ring all-reduce), and each rank sums the dequantized partials in rank order
in f32. Both ranks sum the same values in the same order, so the result is
identical on every rank (the ranks' hidden states must not diverge: each
rank routes its own experts from its copy).

Only large bf16 tensors (>= VLLM_TANDEM_CAR_MIN_MB, prefill) take this path;
decode all-reduces are untouched. Numerics change: KL decides.
"""
import os

import torch

from vllm.triton_utils import tl, triton

_MODE = os.getenv("VLLM_TANDEM_CAR", "")
_MIN_BYTES = int(float(os.getenv("VLLM_TANDEM_CAR_MIN_MB", "16")) * (1 << 20))
_G = int(os.getenv("VLLM_TANDEM_CAR_G", "64"))
assert _MODE in ("", "int8", "fp8"), "VLLM_TANDEM_CAR: int8 or fp8"
assert _G in (32, 64, 128)


def enabled() -> bool:
    return bool(_MODE)


def should(world_size: int, x: torch.Tensor) -> bool:
    return (bool(_MODE) and world_size == 2 and x.dtype == torch.bfloat16
            and x.is_cuda and x.is_contiguous() and x.dim() >= 1
            and x.numel() * 2 >= _MIN_BYTES and x.shape[-1] % _G == 0
            and not torch.cuda.is_current_stream_capturing())


@triton.jit
def _quant_kernel(x_ptr, q_ptr, s_ptr, H, NG, G: tl.constexpr,
                  GB: tl.constexpr, FP8: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    gb = tl.program_id(1)
    g = gb * GB + tl.arange(0, GB)
    c = tl.arange(0, G)
    mk = g < NG
    off = row * H + g[:, None] * G + c[None, :]
    v = tl.load(x_ptr + off, mask=mk[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=1)
    if FP8:
        s = tl.maximum(amax, 1e-20) / 448.0
        q = (v / s[:, None]).to(tl.float8e4nv).to(tl.int8, bitcast=True)
    else:
        s = tl.maximum(amax, 1e-20) / 127.0
        r = v / s[:, None]
        q = tl.where(r >= 0, tl.floor(r + 0.5), -tl.floor(-r + 0.5))
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(q_ptr + off, q, mask=mk[:, None])
    tl.store(s_ptr + row * NG + g, s, mask=mk)


@triton.jit
def _dequant_sum_kernel(q0_ptr, s0_ptr, q1_ptr, s1_ptr, y_ptr, H, NG,
                        G: tl.constexpr, GB: tl.constexpr, FP8: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    gb = tl.program_id(1)
    g = gb * GB + tl.arange(0, GB)
    c = tl.arange(0, G)
    mk = g < NG
    off = row * H + g[:, None] * G + c[None, :]
    a = tl.load(q0_ptr + off, mask=mk[:, None], other=0)
    b = tl.load(q1_ptr + off, mask=mk[:, None], other=0)
    if FP8:
        a = a.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        b = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    sa = tl.load(s0_ptr + row * NG + g, mask=mk, other=0.0)
    sb = tl.load(s1_ptr + row * NG + g, mask=mk, other=0.0)
    y = a * sa[:, None] + b * sb[:, None]
    tl.store(y_ptr + off, y.to(tl.bfloat16), mask=mk[:, None])


def all_reduce(x: torch.Tensor, pynccl_comm) -> torch.Tensor:
    H = x.shape[-1]
    rows = x.numel() // H
    NG = H // _G
    GB = max(1, 2048 // _G)
    nq = rows * H
    ns = rows * NG * 4
    buf = torch.empty(nq + ns, dtype=torch.uint8, device=x.device)
    q = buf[:nq].view(torch.int8)
    s = buf[nq:].view(torch.float32)
    fp8 = _MODE == "fp8"
    grid = (rows, triton.cdiv(NG, GB))
    _quant_kernel[grid](x, q, s, H, NG, G=_G, GB=GB, FP8=fp8, num_warps=4)
    gat = torch.empty(2, nq + ns, dtype=torch.uint8, device=x.device)
    pynccl_comm.all_gather(gat, buf)
    y = torch.empty_like(x)
    _dequant_sum_kernel[grid](
        gat[0, :nq].view(torch.int8), gat[0, nq:].view(torch.float32),
        gat[1, :nq].view(torch.int8), gat[1, nq:].view(torch.float32),
        y, H, NG, G=_G, GB=GB, FP8=fp8, num_warps=4)
    return y
