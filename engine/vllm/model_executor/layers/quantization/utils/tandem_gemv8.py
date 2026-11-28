# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M MXFP8 GEMV for decode (SM89 / SM120): C[M, N] bf16 = A[M, K] x W[N, K]^T.

A and W are e4m3 with ue8m0 scales per 32 values, both scale tensors in FlashInfer's
F8_128x4 swizzled layout (what vLLM's MXFP8 linear stores for weights and produces for
activations), so this is a drop-in for mm_mxfp8 at M <= 16.

Why: at decode the CUTLASS blockscaled GEMM runs a 128-row MMA tile for a few rows. The
idea of a tensor-core GEMV for this case comes from the upstream vLLM-Moet MoET hybrid
(tools/dsv41_sm120/sm120_gemv, Apache-2.0), measured first as a copy (GV1: +7% on epyc
TP2); this kernel is our own, built like moe_w2_mma's NVRTC kernels and also for SM89.

Mapping: weight rows are the MMA's M (16 per warp tile), tokens its N (8 per tile, NT
tiles), one m16n8k32 e4m3 MMA per 32-value block, the two block scales applied to the
fp32 partial before accumulation. Inside a block the lane's k order is permuted the same
way for A and B (lane tid holds bytes tid*8 .. tid*8+7: an 8-byte load for both), which
leaves the dot product unchanged. WK warps of a CTA split the K blocks; shared-memory
reduction; each lane keeps UNROLL blocks of loads in flight.
"""

import ctypes
import os

import torch

_SRC = r"""
// ue8m0 F8_128x4 swizzle: row r, scale column kc, KT = ceil(K / 128) k tiles
__device__ __forceinline__ int sfo(int r, int kc, int KT) {
  return (((r >> 7) * KT + (kc >> 2)) * 32 + (r & 31)) * 16 + ((r >> 5) & 3) * 4 + (kc & 3);
}

template <int WK, int NT, int UNROLL, int PDL>
__device__ __forceinline__ void gemv8(const u8 *A, const u8 *ASF, const u8 *W,
                                      const u8 *WSF, u16 *C, int M, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tid = lane & 3;
  const int n0 = blockIdx.x * 16;
  const int r0 = n0 + gid, r1 = r0 + 8;
  const int KB = K >> 5, KT = (K + 127) >> 7;
  const u8 *w0 = W + (size_t)r0 * K + tid * 8;
  const u8 *w1 = W + (size_t)r1 * K + tid * 8;
  bool tv[NT], c0v[NT], c1v[NT];
  const u8 *ap[NT];
  int t0[NT], t1[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const int tb = gid + 8 * n;            // B column (token) of this lane
    tv[n] = tb < M;
    ap[n] = A + (size_t)(tv[n] ? tb : 0) * K + tid * 8;
    t0[n] = 8 * n + tid * 2; t1[n] = t0[n] + 1;   // accumulator columns
    c0v[n] = t0[n] < M; c1v[n] = t1[n] < M;
  }
  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  if (PDL) {
    // programmatic dependent launch (SM90+): warm this warp's first weight
    // blocks into L2 while the producer of A still runs, then wait for it
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int kb = warp * UNROLL + u;
      if (kb < KB) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w0 + kb * 32));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w1 + kb * 32));
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  for (int kb0 = warp * UNROLL; kb0 < KB; kb0 += WK * UNROLL) {
    uint2 wa[UNROLL], wb[UNROLL], bb[UNROLL][NT];
    float s0[UNROLL], s1[UNROLL], sa0[UNROLL][NT], sa1[UNROLL][NT];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int kb = kb0 + u;
      const bool ok = kb < KB;
      const int kk = ok ? kb : 0;
      wa[u] = ok ? __ldg((const uint2 *)(w0 + kk * 32)) : make_uint2(0, 0);
      wb[u] = ok ? __ldg((const uint2 *)(w1 + kk * 32)) : make_uint2(0, 0);
      s0[u] = ue8m0(__ldg(WSF + sfo(r0, kk, KT)));
      s1[u] = ue8m0(__ldg(WSF + sfo(r1, kk, KT)));
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        bb[u][n] = (ok && tv[n]) ? __ldg((const uint2 *)(ap[n] + kk * 32)) : make_uint2(0, 0);
        sa0[u][n] = c0v[n] ? ue8m0(__ldg(ASF + sfo(t0[n], kk, KT))) : 0.f;
        sa1[u][n] = c1v[n] ? ue8m0(__ldg(ASF + sfo(t1[n], kk, KT))) : 0.f;
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        float p[4];
        mma(p, wa[u].x, wb[u].x, wa[u].y, wb[u].y, bb[u][n].x, bb[u][n].y);
        acc[n][0] = fmaf(p[0], s0[u] * sa0[u][n], acc[n][0]);
        acc[n][1] = fmaf(p[1], s0[u] * sa1[u][n], acc[n][1]);
        acc[n][2] = fmaf(p[2], s1[u] * sa0[u][n], acc[n][2]);
        acc[n][3] = fmaf(p[3], s1[u] * sa1[u][n], acc[n][3]);
      }
    }
  }
  if (WK > 1) {
    __shared__ float red[WK][NT * 4][32];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][n * 4 + i][lane] = acc[n][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float s = red[0][n * 4 + i][lane];
#pragma unroll
        for (int w2 = 1; w2 < WK; ++w2) s += red[w2][n * 4 + i][lane];
        acc[n][i] = s;
      }
  }
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    if (c0v[n]) { C[(size_t)t0[n] * N + r0] = bf16(acc[n][0]); C[(size_t)t0[n] * N + r1] = bf16(acc[n][2]); }
    if (c1v[n]) { C[(size_t)t1[n] * N + r0] = bf16(acc[n][1]); C[(size_t)t1[n] * N + r1] = bf16(acc[n][3]); }
  }
}
"""

_ENTRY = r"""
extern "C" __global__ void __launch_bounds__({threads})
{name}(const u8 *A, const u8 *ASF, const u8 *W, const u8 *WSF, u16 *C, int M, int N, int K)
{{ gemv8<{WK}, {NT}, {UN}, {PDL}>(A, ASF, W, WSF, C, M, N, K); }}
"""

MAX_M = 16
_FNS: dict = {}
_MODS: list = []


_WKS = (4, 8, 16, 32)
_UN = int(os.getenv("VLLM_TANDEM_GEMV8_UNROLL", "2"))
_TARGET_WARPS = int(os.getenv("VLLM_TANDEM_GEMV8_WARPS", "1536"))
# programmatic dependent launch on SM90+ (VLLM_TANDEM_GEMV8_PDL=0: plain launches)
_PDL_ENV = os.getenv("VLLM_TANDEM_GEMV8_PDL", "1") == "1"


class _Attr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4),
                ("val", ctypes.c_int), ("rest", ctypes.c_char * 60)]


class _Cfg(ctypes.Structure):
    _fields_ = [("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
                ("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint),
                ("smem", ctypes.c_uint), ("stream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_Attr)), ("n_attrs", ctypes.c_uint)]


_ATTR_PROG_SERIAL = 6   # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION


def _pdl() -> bool:
    return _PDL_ENV and torch.cuda.get_device_capability() >= (9, 0)


def _pick_wk(N: int, K: int) -> int:
    """Warps per CTA (splitting K): enough warps in flight to fill the GPU at small N,
    at least two unrolled block groups per warp."""
    tiles = N // 16
    for wk in _WKS:
        if tiles * wk >= _TARGET_WARPS or wk * _UN * 2 > K // 32:
            return wk
    return _WKS[-1]


def supported() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    return cap >= (8, 9)


def _build(un: int):
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit, moe_w2_mma
    cap = torch.cuda.get_device_capability()
    src = moe_w2_mma._SRC + _SRC
    names = {}
    for wk in _WKS:
        for nt in (1, 2):
            name = f"tandem_gemv8_wk{wk}_nt{nt}_u{un}"
            names[(wk, nt)] = name
            src += _ENTRY.format(threads=32 * wk, name=name, WK=wk, NT=nt, UN=un,
                                 PDL=int(_pdl()))
    img = moe_w2_mma._compile(src, f"sm_{cap[0]}{cap[1]}")
    cu = moe_w2_cubit._driver()
    mod = ctypes.c_void_p()
    moe_w2_cubit._ck(cu.cuModuleLoadData(ctypes.byref(mod), img), "cuModuleLoadData gemv8")
    _MODS.append((mod, img))
    out = {}
    for key, name in names.items():
        fn = ctypes.c_void_p()
        moe_w2_cubit._ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()),
                         f"cuModuleGetFunction {name}")
        out[key] = fn
    return out


def gemv8(a: torch.Tensor, a_sf: torch.Tensor, w: torch.Tensor, w_sf: torch.Tensor,
          out: torch.Tensor | None = None, cfg=None) -> torch.Tensor:
    """C[M, N] bf16 = A[M, K] e4m3 x W[N, K]^T e4m3 (ue8m0 F8_128x4 scales), M <= 16,
    N % 16 == 0, K % 32 == 0. Graph-capturable (one driver launch on the current stream)."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    M, K = a.shape
    N = w.shape[0]
    assert M <= MAX_M and N % 16 == 0 and K % 32 == 0 and w.shape[1] == K
    un = _UN
    if un not in _FNS:
        _FNS[un] = _build(un)
    wk = cfg if cfg else _pick_wk(N, K)
    nt = 1 if M <= 8 else 2
    fn = _FNS[un][(wk, nt)]
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    args = [ctypes.c_uint64(t.data_ptr()) for t in (a, a_sf, w, w_sf, out)]
    args += [ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)]
    argv = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p)
                                           for x in args])
    cu = moe_w2_cubit._driver()
    stream = torch.cuda.current_stream().cuda_stream
    if _pdl():
        attr = _Attr(id=_ATTR_PROG_SERIAL, val=1)
        cfg_ = _Cfg(N // 16, 1, 1, 32 * wk, 1, 1, 0, stream, ctypes.pointer(attr), 1)
        moe_w2_cubit._ck(cu.cuLaunchKernelEx(ctypes.byref(cfg_), fn, argv, None),
                         "launch tandem_gemv8 (PDL)")
    else:
        moe_w2_cubit._ck(cu.cuLaunchKernel(fn, N // 16, 1, 1, 32 * wk, 1, 1, 0,
                                           stream, argv, None), "launch tandem_gemv8")
    return out
