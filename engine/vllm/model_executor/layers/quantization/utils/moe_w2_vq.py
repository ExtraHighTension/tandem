# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vector-code decode kernel for the 2-bit w2 tier (tools/e2e/vq_pipe.py codes).

A weight group is 8 consecutive k of one row: a pattern index into a learned
table C [P, 8] (e2m1 units, stored as e4m3) plus sign bits (7 stored, the
8th makes the number of negatives even). P = 512: 9 + 7 = 16 bits per group,
the same 2 bits per weight as the scalar planes. Scales are super-block
scales: per row and 256 k one exponent T (half octaves), per 32 k a 2-bit
step j, block scale 2^((T - j) / 2).

Built on moe_w2_mma's mma.sync e4m3 m16n8k32 decode kernel, same descriptor
ABI ({a, as, b, bs, c, m_rows}, one pair per blockIdx.y; b = code plane,
bs = scale plane) plus the table as a second kernel argument. In one 32-k
block a lane holds, per row, the A bytes of k {4t..4t+3} (a0) and
{16+4t..16+4t+3} (a2); here the lane's 8 bytes are the group k {8t..8t+7}
instead, and the activations are loaded in the same order, so the mma sums
the same products. The group decodes as one 8-byte table read from shared
memory with the sign bits XORed in. Both scales fold into the f32
accumulator per 32-k block, so the half-octave steps are exact.

Layouts (pack_vq): code plane [N/16][K/64][32 lanes][4 x u16], lane
(g, t) = (lane / 4, lane % 4), u16 i = (k32 h = i / 2, row g + 8 (i % 2)),
code = idx << 7 | signs 0-6. Scale plane [N/16][K/256][48 B]: T + 128 of
rows 0-15 (16 B), then per g one u32 of 2-bit steps, bit 2 (2 c + r) for
k32 c of the super-block (0-7) and row g + 8 r.
"""

import ctypes
import math
import os

import torch

from vllm.model_executor.layers.quantization.utils import moe_w2_mma

_SRC = r"""
// sign bits s (8) -> e4m3 sign masks of bytes 0-3 (lo) / 4-7 (hi)
__device__ __forceinline__ u32 sgn4(u32 s) {
  const u32 m = ((s & 0xfu) * 0x01010101u) & 0x08040201u;
  return (m + 0x7f7f7f7fu) & 0x80808080u;
}

// sign bits s (bits 0, 1) -> f16x2 sign mask (f16 path: one word = two values)
__device__ __forceinline__ u32 sgn2(u32 s) {
  return ((s & 1u) << 15) | ((s & 2u) << 30);
}

__device__ __forceinline__ float half_oct(int h) {
  // 2^(h / 2), h integer half octaves
  const float r = __uint_as_float((u32)((h >> 1) + 127) << 23);
  return (h & 1) ? r * 1.41421356237f : r;
}

// F16 (SM80/86, SM90): the table is held as f16 (2 x u64 per pattern, exact
// from e4m3), activations convert e4m3 -> f16 in-register (exact), and each
// 32-k block is two m16n8k16 f16 mmas over the same per-lane k order.
template <int K, int NB, int WK, int NT, int P, int F16>
__device__ __forceinline__ void wvq(const u64 *descs, const u64 *tab) {
  __shared__ u64 C[F16 ? 2 * P : P];
  for (int i = threadIdx.x; i < P; i += blockDim.x) {
    if (F16) {
      const u64 t = tab[i];
      u32 x0, x1, x2, x3;
      e4m3x4_f16((u32)t, x0, x1);
      e4m3x4_f16((u32)(t >> 32), x2, x3);
      C[2 * i] = (u64)x0 | ((u64)x1 << 32);
      C[2 * i + 1] = (u64)x2 | ((u64)x3 << 32);
    } else {
      C[i] = tab[i];
    }
  }
  __syncthreads();
  const u64 *d = descs + blockIdx.y * 6;
  const int m = (int)d[5];
  if (m <= 0) return;
  const u8 *A = (const u8 *)d[0];
  const float *AS = (const float *)d[1];
  const u8 *W = (const u8 *)d[2];
  const u8 *WS = (const u8 *)d[3];
  u16 *Cout = (u16 *)d[4];
  const int n_rows = gridDim.x * NB * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tid = lane & 3;
  const int nb0 = blockIdx.x * NB;
  constexpr int KB = K / 64, G = K / 32, BB = 256;
  bool act[NT], v0[NT], v1[NT];
  const u8 *ap[NT];
  const float *as0[NT], *as1[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    act[n] = gid + 8 * n < m;
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
    v0[n] = t0 < m;
    v1[n] = t1 < m;
    ap[n] = A + (size_t)(act[n] ? gid + 8 * n : 0) * K + tid * 8;
    as0[n] = AS + (v0[n] ? t0 : 0) * G;
    as1[n] = AS + (v1[n] ? t1 : 0) * G;
  }
  float acc[NT][NB][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int j = 0; j < NB; ++j)
      acc[n][j][0] = acc[n][j][1] = acc[n][j][2] = acc[n][j][3] = 0.f;
  const u8 *wp[NB];
  const u8 *sp[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    wp[j] = W + (size_t)(nb0 + j) * KB * BB + lane * 8;
    sp[j] = WS + (size_t)(nb0 + j) * (K / 256) * 48;
  }
  for (int kb = warp; kb < KB; kb += WK) {
    uint2 w[NB];
    float r[NB][2][2];     // [k32 h][row g / g+8]
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      w[j] = __ldg((const uint2 *)(wp[j] + (size_t)kb * BB));
      const u8 *s = sp[j] + (kb >> 2) * 48;
      const int T0 = (int)__ldg(s + gid) - 128, T8 = (int)__ldg(s + gid + 8) - 128;
      const u32 js = __ldg((const u32 *)(s + 16) + gid);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = (kb & 3) * 2 + h;
        r[j][h][0] = half_oct(T0 - (int)((js >> (4 * c)) & 3u));
        r[j][h][1] = half_oct(T8 - (int)((js >> (4 * c + 2)) & 3u));
      }
    }
    u32 b[NT][4];
    u32 bh[NT][2][4];      // F16: [k32 h][f16x2 word] of the lane's 8 activations
    float sa[NT][2][2];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const u8 *a = ap[n] + kb * 64;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint2 x = act[n] ? __ldg((const uint2 *)(a + 32 * h)) : make_uint2(0u, 0u);
        b[n][2 * h] = x.x;
        b[n][2 * h + 1] = x.y;
        if (F16) {
          e4m3x4_f16(x.x, bh[n][h][0], bh[n][h][1]);
          e4m3x4_f16(x.y, bh[n][h][2], bh[n][h][3]);
        }
        sa[n][h][0] = v0[n] ? __ldg(as0[n] + kb * 2 + h) : 0.f;
        sa[n][h][1] = v1[n] ? __ldg(as1[n] + kb * 2 + h) : 0.f;
      }
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (F16) {
        // a[h][row t][f16x2 word: values 2w, 2w + 1 of the group]
        u32 a[2][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u32 code = ((i < 2 ? w[j].x : w[j].y) >> (16 * (i & 1))) & 0xffffu;
          u32 sg = code & 0x7fu;
          sg |= (__popc(sg) & 1u) << 7;
          const u64 c0 = C[2 * (code >> 7)], c1 = C[2 * (code >> 7) + 1];
          a[i >> 1][i & 1][0] = (u32)c0 ^ sgn2(sg);
          a[i >> 1][i & 1][1] = (u32)(c0 >> 32) ^ sgn2(sg >> 2);
          a[i >> 1][i & 1][2] = (u32)c1 ^ sgn2(sg >> 4);
          a[i >> 1][i & 1][3] = (u32)(c1 >> 32) ^ sgn2(sg >> 6);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float r0 = r[j][h][0], r8 = r[j][h][1];
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            // m16n8k16: k slots {2t, 2t+1} / {2t+8, 2t+9} <- group values
            // (0, 1) / (2, 3), then (4, 5) / (6, 7) in the second mma
            float p[4] = {0.f, 0.f, 0.f, 0.f};
            mma16(p, a[h][0][0], a[h][1][0], a[h][0][1], a[h][1][1],
                  bh[n][h][0], bh[n][h][1]);
            mma16(p, a[h][0][2], a[h][1][2], a[h][0][3], a[h][1][3],
                  bh[n][h][2], bh[n][h][3]);
            acc[n][j][0] = fmaf(p[0], sa[n][h][0] * r0, acc[n][j][0]);
            acc[n][j][1] = fmaf(p[1], sa[n][h][1] * r0, acc[n][j][1]);
            acc[n][j][2] = fmaf(p[2], sa[n][h][0] * r8, acc[n][j][2]);
            acc[n][j][3] = fmaf(p[3], sa[n][h][1] * r8, acc[n][j][3]);
          }
        }
        continue;
      }
      // a[h][row t][lo/hi]
      u32 a[2][2][2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const u32 code = ((i < 2 ? w[j].x : w[j].y) >> (16 * (i & 1))) & 0xffffu;
        u32 sg = code & 0x7fu;
        sg |= (__popc(sg) & 1u) << 7;
        const u64 v = C[code >> 7];
        a[i >> 1][i & 1][0] = (u32)v ^ sgn4(sg);
        a[i >> 1][i & 1][1] = (u32)(v >> 32) ^ sgn4(sg >> 4);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float r0 = r[j][h][0], r8 = r[j][h][1];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          float p[4] = {0.f, 0.f, 0.f, 0.f};
          mma(p, a[h][0][0], a[h][1][0], a[h][0][1], a[h][1][1], b[n][2 * h],
              b[n][2 * h + 1]);
          acc[n][j][0] = fmaf(p[0], sa[n][h][0] * r0, acc[n][j][0]);
          acc[n][j][1] = fmaf(p[1], sa[n][h][1] * r0, acc[n][j][1]);
          acc[n][j][2] = fmaf(p[2], sa[n][h][0] * r8, acc[n][j][2]);
          acc[n][j][3] = fmaf(p[3], sa[n][h][1] * r8, acc[n][j][3]);
        }
      }
    }
  }

  if (WK > 1) {
    __shared__ float red[WK][NT * NB * 4][32];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          red[warp][(n * NB + j) * 4 + i][lane] = acc[n][j][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float s = red[0][(n * NB + j) * 4 + i][lane];
#pragma unroll
          for (int w2 = 1; w2 < WK; ++w2) s += red[w2][(n * NB + j) * 4 + i][lane];
          acc[n][j][i] = s;
        }
  }
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int row = (nb0 + j) * 16 + gid;
      if (v0[n]) {
        Cout[(size_t)t0 * n_rows + row] = bf16(acc[n][j][0]);
        Cout[(size_t)t0 * n_rows + row + 8] = bf16(acc[n][j][2]);
      }
      if (v1[n]) {
        Cout[(size_t)t1 * n_rows + row] = bf16(acc[n][j][1]);
        Cout[(size_t)t1 * n_rows + row + 8] = bf16(acc[n][j][3]);
      }
    }
  }
}
"""

_ENTRY = r"""
extern "C" __global__ void __launch_bounds__({threads}, {minb})
{name}(const u64 *descs, const u64 *tab) {{ wvq<{K}, {NB}, {WK}, {NT}, {P}, {F16}>(descs, tab); }}
"""

# tier -> NT (token tiles of 8)
_TIERS = {"vq": 1, "vqmc4": 2, "vqmc8": 4}

# Decode tier ("vq", 1-8 tokens) launch config (nb 16-row blocks per CTA, wk warps over K, -, min blocks/SM).
# The shared 2-bit default (VLLM_MOE_W2_MMA_CFG 4,4) leaves ~1 CTA per SM at decode's 1-4 pairs; one 16-row block
# per CTA streams more bytes in flight. Cold-weight microbench, 1x PRO 6000, 1 token, 1/2/3/4 pairs:
# K=5120 N=4608 4,4: 10.9/20.0/22.0/23.7 us -> 1,4: 7.0/13.1/16.1/19.6; K=2304 N=5120: 5.5/6.6/10.5/12.2 ->
# 4.5/5.4/8.4/10.8 (parity unchanged). Other tiers keep VLLM_MOE_W2_MMA_CFG. Default measured on SM120 only;
# other archs keep the shared config until measured there.
_VQ_CFG_ENV = os.getenv("VLLM_MOE_W2_VQ_CFG")


def _vq_cfg(cap):
    if _VQ_CFG_ENV:
        return tuple(int(x) for x in _VQ_CFG_ENV.split(","))
    return (1, 4, 1, 4) if cap[0] == 12 else moe_w2_mma._CFG


def make_launchers(ks, P=512, cfg=None, tiers=("vq", "vqmc4"),
                   dot=None) -> dict:
    """{(tier, K): fn(desc, table, n_rows, pairs, stream=None)}; table: the
    [P, 8] e4m3 pattern table as a uint8 [P, 8] (or float8) CUDA tensor.
    dot: "e4m3" (SM89, SM120) or "f16" (SM80/86, SM90), default
    moe_w2_mma.dot_mode() (VLLM_MOE_W2_MMA_DOT)."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    ucfg = cfg
    torch.zeros(1, device="cuda")
    cap = torch.cuda.get_device_capability()
    dot = dot or moe_w2_mma.dot_mode()
    # VLLM_MOE_W2_MMA_ARCH=sm_80: older same-major target (moe_w2_mma)
    arch = os.getenv("VLLM_MOE_W2_MMA_ARCH") or f"sm_{cap[0]}{cap[1]}"
    src = moe_w2_mma._SRC + _SRC
    names = {}
    tcfg = {}
    for tier in tiers:
        cfg = ucfg or (_vq_cfg(cap) if tier == "vq" else moe_w2_mma._CFG)
        nb, wk = cfg[:2]
        minb = cfg[3] if len(cfg) > 3 else 1
        tcfg[tier] = (nb, wk)
        for k in ks:
            if k % 256:
                continue
            name = f"moe_{tier}_p{P}_k{k}_nb{nb}_wk{wk}_b{minb}_{dot}"
            names[(tier, k)] = name
            src += _ENTRY.format(threads=32 * wk, name=name, K=k, NB=nb, WK=wk,
                                 NT=_TIERS[tier], P=P, minb=minb,
                                 F16=int(dot == "f16"))
    img = moe_w2_mma._compile(src, arch)
    cu = moe_w2_cubit._driver()
    mod = ctypes.c_void_p()
    moe_w2_cubit._ck(cu.cuModuleLoadData(ctypes.byref(mod), img),
                     "cuModuleLoadData moe_w2_vq")
    moe_w2_mma._modules.append((mod, img))
    fns = {}
    for key, name in names.items():
        fn = ctypes.c_void_p()
        moe_w2_cubit._ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod,
                                                name.encode()),
                         f"cuModuleGetFunction {name}")
        fns[key] = _launcher(fn, key[1], *tcfg[key[0]], key[0])
        fns[key].dot = dot
    return fns


def _launcher(fn, K, nb, wk, tier):
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    cu = moe_w2_cubit._driver()
    rows = 16 * nb

    def launch(desc, table, n_rows, pairs, stream=None):
        if n_rows % rows:
            raise ValueError(f"moe_w2_vq: n_rows={n_rows} not a multiple of {rows}")
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        elif not isinstance(stream, int):
            stream = stream.value or 0
        args = [ctypes.c_uint64(desc.data_ptr()), ctypes.c_uint64(table.data_ptr())]
        argv = (ctypes.c_void_p * 2)(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p)
                                       for x in args])
        moe_w2_cubit._ck(cu.cuLaunchKernel(fn, n_rows // rows, pairs, 1, 32 * wk, 1, 1,
                                           0, stream, argv, None), "launch moe_w2_vq")

    launch.tier, launch.K = tier, K
    return launch


# ---- prefill: shared-memory decode-once kernel (tier "vqs") ---------------
# One CTA = NB 16-row blocks x up to MT tokens of one descriptor. Per 64-k
# block a cp.async S-stage pipeline brings the code bytes, activations
# (64-byte rows, 16-byte chunks XOR-swizzled by row bit 1: conflict-free
# fragment loads), activation scales and super-block scales into shared
# memory; every 16-row block is decoded ONCE (one warp each) into double-
# buffered mma A fragments and reused by all WT token warps (vs once per
# 32-token pair in vqmc8). Warps tile WR (rows) x WT (tokens), no split-K, so
# each output is one sequential k sum. SA64: the activation scale is constant
# over each 64-k block (A groups of 64/128, the default), so the two k32
# products fold as (p0 r0 + p1 r1) sa. Descriptors carry m <= MT valid rows.
# The decoded fragments are stored in mma A-register order (a0, a1, a2, a3 =
# rows 0-7 k0, rows 8-15 k0, rows 0-7 k16, rows 8-15 k16) so the LDS.128
# lands in the operand quad as is (no MOV shuffles: +5% w13/w2, bit-identical).
_SRC_SMEM = r"""
__device__ __forceinline__ void cp16(void *s, const void *g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((u32)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void cp8(void *s, const void *g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((u32)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int K, int NB, int MT, int WR, int WT, int S, int P, int SA64>
__device__ __forceinline__ void wvqs(const u64 *descs, const u64 *tab) {
  static_assert(S >= 3, "pipeline depth");
  constexpr int NW = WR * WT, NTH = 32 * NW, KB = K / 64, G = K / 32, BB = 256;
  constexpr int JB = NB / WR, NTW = MT / 8 / WT, AST = 64;
  constexpr int SC = NB * BB, SA = MT * AST, SAS = MT * 8, SW = NB * 48;
  constexpr int SS = SC + SA + SAS + SW;
  extern __shared__ __align__(16) u8 sm[];
  u64 *C = (u64 *)sm;
  uint4 *Wd = (uint4 *)(sm + P * 8);                         // [2][NB][2][32]
  float *Rs = (float *)(sm + P * 8 + 2 * NB * 64 * 16);      // [2][NB][2][16]
  u8 *St = sm + P * 8 + 2 * NB * 64 * 16 + 2 * NB * 32 * 4;  // [S][SS]
  const u64 *d = descs + blockIdx.y * 6;
  const int m = (int)d[5];
  if (m <= 0) return;
  const u8 *A = (const u8 *)d[0];
  const float *AS = (const float *)d[1];
  const u8 *W = (const u8 *)d[2];
  const u8 *WS = (const u8 *)d[3];
  u16 *Cout = (u16 *)d[4];
  const int n_rows = gridDim.x * NB * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tid = lane & 3;
  const int nb0 = blockIdx.x * NB;
  const int wr = warp % WR, wt = warp / WR;
  for (int i = threadIdx.x; i < P; i += NTH) C[i] = tab[i];
  auto issue = [&](int kb) {
    u8 *st = St + (kb % S) * SS;
    for (int i = threadIdx.x; i < NB * 16; i += NTH) {
      const int j = i >> 4, c = i & 15;
      cp16(st + j * BB + c * 16, W + ((size_t)(nb0 + j) * KB + kb) * BB + c * 16);
    }
    for (int i = threadIdx.x; i < MT * 4; i += NTH) {
      const int t = i >> 2, c = i & 3;
      if (t < m) cp16(st + SC + t * AST + ((c ^ (t & 2)) * 16), A + (size_t)t * K + kb * 64 + c * 16);
    }
    for (int t = threadIdx.x; t < MT; t += NTH)
      if (t < m) cp8(st + SC + SA + t * 8, AS + (size_t)t * G + kb * 2);
    for (int i = threadIdx.x; i < NB * 3; i += NTH) {
      const int j = i / 3, c = i % 3;
      cp16(st + SC + SA + SAS + j * 48 + c * 16,
           WS + ((size_t)(nb0 + j) * (K / 256) + (kb >> 2)) * 48 + c * 16);
    }
  };
  auto decode = [&](int kb) {
    const u8 *st = St + (kb % S) * SS;
    const int buf = kb & 1;
#pragma unroll
    for (int j = warp; j < NB; j += NW) {
      const uint2 w = *(const uint2 *)(st + j * BB + lane * 8);
      u32 a[2][2][2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const u32 code = ((i < 2 ? w.x : w.y) >> (16 * (i & 1))) & 0xffffu;
        u32 sg = code & 0x7fu;
        sg |= (__popc(sg) & 1u) << 7;
        const u64 v = C[code >> 7];
        a[i >> 1][i & 1][0] = (u32)v ^ sgn4(sg);
        a[i >> 1][i & 1][1] = (u32)(v >> 32) ^ sgn4(sg >> 4);
      }
      Wd[((buf * NB + j) * 2 + 0) * 32 + lane] = make_uint4(a[0][0][0], a[0][1][0], a[0][0][1], a[0][1][1]);
      Wd[((buf * NB + j) * 2 + 1) * 32 + lane] = make_uint4(a[1][0][0], a[1][1][0], a[1][0][1], a[1][1][1]);
      if (lane < 16) {
        const u8 *s = st + SC + SA + SAS + j * 48;
        const int T = (int)s[lane] - 128;
        const u32 js = *((const u32 *)(s + 16) + (lane & 7));
        const int r = lane >> 3;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (kb & 3) * 2 + h;
          Rs[((buf * NB + j) * 2 + h) * 16 + lane] = half_oct(T - (int)((js >> (2 * (2 * c + r))) & 3u));
        }
      }
    }
  };
  const int live = min(NTW, max(0, (m - 8 * wt * NTW + 7) / 8));
  float acc[NTW][JB][4];
#pragma unroll
  for (int q = 0; q < NTW; ++q)
#pragma unroll
    for (int j = 0; j < JB; ++j) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < KB) issue(s);
    cp_commit();
  }
  cp_wait<S - 2>();
  __syncthreads();
  decode(0);
  for (int kb = 0; kb < KB; ++kb) {
    cp_wait<S - 3>();
    __syncthreads();
    if (kb + S - 1 < KB) issue(kb + S - 1);
    cp_commit();
    if (live > 0) {
      const int buf = kb & 1;
      const u8 *st = St + (kb % S) * SS;
      uint4 f[JB][2];
      float r[JB][2][2];
#pragma unroll
      for (int jj = 0; jj < JB; ++jj)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int j = wr * JB + jj;
          f[jj][h] = Wd[((buf * NB + j) * 2 + h) * 32 + lane];
          r[jj][h][0] = Rs[((buf * NB + j) * 2 + h) * 16 + gid];
          r[jj][h][1] = Rs[((buf * NB + j) * 2 + h) * 16 + gid + 8];
        }
#pragma unroll
      for (int q = 0; q < NTW; ++q) {
        if (q >= live) break;
        const int n = wt * NTW + q;
        const int row = 8 * n + gid;
        const u8 *a = st + SC + row * AST + (tid & 1) * 8;
        const float *sp = (const float *)(st + SC + SA) + (8 * n + tid * 2) * 2;
        u32 b[4];
        float sa[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint2 x = *(const uint2 *)(a + (((2 * h + (tid >> 1)) ^ (row & 2)) * 16));
          b[2 * h] = x.x;
          b[2 * h + 1] = x.y;
          sa[h][0] = sp[h];
          sa[h][1] = sp[2 + h];
        }
#pragma unroll
        for (int jj = 0; jj < JB; ++jj) {
          if (SA64) {
            float p0[4], p1[4];
            mma(p0, f[jj][0].x, f[jj][0].y, f[jj][0].z, f[jj][0].w, b[0], b[1]);
            mma(p1, f[jj][1].x, f[jj][1].y, f[jj][1].z, f[jj][1].w, b[2], b[3]);
            acc[q][jj][0] = fmaf(fmaf(p1[0], r[jj][1][0], p0[0] * r[jj][0][0]), sa[0][0], acc[q][jj][0]);
            acc[q][jj][1] = fmaf(fmaf(p1[1], r[jj][1][0], p0[1] * r[jj][0][0]), sa[0][1], acc[q][jj][1]);
            acc[q][jj][2] = fmaf(fmaf(p1[2], r[jj][1][1], p0[2] * r[jj][0][1]), sa[0][0], acc[q][jj][2]);
            acc[q][jj][3] = fmaf(fmaf(p1[3], r[jj][1][1], p0[3] * r[jj][0][1]), sa[0][1], acc[q][jj][3]);
          } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float p[4];
              mma(p, f[jj][h].x, f[jj][h].y, f[jj][h].z, f[jj][h].w, b[2 * h], b[2 * h + 1]);
              acc[q][jj][0] = fmaf(p[0], sa[h][0] * r[jj][h][0], acc[q][jj][0]);
              acc[q][jj][1] = fmaf(p[1], sa[h][1] * r[jj][h][0], acc[q][jj][1]);
              acc[q][jj][2] = fmaf(p[2], sa[h][0] * r[jj][h][1], acc[q][jj][2]);
              acc[q][jj][3] = fmaf(p[3], sa[h][1] * r[jj][h][1], acc[q][jj][3]);
            }
          }
        }
      }
    }
    if (kb + 1 < KB) decode(kb + 1);
  }
#pragma unroll
  for (int q = 0; q < NTW; ++q) {
    const int n = wt * NTW + q;
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
#pragma unroll
    for (int jj = 0; jj < JB; ++jj) {
      const int row = (nb0 + wr * JB + jj) * 16 + gid;
      if (t0 < m) {
        Cout[(size_t)t0 * n_rows + row] = bf16(acc[q][jj][0]);
        Cout[(size_t)t0 * n_rows + row + 8] = bf16(acc[q][jj][2]);
      }
      if (t1 < m) {
        Cout[(size_t)t1 * n_rows + row] = bf16(acc[q][jj][1]);
        Cout[(size_t)t1 * n_rows + row + 8] = bf16(acc[q][jj][3]);
      }
    }
  }
}
"""

_ENTRY_SMEM = r"""
extern "C" __global__ void __launch_bounds__({threads}, 1)
{name}(const u64 *descs, const u64 *tab) {{ wvqs<{K}, {NB}, {MT}, {WR}, {WT}, {S}, {P}, {SA64}>(descs, tab); }}
"""

# (NB, MT, WR, WT, S): 256 rows x 128 tokens, 8 warps (4 x 2), 3 stages
SMEM_CFG = tuple(int(x) for x in os.getenv("VLLM_MOE_W2_VQ_SMEM_CFG",
                                           "16,128,4,2,3").split(","))


def smem_bytes(nb, mt, s, P=512):
    return (P * 8 + 2 * nb * 64 * 16 + 2 * nb * 32 * 4
            + s * (nb * 256 + mt * 64 + mt * 8 + nb * 48))


def make_launchers_smem(ks, P=512, cfg=None, sa64=True) -> dict:
    """{("vqs", K): fn(desc, table, n_rows, pairs, stream=None)}: the shared-
    memory prefill kernel (e4m3 mma: SM89/SM120). Descriptors as the other
    tiers, m <= MT rows; n_rows a multiple of 16 * NB. sa64: activation
    scales constant per 64 k (A group >= 64)."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    nb, mt, wr, wt, st = cfg or SMEM_CFG
    assert nb % wr == 0 and mt % (8 * wt) == 0 and st >= 3
    torch.zeros(1, device="cuda")
    cap = torch.cuda.get_device_capability()
    arch = os.getenv("VLLM_MOE_W2_MMA_ARCH") or f"sm_{cap[0]}{cap[1]}"
    src = moe_w2_mma._SRC + _SRC + _SRC_SMEM
    names = {}
    for k in ks:
        if k % 256:
            continue
        name = f"moe_vqs_p{P}_k{k}_nb{nb}_mt{mt}_wr{wr}_wt{wt}_s{st}_a{int(sa64)}"
        names[("vqs", k)] = name
        src += _ENTRY_SMEM.format(threads=32 * wr * wt, name=name, K=k, NB=nb,
                                  MT=mt, WR=wr, WT=wt, S=st, P=P,
                                  SA64=int(sa64))
    img = moe_w2_mma._compile(src, arch)
    cu = moe_w2_cubit._driver()
    mod = ctypes.c_void_p()
    moe_w2_cubit._ck(cu.cuModuleLoadData(ctypes.byref(mod), img),
                     "cuModuleLoadData moe_w2_vq smem")
    moe_w2_mma._modules.append((mod, img))
    sb = smem_bytes(nb, mt, st, P)
    fns = {}
    for key, name in names.items():
        fn = ctypes.c_void_p()
        moe_w2_cubit._ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod,
                                                name.encode()),
                         f"cuModuleGetFunction {name}")
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        moe_w2_cubit._ck(cu.cuFuncSetAttribute(fn, 8, sb), f"smem {name}")
        fns[key] = _launcher_smem(fn, key[1], nb, 32 * wr * wt, sb)
        fns[key].dot, fns[key].mt, fns[key].sa64 = "e4m3", mt, sa64
    return fns


def _launcher_smem(fn, K, nb, threads, sb):
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    cu = moe_w2_cubit._driver()
    rows = 16 * nb

    def launch(desc, table, n_rows, pairs, stream=None):
        if n_rows % rows:
            raise ValueError(f"moe_w2_vq smem: n_rows={n_rows} not a multiple of {rows}")
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        elif not isinstance(stream, int):
            stream = stream.value or 0
        args = [ctypes.c_uint64(desc.data_ptr()), ctypes.c_uint64(table.data_ptr())]
        argv = (ctypes.c_void_p * 2)(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p)
                                       for x in args])
        moe_w2_cubit._ck(cu.cuLaunchKernel(fn, n_rows // rows, pairs, 1, threads, 1, 1,
                                           sb, stream, argv, None), "launch moe_w2_vq smem")

    launch.tier, launch.K, launch.rows = "vqs", K, rows
    return launch


# ---- prefill, block-scaled (tier "vqs", SM120a, VLLM_MOE_W2_VQ_BS=1) --------
# mma.sync kind::mxf8f6f4 block_scale (ue8m0, one scale per 32 k for each
# weight row and each token) applies the scales inside the tensor core, so the
# mma accumulates over all of K in its own f32 registers: no per-32 FP32
# rescale (6 FP32 ops per mma in wvqs, half the issue slots). Weight scale
# 2^(h/2) = 2^floor(h/2) * (sqrt2 if h odd): the power of two is the mma row
# scale, the sqrt2 lives in a second e4m3 table (entries P..2P-1, the packaged
# e4m3 values times sqrt2, rounded once more). Activation scales must be powers
# of two (VLLM_MOE_W2_A32_UE8M0=1): their exponent byte is the column scale.
# Warp-specialized: warpgroups 0-1 (8 warps, setmaxnreg 48) cp.async + decode
# into double-buffered fragments, warpgroups 2-3 (8 warps, 208) run the mma;
# FULL/EMPTY named barriers per buffer, 4 cp.async stages (2 ahead).
# RTX PRO 6000, 8k-token slice, routed skew: w13 346 -> 455 TFLOPS, w2 341 ->
# 439 (vs wvqs with per-32 activation groups). Not bit-identical: the sqrt2
# table rounding (~3% rms on the odd blocks' values, same size as the table's
# own e4m3 rounding) and ue8m0 activation scales.
_SRC_BS = r"""
__device__ __forceinline__ void mmabs(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,
                                      u32 sfa, u32 sfb, const int h) {
  if (h == 0)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, {0, 0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {1, 0}, {%11}, {1, 0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}


__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

template <int K, int NB, int MT, int WR, int WT, int P, int RP, int RC, int NWP>
__device__ __forceinline__ void wvqw(const u64 *descs, const u64 *tab) {
  constexpr int S = 4, NW = WR * WT, NTH = 32 * (NW + NWP), NTP = 32 * NWP;
  constexpr int KB = K / 64, G = K / 32, BB = 256;
  constexpr int JB = NB / WR, NTW = MT / 8 / WT, AST = 64;
  constexpr int SC = NB * BB, SA = MT * AST, SAS = MT * 8, SW = NB * 48;
  constexpr int SS = SC + SA + SAS + SW;
  extern __shared__ __align__(16) u8 sm[];
  u64 *C = (u64 *)sm;
  uint4 *Wd = (uint4 *)(sm + P * 16);
  u32 *Rs = (u32 *)(sm + P * 16 + 2 * NB * 64 * 16);
  u8 *St = sm + P * 16 + 2 * NB * 64 * 16 + 2 * NB * 16 * 4;
  const u64 *d = descs + blockIdx.y * 6;
  const int m = (int)d[5];
  if (m <= 0) return;
  const u8 *A = (const u8 *)d[0];
  const float *AS = (const float *)d[1];
  const u8 *W = (const u8 *)d[2];
  const u8 *WS = (const u8 *)d[3];
  u16 *Cout = (u16 *)d[4];
  const int n_rows = gridDim.x * NB * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tid = lane & 3;
  const int nb0 = blockIdx.x * NB;
  for (int i = threadIdx.x; i < 2 * P; i += NTH) C[i] = tab[i];
  __syncthreads();
  if (warp < NWP) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = threadIdx.x;
    auto issue = [&](int kb) {
      u8 *st = St + (kb % S) * SS;
      for (int i = pt; i < NB * 16; i += NTP) {
        const int j = i >> 4, c = i & 15;
        cp16(st + j * BB + c * 16, W + ((size_t)(nb0 + j) * KB + kb) * BB + c * 16);
      }
      for (int i = pt; i < MT * 4; i += NTP) {
        const int t = i >> 2, c = i & 3;
        if (t < m) cp16(st + SC + t * AST + ((c ^ (t & 2)) * 16), A + (size_t)t * K + kb * 64 + c * 16);
      }
      for (int t = pt; t < MT; t += NTP)
        if (t < m) cp8(st + SC + SA + t * 8, AS + (size_t)t * G + kb * 2);
      for (int i = pt; i < NB * 3; i += NTP) {
        const int j = i / 3, c = i % 3;
        cp16(st + SC + SA + SAS + j * 48 + c * 16,
             WS + ((size_t)(nb0 + j) * (K / 256) + (kb >> 2)) * 48 + c * 16);
      }
    };
    issue(0); cp_commit();
    if (1 < KB) issue(1);
    cp_commit();
    for (int kb = 0; kb < KB; ++kb) {
      const int buf = kb & 1;
      if (kb >= 2) nbar_sync(3 + buf, NTH);            // EMPTY[buf]: mma warps done with kb-2
      if (kb + 2 < KB) issue(kb + 2);
      cp_commit();
      cp_wait<2>();
      nbar_sync(5, NTP);                                // stage kb landed for every producer thread
      const u8 *st = St + (kb % S) * SS;
#pragma unroll
      for (int j = warp; j < NB; j += NWP) {
        const uint2 w = *(const uint2 *)(st + j * BB + lane * 8);
        const u8 *s = st + SC + SA + SAS + j * 48;
        const int T0 = (int)s[gid] - 128, T1 = (int)s[gid + 8] - 128;
        const u32 js = *((const u32 *)(s + 16) + gid);
        u32 a[2][2][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int h = i >> 1, t = i & 1, c = (kb & 3) * 2 + h;
          const int hv = (t ? T1 : T0) - (int)((js >> (2 * (2 * c + t))) & 3u);
          const u32 code = ((i < 2 ? w.x : w.y) >> (16 * (i & 1))) & 0xffffu;
          u32 sg = code & 0x7fu;
          sg |= (__popc(sg) & 1u) << 7;
          const u64 v = C[(code >> 7) + (hv & 1) * P];
          a[h][t][0] = (u32)v ^ sgn4(sg);
          a[h][t][1] = (u32)(v >> 32) ^ sgn4(sg >> 4);
        }
        Wd[((buf * NB + j) * 2 + 0) * 32 + lane] = make_uint4(a[0][0][0], a[0][1][0], a[0][0][1], a[0][1][1]);
        Wd[((buf * NB + j) * 2 + 1) * 32 + lane] = make_uint4(a[1][0][0], a[1][1][0], a[1][0][1], a[1][1][1]);
        if (lane < 16) {
          const int T = (int)s[lane] - 128;
          const u32 jw = *((const u32 *)(s + 16) + (lane & 7));
          const int r = lane >> 3;
          u32 e = 0;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c = (kb & 3) * 2 + h;
            const int hv = T - (int)((jw >> (2 * (2 * c + r))) & 3u);
            e |= (u32)((hv >> 1) + 127) << (8 * h);
          }
          Rs[(buf * NB + j) * 16 + lane] = e;
        }
      }
      nbar_arrive(1 + buf, NTH);                        // FULL[buf]
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int cw = warp - NWP;
  const int wr = cw % WR, wt = cw / WR;
  const int live = min(NTW, max(0, (m - 8 * wt * NTW + 7) / 8));
  float acc[NTW][JB][4];
#pragma unroll
  for (int q = 0; q < NTW; ++q)
#pragma unroll
    for (int j = 0; j < JB; ++j) acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
  for (int kb = 0; kb < KB; ++kb) {
    const int buf = kb & 1;
    nbar_sync(1 + buf, NTH);                            // FULL[buf]
    if (live > 0) {
      const u8 *st = St + (kb % S) * SS;
      uint4 f[JB][2];
      u32 sfa[JB];
#pragma unroll
      for (int jj = 0; jj < JB; ++jj) {
        const int j = wr * JB + jj;
        f[jj][0] = Wd[((buf * NB + j) * 2 + 0) * 32 + lane];
        f[jj][1] = Wd[((buf * NB + j) * 2 + 1) * 32 + lane];
        sfa[jj] = Rs[(buf * NB + j) * 16 + (lane & 1) * 8 + gid];
      }
#pragma unroll
      for (int q = 0; q < NTW; ++q) {
        if (q >= live) break;
        const int n = wt * NTW + q;
        const int row = 8 * n + gid;
        const u8 *a = st + SC + row * AST + (tid & 1) * 8;
        const uint2 sp = *(const uint2 *)(st + SC + SA + row * 8);
        const u32 sfb = ((sp.x >> 23) & 0xffu) | (((sp.y >> 23) & 0xffu) << 8);
        u32 b[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint2 x = *(const uint2 *)(a + (((2 * h + (tid >> 1)) ^ (row & 2)) * 16));
          b[2 * h] = x.x;
          b[2 * h + 1] = x.y;
        }
#pragma unroll
        for (int jj = 0; jj < JB; ++jj) {
          mmabs(acc[q][jj], f[jj][0].x, f[jj][0].y, f[jj][0].z, f[jj][0].w, b[0], b[1], sfa[jj], sfb, 0);
          mmabs(acc[q][jj], f[jj][1].x, f[jj][1].y, f[jj][1].z, f[jj][1].w, b[2], b[3], sfa[jj], sfb, 1);
        }
      }
    }
    if (kb + 2 < KB) nbar_arrive(3 + buf, NTH);         // EMPTY[buf]
  }
#pragma unroll
  for (int q = 0; q < NTW; ++q) {
    const int n = wt * NTW + q;
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
#pragma unroll
    for (int jj = 0; jj < JB; ++jj) {
      const int row = (nb0 + wr * JB + jj) * 16 + gid;
      if (t0 < m) {
        Cout[(size_t)t0 * n_rows + row] = bf16(acc[q][jj][0]);
        Cout[(size_t)t0 * n_rows + row + 8] = bf16(acc[q][jj][2]);
      }
      if (t1 < m) {
        Cout[(size_t)t1 * n_rows + row] = bf16(acc[q][jj][1]);
        Cout[(size_t)t1 * n_rows + row + 8] = bf16(acc[q][jj][3]);
      }
    }
  }
}
"""

_ENTRY_BS = r"""
extern "C" __global__ void __launch_bounds__({threads}, 1)
{name}(const u64 *descs, const u64 *tab) {{ wvqw<{K}, {NB}, {MT}, {WR}, {WT}, {P}, {RP}, {RC}, {NWP}>(descs, tab); }}
"""


def smem_bytes_bs(nb, mt, P=512):
    return (P * 16 + 2 * nb * 64 * 16 + 2 * nb * 16 * 4
            + 4 * (nb * 256 + mt * 64 + mt * 8 + nb * 48))


def bs_supported() -> bool:
    return torch.cuda.get_device_capability()[0] == 12


def make_launchers_bs(ks, P=512, cfg=None, nwp=8) -> dict:
    """{("vqs", K): fn}: the block-scaled warp-specialized prefill kernel
    (SM120a). Same descriptors as make_launchers_smem (m <= MT rows); the
    table is table2_e4m3(...) [2P, 8]; activation scales powers of two."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    nb, mt, wr, wt, _ = cfg or SMEM_CFG
    assert nb % wr == 0 and mt % (8 * wt) == 0 and nwp in (4, 8)
    rp, rc = (40, 232) if nwp == 4 else (48, 208)
    torch.zeros(1, device="cuda")
    src = moe_w2_mma._SRC + _SRC + _SRC_SMEM + _SRC_BS
    threads = 32 * (wr * wt + nwp)
    names = {}
    for k in ks:
        if k % 256:
            continue
        name = f"moe_vqw_p{P}_k{k}_nb{nb}_mt{mt}_wr{wr}_wt{wt}_p{nwp}"
        names[("vqs", k)] = name
        src += _ENTRY_BS.format(threads=threads, name=name, K=k, NB=nb, MT=mt,
                                WR=wr, WT=wt, P=P, RP=rp, RC=rc, NWP=nwp)
    img = moe_w2_mma._compile(src, "sm_120a")
    cu = moe_w2_cubit._driver()
    mod = ctypes.c_void_p()
    moe_w2_cubit._ck(cu.cuModuleLoadData(ctypes.byref(mod), img),
                     "cuModuleLoadData moe_w2_vq bs")
    moe_w2_mma._modules.append((mod, img))
    sb = smem_bytes_bs(nb, mt, P)
    fns = {}
    for key, name in names.items():
        fn = ctypes.c_void_p()
        moe_w2_cubit._ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod,
                                                name.encode()),
                         f"cuModuleGetFunction {name}")
        moe_w2_cubit._ck(cu.cuFuncSetAttribute(fn, 8, sb), f"smem {name}")
        fns[key] = _launcher_smem(fn, key[1], nb, threads, sb)
        fns[key].dot, fns[key].mt, fns[key].sa64, fns[key].bs = "e4m3bs", mt, False, True
    return fns


def table2_e4m3(t: torch.Tensor) -> torch.Tensor:
    """e4m3 table uint8 [P, 8] -> [2P, 8]: itself, then e4m3(value * sqrt2)."""
    c = t.view(torch.float8_e4m3fn).float()
    return torch.cat((c, c * math.sqrt(2))).to(torch.float8_e4m3fn).view(
        torch.uint8).contiguous()


def table_e4m3(C: torch.Tensor) -> torch.Tensor:
    """float [P, 8] (e2m1 units) -> uint8 [P, 8] e4m3 bytes."""
    return C.float().to(torch.float8_e4m3fn).view(torch.uint8).contiguous()


def pack_vq(idx: torch.Tensor, sg: torch.Tensor, s: torch.Tensor,
            q: torch.Tensor | None = None):
    """One matrix's codes (VQExperts layout: idx [N, K/8] pattern index, sg
    [N, K/8] sign bits, s [N, K/32] UE8M0-style exponent byte, q [N, K/32]
    quarter-octave steps, even) -> (code plane uint8, scale plane uint8)."""
    N, K8 = idx.shape
    K = K8 * 8
    assert N % 16 == 0 and K % 256 == 0
    code = (idx.int() << 7) | (sg.int() & 0x7F)                      # [N, K/8]
    # [N/16, 16 rows, K/64, k32 h, tid] -> [N/16, K/64, g, tid, (h, row t)]
    c = code.view(N // 16, 2, 8, K // 64, 2, 4)                      # nb, t, g, kb, h, tid
    c = c.permute(0, 3, 2, 5, 4, 1).contiguous()                     # nb, kb, g, tid, h, t
    plane = c.to(torch.int32).to(torch.int16).view(torch.uint8).reshape(N // 16, K // 64, 256)
    H = 2 * (s.int() - 127)
    if q is not None:
        assert bool((q.int() % 2 == 0).all()), "super-block steps are half octaves"
        H = H + q.int() // 2
    Hs = H.view(N, K // 256, 8)
    T = Hs.max(-1).values                                            # [N, K/256]
    j = T[..., None] - Hs                                            # [N, K/256, 8]
    assert int(j.max()) <= 3, f"step range {int(j.max())} > 3 half octaves"
    assert int(T.min()) >= -128 and int(T.max()) < 128
    Tb = (T + 128).to(torch.uint8).view(N // 16, 16, K // 256).permute(0, 2, 1)   # nb, sb, row
    jj = j.view(N // 16, 2, 8, K // 256, 8)                          # nb, r, g, sb, c
    sh = (2 * (2 * torch.arange(8, device=j.device)[:, None]
               + torch.arange(2, device=j.device)[None, :])).view(1, 1, 1, 8, 2)  # c, r
    js = (jj.permute(0, 3, 2, 4, 1).long() << sh).sum((-1, -2))     # nb, sb, g
    js = js.to(torch.int64).to(torch.int32).view(torch.uint8).view(N // 16, K // 256, 32)
    sp = torch.cat((Tb.contiguous(), js), -1).contiguous()           # [N/16, K/256, 48]
    return plane.contiguous(), sp


def ref_weight(idx, sg, s, q, C):
    """bf16 [N, K] reference decode (vq_pipe.VQExperts.get_one_ref) with an
    e4m3-rounded table."""
    Ce = C.float().to(torch.float8_e4m3fn).float()
    bits = torch.tensor([1 << j for j in range(8)], dtype=torch.int32, device=idx.device)
    sgb = (sg.int()[..., None] & bits) != 0
    sgb[..., 7] = sgb[..., :7].sum(-1) % 2 == 1
    v = Ce[idx.long()] * (1 - 2 * sgb.float())
    N = v.shape[0]
    e = s.float() - 127 + (q.float() * 0.25 if q is not None else 0)
    return v.view(N, -1) * torch.exp2(e).repeat_interleave(32, 1)


def ref_weight_bs(idx, sg, s, q, C):
    """bf16-free [N, K] reference of the block-scaled decode: odd half-octave
    blocks take e4m3(e4m3(C) * sqrt2) * 2^floor(h/2)."""
    Ce = C.float().to(torch.float8_e4m3fn).float()
    Co = (Ce * math.sqrt(2)).to(torch.float8_e4m3fn).float()
    bits = torch.tensor([1 << j for j in range(8)], dtype=torch.int32, device=idx.device)
    sgb = (sg.int()[..., None] & bits) != 0
    sgb[..., 7] = sgb[..., :7].sum(-1) % 2 == 1
    N = idx.shape[0]
    H = 2 * (s.int() - 127) + (q.int() // 2 if q is not None else 0)
    odd = (H.repeat_interleave(4, 1) & 1).bool()
    v = torch.where(odd[..., None], Co[idx.long()], Ce[idx.long()]) * (1 - 2 * sgb.float())
    e = torch.div(H, 2, rounding_mode="floor").float()
    return v.view(N, -1) * torch.exp2(e).repeat_interleave(32, 1)


def op_case(N, K, m, P, gen, dev="cuda", ag=32, bs=False):
    """Random codes in the super-block format, e4m3 activations with per-32
    scales -> (desc, buffers, f32 reference [m, N], e4m3 table)."""
    K8, G = K // 8, K // 32
    idx = torch.randint(0, P, (N, K8), generator=gen).to(dev)
    sg = torch.randint(0, 256, (N, K8), generator=gen).to(dev).to(torch.uint8)
    T = torch.randint(-24, 2, (N, K // 256), generator=gen).to(dev)
    j = torch.randint(0, 4, (N, K // 256, 8), generator=gen).to(dev)
    j[..., 0] = 0                                     # T is the max of its blocks
    H = (T[..., None] - j).view(N, G)
    s = (127 + torch.div(H, 2, rounding_mode="floor")).to(torch.uint8)
    q = (2 * (H % 2)).to(torch.uint8)
    C = torch.rand(P, 8, generator=gen).to(dev) * 6
    a = (torch.randn(m, K, generator=gen).to(dev) * 2).to(torch.float8_e4m3fn)
    a_s = torch.exp2(torch.randint(-4, 4, (m, K // ag), generator=gen).float()).to(dev)
    a_s = a_s.repeat_interleave(ag // 32, 1).contiguous()
    W = (ref_weight_bs if bs else ref_weight)(idx, sg, s, q, C)
    ref = (a.float() * a_s.repeat_interleave(32, 1)) @ W.t()
    plane, sp = pack_vq(idx, sg, s, q)
    out = torch.zeros(m, N, dtype=torch.bfloat16, device=dev)
    desc = torch.tensor([a.data_ptr(), a_s.data_ptr(), plane.data_ptr(),
                         sp.data_ptr(), out.data_ptr(), m],
                        dtype=torch.int64, device=dev)
    tab = table_e4m3(C)
    return desc, (a, a_s, plane, sp, out, C), ref, (table2_e4m3(tab) if bs else tab)


_GATE = 5e-3


def self_test(fns: dict, P: int = 512, n_rows: int = 256) -> dict:
    """Boot parity gate: every (tier, K) launcher at its token range against
    the torch decode; raises on a relative error >= _GATE."""
    gen = torch.Generator().manual_seed(0)
    out = {}
    for (tier, K), fn in fns.items():
        rows = max(n_rows, getattr(fn, "rows", 0))
        ms = {"vq": (1, 4, 8), "vqmc4": (9, 16),
              "vqs": (5, 77, getattr(fn, "mt", 128))}.get(tier, (17, 32))
        ag = 64 if getattr(fn, "sa64", False) else 32
        for m in ms:
            desc, bufs, ref, tab = op_case(rows, K, m, P, gen, ag=ag,
                                           bs=getattr(fn, "bs", False))
            fn(desc, tab, rows, 1)
            torch.cuda.synchronize()
            rel = float((bufs[4].float() - ref).norm() / ref.norm())
            out[(tier, K, m)] = rel
            if not rel < _GATE:
                raise RuntimeError(
                    f"moe_w2_vq parity FAILED: {tier} K={K} m={m} rel={rel:.3e} "
                    f"(gate {_GATE}), dot {getattr(fn, 'dot', '?')}")
    return out
