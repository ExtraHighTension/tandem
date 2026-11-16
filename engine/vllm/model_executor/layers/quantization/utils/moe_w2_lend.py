# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill VRAM lending: the BASE expert cache lends the physical memory of
its pool tail to big prefill chunks and takes it back for decode.

VLLM_MOE_W2_PREFILL_LEND = off (default) | idle | cold
  off   the pool is a plain tensor, chunks are --max-num-batched-tokens.
  idle  big chunks (above VLLM_MOE_W2_LEND_T tokens) run only when no request
        is decoding (scheduler cap, see cap_tokens); the step lends
        VLLM_MOE_W2_LEND_GB of the pool for its duration.
  cold  as idle, but big chunks also run next to decodes (the lent tail holds
        the coldest slots after an eviction-ordered compaction: TODO, today
        same as idle when decodes run).

The pool is allocated with the CUDA virtual memory API (moe_w2_lend.VmmPool):
a fixed virtual range, physical memory mapped in chunks. Lending evicts the
owners of the tail slots, unmaps and releases the tail chunks (torch's
allocator then serves the chunk's activations from them); returning empties
torch's cache and maps fresh memory at the SAME addresses, so captured graphs
and descriptor pointers stay valid. The returned slots refill on demand
(misses) and through the manager."""

import ctypes
import os
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MODE = os.getenv("VLLM_MOE_W2_PREFILL_LEND", "off")
assert MODE in ("off", "idle", "cold"), "VLLM_MOE_W2_PREFILL_LEND: off|idle|cold"
LEND_T = int(os.getenv("VLLM_MOE_W2_LEND_T", "2048"))
LEND_GB = float(os.getenv("VLLM_MOE_W2_LEND_GB", "0"))
_CHUNK_MB = int(os.getenv("VLLM_MOE_W2_LEND_CHUNK_MB", "256"))


def enabled() -> bool:
    return MODE != "off" and LEND_GB > 0


_cu = None


def _drv():
    global _cu
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
    return _cu


def _ck(r, what):
    if r:
        raise RuntimeError(f"moe_w2_lend: CUDA error {r} in {what}")


class _Prop(ctypes.Structure):      # CUmemAllocationProp
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                ("locType", ctypes.c_int), ("locId", ctypes.c_int),
                ("win32HandleMetaData", ctypes.c_void_p),
                ("compressionType", ctypes.c_ubyte),
                ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _Access(ctypes.Structure):    # CUmemAccessDesc
    _fields_ = [("locType", ctypes.c_int), ("locId", ctypes.c_int),
                ("flags", ctypes.c_int)]


class VmmPool:
    """nbytes of device memory at a fixed virtual address, mapped in chunks."""

    def __init__(self, nbytes: int, dev: torch.device):
        torch.zeros(1, device=dev)
        cu = _drv()
        self.dev = dev.index if dev.index is not None else torch.cuda.current_device()
        self.prop = _Prop(type=1, locType=1, locId=self.dev)   # PINNED, DEVICE
        g = ctypes.c_size_t()
        _ck(cu.cuMemGetAllocationGranularity(ctypes.byref(g),
                                             ctypes.byref(self.prop), 0), "gran")
        self.chunk = ((_CHUNK_MB << 20) + g.value - 1) // g.value * g.value
        self.n = max(1, (nbytes + self.chunk - 1) // self.chunk)
        self.size = self.n * self.chunk
        va = ctypes.c_uint64()
        _ck(cu.cuMemAddressReserve(ctypes.byref(va), ctypes.c_size_t(self.size),
                                   ctypes.c_size_t(0), ctypes.c_uint64(0),
                                   ctypes.c_uint64(0)), "reserve")
        self.va = va.value
        self.h = [None] * self.n
        for i in range(self.n):
            self.map(i)

    def map(self, i: int) -> None:
        cu = _drv()
        h = ctypes.c_uint64()
        _ck(cu.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(self.chunk),
                           ctypes.byref(self.prop), ctypes.c_uint64(0)), "create")
        a = ctypes.c_uint64(self.va + i * self.chunk)
        _ck(cu.cuMemMap(a, ctypes.c_size_t(self.chunk), ctypes.c_size_t(0), h,
                        ctypes.c_uint64(0)), "map")
        acc = _Access(locType=1, locId=self.dev, flags=3)      # READWRITE
        _ck(cu.cuMemSetAccess(a, ctypes.c_size_t(self.chunk), ctypes.byref(acc),
                              ctypes.c_size_t(1)), "access")
        self.h[i] = h

    def unmap(self, i: int) -> None:
        cu = _drv()
        _ck(cu.cuMemUnmap(ctypes.c_uint64(self.va + i * self.chunk),
                          ctypes.c_size_t(self.chunk)), "unmap")
        _ck(cu.cuMemRelease(self.h[i]), "release")
        self.h[i] = None

    def tensor(self, rows: int, cols: int) -> torch.Tensor:
        assert rows * cols <= self.size
        va = self.va

        class _A:
            __cuda_array_interface__ = {"shape": (rows, cols), "typestr": "|u1",
                                        "data": (va, False), "version": 3}
        t = torch.as_tensor(_A(), device=f"cuda:{self.dev}")
        t._vmm_owner = self          # keep the mapping alive with the tensor
        return t


def alloc_pool(n_slots: int, slot_bytes: int, dev) -> tuple:
    """(pool tensor [n_slots, slot_bytes] zeroed, VmmPool)."""
    vp = VmmPool(n_slots * slot_bytes, torch.device(dev))
    t = vp.tensor(n_slots, slot_bytes)
    t.zero_()
    return t, vp


# ---- step driver ---------------------------------------------------------
_state = {"lent": False, "n_lend": 0, "lend_s": 0.0, "back_s": 0.0}


def _tier():
    from vllm.model_executor.layers.quantization.utils import moe_w2_delta
    t = moe_w2_delta._BASE_TIER
    return t if t is not None and getattr(t, "_vmm", None) is not None else None


def step(n_tokens: int) -> None:
    """Before a forward of n_tokens: lend for a big chunk, return for a small
    step. Eager, outside capture; the tier's manager is drained."""
    t = _tier()
    if t is None or torch.cuda.is_current_stream_capturing():
        return
    if n_tokens > LEND_T and not _state["lent"]:
        t0 = time.perf_counter()
        n = t.lend(int(LEND_GB * 2**30))
        _state.update(lent=True, n_lend=_state["n_lend"] + 1)
        _state["lend_s"] += time.perf_counter() - t0
        if _state["n_lend"] <= 3:
            logger.info("moe_w2 lend: %d-token step, pool lent %d slots "
                        "(%.2f GiB) in %.1f ms", n_tokens, n,
                        n * t.slot_bytes / 2**30,
                        1e3 * (time.perf_counter() - t0))
    elif n_tokens <= LEND_T and _state["lent"]:
        t0 = time.perf_counter()
        n = t.unlend()
        _state["lent"] = False
        _state["back_s"] += time.perf_counter() - t0
        if _state["n_lend"] <= 3:
            logger.info("moe_w2 lend: pool back (%d slots) in %.1f ms", n,
                        1e3 * (time.perf_counter() - t0))


def cap_tokens(budget: int, decoding: bool) -> int:
    """Scheduler token budget: big chunks only while nothing decodes."""
    if not enabled() or not decoding:
        return budget
    return min(budget, LEND_T)
