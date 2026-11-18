# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill VRAM lending: the BASE expert cache lends the physical memory of
its pool tail to big prefill chunks and takes it back for decode.

VLLM_MOE_W2_PREFILL_LEND = off (default) | idle | cold
  off   the pool is a plain tensor, chunks are --max-num-batched-tokens.
  idle  big chunks (above VLLM_MOE_W2_LEND_T tokens) run only when no request
        is decoding (scheduler cap, see cap_tokens); the step lends
        VLLM_MOE_W2_LEND_GB of the pool for its duration.
  cold  big chunks also run while requests decode. On a small card a prefill
        step is bound by streaming every layer's experts over PCIe, so a few
        big chunks stall the decoders for less total time than many small
        ones (idle caps them at LEND_T). After each big step the scheduler
        defers prefill work for VLLM_MOE_W2_LEND_COLD_RATIO (default 1.0) x
        that step's time, so the decoders run decode-only steps (pool
        returned) in between: with ratio r they keep about r / (1 + r) of the
        wall time at full decode speed while a long prompt prefills.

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
# Every prefill step above LEND_MIN tokens runs lent, not only the big ones:
# after a lent step the grown workspaces stay allocated, so an unlent prefill
# chunk of ~2k tokens no longer fits on a 24 GB card (rome 4090 BASE 7: idle
# mode's 2048 chunks next to a decode OOMed at any context, CR1/CR3; a ~1.2k
# last chunk at 24.6k context, CR2). Costs little cache: a prefill streams
# every layer's experts through the pool anyway. Pure decode steps (no
# prefilling request) never lend. LEND_CTX (default 0) can restrict it to
# prefills reaching a longer context. LEND_T stays the MoE slice and the
# "big step" mark (idle cap, cold pacing).
LEND_MIN = int(os.getenv("VLLM_MOE_W2_LEND_MIN", "256"))
LEND_CTX = int(os.getenv("VLLM_MOE_W2_LEND_CTX", "0"))
LEND_GB = float(os.getenv("VLLM_MOE_W2_LEND_GB", "0"))
_CHUNK_MB = int(os.getenv("VLLM_MOE_W2_LEND_CHUNK_MB", "256"))
COLD_RATIO = float(os.getenv("VLLM_MOE_W2_LEND_COLD_RATIO", "1.0"))
_DBG = os.getenv("VLLM_MOE_W2_LEND_DEBUG", "0") == "1"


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


def step(n_tokens: int, prefill_ctx: int = 0) -> None:
    """Before a forward of n_tokens: lend for a big chunk or a prefill chunk
    at long context (prefill_ctx: the longest context a prefilling request
    reaches in this step), return for a small step. Eager, outside capture;
    the tier's manager is drained."""
    t = _tier()
    if t is None or torch.cuda.is_current_stream_capturing():
        return
    want = n_tokens > LEND_T or (n_tokens > LEND_MIN and prefill_ctx > 0
                                 and prefill_ctx >= LEND_CTX)
    if want and not _state["lent"]:
        t0 = time.perf_counter()
        n = t.lend(int(LEND_GB * 2**30))
        _state.update(lent=True, n_lend=_state["n_lend"] + 1)
        _state["lend_s"] += time.perf_counter() - t0
        if _state["n_lend"] <= 3:
            logger.info("moe_w2 lend: %d-token step, pool lent %d slots "
                        "(%.2f GiB) in %.1f ms", n_tokens, n,
                        n * t.slot_bytes / 2**30,
                        1e3 * (time.perf_counter() - t0))
    elif not want and _state["lent"]:
        t0 = time.perf_counter()
        n = t.unlend()
        _state["lent"] = False
        _state["back_s"] += time.perf_counter() - t0
        if _state["n_lend"] <= 3:
            logger.info("moe_w2 lend: pool back (%d slots) in %.1f ms", n,
                        1e3 * (time.perf_counter() - t0))


def cap_tokens(budget: int, decoding: bool) -> int:
    """Scheduler token budget: idle mode runs big chunks only while nothing
    decodes; cold mode never caps (it paces with defer_prefill)."""
    if not enabled() or not decoding or MODE == "cold":
        return budget
    return min(budget, LEND_T)


# ---- cold-mode pacing (scheduler process) ----------------------------------
_pace = {"t": {}, "done": 0.0, "big_end": 0.0, "big_dur": 0.0, "n_defer": 0}


def note_scheduled(out, n_tokens: int) -> None:
    """Scheduler: step `out` (a SchedulerOutput) of n_tokens scheduled now."""
    if MODE == "cold" and enabled() and n_tokens > 0:
        t = _pace["t"]
        if len(t) > 64:              # outputs that never came back (aborts)
            t.clear()
        t[id(out)] = (time.monotonic(), n_tokens)


def note_done(out) -> None:
    """Scheduler: step `out` finished now (update_from_output)."""
    if MODE != "cold" or not enabled():
        return
    e = _pace["t"].pop(id(out), None)
    if e is None:
        return
    t_s, n = e
    now = time.monotonic()
    if n > LEND_T:
        # from its scheduling: with async scheduling the step queued before
        # it reports done only just before it (so "previous done" is no
        # start mark); this over-counts by at most one short decode step
        start = t_s
        _pace["big_end"], _pace["big_dur"] = now, now - start
        if _DBG:
            logger.info("moe_w2 lend cold: big step %d tok done, %.2f s, defers so far %d, in flight %d",
                        n, now - start, _pace["n_defer"], len(_pace["t"]))


def defer_prefill(decoding: bool) -> bool:
    """Cold mode: hold prefill work back for COLD_RATIO x the last big step
    after it ends, while requests decode (decode-only steps in between)."""
    if MODE != "cold" or not enabled() or not decoding:
        return False
    # also while a big step is still in flight: with async scheduling the
    # next step is scheduled before the current one ends, which would queue
    # big chunks back to back
    d = (any(n > LEND_T for _, n in _pace["t"].values())
         or time.monotonic() < _pace["big_end"] + COLD_RATIO * _pace["big_dur"])
    if d:
        _pace["n_defer"] += 1
    if _DBG and d != _pace.get("last_d"):
        logger.info("moe_w2 lend cold: defer %s (in flight %s, window %.2f s left)", d,
                    [n for _, n in _pace["t"].values()],
                    _pace["big_end"] + COLD_RATIO * _pace["big_dur"] - time.monotonic())
    _pace["last_d"] = d
    return d
