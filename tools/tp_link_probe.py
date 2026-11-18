#!/usr/bin/env python3
"""TP startup link probe: choose NCCL P2P on/off for this board.

Prefill all-reduces share PCIe with expert-cache uploads (host -> GPU). On some
boards NCCL's P2P path is faster alone but slows down when uploads run at the
same time; the SHM path (through host memory) can win then (2x PRO 6000 on an EPYC board: P2P
-15% prefill). So the probe times a fixed amount of work under both settings:
N prefill-sized all-reduces on the compute stream while every rank streams
pinned host buffers to its GPU on a side stream. The faster setting wins.

Prints one line "p2p" or "shm" on stdout (details on stderr) and caches the
answer per GPU set + driver in ~/.cache/tandem/link_probe.json.

  tp_link_probe.py [--gpus 0,1] [--mb 64] [--iters 20] [--h2d-mb 256] [--force]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

CACHE = os.path.expanduser("~/.cache/tandem/link_probe.json")


def _worker(rank, world, port, mode, mb, iters, h2d_mb, q):
    if mode == "shm":
        os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=world)
    x = torch.ones(mb << 19, dtype=torch.bfloat16, device="cuda")   # mb MiB
    host = torch.empty(h2d_mb << 20, dtype=torch.uint8).pin_memory()
    dev = torch.empty_like(host, device="cuda")
    side = torch.cuda.Stream()

    def run(n, uploads):
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if uploads:
            with torch.cuda.stream(side):
                for _ in range(n):
                    dev.copy_(host, non_blocking=True)
        for _ in range(n):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        return time.perf_counter() - t0

    run(3, True)                                   # warm up comm + copies
    alone = min(run(iters, False) for _ in range(2))
    both = min(run(iters, True) for _ in range(2))
    if rank == 0:
        q.put((alone, both))
    dist.destroy_process_group()


def measure(mode, gpus, mb, iters, h2d_mb):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29000 + (os.getpid() % 2000)
    ps = [ctx.Process(target=_worker, args=(r, len(gpus), port, mode, mb, iters,
                                            h2d_mb, q)) for r in range(len(gpus))]
    for p in ps:
        p.start()
    for p in ps:
        p.join(300)
    if any(p.exitcode != 0 for p in ps):
        for p in ps:
            if p.is_alive():
                p.kill()
        return None
    return q.get(timeout=5)


def board_key(gpus):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout
    rows = [r for r in out.strip().splitlines() if r.split(",")[0].strip() in gpus]
    return hashlib.sha1("|".join(rows).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1"))
    ap.add_argument("--mb", type=int, default=64)        # 8192 tok x 4096 x bf16
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--h2d-mb", type=int, default=256)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    if len(gpus) < 2:
        print("p2p")
        return
    key = board_key(gpus)
    cache = {}
    try:
        cache = json.load(open(CACHE))
    except Exception:
        pass
    if key in cache and not a.force:
        print(f"link probe: cached {cache[key]}", file=sys.stderr)
        print(cache[key]["pick"])
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    res = {}
    for mode in ("p2p", "shm"):
        r = measure(mode, gpus, a.mb, a.iters, a.h2d_mb)
        res[mode] = r
        if r:
            alone, both = r
            ar_gb = a.iters * a.mb / 1024 / alone
            print(f"link probe {mode}: all-reduce alone {1e3 * alone / a.iters:.2f} ms "
                  f"({ar_gb:.1f} GiB/s algo), with uploads {1e3 * both / a.iters:.2f} ms",
                  file=sys.stderr)
        else:
            print(f"link probe {mode}: failed", file=sys.stderr)
    ok = {m: r[1] for m, r in res.items() if r}
    pick = min(ok, key=ok.get) if ok else "shm"
    # P2P is the default unless SHM is clearly (>5%) faster under uploads
    if pick == "shm" and "p2p" in ok and ok["p2p"] < 1.05 * ok["shm"]:
        pick = "p2p"
    cache[key] = {"pick": pick, "gpus": gpus,
                  "p2p": res.get("p2p"), "shm": res.get("shm"),
                  "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(cache, open(CACHE, "w"), indent=1)
    print(pick)


if __name__ == "__main__":
    main()
