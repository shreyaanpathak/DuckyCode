#!/usr/bin/env python3
"""Replay a llama.cpp MoE expert trace (LLAMA_MOE_CACHE_TRACE) against laptop memory budgets.

Per decode token, any routed expert not resident in the RAM+VRAM expert cache must be read from NVMe.
Outputs NVMe bytes/token and estimated decode tok/s.
"""
import argparse
import struct
from collections import Counter, OrderedDict

GiB = 1024**3


def read_trace(path):
    with open(path, "rb") as f:
        data = f.read()
    off = 0

    def take(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, data, off)
        off += struct.calcsize("<" + fmt)
        return v

    assert data[:4] == b"MCT1", "not an MCT1 trace"
    off = 4
    n_layer, n_used, n_group = take("III")
    layer_bytes = {}
    for _ in range(n_group):
        _dev, _n_expert, n_layers = take("III")
        layers = take(f"{n_layers}I")
        _split, _split_sum = take("dd")
        _g_host, _d_host, _align = take("QQQ")
        (n_tensors,) = take("I")
        per_expert = sum(take(f"{n_tensors}Q"))
        for il in layers:
            layer_bytes[il] = per_expert

    records = []  # (layer, n_tokens, ids)
    while off < len(data):
        il, nu, n_ids = take("iii")
        ids = take(f"{n_ids}i")
        records.append((il, n_ids // max(nu, 1), ids))
    return n_used, layer_bytes, records


def n_expert_per_layer(path):
    with open(path, "rb") as f:
        head = f.read(32)
    return struct.unpack_from("<I", head, 4 + 12 + 4)[0]  # first group's n_expert


def split_phases(records):
    """Prefill records hold many tokens per lookup; decode records hold one."""
    prefill = [r for r in records if r[1] > 1]
    decode = [r for r in records if r[1] == 1]
    return prefill, decode


def simulate_lru(prefill, decode, layer_bytes, cap):
    cache, used, miss_bytes = OrderedDict(), 0, 0

    def touch(key, count):
        nonlocal used, miss_bytes
        if key in cache:
            cache.move_to_end(key)
            return
        sz = layer_bytes[key[0]]
        if count:
            miss_bytes += sz
        if sz > cap:
            return
        while used + sz > cap:
            k, s = cache.popitem(last=False)
            used -= s
        cache[key] = sz
        used += sz

    for il, _, ids in prefill:
        for e in set(ids):
            touch((il, e), False)
    for il, _, ids in decode:
        for e in ids:
            touch((il, e), True)
    return miss_bytes


def simulate_static(decode, layer_bytes, cap, freq):
    """Pin the most frequently used experts (hot set from a calibration run); everything else streams."""
    pinned, used = set(), 0
    for (il, e), _ in freq.most_common():
        sz = layer_bytes[il]
        if used + sz <= cap:
            pinned.add((il, e))
            used += sz
    return sum(layer_bytes[il] for il, _, ids in decode for e in ids if (il, e) not in pinned)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="+", help="one or more traces; several are replayed back to back as one session")
    ap.add_argument("--train", nargs="*", default=None,
                    help="traces used to choose the static hot set (default: the evaluated traces, i.e. in-sample)")
    ap.add_argument("--model-gib", type=float, default=132.39, help="total GGUF size")
    ap.add_argument("--os-gib", type=float, default=8.0, help="RAM reserved for OS/apps/editor")
    ap.add_argument("--kv-gib", type=float, default=1.5, help="VRAM for KV cache + compute buffers")
    ap.add_argument("--compute-s", type=float, default=0.30, help="per-token compute time with experts resident (measured 3.33 tok/s)")
    ap.add_argument("--nvme", default="3.5,7,14", help="NVMe read GB/s values")
    args = ap.parse_args()

    prefill, decode = [], []
    for path in args.trace:
        n_used, layer_bytes, records = read_trace(path)
        p, d = split_phases(records)
        prefill += p
        decode += d
    n_layers = len(layer_bytes)
    n_tok = len(decode) // n_layers
    n_expert = n_expert_per_layer(args.trace[0])
    expert_total = sum(layer_bytes[il] for il in layer_bytes) * n_expert
    dense_gib = args.model_gib - expert_total / GiB
    per_tok_all = sum(layer_bytes[il] for il, _, ids in decode for _ in ids) / max(n_tok, 1)
    if args.train is None:
        freq = Counter((il, e) for il, _, ids in decode for e in ids)
        hot_src = "in-sample"
    else:
        freq = Counter()
        for path in args.train:
            _, _, recs = read_trace(path)
            freq.update((il, e) for il, nt, ids in recs if nt == 1 for e in ids)
        hot_src = "trained on " + ",".join(p.split("/")[-1] for p in args.train)

    print(f"session: {', '.join(p.split('/')[-1] for p in args.trace)}")
    print(f"static-hot set: {hot_src}")
    print(f"trace: {n_tok} decode tokens, {n_layers} MoE layers, top-{n_used} of {n_expert}")
    print(f"expert weights total {expert_total/GiB:.1f} GiB, non-expert {dense_gib:.1f} GiB (kept on GPU)")
    used = len({(il, e) for il, _, ids in decode for e in ids})
    print(f"expert bytes touched per token: {per_tok_all/GiB:.2f} GiB  (unique experts used: {used}/{n_layers*n_expert})\n")

    nvmes = [float(x) for x in args.nvme.split(",")]
    hdr = "| RAM | VRAM | expert cache | policy | hit % | NVMe GiB/tok | " + " | ".join(f"tok/s @{b:g}GB/s" for b in nvmes) + " |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for ram, vram in [(32, 8), (32, 16), (64, 8), (64, 16), (96, 16), (128, 24)]:
        vram_free = max(0.0, vram - dense_gib - args.kv_gib)
        cap = (ram - args.os_gib + vram_free) * GiB
        for name, mb in (("LRU", simulate_lru(prefill, decode, layer_bytes, cap)),
                         ("static-hot", simulate_static(decode, layer_bytes, cap, freq))):
            per_tok = mb / n_tok
            hit = 100 * (1 - per_tok / per_tok_all)
            tps = [1 / (args.compute_s + per_tok / (b * 1e9)) for b in nvmes]
            print(f"| {ram} | {vram} | {cap/GiB:.0f} GiB | {name} | {hit:.1f} | {per_tok/GiB:.2f} | "
                  + " | ".join(f"{t:.2f}" for t in tps) + " |")


if __name__ == "__main__":
    main()
