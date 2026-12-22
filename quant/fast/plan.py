"""Evaluate placement changes on private, prompt-separated route traces.

Scores are routed milliseconds per token, not measurements of decode speed.
Keep a disjoint evaluation set, since a trace-specific optimum cannot be deployed.
"""

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "basalt/data/profiles/deepseek41-40x384.prof"
LAYERS, EXPERTS = 40, 384
GIB = 1 << 30
SWAP_STRIDE = 16406528
PIN_LIMIT = 144 * GIB


def ranks():
    data = PROFILE.read_bytes()
    rank = np.full((LAYERS, EXPERTS), -1, dtype=int)
    next_rank = np.zeros(LAYERS, dtype=int)
    for l, e in struct.iter_unpack("<HH", data[20:20 + LAYERS * EXPERTS * 4]):
        if rank[l, e] != -1:
            raise ValueError("duplicate expert")
        rank[l, e] = next_rank[l]
        next_rank[l] += 1
    if np.min(rank) < 0:
        raise ValueError("incomplete order")
    return rank


def catalog(path):
    data = np.loadtxt(path, delimiter=",", dtype=np.int64)
    keys = np.arange(LAYERS * EXPERTS)
    if (data.shape != (len(keys), 5) or np.any(data[:, 0] != keys // EXPERTS)
            or np.any(data[:, 1] != keys % EXPERTS) or np.any(data[:, 2:] % 256)
            or np.min(data[:, 2:]) <= 0):
        raise ValueError("expected ordered, aligned compact/GPU/dense byte counts")
    return data[:, 2:].reshape(LAYERS, EXPERTS, 3)


def traces(log, trace):
    raw = trace.read_bytes()
    offset = 0
    prompts = {}
    for r in map(json.loads, log.read_text().splitlines()):
        if r["event"] != "response":
            continue
        stop = r["trace_bytes"]
        rows = []
        for phase, layer, n, *ids in csv.reader(raw[offset:stop].decode().splitlines()):
            if phase == "p":
                continue
            if (phase != "d" or int(layer) != len(rows) % LAYERS or n != "1" or len(ids) != 6
                    or len(set(ids)) != 6 or not all(0 <= int(e) < EXPERTS for e in ids)):
                raise ValueError("use a complete plain decode trace")
            rows.append(list(map(int, ids)))
        if len(rows) != r["timings"]["predicted_n"] * LAYERS:
            raise ValueError("expected one route per layer and step, with separate prefill")
        prompts[r["name"]] = np.array(rows).reshape(-1, LAYERS, 6).transpose(1, 0, 2)
        offset = stop
    if offset != len(raw):
        raise ValueError("incomplete trial")
    return prompts


def costs(bench, host_gbs):
    old = json.loads((ROOT / "quant/results/placement.json").read_text())
    rows = [line.split() for line in bench.read_text().splitlines()]
    if [int(r[1]) for r in rows] != list(range(1, 7)):
        raise ValueError("missing batch size")
    return (np.array(old["cpu_median_ms"]) * 138 / host_gbs,
            np.array(old["gpu_median_ms"]) + np.array([0.] + [float(r[2])/1000 for r in rows]))


def usage(plan, sizes):
    assigned = np.take_along_axis(sizes, plan[..., None], axis=2)[..., 0]
    return np.array([assigned[plan != 1].sum(), assigned[plan == 1].sum()])


def score(plan, routes, cpu, gpu, dense_cost):
    selected = plan[np.arange(LAYERS)[:, None, None], routes]
    hits = (selected == 1).sum(axis=2)
    extra = (selected == 2).sum(axis=2) * dense_cost * cpu[1]
    return float(np.maximum(cpu[6 - hits] + extra, gpu[hits]).sum(axis=0).mean())


def improve(rank, routes, homes, cpu, gpu, changes, penalty):
    # Recalculate the value of every possible move after each round.
    # A prior favors the shipped ranking for rarely observed experts.
    plan = rank < homes
    used = np.zeros_like(plan)
    prices = np.maximum(cpu[::-1], gpu)
    for _ in range(changes):
        old = plan[np.arange(LAYERS)[:, None, None], routes].sum(axis=2)
        loss = np.zeros(rank.shape)
        layer = np.arange(LAYERS)[:, None, None]
        shift = np.where(plan[layer, routes], -1, 1)
        np.add.at(loss, (layer, routes), prices[old[:, :, None] + shift] - prices[old[:, :, None]])
        loss += penalty * cpu[1] * (1 + np.abs(rank - homes)/homes)
        loss[used] = np.inf
        # Simultaneous one-for-one swaps per layer. Reject a proposal when
        # co-occurrence makes the actual combined move less attractive.
        drop = np.where(plan, loss, np.inf).argmin(axis=1)
        add = np.where(~plan, loss, np.inf).argmin(axis=1)
        idx = np.arange(LAYERS)
        new = old - (routes == drop[:, None, None]).any(axis=2) + (routes == add[:, None, None]).any(axis=2)
        delta = (prices[new] - prices[old]).sum(axis=1)
        reg = penalty * cpu[1] * (2 + (rank[idx, add] - rank[idx, drop])/homes)
        active = (delta + reg < 0) & ~used[idx, drop] & ~used[idx, add]
        if not active.any():
            break
        for keys in (drop, add):
            plan[idx[active], keys[active]] ^= True
            used[idx[active], keys[active]] = True
    return plan.astype(np.uint8)


def fit_host(plan, sizes, budget, rank, train):
    need = usage(plan, sizes)[0] - budget
    if need <= 0:
        return
    saving = sizes[..., 0] - sizes[..., 2]
    hits = np.zeros(rank.shape)
    np.add.at(hits, (np.arange(LAYERS)[:, None, None], train), 1)
    cost = (hits + 0.1 + (EXPERTS - rank)/EXPERTS) / np.maximum(saving, 1)
    for k in np.argsort(cost, axis=None):
        if not plan.flat[k] and saving.flat[k] > 0:
            plan.flat[k] = 2
            need -= saving.flat[k]
            if need <= 0:
                return
    raise ValueError("host budget impossible")


def _sizes4(sizes):
    if sizes.shape[-1] == 4:
        return sizes
    if sizes.shape[-1] != 3:
        raise ValueError("expected 3- or 4-tier byte catalog")
    # Paired GPU and cold-DMA payloads occupy identical bytes per expert.
    return np.concatenate((sizes, sizes[..., 1:2]), axis=2)


def layer_homes(homes, weights=None, lo=1, hi=EXPERTS - 1):
    """Allocate `LAYERS * homes` GPU slots across layers, preserving the exact total."""
    if not (1 <= lo <= hi < EXPERTS):
        raise ValueError("invalid layer home bounds")
    if isinstance(homes, (int, np.integer)):
        total = int(homes) * LAYERS
        if weights is None:
            if not lo <= int(homes) <= hi:
                raise ValueError("uniform homes outside bounds")
            return np.full(LAYERS, int(homes), dtype=int)
    else:
        arr = np.asarray(homes)
        if weights is not None or arr.dtype.kind not in "iu" or arr.shape != (LAYERS,) or np.any((arr < lo) | (arr > hi)):
            raise ValueError("expected 40 per-layer GPU counts within bounds")
        return arr.astype(int)
    w = np.asarray(weights, dtype=float)
    if w.shape != (LAYERS,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("expected 40 positive layer weights")
    if not LAYERS * lo <= total <= LAYERS * hi:
        raise ValueError("total GPU budget outside bounds")
    # Redistribute overflow proportionally among the layers still below the cap.
    # Assign the final indivisible slots by largest remainder.
    alloc = np.zeros(LAYERS, dtype=int)
    free = np.ones(LAYERS, dtype=bool)
    while free.any():
        idx = np.flatnonzero(free)
        relative = w[idx] / w[idx].max()
        scaled = relative * ((total - alloc.sum()) / relative.sum())
        bounded = np.clip(scaled, lo, hi)
        # Fix only the bounds that cannot change as the scale is adjusted.
        if bounded.sum() > total - alloc.sum() and np.any(scaled < lo):
            fixed = idx[scaled < lo]
            alloc[fixed] = lo
        elif np.any(scaled > hi):
            fixed = idx[scaled > hi]
            alloc[fixed] = hi
        else:
            alloc[idx] = np.floor(bounded).astype(int)
            left = total - int(alloc.sum())
            order = np.argsort(alloc[idx] - bounded, kind="stable")
            alloc[idx[order[:left]]] += 1
            break
        free[fixed] = False
    return alloc


def build_plan(rank, homes, cold=0):
    """Build a (40, 384) tier matrix: 0=compact CPU, 1=GPU, 2=dense CPU, 3=cold DMA."""
    h = layer_homes(homes)
    c = np.full(LAYERS, int(cold), dtype=int) if isinstance(cold, (int, np.integer)) else np.asarray(cold)
    if c.shape != (LAYERS,) or c.dtype.kind not in "iu" or np.any(c < 0) or np.any(c >= EXPERTS - h):
        raise ValueError("invalid per-layer homes/cold counts (need at least one warm CPU expert)")
    plan = (rank < h[:, None]).astype(np.uint8)
    cold_mask = rank >= (EXPERTS - c)[:, None]
    plan[cold_mask] = 3
    return plan


def memory_budget(plan, sizes, swap_stride=0, *, compact_dma=True, slots=6):
    """Pinned, overlapping FMX1. Separate archive allocations from the compressed upload banks."""
    if not 0 <= swap_stride <= 2 * 18800640 or swap_stride % 256 or not 1 <= slots <= 36:
        raise ValueError("invalid swap stride or cold staging capacity")
    s4 = _sizes4(sizes).astype(np.int64, copy=False)
    assigned = np.take_along_axis(s4, plan[..., None], axis=2)[..., 0]
    gpu_mask = plan == 1
    cold_mask = plan == 3
    host_bytes = int(assigned[~gpu_mask].sum())
    gpu_bytes = int(assigned[gpu_mask].sum())
    pinned_cold_bytes = int(assigned[cold_mask].sum())
    swap_host_pad = 0
    swap_gpu_pad = 0
    if swap_stride > 0 and cold_mask.any():
        cold_b = assigned[cold_mask]
        gpu_b = assigned[gpu_mask]
        swap_host_pad = int(np.maximum(0, swap_stride - cold_b).sum())
        swap_gpu_pad = int(np.maximum(0, swap_stride - gpu_b).sum())
    # Match Layout.cold_start, State::pin_compact and Cold::open. Padding
    # aligns the start of the cold partition, even with swaps disabled.
    warm = host_bytes - pinned_cold_bytes
    align = (-warm) % 4096 if pinned_cold_bytes else 0
    pinned = pinned_cold_bytes + swap_host_pad
    compact = compact_dma and pinned > 0 and warm > 0
    prefix = min(warm + align, max(0, PIN_LIMIT - pinned)) // 4096 * 4096 if compact else 0
    stride = max(swap_stride, int(assigned[cold_mask].max())) if pinned else 0
    if compact:
        stride = max(stride, 18_800_640)
    return {
        "host_bytes": host_bytes,
        "gpu_bytes": gpu_bytes,
        "pinned_cold_bytes": pinned_cold_bytes,
        "swap_host_pad_bytes": swap_host_pad,
        "swap_gpu_pad_bytes": swap_gpu_pad,
        "alignment_bytes": align,
        "total_host_bytes": host_bytes + swap_host_pad + align,
        "total_gpu_bytes": gpu_bytes + swap_gpu_pad,
        "staging_gpu_bytes": slots * stride * (2 if compact else 1),
        "compact_pinned_bytes": prefix,
        "total_pinned_bytes": pinned + prefix,
    }


def default_rank_weights(a=0.001, b=1.7e-5):
    """Smooth prior assigning 60.6% / 29.4% / 10.0% of demand to ranks split 131/121/132."""
    r = np.arange(EXPERTS, dtype=float)
    w = np.exp(-a * r - b * r * r)
    return w / w.sum()


def sweep_cold(
    rank,
    sizes,
    homes=131,
    *,
    host_gib=168.2,
    gpu_gib=82.0,
    pin_gib=144.0,
    swap_stride=SWAP_STRIDE,
    min_cold=0,
    max_cold=132,
    base_cold=132,
    cold_ms=43.272,
    exposed_cold_ms=11.865,
    gpu_hot_ms=26.678,
    cold_gpu_ms=7.390,
    spill_ms=2.006,
    cpu_ms=33.401,
    cpu_us_per_expert=122.0,
    cold_experts=137.84,
    dense_and_residual_ms=17.144,
    rank_weights=None,
    step=1,
):
    """Sweep feasible cold-tier sizes per layer and model verify6 bus balance.

    phase2_layers.csv pipeprof verify6 sums: 34.068 ms fused products,
    2.006 ms spill wait/products, 11.865 ms exposed DMA. Keep residual
    (including CPU tail and head) and hidden overlap fixed. Approximate
    cold work by 2.240 GB / 16.25 MB out of 635.6 paired restores in
    aheadprof. Its 33.401 ms CPU join is a proxy for the CPU branch,
    not a full CPU timer. Marginal cost uses zen5.md (23 workers, 3 experts).
    Rank mass approximates demand changes, without replaying adaptive swaps.
    """
    h = layer_homes(homes)
    upper = min(int(max_cold), int(EXPERTS - 1 - h.max()))
    lower = max(0, int(min_cold))
    if not (0 < base_cold < EXPERTS and 0 <= min_cold <= max_cold < EXPERTS
            and all(np.isfinite(x) and x > 0 for x in (host_gib, gpu_gib, pin_gib))):
        raise ValueError("invalid reference count, cold range or budget")
    if not isinstance(step, (int, np.integer)) or step <= 0 or lower > upper:
        raise ValueError("empty cold sweep range")
    w = default_rank_weights() if rank_weights is None else np.asarray(rank_weights, dtype=float)
    if w.shape != (EXPERTS,) or np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError("expected 384 non-negative rank weights")
    w = w / w.sum()
    base_mass = float(w[EXPERTS - base_cold:].sum())
    if base_mass <= 0:
        raise ValueError("zero reference cold mass")
    # Price the changed GPU head against the same 131-home reference.
    cumulative = np.cumsum(w)
    hot_mass = float(cumulative[h - 1].mean())
    ref_hot = float(cumulative[130])
    hot_ratio = hot_mass / ref_hot if ref_hot else 1.0
    hidden_overlap_ms = max(0.0, float(cold_ms) - float(exposed_cold_ms))
    s4 = _sizes4(sizes)
    rows = []
    for cold in range(upper, lower - 1, -int(step)):
        plan = build_plan(rank, h, cold)
        # The engine has a fixed 144 GiB registration cap. A lower pin
        # budget needs FASTMX_COMPACT=0 unless both partitions fit.
        mem = memory_budget(plan, s4, swap_stride=swap_stride)
        compact = bool(cold)
        if mem["total_pinned_bytes"] > pin_gib * GIB:
            compact = False
            mem = memory_budget(plan, s4, swap_stride=swap_stride, compact_dma=False)
        device = mem["total_gpu_bytes"] + mem["staging_gpu_bytes"]
        if (mem["total_host_bytes"] > host_gib * GIB
                or device > gpu_gib * GIB
                or mem["total_pinned_bytes"] > pin_gib * GIB):
            continue
        frac = float(w[EXPERTS - cold:].sum()) / base_mass if cold > 0 else 0.0
        cold_dma_ms = float(cold_ms) * frac
        exposed_wait_ms = max(0.0, cold_dma_ms - hidden_overlap_ms)
        gpu_routed_ms = float(gpu_hot_ms) * hot_ratio + float(cold_gpu_ms) * frac + exposed_wait_ms
        if compact:
            gpu_routed_ms += spill_ms
        # Without the compact prefix, the CPU retains the ~8.7 spilled
        # experts (155.84 MB / 17.84 MB) from the reference pass.
        moved_experts = cold_experts * (1 - frac + (ref_hot - hot_mass) / base_mass)
        if not compact:
            moved_experts += 8.74
        cpu_routed_ms = max(0.0, float(cpu_ms) + moved_experts * float(cpu_us_per_expert) / 1000.0)
        verify6_ms = float(dense_and_residual_ms) + max(gpu_routed_ms, cpu_routed_ms)
        rows.append({
            "gpu_mean": round(float(h.mean()), 3),
            "cpu_mean": round(float((EXPERTS - h - cold).mean()), 3),
            "cold": cold,
            "cold_fraction": round(frac, 5),
            "cold_dma_ms": round(cold_dma_ms, 3),
            "exposed_cold_wait_ms": round(exposed_wait_ms, 3),
            "gpu_routed_ms": round(gpu_routed_ms, 3),
            "cpu_routed_ms": round(cpu_routed_ms, 3),
            "verify6_ms": round(verify6_ms, 3),
            "host_gib": round(mem["total_host_bytes"] / GIB, 6),
            "gpu_gib": round(device / GIB, 6),
            "FASTMX_COMPACT": int(compact),
            "cold_pinned_gib": round((mem["total_pinned_bytes"] - mem["compact_pinned_bytes"]) / GIB, 6),
            "pinned_gib": round(mem["total_pinned_bytes"] / GIB, 6),
        })
    if not rows:
        raise ValueError("no cold-tier size fits the memory and pin budgets")
    return rows


def recommend_cold(rank, sizes, homes=131, **kwargs):
    """Pick the bus-balanced cold count minimizing modeled verify6 window latency."""
    rows = sweep_cold(rank, sizes, homes, **kwargs)
    # Break ties toward larger cold counts to retain more host RAM headroom and swap coverage.
    best = min(rows, key=lambda r: (r["verify6_ms"], -r["cold"]))
    return best["cold"], best


def _parse_weights(spec):
    text = spec if "," in spec else Path(spec).read_text()
    vals = [float(x) for x in text.replace("\n", ",").split(",") if x.strip()]
    return np.array(vals, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalog", "output"):
        parser.add_argument(key, type=Path)
    for key in ("log", "trace", "bench"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--train", nargs="+", default=[])
    parser.add_argument("--homes", type=int, default=131)
    parser.add_argument("--layer-weights", type=str, default=None,
                        help="optional 40 positive per-layer GPU weights (file or comma-separated)")
    parser.add_argument("--cold", type=int, default=None,
                        help="move this many lowest-ranked host experts per layer to paired DMA storage")
    parser.add_argument("--bus-balance", action="store_true",
                        help="choose cold-tier count per layer to balance Zen 5 CPU and PCIe cold DMA")
    parser.add_argument("--min-cold", type=int, default=0,
                        help="minimum cold experts per layer when using --bus-balance")
    parser.add_argument("--swap-stride", type=int, default=SWAP_STRIDE,
                        help="adaptive swap slot stride in bytes for RAM/VRAM padding accounting")
    parser.add_argument("--pin-gib", type=float, default=144.0,
                        help="combined cudaHostRegister pinned-memory budget in GiB")
    parser.add_argument("--changes", type=int, default=8)
    parser.add_argument("--penalty", type=float, default=0.25)
    parser.add_argument("--host-gbs", type=float, default=149.)
    parser.add_argument("--host-gib", type=float, default=168.2)
    parser.add_argument("--gpu-gib", type=float, default=82.)
    parser.add_argument("--dense-cost", type=float, default=0.6)
    args = parser.parse_args()
    if not (1 <= args.homes < EXPERTS and 0 <= args.changes <= min(args.homes, EXPERTS - args.homes)
            and args.host_gbs > 0 and args.penalty >= 0 and args.dense_cost >= 0 and args.pin_gib > 0):
        parser.error("invalid placement parameters")
    if args.train and args.cold:
        parser.error("--cold requires the fixed profile (without --train)")
    if args.bus_balance and (args.train or args.cold is not None):
        parser.error("--bus-balance cannot be combined with --train or an explicit --cold")
    sizes, rank = catalog(args.catalog), ranks()
    data = {}
    weights = _parse_weights(args.layer_weights) if args.layer_weights else None
    if not 0 <= (args.cold or 0) < EXPERTS - args.homes:
        parser.error("cold-tier sizing needs at least one warm expert")
    reserve = args.min_cold if args.bus_balance else (args.cold or 0)
    homes_per_layer = layer_homes(args.homes, weights, hi=EXPERTS - 1 - reserve)
    balance_summary = None
    if args.train:
        if weights is not None:
            parser.error("--layer-weights requires the fixed profile (without --train)")
        if not (args.log and args.trace and args.bench):
            parser.error("training needs --log --trace --bench")
        data = traces(args.log, args.trace)
        if not set(args.train) < set(data) or len(set(args.train)) != len(args.train):
            parser.error("specify distinct training prompts and leave at least one held out")
        train = np.concatenate([data[x] for x in args.train], axis=1)
        cpu, gpu = costs(args.bench, args.host_gbs)
        candidate = improve(rank, train, args.homes, cpu, gpu, args.changes, args.penalty)
    else:
        if args.log or args.trace or args.bench:
            parser.error("use --train to select training cases")
        train = np.empty((LAYERS, 0, 6), dtype=int)
        cold_count = args.cold
        if args.bus_balance:
            cold_count, balance_summary = recommend_cold(
                rank, sizes, homes_per_layer,
                host_gib=args.host_gib, gpu_gib=args.gpu_gib,
                pin_gib=args.pin_gib, swap_stride=args.swap_stride,
                min_cold=args.min_cold,
            )
        candidate = build_plan(rank, homes_per_layer, cold_count or 0)
        if cold_count:
            sizes = _sizes4(sizes)
    fit_host(candidate, sizes, args.host_gib * GIB, rank, train)
    if usage(candidate, sizes)[1] > args.gpu_gib * GIB:
        parser.error("GPU budget exceeded, reduce --homes")
    original = (rank < 131).astype(np.uint8)
    for key, plan in [("reference", original), ("candidate", candidate)]:
        rec = {"plan": key, "host_gpu_gib": (usage(plan, sizes)/GIB).round(6).tolist(),
               "cold": int((plan == 3).sum()), "dense": int((plan == 2).sum()),
               "new_gpu": int(((plan == 1) & (original != 1)).sum()),
               "train": args.train, "routed_ms": {
                   name: round(score(plan, r, cpu, gpu, args.dense_cost), 5)
                   for name, r in data.items()}}
        if key == "candidate" and balance_summary is not None:
            rec["bus_balance"] = balance_summary
        print(json.dumps(rec))
    with args.output.open("xb") as f:
        f.write(candidate.tobytes())


if __name__ == "__main__":
    main()
