"""Exact multi-scale 3D uniform-grid 3-nearest-neighbour mean squared distance in PyTorch."""

import torch

_CELL_LIM = (1 << 20) - 2
_BIAS = 1 << 20
_Q_BATCH = 327_680
_BRUTE_BYTES = 64 * 1024 * 1024
_OFFSETS_CPU = torch.tensor(
    [(dx << 42) + (dy << 21) + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=torch.int64,
)


def _pack_keys(c):
    return ((c[:, 0] + _BIAS) << 42) | ((c[:, 1] + _BIAS) << 21) | (c[:, 2] + _BIAS)


def _spread20(v):
    v = ((v & 0xF0000) << 32) | (v & 0xFFFF)
    v = (v & 0x000F000000000000) | ((v & 0xFF00) << 16) | (v & 0xFF)
    v = (v | (v << 8)) & 0x000F00F00F00F00F
    v = (v | (v << 4)) & 0x00C30C30C30C30C3
    return (v | (v << 2)) & 0x0249249249249249


def _dedup_points(points):
    n, dev = int(points.shape[0]), points.device
    p0 = (points + 0.0).contiguous()  # canonicalize -0.0 to +0.0 before bit hashing
    u = p0.view(torch.int64) if p0.element_size() == 8 else p0.float().view(torch.int32).to(torch.int64)
    u = (u & 0xFFFFFFFF) ^ ((u >> 32) & 0xFFFFFFFF) if p0.element_size() == 8 else (u & 0xFFFFFFFF)
    ord_idx = torch.argsort((u[:, 0] * 73856093) ^ (u[:, 1] * 19349663) ^ (u[:, 2] * 83492791))
    p_ord = points[ord_idx]
    is_new = torch.ones(n, dtype=torch.bool, device=dev)
    is_new[1:] = (p_ord[1:] != p_ord[:-1]).any(dim=1)
    run_id = torch.cumsum(is_new, dim=0) - 1
    starts = torch.nonzero(is_new, as_tuple=False).squeeze(1)
    lens = torch.diff(starts, append=starts.new_tensor([n]))
    return ord_idx[lens[run_id] < 4], ord_idx[(torch.arange(n, device=dev) - starts[run_id]) < 3]


def _estimate_grid(pts_f64):
    m = int(pts_f64.shape[0])
    samp = pts_f64[:: max(1, (m + 16383) // 16384)]
    origin = torch.quantile(samp, 0.5, dim=0)
    full_span = pts_f64.max(dim=0).values - pts_f64.min(dim=0).values
    max_span = float(full_span.max().item())
    if max_span <= 0.0:
        return 0.0, origin, 0.0
    lo, hi = torch.quantile(samp, 0.05, dim=0), torch.quantile(samp, 0.95, dim=0)
    span, q_max = hi - lo, float((hi - lo).max().item())
    if q_max <= 0.0:
        lo, span, q_max = pts_f64.min(dim=0).values, full_span, max_span
    q = ((pts_f64 - lo) / torch.where(span > 0.0, span, span.new_full((), q_max)) * 1048575.0).clamp(0.0, 1048575.0).to(torch.int64)
    s_pts = pts_f64[torch.argsort((_spread20(q[:, 0]) << 2) | (_spread20(q[:, 1]) << 1) | _spread20(q[:, 2]))]
    d3 = torch.linalg.vector_norm(s_pts[3:] - s_pts[:-3], dim=1)
    pos = d3[d3 > 0.0]
    if int(pos.numel()) == 0:
        return max_span / (m ** (1.0 / 3.0)), origin, max_span
    med = float(torch.quantile(pos[:: max(1, (int(pos.numel()) + 16383) // 16384)], 0.5).item())
    return 1.2 * med, origin, max_span


def _block_top3(q_b, pair_q, sq, dtype, dev):
    pair_ids = torch.arange(int(pair_q.shape[0]), dtype=torch.int64, device=dev)
    neg1 = torch.tensor(-1, dtype=torch.int64, device=dev)
    cols = []
    for step in range(3):
        mn = torch.full((q_b,), float("inf"), dtype=dtype, device=dev)
        mn.scatter_reduce_(0, pair_q, sq, reduce="amin", include_self=True)
        cols.append(mn)
        if step < 2:
            # Mask only one winning pair index per query so equal-distance ties survive to the next round.
            win = torch.full((q_b,), -1, dtype=torch.int64, device=dev)
            win.scatter_reduce_(
                0, pair_q, torch.where((sq == mn[pair_q]) & torch.isfinite(sq), pair_ids, neg1),
                reduce="amax", include_self=True,
            )
            sq.masked_fill_(pair_ids == win[pair_q], float("inf"))
    return torch.stack(cols, dim=1)


def _brute_knn3(points, open_idx, ref_pts, ref_orig, result):
    q_n, r_n = int(open_idx.shape[0]), int(ref_pts.shape[0])
    if q_n == 0:
        return
    dtype, dev = points.dtype, points.device
    q_step = min(q_n, 512)
    r_step = max(1, min(r_n, max(1, _BRUTE_BYTES // points.element_size()) // q_step))
    for q_lo in range(0, q_n, q_step):
        q_orig = open_idx[q_lo : min(q_lo + q_step, q_n)]
        q_pts = points[q_orig]
        best = torch.full((int(q_orig.shape[0]), 3), float("inf"), dtype=dtype, device=dev)
        for r_lo in range(0, r_n, r_step):
            r_hi = min(r_lo + r_step, r_n)
            d = torch.cdist(q_pts, ref_pts[r_lo:r_hi], p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
            d.masked_fill_(q_orig[:, None] == ref_orig[r_lo:r_hi][None, :], float("inf"))
            cand = d.topk(3, dim=1, largest=False, sorted=True).values if d.shape[1] > 3 else d
            best = torch.cat((best, cand), dim=1).topk(3, dim=1, largest=False, sorted=True).values
        result[q_orig] = (best * best).mean(dim=1)


@torch.no_grad()
def dist_knn3(points):
    """Return exact mean squared Euclidean distance to the 3 nearest distinct other points.

    Exactness: (1) runs of >= 4 identical points have exact answer 0 and at most 3 copies can enter
    any other query's 3-NN; (2) on each float64 uniform grid level, bounded cell indices pack
    bijectively into 63 bits, so a query's 27-cell cube holds every reference point within its
    border distance b(q); (3) a query is certified only when its 3rd squared distance <=
    (0.9999 * b(q))^2, safely below float rounding of any outside point; (4) every uncertified query
    finishes via direct-difference brute force against all reference points.
    """
    if not torch.is_tensor(points) or not points.is_floating_point():
        raise TypeError("dist_knn3 expects a floating-point PyTorch tensor")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"dist_knn3 expects shape (N, 3), got {tuple(points.shape)}")

    n, dtype, dev = int(points.shape[0]), points.dtype, points.device
    if n == 0:
        return torch.empty((0,), dtype=dtype, device=dev)
    if n == 1:
        return torch.zeros((1,), dtype=dtype, device=dev)
    if n <= 3:
        diff = points[:, None, :] - points[None, :, :]
        sq = (diff * diff).sum(dim=-1)
        sq.fill_diagonal_(float("inf"))
        return sq.topk(n - 1, dim=1, largest=False).values.mean(dim=1).to(dtype)

    result = torch.zeros((n,), dtype=dtype, device=dev)
    open_idx, ref_orig = _dedup_points(points)
    if int(open_idx.shape[0]) == 0:
        return result

    pts_f64 = points.to(torch.float64)
    if int(open_idx.shape[0]) == n:
        ref_orig = open_idx = torch.arange(n, dtype=torch.int64, device=dev)
        ref_pts, ref_f64 = points, pts_f64
    else:
        ref_pts, ref_f64 = points[ref_orig], pts_f64[ref_orig]

    m = int(ref_pts.shape[0])
    brute_limit = min(2048, max(64, m // 64))
    if int(open_idx.shape[0]) <= brute_limit:
        _brute_knn3(points, open_idx, ref_pts, ref_orig, result)
        return result

    h, origin, max_span = _estimate_grid(ref_f64)
    if h <= 0.0:
        return result

    pair_block = max(1, (24 * 1024 * 1024) // points.element_size())
    offsets = _OFFSETS_CPU.to(device=dev)

    for _ in range(10):
        q_n = int(open_idx.shape[0])
        if q_n <= brute_limit or h >= max_span:
            break
        c_ref = torch.floor((ref_f64 - origin) / h)
        in_idx = torch.nonzero((c_ref.abs() <= _CELL_LIM).all(dim=1), as_tuple=False).squeeze(1)
        if int(in_idx.numel()) == 0:
            h *= 3.0
            continue
        ref_keys = _pack_keys(c_ref[in_idx].to(torch.int64))
        sort_ord = torch.argsort(ref_keys)
        sorted_ref = in_idx[sort_ord]
        sorted_pts, sorted_orig = ref_pts[sorted_ref], ref_orig[sorted_ref]
        uniq_keys, cell_counts = torch.unique_consecutive(ref_keys[sort_ord], return_counts=True)
        num_cells = int(uniq_keys.numel())
        if num_cells <= 27:
            break
        cell_starts = torch.cumsum(cell_counts, dim=0) - cell_counts

        q_f64 = pts_f64[open_idx]
        c_q = torch.floor((q_f64 - origin) / h)
        in_local = torch.nonzero((c_q.abs() <= (_CELL_LIM - 1)).all(dim=1), as_tuple=False).squeeze(1)
        q_in_total = int(in_local.numel())
        if q_in_total == 0:
            h *= 3.0
            continue

        still_open = torch.ones(q_n, dtype=torch.bool, device=dev)
        abort = False
        for qb_lo in range(0, q_in_total, _Q_BATCH):
            batch_local = in_local[qb_lo : min(qb_lo + _Q_BATCH, q_in_total)]
            q_b = int(batch_local.shape[0])
            q_orig, c_qb = open_idx[batch_local], c_q[batch_local]
            q_pts = points[q_orig]
            frac = (q_f64[batch_local] - origin) / h - c_qb
            safe_border_sq = (torch.minimum(1.0 + frac, 2.0 - frac).amin(dim=1).clamp_min(0.0) * (h * (1.0 - 1e-4))) ** 2

            nbr_keys = (_pack_keys(c_qb.to(torch.int64))[:, None] + offsets[None, :]).reshape(-1)
            pos = torch.searchsorted(uniq_keys, nbr_keys)
            in_b = pos < num_cells
            pos.clamp_max_(num_cells - 1)
            hit = torch.nonzero(in_b & (uniq_keys[pos] == nbr_keys), as_tuple=False).squeeze(1)
            if int(hit.numel()) == 0:
                continue
            edge_q, edge_cell = torch.div(hit, 27, rounding_mode="floor"), pos[hit]
            del nbr_keys, pos, in_b, hit

            edge_start, edge_cnt = cell_starts[edge_cell], cell_counts[edge_cell]
            cum_pairs = torch.cumsum(edge_cnt, dim=0)
            total_pairs = int(cum_pairs[-1].item())
            if total_pairs * 4 >= q_b * m:
                abort = True
                break

            n_blocks = (total_pairs + pair_block - 1) // pair_block
            targets = torch.arange(1, n_blocks, dtype=torch.int64, device=dev) * pair_block
            bounds = [0, *torch.searchsorted(cum_pairs, targets, right=True).tolist(), int(edge_cnt.numel())]
            ranges = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]
            end_cum = cum_pairs[torch.tensor([hi - 1 for _, hi in ranges], dtype=torch.int64, device=dev)].tolist()

            best_sq = torch.full((q_b, 3), float("inf"), dtype=dtype, device=dev)
            prev_cum = 0
            for (e_lo, e_hi), cur_cum in zip(ranges, end_cum):
                p_len = cur_cum - prev_cum
                b_q, b_cnt = edge_q[e_lo:e_hi], edge_cnt[e_lo:e_hi]
                edge_base = edge_start[e_lo:e_hi] - (cum_pairs[e_lo:e_hi] - prev_cum - b_cnt)
                prev_cum = cur_cum
                pair_q = torch.repeat_interleave(b_q, b_cnt, output_size=p_len)
                pair_ref = (
                    torch.repeat_interleave(edge_base, b_cnt, output_size=p_len)
                    + torch.arange(p_len, dtype=torch.int64, device=dev)
                )
                diff = q_pts[pair_q]
                diff.sub_(sorted_pts[pair_ref])
                sq = diff.square_().sum(dim=-1)
                sq.masked_fill_(q_orig[pair_q] == sorted_orig[pair_ref], float("inf"))
                del diff, pair_ref
                blk_top3 = _block_top3(q_b, pair_q, sq, dtype, dev)
                best_sq = torch.cat((best_sq, blk_top3), dim=1).topk(3, dim=1, largest=False, sorted=True).values

            done_local = torch.nonzero(best_sq[:, 2].to(torch.float64) <= safe_border_sq, as_tuple=False).squeeze(1)
            result[q_orig[done_local]] = best_sq[done_local].mean(dim=1)
            still_open[batch_local[done_local]] = False

        open_idx = open_idx[still_open]
        if abort:
            break
        h *= 3.0

    _brute_knn3(points, open_idx, ref_pts, ref_orig, result)
    return result
