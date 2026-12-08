import time
import numpy as np
from scipy import ndimage


def is_qualified(hist, valid_count, balance_tol=0.25, min_pair_pixels=10):
    if valid_count <= 0:
        return False
    n1 = hist[:4]; n2 = hist[4:]
    s = n1 + n2
    min_s_ok = (s >= min_pair_pixels) | (s > 0.05 * valid_count)
    ratio = np.where(s > 0, np.abs(n1 - n2) / np.maximum(s, 1), 1.0)
    balanced = min_s_ok & (ratio <= balance_tol)
    return int(np.sum(balanced)) >= 2


def aspect_loss(hist, valid_count, balance_tol=0.25, min_pair_pixels=10, margin=0.015):
    if valid_count <= 0:
        return 10.0
    n1 = hist[:4].astype(np.float64); n2 = hist[4:].astype(np.float64)
    s = n1 + n2
    target_tol = max(0.0, balance_tol - margin)
    v = np.zeros(4, dtype=np.float64)
    for j in range(4):
        sj = s[j]
        if sj < min_pair_pixels and sj <= 0.05 * valid_count:
            v[j] = 1.0 + (min_pair_pixels - sj) / max(min_pair_pixels, 1)
        else:
            r = abs(n1[j] - n2[j]) / sj
            if r > target_tol:
                v[j] = (r - target_tol)
                if r > balance_tol:
                    v[j] += 0.25
    v.sort()
    return float(v[0] + v[1])


def build_simple_point_lut():
    coords = [(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0),(0,0)]
    n4_idx = [0, 2, 4, 6]
    lut = np.zeros(256, dtype=np.bool_)
    for mask in range(256):
        grid = np.zeros((3,3), dtype=np.bool_)
        for bit, (r,c) in enumerate(coords):
            if (mask >> bit) & 1:
                grid[r,c] = True
        n4_present = [coords[i] for i in n4_idx if (mask >> i) & 1]
        if len(n4_present) == 0:
            lut[mask] = False
        elif len(n4_present) == 1:
            lut[mask] = True
        else:
            visited = set(); stack = [n4_present[0]]; visited.add(n4_present[0])
            while stack:
                cr, cc = stack.pop()
                for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                    nr, nc = cr+dr, cc+dc
                    if 0 <= nr < 3 and 0 <= nc < 3 and grid[nr,nc] and (nr,nc) not in visited:
                        visited.add((nr,nc)); stack.append((nr,nc))
            lut[mask] = all(p in visited for p in n4_present)
    return lut

SIMPLE_LUT = build_simple_point_lut()

def is_simple_removal(labels, r, c, pid):
    H, W = labels.shape
    mask = 0
    offsets = ((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))
    for bit, (dr, dc) in enumerate(offsets):
        nr, nc = r+dr, c+dc
        if 0 <= nr < H and 0 <= nc < W and labels[nr,nc] == pid:
            mask |= (1 << bit)
    return bool(SIMPLE_LUT[mask])


def coarsen_grid(aspect, valid, atom):
    H, W = valid.shape
    Hg = (H + atom - 1)//atom; Wg = (W + atom - 1)//atom
    pad_h = Hg*atom - H; pad_w = Wg*atom - W
    aspect_clean = np.where(np.isfinite(aspect), aspect, 0.0)
    v_pad = np.pad(valid, ((0,pad_h),(0,pad_w)), mode='constant', constant_values=False)
    a_pad = np.pad(aspect_clean, ((0,pad_h),(0,pad_w)), mode='constant', constant_values=0.0)
    v_blocks = v_pad.reshape(Hg, atom, Wg, atom)
    cell_valid = v_blocks.sum(axis=(1,3), dtype=np.int32)
    bins = np.clip(np.floor(np.mod(a_pad, 360.0)/45.0).astype(np.int32), 0, 7)
    bins_blocks = bins.reshape(Hg, atom, Wg, atom)
    cell_hist = np.zeros((Hg, Wg, 8), dtype=np.int32)
    for b in range(8):
        cell_hist[:, :, b] = np.sum(v_blocks & (bins_blocks == b), axis=(1,3), dtype=np.int32)
    return cell_valid, cell_hist


def repair_connectivity(labels, cell_valid):
    Hg, Wg = labels.shape
    struct4 = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=np.int32)
    unique_ids = np.unique(labels); unique_ids = unique_ids[unique_ids > 0]
    max_id = int(unique_ids.max()) if len(unique_ids) > 0 else 0
    areas = np.bincount(labels.ravel(), weights=cell_valid.ravel(), minlength=max_id+1)
    fragments = []
    for pid in unique_ids:
        mask = (labels == pid)
        comp, n_comp = ndimage.label(mask, structure=struct4)
        if n_comp <= 1:
            continue
        comp_areas = np.bincount(comp.ravel(), weights=cell_valid.ravel(), minlength=n_comp+1)
        main_c = int(np.argmax(comp_areas[1:])) + 1
        for c_id in range(1, n_comp+1):
            if c_id != main_c:
                fragments.append((pid, np.argwhere(comp == c_id)))
    for old_pid, coords in fragments:
        coord_set = set(map(tuple, coords))
        neighbor_pids = set()
        for r, c in coords:
            for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                nr, nc = r+dr, c+dc
                if 0 <= nr < Hg and 0 <= nc < Wg:
                    npid = int(labels[nr,nc])
                    if npid > 0 and npid != old_pid and (nr,nc) not in coord_set:
                        neighbor_pids.add(npid)
        if neighbor_pids:
            best_pid = min(neighbor_pids, key=lambda p: areas[p])
            for r, c in coords:
                labels[r, c] = best_pid
    return relabel_contiguous(labels)


def relabel_contiguous(labels):
    unique_ids = np.unique(labels); unique_ids = unique_ids[unique_ids > 0]
    lut = np.zeros(int(labels.max())+1, dtype=np.int32)
    lut[unique_ids] = np.arange(1, len(unique_ids)+1, dtype=np.int32)
    return lut[labels]


def init_power_diagram(cell_valid, target_area, n_iters=12, seed=42):
    rng = np.random.default_rng(seed)
    Hg, Wg = cell_valid.shape
    active_mask = cell_valid > 0
    active_rc = np.argwhere(active_mask); M = len(active_rc)
    if M == 0:
        return np.zeros((Hg, Wg), dtype=np.int32)
    weights_cell = cell_valid[active_mask].astype(np.float64)
    total_valid = float(weights_cell.sum())
    K = max(1, int(round(total_valid / target_area)))
    centers = np.empty((K, 2), dtype=np.float64)
    first_idx = rng.choice(M, p=weights_cell/total_valid)
    centers[0] = active_rc[first_idx]
    min_d2 = np.sum((active_rc - centers[0])**2, axis=1)
    for k in range(1, K):
        probs = min_d2 * weights_cell; s = probs.sum()
        if s <= 0:
            idx = rng.integers(0, M)
        else:
            idx = rng.choice(M, p=probs/s)
        centers[k] = active_rc[idx]
        d2 = np.sum((active_rc - centers[k])**2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    w = np.zeros(K, dtype=np.float64)
    avg_r2 = M / (np.pi * K)
    assign = np.zeros(M, dtype=np.int32)
    chunk_size = 20000
    for it in range(n_iters):
        c_norm2 = np.sum(centers**2, axis=1) - w
        for start in range(0, M, chunk_size):
            end = min(start+chunk_size, M)
            pts = active_rc[start:end].astype(np.float64)
            scores = -2.0*(pts @ centers.T) + c_norm2[None, :]
            assign[start:end] = np.argmin(scores, axis=1)
        areas = np.bincount(assign, weights=weights_cell, minlength=K)
        sum_r = np.bincount(assign, weights=weights_cell*active_rc[:,0], minlength=K)
        sum_c = np.bincount(assign, weights=weights_cell*active_rc[:,1], minlength=K)
        non_empty = areas > 0
        centers[non_empty, 0] = sum_r[non_empty]/areas[non_empty]
        centers[non_empty, 1] = sum_c[non_empty]/areas[non_empty]
        eta = 0.6 * (0.9**it)
        w += eta * ((target_area - areas)/max(target_area,1.0)) * avg_r2
        w -= np.mean(w)
    labels = np.zeros((Hg, Wg), dtype=np.int32)
    labels[active_mask] = assign + 1
    labels = repair_connectivity(labels, cell_valid)
    return labels


def _knob_params(compactness):
    c = float(np.clip(compactness, 0.0, 1.0))
    return {
        "min_fill": 0.45 + 0.30 * c,
        "max_ar": 3.5 - 1.5 * c,
        "max_drift": 1.9 - 0.65 * c,
        "lam_fill": 1.0 + 25.0 * (c ** 2),
        "lam_perim": 0.10 + 0.35 * c,
        "merge_shape_w": 1.0 + 15.0 * c,
    }


def _compute_bboxes(labels, N):
    n_cells = np.zeros(N + 1, dtype=np.int64)
    r_min = np.full(N + 1, 10**9, dtype=np.int64)
    r_max = np.full(N + 1, -1, dtype=np.int64)
    c_min = np.full(N + 1, 10**9, dtype=np.int64)
    c_max = np.full(N + 1, -1, dtype=np.int64)
    slices = ndimage.find_objects(labels)
    for pid, slc in enumerate(slices, start=1):
        if slc is None or pid > N:
            continue
        r0, r1 = slc[0].start, slc[0].stop - 1
        c0, c1 = slc[1].start, slc[1].stop - 1
        r_min[pid], r_max[pid] = r0, r1
        c_min[pid], c_max[pid] = c0, c1
        n_cells[pid] = int(np.sum(labels[slc] == pid))
    return n_cells, r_min, r_max, c_min, c_max


def optimize_boundaries(labels, cell_valid, cell_hist, min_area, max_area,
                        compactness=0.75, balance_tol=0.25, min_pair_pixels=10,
                        max_sweeps=50, lam_asp=10.0, seed=42):
    rng = np.random.default_rng(seed)
    Hg, Wg = labels.shape
    N = int(labels.max())
    if N <= 1:
        return labels
    kp = _knob_params(compactness)
    min_fill = kp["min_fill"]; max_ar = kp["max_ar"]
    max_drift2 = kp["max_drift"] ** 2
    lam_fill = kp["lam_fill"]; lam_perim = kp["lam_perim"]
    areas = np.zeros(N+1, dtype=np.int64)
    hists = np.zeros((N+1, 8), dtype=np.int64)
    sum_r = np.zeros(N+1, dtype=np.float64)
    sum_c = np.zeros(N+1, dtype=np.float64)
    for r, c in np.argwhere(labels > 0):
        pid = int(labels[r,c]); v = int(cell_valid[r,c])
        areas[pid] += v; hists[pid] += cell_hist[r,c]
        sum_r[pid] += r*v; sum_c[pid] += c*v
    losses = np.zeros(N+1, dtype=np.float64); quals = np.zeros(N+1, dtype=np.bool_)
    for pid in range(1, N+1):
        losses[pid] = aspect_loss(hists[pid], int(areas[pid]), balance_tol, min_pair_pixels)
        quals[pid] = is_qualified(hists[pid], int(areas[pid]), balance_tol, min_pair_pixels)
    for sweep in range(max_sweeps):
        if np.all(quals[1:]):
            break
        n_cells, r_min, r_max, c_min, c_max = _compute_bboxes(labels, N)
        bnd = np.zeros((Hg, Wg), dtype=np.bool_)
        vg = labels > 0
        bnd[:-1, :] |= vg[:-1, :] & vg[1:, :] & (labels[:-1, :] != labels[1:, :])
        bnd[1:, :]  |= vg[:-1, :] & vg[1:, :] & (labels[:-1, :] != labels[1:, :])
        bnd[:, :-1] |= vg[:, :-1] & vg[:, 1:] & (labels[:, :-1] != labels[:, 1:])
        bnd[:, 1:]  |= vg[:, :-1] & vg[:, 1:] & (labels[:, :-1] != labels[:, 1:])
        bnd_rc = np.argwhere(bnd)
        if len(bnd_rc) == 0:
            break
        rng.shuffle(bnd_rc)
        moves = 0
        for r, c in bnd_rc:
            a = int(labels[r,c]); v_u = int(cell_valid[r,c])
            nbrs = []; same_a = 0
            for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                nr, nc = r+dr, c+dc
                if 0 <= nr < Hg and 0 <= nc < Wg:
                    nb = int(labels[nr,nc])
                    if nb == a: same_a += 1
                    elif nb > 0 and nb not in nbrs: nbrs.append(nb)
            if not nbrs:
                continue
            a_needs = (not quals[a]) or (areas[a] < min_area) or (areas[a] > max_area)
            if not a_needs and all(quals[b] and min_area <= areas[b] <= max_area for b in nbrs):
                continue
            new_area_a = areas[a] - v_u
            if (new_area_a < min_area and areas[a] >= min_area) or new_area_a <= 0 or n_cells[a] <= 1:
                continue
            if not is_simple_removal(labels, r, c, a):
                continue
            bh_a = r_max[a]-r_min[a]+1; bw_a = c_max[a]-c_min[a]+1
            cur_fill_a = n_cells[a]/max(bh_a*bw_a,1)
            new_fill_a = (n_cells[a]-1)/max(bh_a*bw_a,1)
            on_edge_a = (r == r_min[a] or r == r_max[a] or c == c_min[a] or c == c_max[a])
            if (not on_edge_a) and new_fill_a < min_fill and new_fill_a < cur_fill_a:
                continue
            h_u = cell_hist[r,c]
            new_hist_a = hists[a] - h_u
            new_loss_a = aspect_loss(new_hist_a, int(new_area_a), balance_tol, min_pair_pixels)
            best_b = -1; best_delta = -1e-9
            for b in nbrs:
                new_area_b = areas[b] + v_u
                if new_area_b > max_area and areas[b] <= max_area:
                    continue
                cur_bh_b = r_max[b]-r_min[b]+1; cur_bw_b = c_max[b]-c_min[b]+1
                cur_fill_b = n_cells[b]/max(cur_bh_b*cur_bw_b,1)
                cur_ar_b = max(cur_bh_b,cur_bw_b)/max(min(cur_bh_b,cur_bw_b),1)
                nb_rmin = r if r < r_min[b] else r_min[b]
                nb_rmax = r if r > r_max[b] else r_max[b]
                nb_cmin = c if c < c_min[b] else c_min[b]
                nb_cmax = c if c > c_max[b] else c_max[b]
                new_bh_b = nb_rmax-nb_rmin+1; new_bw_b = nb_cmax-nb_cmin+1
                new_fill_b = (n_cells[b]+1)/max(new_bh_b*new_bw_b,1)
                new_ar_b = max(new_bh_b,new_bw_b)/max(min(new_bh_b,new_bw_b),1)
                if new_fill_b < min_fill and new_fill_b < cur_fill_b:
                    continue
                if new_ar_b > max_ar and new_ar_b > cur_ar_b:
                    continue
                mu_br = sum_r[b]/areas[b]; mu_bc = sum_c[b]/areas[b]
                d2_b = (r-mu_br)**2 + (c-mu_bc)**2
                if d2_b > max_drift2 * (n_cells[b]/np.pi):
                    continue
                new_hist_b = hists[b] + h_u
                new_loss_b = aspect_loss(new_hist_b, int(new_area_b), balance_tol, min_pair_pixels)
                same_b = 0
                for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < Hg and 0 <= nc < Wg and labels[nr,nc] == b:
                        same_b += 1
                delta_perim = 2.0*(same_a - same_b)
                delta_fill = -((new_fill_a + new_fill_b) - (cur_fill_a + cur_fill_b))
                delta_area_pen = 0.0
                if areas[a] > max_area: delta_area_pen -= 5.0
                if areas[b] < min_area: delta_area_pen -= 5.0
                delta_asp = (new_loss_a + new_loss_b) - (losses[a] + losses[b])
                delta_E = (lam_asp*delta_asp + lam_fill*delta_fill + lam_perim*delta_perim + delta_area_pen)
                if delta_E < best_delta:
                    best_delta = delta_E; best_b = b
            if best_b != -1:
                b = best_b
                labels[r,c] = b
                areas[a] -= v_u; areas[b] += v_u
                n_cells[a] -= 1; n_cells[b] += 1
                hists[a] -= h_u; hists[b] += h_u
                sum_r[a] -= r*v_u; sum_c[a] -= c*v_u
                sum_r[b] += r*v_u; sum_c[b] += c*v_u
                if r < r_min[b]: r_min[b] = r
                if r > r_max[b]: r_max[b] = r
                if c < c_min[b]: c_min[b] = c
                if c > c_max[b]: c_max[b] = c
                losses[a] = aspect_loss(hists[a], int(areas[a]), balance_tol, min_pair_pixels)
                losses[b] = aspect_loss(hists[b], int(areas[b]), balance_tol, min_pair_pixels)
                quals[a] = is_qualified(hists[a], int(areas[a]), balance_tol, min_pair_pixels)
                quals[b] = is_qualified(hists[b], int(areas[b]), balance_tol, min_pair_pixels)
                moves += 1
        if moves == 0:
            break
    return labels


def merge_unqualified(labels, cell_valid, cell_hist, min_area, max_area,
                      compactness=0.75, balance_tol=0.25, min_pair_pixels=10):
    kp = _knob_params(compactness)
    min_fill = kp["min_fill"]; max_ar = kp["max_ar"]; w_shape = kp["merge_shape_w"]
    while True:
        N = int(labels.max())
        areas = np.zeros(N+1, dtype=np.int64)
        hists = np.zeros((N+1, 8), dtype=np.int64)
        for r, c in np.argwhere(labels > 0):
            pid = int(labels[r,c]); areas[pid] += int(cell_valid[r,c]); hists[pid] += cell_hist[r,c]
        n_cells, r_min, r_max, c_min, c_max = _compute_bboxes(labels, N)
        adj = {}
        m_h = (labels[:, :-1] > 0) & (labels[:, 1:] > 0) & (labels[:, :-1] != labels[:, 1:])
        for a, b in zip(labels[:, :-1][m_h], labels[:, 1:][m_h]):
            pair = (int(min(a,b)), int(max(a,b))); adj[pair] = adj.get(pair, 0) + 1
        m_v = (labels[:-1, :] > 0) & (labels[1:, :] > 0) & (labels[:-1, :] != labels[1:, :])
        for a, b in zip(labels[:-1, :][m_v], labels[1:, :][m_v]):
            pair = (int(min(a,b)), int(max(a,b))); adj[pair] = adj.get(pair, 0) + 1
        best_pair = None; best_score = -1e9
        for (a, b), shared_edge in adj.items():
            comb_area = int(areas[a] + areas[b])
            if comb_area > max_area: continue
            qa = is_qualified(hists[a], int(areas[a]), balance_tol, min_pair_pixels)
            qb = is_qualified(hists[b], int(areas[b]), balance_tol, min_pair_pixels)
            too_small = (areas[a] < min_area) or (areas[b] < min_area)
            if not ((not qa) or (not qb) or too_small): continue
            m_bh = max(r_max[a], r_max[b]) - min(r_min[a], r_min[b]) + 1
            m_bw = max(c_max[a], c_max[b]) - min(c_min[a], c_min[b]) + 1
            m_fill = (n_cells[a] + n_cells[b]) / max(m_bh * m_bw, 1)
            m_ar = max(m_bh, m_bw) / max(min(m_bh, m_bw), 1)
            if not too_small:
                if m_fill < min_fill * 0.85 or m_ar > max_ar * 1.15:
                    continue
            comb_hist = hists[a] + hists[b]
            q_comb = is_qualified(comb_hist, comb_area, balance_tol, min_pair_pixels)
            la = aspect_loss(hists[a], int(areas[a]), balance_tol, min_pair_pixels)
            lb = aspect_loss(hists[b], int(areas[b]), balance_tol, min_pair_pixels)
            l_comb = aspect_loss(comb_hist, comb_area, balance_tol, min_pair_pixels)
            ar_pen = max(0.0, m_ar - 1.8) * 1.5
            score = ((6.0 if q_comb else 0.0)
                     + (la + lb - l_comb) * 2.5
                     + w_shape * (m_fill - 0.5)
                     - w_shape * 0.25 * ar_pen
                     + 0.05 * shared_edge)
            if too_small: score += 20.0
            if score > best_score: best_score = score; best_pair = (a, b)
        if best_pair is None: break
        a, b = best_pair
        labels[labels == b] = a
        labels = relabel_contiguous(labels)
    return labels


def aspect_balanced_partition(aspect, valid, min_area=20000, max_area=150000,
                              atom=16, compactness=0.75, balance_tol=0.25,
                              min_pair_pixels=10, target_area=None, max_sweeps=50, seed=42):
    H, W = valid.shape
    if target_area is None:
        target_area = min(max(min_area*1.6, 0.35*(min_area+max_area)), 0.7*max_area)
    cell_valid, cell_hist = coarsen_grid(aspect, valid, atom)
    labels_g = init_power_diagram(cell_valid, target_area=target_area, seed=seed)
    labels_g = optimize_boundaries(labels_g, cell_valid, cell_hist,
                                   min_area=min_area, max_area=max_area,
                                   compactness=compactness,
                                   balance_tol=balance_tol, min_pair_pixels=min_pair_pixels,
                                   max_sweeps=max_sweeps, seed=seed)
    labels_g = merge_unqualified(labels_g, cell_valid, cell_hist,
                                 min_area=min_area, max_area=max_area,
                                 compactness=compactness,
                                 balance_tol=balance_tol, min_pair_pixels=min_pair_pixels)
    labels_full = np.repeat(np.repeat(labels_g, atom, axis=0), atom, axis=1)[:H, :W]
    labels_full[~valid] = 0
    return labels_full


def evaluate_partition(labels, aspect, valid, atom=16, balance_tol=0.25,
                      min_pair_pixels=10, labels_g=None):
    H, W = labels.shape
    unique_ids = np.unique(labels); unique_ids = unique_ids[unique_ids > 0]
    N = len(unique_ids)
    if N == 0:
        return {"n_partitions": 0, "qualification_rate": 0.0, "area_min": 0,
                "area_median": 0.0, "area_max": 0, "mean_bbox_fill_ratio": 0.0,
                "mean_pixel_bbox_fill_ratio": 0.0, "mean_isoperimetric": 0.0,
                "n_aspect_ratio_gt_2": 0}
    aspect_clean = np.where(np.isfinite(aspect), aspect, 0.0)
    bins = np.clip(np.floor(np.mod(aspect_clean, 360.0)/45.0).astype(np.int32), 0, 7)
    areas = []; pixel_fill_ratios = []; qualified_cnt = 0
    slices_px = ndimage.find_objects(labels)
    for pid in unique_ids:
        slc = slices_px[pid-1]
        if slc is None: continue
        sub_mask = (labels[slc] == pid)
        sub_valid = valid[slc] & sub_mask
        area = int(sub_valid.sum()); areas.append(area)
        hist = np.bincount(bins[slc][sub_valid], minlength=8)
        if is_qualified(hist, area, balance_tol, min_pair_pixels): qualified_cnt += 1
        bh_px, bw_px = sub_mask.shape
        pixel_fill_ratios.append(float(area)/max(bh_px*bw_px, 1))
    if labels_g is None:
        if atom > 1:
            Hg = (H + atom - 1)//atom; Wg = (W + atom - 1)//atom
            pad_h = Hg*atom - H; pad_w = Wg*atom - W
            lbl_pad = np.pad(labels, ((0,pad_h),(0,pad_w)), mode='constant', constant_values=0)
            labels_g = lbl_pad.reshape(Hg, atom, Wg, atom).max(axis=(1,3))
        else:
            labels_g = labels
    grid_fill_ratios = []; iso_quotients = []; ar_gt_2_cnt = 0
    slices_g = ndimage.find_objects(labels_g)
    for pid in unique_ids:
        slc = slices_g[pid-1]
        if slc is None: continue
        sub_g = (labels_g[slc] == pid)
        n_cells = int(sub_g.sum())
        if n_cells == 0: continue
        bh_g, bw_g = sub_g.shape
        grid_fill_ratios.append(float(n_cells)/max(bh_g*bw_g, 1))
        if max(bh_g, bw_g)/max(min(bh_g, bw_g), 1) > 2.0: ar_gt_2_cnt += 1
        p_pad = np.pad(sub_g, 1, mode='constant', constant_values=False)
        perim_g = int(np.sum(p_pad[1:,:] != p_pad[:-1,:]) + np.sum(p_pad[:,1:] != p_pad[:,:-1]))
        iso_quotients.append((4.0*np.pi*float(n_cells))/max(perim_g**2, 1.0))
    areas_arr = np.array(areas, dtype=np.int64)
    return {"n_partitions": N,
            "qualification_rate": qualified_cnt/max(N,1),
            "area_min": int(areas_arr.min()), "area_median": float(np.median(areas_arr)),
            "area_max": int(areas_arr.max()),
            "mean_bbox_fill_ratio": float(np.mean(grid_fill_ratios)),
            "mean_pixel_bbox_fill_ratio": float(np.mean(pixel_fill_ratios)),
            "mean_isoperimetric": float(np.mean(iso_quotients)),
            "n_aspect_ratio_gt_2": ar_gt_2_cnt}


if __name__ == "__main__":
    H, W = 1000, 800
    yy, xx = np.mgrid[0:H, 0:W]
    u = 0.85*xx + 0.52*yy; v = -0.52*xx + 0.85*yy
    valid_syn = (u > 250) & (u < 900) & (v > -100) & (v < 600)
    z = 100*np.sin(xx/45.0)*np.cos(yy/55.0) + 40*np.sin((xx+yy)/25.0)
    gy, gx = np.gradient(z)
    aspect_syn = np.mod(np.degrees(np.arctan2(gx, -gy)), 360.0)
    t0 = time.time()
    labels_out = aspect_balanced_partition(aspect=aspect_syn, valid=valid_syn,
                                           min_area=5000, max_area=30000, atom=8)
    elapsed = time.time()-t0
    metrics = evaluate_partition(labels_out, aspect_syn, valid_syn, atom=8)
    print(f"Elapsed: {elapsed:.2f} s")
    for k, val in metrics.items():
        print(f"  {k}: {val:.4f}" if isinstance(val, float) else f"  {k}: {val}")
