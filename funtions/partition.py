"""
统一的分块算法：三种策略共用同一套准则与参数。

统一准则
--------
    H_variability = std(dh) / (max(dh) - min(dh))      # 空间变异性
    D_aspect      = 满足 |n_j - n_opp|/(n_j+n_opp) <= balance_thresh 的对向轴对数

三种策略：
    standard_quadtree    标准四叉树：按 H_variability 自顶向下分裂
    aspect_quadtree      坡向约束四叉树：按 H_variability 分裂，但仅当四个子块都坡向合格才分裂
    bottom_up_partition  坡向约束自下而上：超精细分割(SLIC) + 紧凑BFS合并，坡向合格即停

约定
----
    * 所有函数不丢弃任何有效像素：valid 内每个像素都归入且仅归入一个分块。
    * 四叉树返回 [(x, y, w, h), ...]；自下而上返回标签图 (0=无效, 1..N=分区)。
    * 只依赖 numpy / scipy / skimage，不依赖 xdem。
"""

import numpy as np
import heapq
from collections import defaultdict, deque
from scipy import ndimage


# --------------------------------------------------------------------------
# 输入适配：支持 xdem.DEM / geoutils.Raster / MaskedArray / ndarray
# --------------------------------------------------------------------------
def _as_float(x):
    """把 DEM/Raster/MaskedArray/ndarray 统一转成 float ndarray（mask 填 NaN）。"""
    if x is None:
        return None
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, np.nan)
    return np.asarray(x, dtype=float)


def _as_bool(x):
    """把 Mask/MaskedArray/ndarray 统一转成 bool ndarray（mask 填 False）。"""
    if x is None:
        return None
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, False)
    return np.asarray(x).astype(bool)


def _clean_valid(valid, min_component=100, min_hole=100):
    """清理稳定区掩膜的麻点：去掉 <min_component 的孤立碎块，填掉 <min_hole 的内部空洞。

    分区的区域边界依赖掩膜连通性；掩膜若被打成 1~2 像素的麻点，分区就会跟着
    碎成几十片。此步只用于“确定哪些区域参与分区”，不影响最终的有效像素覆盖。
    """
    if min_component <= 0 and min_hole <= 0:
        return valid
    m = np.asarray(valid, bool)
    if min_component > 0:
        cc, _ = ndimage.label(m)
        sz = np.bincount(cc.ravel())
        keep = sz >= min_component
        keep[0] = False
        m = keep[cc]
    if min_hole > 0:
        cc2, _ = ndimage.label(~m)
        sz2 = np.bincount(cc2.ravel())
        fill = sz2 <= min_hole
        fill[0] = False
        m = m | fill[cc2]
    return m


# --------------------------------------------------------------------------
# 统一准则
# --------------------------------------------------------------------------
def h_variability(dh_vals):
    """空间变异性 H_variability = std(dh) / (max(dh) - min(dh))。"""
    dh_vals = np.asarray(dh_vals, dtype=float)
    dh_vals = dh_vals[np.isfinite(dh_vals)]
    if dh_vals.size < 2:
        return 0.0
    rng = np.nanmax(dh_vals) - np.nanmin(dh_vals)
    return float(np.nanstd(dh_vals) / (rng + 1e-9))


def aspect_histogram(aspect_vals):
    """8 方位直方图 (45° 每扇区)。"""
    aspect_vals = np.asarray(aspect_vals, dtype=float)
    aspect_vals = aspect_vals[np.isfinite(aspect_vals)]
    return np.histogram(aspect_vals, bins=8, range=(0.0, 360.0))[0].astype(float)


def aspect_balance(hist, balance_thresh=0.25, min_pair=0):
    """满足平衡条件的对向轴对数 (0..4)。

    判据（论文式 4）：IR_j = |n_j - n_opp| / (n_j + n_opp) <= balance_thresh。

    注意：这里刻意**不设最小像素阈值**。因为 IR<=0.25 本身就要求对向两侧数量可比
    （比值 >= 0.6），一边为 0 时 IR=1 必然不合格。判据只关乎「对向两边的相对数量」，
    与块的绝对大小、总像素数无关，因此对所有尺寸的分区一视同仁。
    """
    hist = np.asarray(hist, dtype=float)
    c = 0
    for i in range(4):
        a, b = hist[i], hist[i + 4]
        s = a + b
        if s > 0 and abs(a - b) / (s + 1e-9) <= balance_thresh:
            c += 1
    return c


def aspect_qualified(hist, balance_thresh=0.25, min_pairs=2, min_pair=0):
    """坡向是否合格：至少 min_pairs 对对向轴平衡（默认纯比例判据）。"""
    return aspect_balance(hist, balance_thresh, min_pair=min_pair) >= min_pairs


# --------------------------------------------------------------------------
# 策略 1：标准四叉树
# --------------------------------------------------------------------------
def standard_quadtree(dh, slope, aspect, valid, min_size=128, slope_thre=5.0,
                      heter_thre=0.01, min_ratio=0.25):
    """标准四叉树：按 QT seg_or_not（平均坡度）或 Reseg_or_not（SSTD）自顶向下分裂。

    分裂判据：w > min_size 且 (平均坡度 > slope_thre 或 H_variability > heter_thre)。
    min_ratio：当前块有效像素占比 < min_ratio 时不再分裂（保留为叶）。

    返回 [(x, y, w, h), ...]。
    """
    dh = _as_float(dh)
    slope = _as_float(slope)
    aspect = _as_float(aspect)   # 本策略未用坡向，仅归一化占位
    valid = _as_bool(valid)
    H, W = dh.shape
    leaves = []
    stack = [(0, 0, W, H)]
    while stack:
        x, y, w, h = stack.pop()
        m = valid[y:y + h, x:x + w]
        if m.sum() == 0:
            continue
        # min_ratio：当前块有效像素占比 < min_ratio 则不再分裂
        if m.sum() / (w * h) < min_ratio:
            leaves.append((x, y, w, h))
            continue
        avg_slope = float(np.nanmean(slope[y:y + h, x:x + w][m]))
        hv = h_variability(dh[y:y + h, x:x + w][m])
        wants = (w > min_size) and (avg_slope > slope_thre or hv > heter_thre)
        if not wants:
            leaves.append((x, y, w, h))
            continue
        hw, hh = w // 2, h // 2
        subs = [(x, y, hw, hh), (x + hw, y, w - hw, hh),
                (x, y + hh, hw, h - hh), (x + hw, y + hh, w - hw, h - hh)]
        stack.extend(subs)
    return leaves


# --------------------------------------------------------------------------
# 策略 2：坡向约束四叉树
# --------------------------------------------------------------------------
def aspect_quadtree(dh, slope, aspect, valid, min_size=128, slope_thre=5.0,
                    heter_thre=0.01, split_balance_thre=0.25, min_pairs=2,
                    min_ratio=0.25, min_balanced_children=3,
                    do_merge=False, max_area=300000):
    """坡向约束四叉树（自上而下分裂）。

    在标准四叉树的分裂判据（QT seg_or_not / Reseg_or_not / min_ratio）之上，额外
    要求「四个子块中至少有 min_balanced_children 个坡向合格」才分裂：

      - min_balanced_children=4：原版 look-ahead（四个子块全合格），最保守、最粗；
      - =3：允许 1 个坏子块，其余 3 个照常分裂（解决“一个坏子块拖累三个好子块”）；
      - =2 / =1：更宽松。

    不满足则当前块保留为叶，不丢弃有效像素。

    do_merge=True 时，分裂完成后对仍不合格的块再执行 merge_unbalanced
    （就近合并到最能提升坡向平衡的邻居），返回整数标签图 (1..N)；
    do_merge=False（默认）时只返回分裂结果 [(x, y, w, h), ...]（矩形列表），
    与 visualize_adaptive_results / verify_aspect_compliance 等按矩形的下游代码兼容。
    """
    dh = _as_float(dh)
    slope = _as_float(slope)
    aspect = _as_float(aspect)
    valid = _as_bool(valid)
    H, W = dh.shape
    leaves = []
    stack = [(0, 0, W, H)]
    while stack:
        x, y, w, h = stack.pop()
        m = valid[y:y + h, x:x + w]
        if m.sum() == 0:
            continue
        if m.sum() / (w * h) < min_ratio:
            leaves.append((x, y, w, h))
            continue
        avg_slope = float(np.nanmean(slope[y:y + h, x:x + w][m]))
        hv = h_variability(dh[y:y + h, x:x + w][m])
        wants = (w > min_size) and (avg_slope > slope_thre or hv > heter_thre)
        if not wants:
            leaves.append((x, y, w, h))
            continue
        hw, hh = w // 2, h // 2
        subs = [(x, y, hw, hh), (x + hw, y, w - hw, hh),
                (x, y + hh, hw, h - hh), (x + hw, y + hh, w - hw, h - hh)]
        # 面积超上限的块必须继续分裂（否则会留下「既超 max_area、又不合格」的巨型叶块，
        # 合并阶段因超限也无法修复）
        too_big = (hw >= min_size) and (hh >= min_size) and (w * h) > max_area
        n_bal = 0
        for (sx, sy, sw, sh) in subs:
            sm = valid[sy:sy + sh, sx:sx + sw]
            if sm.sum() == 0:
                continue
            hist = aspect_histogram(aspect[sy:sy + sh, sx:sx + sw][sm])
            if aspect_qualified(hist, split_balance_thre, min_pairs):
                n_bal += 1
        if n_bal < min_balanced_children and not too_big:
            leaves.append((x, y, w, h))
            continue
        stack.extend(subs)
    if do_merge:
        return merge_unbalanced(leaves, aspect, valid, max_area=max_area,
                                audit_balance_thre=split_balance_thre,
                                min_pairs=min_pairs)
    return leaves


def merge_unbalanced(partitions, aspect, valid, max_area=300000,
                     audit_balance_thre=0.25, min_pairs=2):
    """把坡向不合格的矩形分块“就近合并”到相邻分块，直到合格或达到 max_area。

    这是 aspect_quadtree 之后的“再加一步”：四叉树分裂后仍不合格的块，与相邻块合并，
    合并方向由“最能提升坡向平衡”的邻居决定。返回整数标签图 (0=无效, 1..N=分区)。
    """
    aspect = _as_float(aspect)
    valid = _as_bool(valid)
    H, W = valid.shape

    # 1) 矩形 -> 标签图
    lab = np.zeros((H, W), int)
    for i, (x, y, w, h) in enumerate(partitions, 1):
        lab[y:y + h, x:x + w] = i

    # 2) 区域属性
    reg_area = defaultdict(int)
    reg_hist = defaultdict(lambda: np.zeros(8, float))
    for rid in np.unique(lab):
        if rid == 0:
            continue
        m = (lab == rid) & valid
        if m.sum() == 0:
            continue
        reg_area[rid] = int(m.sum())
        reg_hist[rid] = aspect_histogram(aspect[m])

    # 3) 区域邻接
    radj = defaultdict(set)
    hd = lab[:, :-1] != lab[:, 1:]
    for r, c in np.argwhere(hd):
        u, v = lab[r, c], lab[r, c + 1]
        if u > 0 and v > 0 and u != v:
            radj[int(u)].add(int(v)); radj[int(v)].add(int(u))
    vd = lab[:-1, :] != lab[1:, :]
    for r, c in np.argwhere(vd):
        u, v = lab[r, c], lab[r + 1, c]
        if u > 0 and v > 0 and u != v:
            radj[int(u)].add(int(v)); radj[int(v)].add(int(u))

    # 4) 不合格区域并入最能提升平衡的邻居
    alive = set(reg_area.keys())
    changed = True
    while changed:
        changed = False
        for rid in list(alive):
            if rid not in alive or aspect_qualified(reg_hist[rid], audit_balance_thre, min_pairs):
                continue
            # 只在「合并后不超 max_area」的邻居里挑最优（原来是最优邻居超限就放弃，
            # 导致明明还有能合并的邻居却停手）
            nbrs = [n for n in radj[rid] if n in alive
                    and reg_area[n] + reg_area[rid] <= max_area]
            if not nbrs:
                continue
            best = max(nbrs, key=lambda n: (
                aspect_balance(reg_hist[rid] + reg_hist[n], audit_balance_thre),
                reg_area[n]))
            lab[lab == rid] = best
            reg_area[best] += reg_area[rid]
            reg_hist[best] += reg_hist[rid]
            alive.discard(rid)
            for n in nbrs:
                if n != best and n in alive:
                    radj[n].discard(rid); radj[n].add(best); radj[best].add(n)
            changed = True

    # 5) 重编号
    present = np.unique(lab)
    present = present[present > 0]
    lut = np.zeros(int(lab.max()) + 1, int)
    for new_id, oid in enumerate(present, 1):
        lut[oid] = new_id
    lab = lut[lab]
    # 未覆盖像素并入最近分区（矩形分块本就铺满全图，这里只兜底被丢弃的叶）
    if (lab == 0).any() and (lab > 0).any():
        idx = ndimage.distance_transform_edt(lab == 0, return_distances=False,
                                             return_indices=True)
        lab = lab[tuple(idx)]
    return lab


# --------------------------------------------------------------------------
# 策略 3：坡向约束自下而上（超精细分割 + 紧凑合并）
# --------------------------------------------------------------------------
def bottom_up_partition(dh, aspect, valid, atom=16,
                        min_area=20000, max_area=300000,
                        heter_thre=0.3, merge_balance_thre=0.25, min_pairs=2,
                        min_component=0, min_hole=0, undo_trapped=False, grow_order="lattice"):
    """超精细规则网格 + 紧凑 BFS 合并（坡向合格即停）。

    设计要点
    --------
    1. 初始单元是 atom×atom 的规则小格（默认 8px），足够小，单个格子坡向通常
       不够平衡，必须靠合并——这正是本算法区别于“粗规则分割”的意义所在。
    2. 合并阶段用紧凑 BFS（广度优先）生长，保证区域紧凑、不拉细长条；坡向平衡
       通过“合格即停”的停止准则实现。
    3. 区域一旦“坡向合格 且 面积 >= min_area”即停止；面积达 max_area 仍不合格的
       少数区域在清理阶段并进最能提升平衡的邻居；实在凑不齐的保留原样、不丢弃。

    H_variability 作为合并资格约束（合并后 std(dh)/range(dh) 超过 heter_thre 则拒绝），
    只在区域达到 min_area 后生效，保证分区内部空间同质。

    返回整数标签图 (0=无效, 1..N=分区)。
    """
    dh = _as_float(dh)
    aspect = _as_float(aspect)
    valid = _as_bool(valid)
    H, W = dh.shape
    Hc = (H + atom - 1) // atom
    Wc = (W + atom - 1) // atom

    # 分区用的掩膜：去掉麻点，避免区域被切成碎片（原始 valid 仍用于最终覆盖）
    valid_part = _clean_valid(valid, min_component, min_hole)

    # 1) 每个小格的属性
    cell_area = np.zeros((Hc, Wc), int)
    cell_hist = np.zeros((Hc, Wc, 8), float)
    cell_s1 = np.zeros((Hc, Wc), float)
    cell_s2 = np.zeros((Hc, Wc), float)
    cell_min = np.full((Hc, Wc), np.inf)
    cell_max = np.full((Hc, Wc), -np.inf)
    for r in range(Hc):
        for c in range(Wc):
            y0, x0 = r * atom, c * atom
            y1, x1 = min(y0 + atom, H), min(x0 + atom, W)
            m = valid_part[y0:y1, x0:x1]
            if m.sum() == 0:
                continue
            cell_area[r, c] = int(m.sum())
            cell_hist[r, c] = np.histogram(aspect[y0:y1, x0:x1][m],
                                           bins=8, range=(0.0, 360.0))[0]
            dv = dh[y0:y1, x0:x1][m]
            cell_s1[r, c] = float(dv.sum())
            cell_s2[r, c] = float((dv * dv).sum())
            cell_min[r, c] = float(dv.min())
            cell_max[r, c] = float(dv.max())

    # 2) 坡向增益优先合并
    assigned = np.zeros((Hc, Wc), bool)
    lab = np.zeros((Hc, Wc), int)
    p_id = 0
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def hvar_ok(ncnt, ns, ns2, nmin, nmax):
        if heter_thre is None:
            return True
        std = np.sqrt(max(ns2 / ncnt - (ns / ncnt) ** 2, 0.0))
        return std / (nmax - nmin + 1e-9) <= heter_thre

    if grow_order == "lattice":
        # 网格布种 + 多源 BFS 同步生长：每个种子拿到一块面积相近、形状紧凑的地盘，
        # 彼此不会互相围死，也不会出现细长条。之后交给清理阶段按坡向合并。
        step = max(1, int(round(np.sqrt(max(min_area, 1)) / atom)))
        lab_q = deque()
        p_id = 0
        for r in range(0, Hc, step):
            for c in range(0, Wc, step):
                if cell_area[r, c] > 0 and lab[r, c] == 0:
                    p_id += 1
                    lab[r, c] = p_id
                    assigned[r, c] = True
                    lab_q.append((r, c))
        while lab_q:
            r, c = lab_q.popleft()
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < Hc and 0 <= nc < Wc):
                    continue
                if assigned[nr, nc] or cell_area[nr, nc] == 0:
                    continue
                assigned[nr, nc] = True
                lab[nr, nc] = lab[r, c]
                lab_q.append((nr, nc))

    for r0 in (range(Hc) if grow_order != "lattice" else []):
        for c0 in (range(Wc) if grow_order != "lattice" else []):
            if assigned[r0, c0] or cell_area[r0, c0] == 0:
                continue
            p_id += 1
            assigned[r0, c0] = True
            lab[r0, c0] = p_id
            cnt = cell_area[r0, c0]
            hist = cell_hist[r0, c0].copy()
            s1 = cell_s1[r0, c0]; s2 = cell_s2[r0, c0]
            mn = cell_min[r0, c0]; mx = cell_max[r0, c0]
            # grow_order="fifo"  : 环形 BFS（紧凑，但可能把后方围成孤岛）
            # grow_order="scan"  : 按行主序优先推进（左上→右下扫描，不在身后留孤岛）
            if grow_order == "scan":
                q = [(r0 * Wc + c0, r0, c0)]
            else:
                q = deque([(r0, c0)])
            cells = [(r0, c0)]             # 记录本区域占用的格子，便于撤销

            while q and cnt < max_area:
                # 停止：坡向合格 且 面积 >= min_area
                if aspect_qualified(hist, merge_balance_thre, min_pairs) and cnt >= min_area:
                    break
                if grow_order == "scan":
                    _, r, c = heapq.heappop(q)
                else:
                    r, c = q.popleft()
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < Hc and 0 <= nc < Wc):
                        continue
                    if assigned[nr, nc] or cell_area[nr, nc] == 0:
                        continue
                    ncnt = cnt + cell_area[nr, nc]
                    if ncnt > max_area:
                        continue
                    # H_variability 约束：只在达到 min_area 后生效
                    if cnt >= min_area and not hvar_ok(
                            ncnt, s1 + cell_s1[nr, nc], s2 + cell_s2[nr, nc],
                            min(mn, cell_min[nr, nc]), max(mx, cell_max[nr, nc])):
                        continue
                    assigned[nr, nc] = True
                    lab[nr, nc] = p_id
                    cells.append((nr, nc))
                    cnt += cell_area[nr, nc]
                    hist += cell_hist[nr, nc]
                    s1 += cell_s1[nr, nc]; s2 += cell_s2[nr, nc]
                    mn = min(mn, cell_min[nr, nc]); mx = max(mx, cell_max[nr, nc])
                    if grow_order == "scan":
                        heapq.heappush(q, (nr * Wc + nc, nr, nc))
                    else:
                        q.append((nr, nc))

            # 撤销“被围死”的碎块：队列空了、既没到 min_area 也没合格，
            # 说明它是光栅顺序的产物而非真正合并结果 —— 释放格子，交给后续区域
            # 或最近分区吸收，避免畸形小碎块。
            if undo_trapped and (not q) and cnt < min_area and not aspect_qualified(
                    hist, merge_balance_thre, min_pairs):
                for (rr, cc) in cells:
                    assigned[rr, cc] = False
                    lab[rr, cc] = 0
                p_id -= 1

    # 2.5) 清理：把坡向不合格的区域并进“最能提升平衡”的相邻区域
    radj = defaultdict(set)
    hd = lab[:, :-1] != lab[:, 1:]
    for r, c in np.argwhere(hd):
        u, v = lab[r, c], lab[r, c + 1]
        if u > 0 and v > 0 and u != v:
            radj[int(u)].add(int(v)); radj[int(v)].add(int(u))
    vd = lab[:-1, :] != lab[1:, :]
    for r, c in np.argwhere(vd):
        u, v = lab[r, c], lab[r + 1, c]
        if u > 0 and v > 0 and u != v:
            radj[int(u)].add(int(v)); radj[int(v)].add(int(u))

    reg_area = defaultdict(int)
    reg_hist = defaultdict(lambda: np.zeros(8, float))
    for r in range(Hc):
        for c in range(Wc):
            rid = lab[r, c]
            if rid > 0:
                reg_area[rid] += cell_area[r, c]
                reg_hist[rid] += cell_hist[r, c]

    alive = set(reg_area.keys())
    changed = True
    while changed:
        changed = False
        for rid in list(alive):
            if rid not in alive or (aspect_qualified(reg_hist[rid], merge_balance_thre, min_pairs)
                                        and reg_area[rid] >= min_area):
                continue
            nbrs = [n for n in radj[rid] if n in alive]
            if not nbrs:
                continue
            best = max(nbrs, key=lambda n: (
                aspect_balance(reg_hist[rid] + reg_hist[n], merge_balance_thre),
                reg_area[n]))
            if reg_area[best] + reg_area[rid] > max_area:
                continue
            lab[lab == rid] = best
            reg_area[best] += reg_area[rid]
            reg_hist[best] += reg_hist[rid]
            alive.discard(rid)
            for n in nbrs:
                if n != best and n in alive:
                    radj[n].discard(rid); radj[n].add(best); radj[best].add(n)
            changed = True

    # 3) 标签重编号（清理后可能有空洞），再回写到像素
    present = np.unique(lab)
    present = present[present > 0]
    lut = np.zeros(int(lab.max()) + 1, int)
    for new_id, oid in enumerate(present, 1):
        lut[oid] = new_id
    lab = lut[lab]

    out = np.zeros((H, W), int)
    for r in range(Hc):
        for c in range(Wc):
            if lab[r, c] > 0:
                y0, x0 = r * atom, c * atom
                y1, x1 = min(y0 + atom, H), min(x0 + atom, W)
                out[y0:y1, x0:x1] = lab[r, c]

    # 仍未被分区覆盖的像素（含被清理掉的麻点）：并入最近分区，保证区域连通且不丢像素
    if (out == 0).any() and (out > 0).any():
        idx = ndimage.distance_transform_edt(out == 0, return_distances=False,
                                             return_indices=True)
        out = out[tuple(idx)]

    # 兜底：有效面积不足 min_area 的碎区（往往是麻点被围死、清理阶段无邻居可并）
    # 整体并入最近的分区，保证不出现极小碎块
    n = int(out.max())
    if n > 0 and min_area > 0:
        cnt = np.bincount(out[valid].ravel(), minlength=n + 1)
        bad = np.where(cnt < min_area)[0]
        bad = bad[bad > 0]
        if bad.size:
            keep = np.ones(n + 1, bool)
            keep[0] = False
            keep[bad] = False
            if keep.any():
                good = keep[out]
                idx = ndimage.distance_transform_edt(~good, return_distances=False,
                                                     return_indices=True)
                out = np.where(good, out, out[tuple(idx)])
            present = np.unique(out)
            present = present[present > 0]
            lut = np.zeros(int(out.max()) + 1, int)
            for new_id, oid in enumerate(present, 1):
                lut[oid] = new_id
            out = lut[out]
    return out


# --------------------------------------------------------------------------
# 策略 4：Power Diagram（几何划分 + 保拓扑边界微调 + 定向合并）
# --------------------------------------------------------------------------
def power_diagram_partition(dh, aspect, valid, min_area=20000, max_area=150000,
                            atom=16, compactness=0.75, balance_thresh=0.25,
                            min_pairs=2, min_pair_pixels=10, target_area=None,
                            max_sweeps=50, seed=42):
    """Power Diagram（加权 Voronoi）分区。

    与自下而上（逐格合并生长）不同：它先在有效区内按目标面积布种子、做加权
    Voronoi 划分得到面积均衡的凸多边形，再用「保 4-连通的边界移动」修复坡向平衡，
    最后把顽固不合格块定向合并。

    注意：坡向平衡判据固定为「≥2 对平衡」（与论文一致），min_pairs 仅作记录。
    返回整数标签图 (0=无效, 1..N=分区)。
    """
    try:
        from .power_partition import aspect_balanced_partition as _pd
    except ImportError:
        from power_partition import aspect_balanced_partition as _pd
    return _pd(_as_float(aspect), _as_bool(valid),
               min_area=min_area, max_area=max_area, atom=atom,
               compactness=compactness, balance_tol=balance_thresh,
               min_pair_pixels=min_pair_pixels, target_area=target_area,
               max_sweeps=max_sweeps, seed=seed)


# --------------------------------------------------------------------------
# 自下而上（缺口定向生长）：块小、块多、坡向合格率高
# --------------------------------------------------------------------------
def deficit_partition(dh, aspect, valid, atom=16, min_area=2000, max_area=60000,
                      balance_thresh=0.25, min_pairs=2, w_comp=1.5,
                      min_component=0, min_hole=0):
    """自下而上 + 缺口定向生长。

    与「按空间顺序一圈圈往外长」的传统自下而上不同：每个区域在边界上**优先吞并
    能补上当前缺失坡向的格子**，于是用更少的面积就凑齐对向坡向，块因此可以做得
    很小。生长到的区域一旦「坡向合格 且 面积 >= min_area」立即停止；仍不合格的
    区域再就近合并（受 max_area 约束）。

    返回整数标签图 (0=无效, 1..N=分区)。
    """
    dh = _as_float(dh); aspect = _as_float(aspect); valid = _as_bool(valid)
    H, W = dh.shape
    Hc = (H + atom - 1) // atom; Wc = (W + atom - 1) // atom
    valid_part = _clean_valid(valid, min_component, min_hole)

    cell_area = np.zeros((Hc, Wc), int)
    cell_hist = np.zeros((Hc, Wc, 8), np.int64)
    for r in range(Hc):
        for c in range(Wc):
            y0, x0 = r*atom, c*atom
            y1, x1 = min(y0+atom, H), min(x0+atom, W)
            m = valid_part[y0:y1, x0:x1]
            if m.sum() == 0:
                continue
            cell_area[r, c] = int(m.sum())
            cell_hist[r, c] = np.histogram(aspect[y0:y1, x0:x1][m],
                                           bins=8, range=(0.0, 360.0))[0]

    def ok(hist, area):
        # 与审计完全同一把尺子：纯比例判据，无最小像素阈值
        return aspect_balance(hist, balance_thresh) >= min_pairs

    def bal(h):
        # 连续违约量：4 个对向对里违约最小的两对之和（越小越好，0 = 合格）。
        # 用它代替离散的“平衡对数”，生长时就能看到“朝对坡走一小步”的收益，
        # 避免均匀坡面上增益恒为 0、只能一圈圈摊大。
        h = np.asarray(h, dtype=float)
        n1 = h[..., :4]; n2 = h[..., 4:]
        ssum = n1 + n2
        ir = np.abs(n1 - n2) / np.maximum(ssum, 1e-9)
        viol = np.where(ssum > 0, np.maximum(ir - balance_thresh, 0.0), 1.0)
        viol = np.sort(viol, axis=-1)
        return -(viol[..., 0] + viol[..., 1])

    lab = np.zeros((Hc, Wc), int)
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    p_id = 0
    for r0 in range(Hc):
        for c0 in range(Wc):
            if lab[r0, c0] or cell_area[r0, c0] == 0:
                continue
            p_id += 1
            lab[r0, c0] = p_id
            cnt = int(cell_area[r0, c0]); hist = cell_hist[r0, c0].copy()
            sr = float(r0)*cnt; sc = float(c0)*cnt
            frontier = {}
            for dr, dc in dirs:
                nr, nc = r0+dr, c0+dc
                if 0 <= nr < Hc and 0 <= nc < Wc and lab[nr, nc] == 0 and cell_area[nr, nc] > 0:
                    frontier[(nr, nc)] = True
            while frontier and cnt < max_area:
                if ok(hist, cnt) and cnt >= min_area:
                    break
                cur = bal(hist)
                mr, mc = sr/cnt, sc/cnt
                R = max(np.sqrt(cnt/np.pi), 1.0)
                best, bs = None, -1e18
                for (nr, nc) in frontier:
                    if lab[nr, nc] or cell_area[nr, nc] == 0:
                        continue
                    if cnt + cell_area[nr, nc] > max_area:
                        continue
                    gain = bal(hist + cell_hist[nr, nc]) - cur
                    s_ = gain - w_comp*np.hypot(nr-mr, nc-mc)/R
                    if s_ > bs:
                        bs, best = s_, (nr, nc)
                if best is None:
                    break
                nr, nc = best
                frontier.pop(best, None)
                lab[nr, nc] = p_id
                cnt += int(cell_area[nr, nc]); hist += cell_hist[nr, nc]
                sr += nr*cell_area[nr, nc]; sc += nc*cell_area[nr, nc]
                for dr, dc in dirs:
                    tr, tc = nr+dr, nc+dc
                    if (0 <= tr < Hc and 0 <= tc < Wc and lab[tr, tc] == 0
                            and cell_area[tr, tc] > 0):
                        frontier[(tr, tc)] = True

    # 合并：不合格或过小的区域并入最优邻居（不超 max_area）
    while True:
        N = int(lab.max())
        if N <= 1:
            break
        areas = np.zeros(N+1, np.int64); hists = np.zeros((N+1, 8), np.int64)
        for r in range(Hc):
            for c in range(Wc):
                p = lab[r, c]
                if p:
                    areas[p] += int(cell_area[r, c]); hists[p] += cell_hist[r, c]
        adj = {}
        mh = (lab[:, :-1] > 0) & (lab[:, 1:] > 0) & (lab[:, :-1] != lab[:, 1:])
        for a, b in zip(lab[:, :-1][mh], lab[:, 1:][mh]):
            k = (int(min(a, b)), int(max(a, b))); adj[k] = adj.get(k, 0) + 1
        mv = (lab[:-1, :] > 0) & (lab[1:, :] > 0) & (lab[:-1, :] != lab[1:, :])
        for a, b in zip(lab[:-1, :][mv], lab[1:, :][mv]):
            k = (int(min(a, b)), int(max(a, b))); adj[k] = adj.get(k, 0) + 1
        best, best_s = None, -1e18
        for (a, b), sh in adj.items():
            if areas[a] + areas[b] > max_area:
                continue
            qa = ok(hists[a], areas[a])
            qb = ok(hists[b], areas[b])
            if qa and qb and areas[a] >= min_area and areas[b] >= min_area:
                continue
            qc = ok(hists[a] + hists[b], areas[a] + areas[b])
            sc_ = (6.0 if qc else 0.0) + 0.02*sh
            # 最终检查优先级：面积贴着下限、却仍不合格的块，优先被合并掉
            small_unq = ((areas[a] <= min_area*1.05 and not qa)
                         or (areas[b] <= min_area*1.05 and not qb))
            if small_unq:
                sc_ += 40.0
            if areas[a] < min_area or areas[b] < min_area:
                sc_ += 20.0
            if sc_ > best_s:
                best_s, best = sc_, (a, b)
        if best is None:
            break
        a, b = best
        lab[lab == b] = a
        u = np.unique(lab); u = u[u > 0]
        lut = np.zeros(int(lab.max())+1, int); lut[u] = np.arange(1, len(u)+1)
        lab = lut[lab]

    # 最终修复：仍有不合格的块 -> 并入「合并后能合格、且面积增量最小」的邻居。
    # 这一步不受 max_area 约束：留着不合格的块比略微超上限更糟（往往是被大块围死）。
    while True:
        N = int(lab.max())
        if N <= 1:
            break
        areas = np.zeros(N+1, np.int64); hists = np.zeros((N+1, 8), np.int64)
        for r in range(Hc):
            for c in range(Wc):
                p_ = lab[r, c]
                if p_:
                    areas[p_] += int(cell_area[r, c]); hists[p_] += cell_hist[r, c]
        adj = {}
        mh = (lab[:, :-1] > 0) & (lab[:, 1:] > 0) & (lab[:, :-1] != lab[:, 1:])
        for a, b in zip(lab[:, :-1][mh], lab[:, 1:][mh]):
            k = (int(min(a, b)), int(max(a, b))); adj[k] = adj.get(k, 0) + 1
        mv = (lab[:-1, :] > 0) & (lab[1:, :] > 0) & (lab[:-1, :] != lab[1:, :])
        for a, b in zip(lab[:-1, :][mv], lab[1:, :][mv]):
            k = (int(min(a, b)), int(max(a, b))); adj[k] = adj.get(k, 0) + 1
        best, best_sc = None, -1e18
        for (a, b), sh in adj.items():
            qa = ok(hists[a], areas[a])
            qb = ok(hists[b], areas[b])
            if qa and qb:
                continue
            qm = ok(hists[a] + hists[b], areas[a] + areas[b])
            # 优先“合并后能合格”，其次总面积增量最小
            sc_ = (100.0 if qm else 0.0) - (areas[a] + areas[b]) / 1000.0
            if sc_ > best_sc:
                best_sc, best = sc_, (a, b)
        if best is None:
            break
        a, b = best
        lab[lab == b] = a
        u = np.unique(lab); u = u[u > 0]
        lut = np.zeros(int(lab.max())+1, int); lut[u] = np.arange(1, len(u)+1)
        lab = lut[lab]

    # 回写像素并补齐（碎块并入最近分区，保证连通、不丢像素）
    out = np.zeros((H, W), int)
    for r in range(Hc):
        for c in range(Wc):
            if lab[r, c] > 0:
                out[r*atom:min((r+1)*atom, H), c*atom:min((c+1)*atom, W)] = lab[r, c]
    if (out == 0).any() and (out > 0).any():
        idx = ndimage.distance_transform_edt(out == 0, return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    n = int(out.max())
    if n > 0 and min_area > 0:
        cnt = np.bincount(out[valid].ravel(), minlength=n+1)
        bad = np.where(cnt < min_area)[0]; bad = bad[bad > 0]
        if bad.size:
            keep = np.ones(n+1, bool); keep[0] = False; keep[bad] = False
            if keep.any():
                good = keep[out]
                idx = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
                out = np.where(good, out, out[tuple(idx)])
            u = np.unique(out); u = u[u > 0]
            lut = np.zeros(int(out.max())+1, int); lut[u] = np.arange(1, len(u)+1)
            out = lut[out]
    return out


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def to_label_map(blocks, shape):
    """把 [(x,y,w,h), ...] 转成标签图（0=无效，1..N 按顺序）。"""
    H, W = shape
    out = np.zeros((H, W), int)
    for i, (x, y, w, h) in enumerate(blocks, 1):
        out[y:y + h, x:x + w] = i
    return out


def audit_aspect(partition, aspect, valid, audit_balance_thre=0.25, min_pairs=2,
                 is_label_map=False, blocks_shape=None):
    """坡向审计：返回 (合格数, 总数, 合格率%)。

    partition 可为 [(x,y,w,h),...]（is_label_map=False）或标签图（is_label_map=True）。
    """
    aspect = _as_float(aspect)
    valid = _as_bool(valid)
    passed = total = 0

    def check(sel):
        nonlocal passed, total
        sel = sel & valid
        if sel.sum() == 0:
            return
        hist = aspect_histogram(aspect[sel])
        total += 1
        passed += int(aspect_qualified(hist, audit_balance_thre, min_pairs))

    if is_label_map:
        for rid in np.unique(partition):
            if rid == 0:
                continue
            check(partition == rid)
    else:
        for (x, y, w, h) in partition:
            check(_rect_mask(valid, x, y, w, h))
    rate = 100.0 * passed / max(total, 1)
    return passed, total, rate


def _rect_mask(valid, x, y, w, h):
    m = np.zeros(valid.shape, bool)
    m[y:y + h, x:x + w] = True
    return m
