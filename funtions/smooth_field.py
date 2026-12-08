"""分块偏移 → 平滑连续场 → 全局校正。

思路：不直接把每块的偏移施加在该块上（会在边界产生跳变），而是把各块质心处的
(dE, dN, dZ) 当作离散控制点，用空间平滑插值（TPS）拟合成三个连续场，再逐像元
施加解析校正 dh -= tanα·(dE·sinψ + dN·cosψ) + dZ，从而消除块边界不连续。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _arr(x):
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, np.nan)
    return np.asarray(x, dtype=float).squeeze()


def _bool(x):
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, False)
    return np.asarray(x).astype(bool).squeeze()


def block_control_points(df_shift, partitions):
    """取每块质心与其 (dE, dN, dZ)。partitions 支持矩形列表或标签图。"""
    from scipy import ndimage as ndi
    out = []
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        sls = ndi.find_objects(partitions)
        for _, r in df_shift.iterrows():
            pid = int(r["Block_ID"])
            sl = sls[pid-1]
            if sl is None:
                continue
            m = (partitions[sl] == pid)
            if not m.any():
                continue
            cx = sl[1].start + m.any(axis=0).nonzero()[0].mean()
            cy = sl[0].start + m.any(axis=1).nonzero()[0].mean()
            out.append((cx, cy, float(r["dE"]), float(r["dN"]), float(r["dZ"]), pid))
    else:
        for _, r in df_shift.iterrows():
            pid = int(r["Block_ID"])
            x, y, w, h = partitions[pid]
            out.append((x + w/2.0, y + h/2.0, float(r["dE"]), float(r["dN"]),
                        float(r["dZ"]), pid))
    return out


def _sph_gamma(h, a):
    r = np.asarray(h, float) / a
    return np.where(r < 1.0, 1.5*r - 0.5*r**3, 1.0)


def _kriging_on_grid(cx, cy, v, H, W, nugget, sill, rng, grid_step=8, k=25, chunk=2000):
    """普通克里金（移动邻域 k 个控制点），返回粗网格值。"""
    from scipy.spatial import cKDTree
    ys = np.arange(0, H, grid_step); xs = np.arange(0, W, grid_step)
    Xs, Ys = np.meshgrid(xs, ys)
    qx = Xs.ravel(); qy = Ys.ravel()
    k = min(k, len(cx))
    _, idx = cKDTree(np.c_[cx, cy]).query(np.c_[qx, qy], k=k)
    out = np.empty(qx.size)
    cov = sill - nugget
    for st in range(0, qx.size, chunk):
        ii = idx[st:st+chunk]
        m = ii.shape[0]
        px = cx[ii]; py = cy[ii]; vv = v[ii]            # (m, k)
        dx = px[:, :, None] - px[:, None, :]
        dy = py[:, :, None] - py[:, None, :]
        G = nugget + cov*_sph_gamma(np.hypot(dx, dy), rng)   # (m, k, k)
        di = np.arange(k)
        G[:, di, di] = 0.0
        b = nugget + cov*_sph_gamma(np.hypot(px - qx[st:st+chunk, None],
                                             py - qy[st:st+chunk, None]), rng)
        A = np.zeros((m, k+1, k+1))
        A[:, :k, :k] = G
        A[:, k, :k] = 1.0
        A[:, :k, k] = 1.0
        rhs = np.concatenate([b, np.ones((m, 1))], axis=1)[..., None]
        try:
            w = np.linalg.solve(A, rhs)[..., 0]
        except np.linalg.LinAlgError:
            w = np.concatenate([np.full((m, k), 1.0/k), np.zeros((m, 1))], axis=1)
        out[st:st+m] = np.einsum("mk,mk->m", w[:, :k], vv)
    return out.reshape(Xs.shape)


def fit_offset_field(df_shift, partitions, shape=None, method="tps", smooth=0.1,
                     grid_step=4, robust_clip=5.0, variogram=None, krige_k=25,
                     clip_to_data=True):
    """把各块偏移拟合为连续场。

    返回 dict(e=, n=, z=)，三个 (H, W) 栅格（在 1/grid_step 网格上求值后双线性放大）。
    robust_clip: 控制点超出 |median|+k·NMAD 的视为离群，先剔除（防止 TPS 被个别块带飞）。
    """
    from scipy.interpolate import Rbf
    from scipy import ndimage as ndi
    if shape is None:
        if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
            shape = partitions.shape
        else:
            shape = (max(y+h for (x, y, w, h) in partitions),
                     max(x+w for (x, y, w, h) in partitions))
    H, W = shape
    pts = block_control_points(df_shift, partitions)
    if len(pts) < 5:
        raise ValueError("控制点太少，无法拟合")
    cx = np.array([p[0] for p in pts]); cy = np.array([p[1] for p in pts])
    vals = {"e": np.array([p[2] for p in pts]),
            "n": np.array([p[3] for p in pts]),
            "z": np.array([p[4] for p in pts])}

    keep = np.ones(len(cx), bool)
    for k, v in vals.items():
        med = np.median(v)
        nm = 1.4826*np.median(np.abs(v - med))
        if nm > 0:
            keep &= np.abs(v - med) <= robust_clip*nm
    keep &= np.isfinite(cx) & np.isfinite(cy)
    if keep.sum() < 5:
        keep[:] = True
    cx, cy = cx[keep], cy[keep]
    vals = {k: v[keep] for k, v in vals.items()}
    _lim = {}
    for k, v in vals.items():
        lo, hi = float(np.min(v)), float(np.max(v))
        span = hi - lo if hi > lo else 1.0
        _lim[k] = (lo - 0.5*span, hi + 0.5*span)
    lim = _lim

    out = {}
    if method == "kriging":
        if variogram is None:
            raise ValueError("kriging 需要 variogram=(nugget, sill, range) 或 {e/n/z: (...)}")
        step_k = max(int(grid_step), 8)
        for k, v in vals.items():
            vg = variogram.get(k, variogram) if isinstance(variogram, dict) else variogram
            nug, si, rg = [float(x) for x in vg]
            coarse = _kriging_on_grid(cx, cy, v, H, W, nug, si, rg,
                                      grid_step=step_k, k=krige_k)
            full = ndi.zoom(coarse, (H/coarse.shape[0], W/coarse.shape[1]), order=1)[:H, :W]
            if clip_to_data:
                full = np.clip(full, *lim[k])
            out[k] = full
    else:
        ys = np.arange(0, H, grid_step); xs = np.arange(0, W, grid_step)
        Xs, Ys = np.meshgrid(xs, ys)
        for k, v in vals.items():
            rbf = Rbf(cx, cy, v, function="thin_plate", smooth=smooth)
            coarse = rbf(Xs, Ys)
            full = ndi.zoom(coarse, (H/coarse.shape[0], W/coarse.shape[1]), order=1)[:H, :W]
            if clip_to_data:
                full = np.clip(full, *lim[k])
            out[k] = full
    out["_n_ctrl"] = int(keep.sum())
    out["_method"] = method
    out["_smooth"] = smooth
    return out


def apply_field_correction(dh, slope, aspect, field, valid=None):
    """用连续场校正残差：dh_corr = dh - [tanα(dE sinψ + dN cosψ) + dZ]。"""
    dh_a = _arr(dh)
    slp = np.deg2rad(_arr(slope)); asp = np.deg2rad(_arr(aspect))
    tan_s = np.where(np.tan(slp) < 0.001, 0.001, np.tan(slp))
    corr = tan_s*(field["e"]*np.sin(asp) + field["n"]*np.cos(asp)) + field["z"]
    out = dh_a - corr
    if valid is not None:
        out = np.where(_bool(valid) | ~np.isfinite(out), out, out)
    return out


def visualize_offset_field(field, save_path, dpi=300, figsize=(15, 6),
                           show_points=False, points=None, point_size=4.0,
                           point_color="k", colorbar_label="Offset (m)"):
    """三面板：拟合后的 dE / dN / dZ 连续场。

    show_points: 是否在控制点位置画小圆圈（points=[(x,y),...]）。
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, k, title in zip(axes, ["e", "n", "z"],
                            ["dE field", "dN field", "dZ field"]):
        v = np.asarray(field[k], float)
        vmax = np.nanmax(np.abs(v)) or 1.0
        im = ax.imshow(v, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        if show_points and points is not None and len(points):
            ax.scatter([p[0] for p in points], [p[1] for p in points],
                       s=point_size, facecolors="none", edgecolors=point_color,
                       linewidths=0.4, zorder=3)
        ax.set_title(title, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        _d = make_axes_locatable(ax)
        _cax = _d.append_axes("right", size="4%", pad=0.08)
        cb = fig.colorbar(im, cax=_cax)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=14)
        cb.ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def boundary_jump_stats(corr, partitions):
    """校正场在块边界上的跳变统计。

    返回 dict(boundary_mean, boundary_p99, interior_mean)：
    boundary_* 为相邻像元跨块边界时校正场之差，interior_mean 为块内相邻像元之差。
    若 boundary_mean 接近 interior_mean，说明没有额外断差。
    """
    corr = _arr(corr)
    lab = np.asarray(partitions)
    if lab.shape != corr.shape:
        # 矩形列表（会被 np.asarray 变成 (N,4)）-> 标签图
        H, W = corr.shape
        lab2 = np.zeros((H, W), int)
        for i, (x, y, w, h) in enumerate(partitions, start=1):
            lab2[y:y+h, x:x+w] = i
        lab = lab2
    jh = np.abs(corr[:, :-1] - corr[:, 1:])
    labh = lab[:, :-1] != lab[:, 1:]
    okh = np.isfinite(corr[:, :-1]) & np.isfinite(corr[:, 1:]) & (lab[:, :-1] > 0) & (lab[:, 1:] > 0)
    jv = np.abs(corr[:-1, :] - corr[1:, :])
    labv = lab[:-1, :] != lab[1:, :]
    okv = np.isfinite(corr[:-1, :]) & np.isfinite(corr[1:, :]) & (lab[:-1, :] > 0) & (lab[1:, :] > 0)
    boundary = np.concatenate([jh[okh & labh], jv[okv & labv]])
    interior = np.concatenate([jh[okh & ~labh], jv[okv & ~labv]])
    if boundary.size == 0:
        return dict(boundary_mean=np.nan, boundary_p99=np.nan, interior_mean=np.nan)
    return dict(boundary_mean=float(boundary.mean()),
                boundary_p99=float(np.percentile(boundary, 99)),
                interior_mean=float(interior.mean()))


def visualize_block_offsets_cell20(partitions, df_shift, save_path, scale=50,
                                   show_points=False, point_size=8,
                                   point_color="#1f4e9c", dpi=300, figsize=(10, 6)):
    """复刻 bottom-up notebook cell 20 的分块偏移图。

    左：灰色块边界矩形 + 水平位移矢量（plasma，0–5 m）
    右：各块 dz 以【外接矩形】填充（RdBu_r）
    show_points: 是否在每个块质心画小圆圈（拟合控制点）。
    """
    import matplotlib.patches as patches
    from matplotlib.colors import Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from scipy import ndimage as ndi

    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        H, W = partitions.shape
        sls = ndi.find_objects(partitions)
        bbox = {}
        for rid, sl in enumerate(sls, start=1):
            if sl is None:
                continue
            m = (partitions[sl] == rid)
            if not m.any():
                continue
            x0 = sl[1].start + m.any(axis=0).nonzero()[0].min()
            x1 = sl[1].start + m.any(axis=0).nonzero()[0].max()
            y0 = sl[0].start + m.any(axis=1).nonzero()[0].min()
            y1 = sl[0].start + m.any(axis=1).nonzero()[0].max()
            bbox[rid] = (x0, y0, x1-x0+1, y1-y0+1)
    else:
        bbox = {}
        for i, (x, y, w, h) in enumerate(partitions):
            bbox[i] = (x, y, w, h)
        H = max(y+h for (_, y, _, h) in bbox.values())
        W = max(x+w for (x, _, w, _) in bbox.values())

    dz_map = np.full((H, W), np.nan)
    for _, row in df_shift.iterrows():
        pid = int(row["Block_ID"])
        if pid not in bbox:
            continue
        x, y, w, h = bbox[pid]
        dz_map[y:y+h, x:x+w] = row["dZ"]

    mag_all = np.sqrt(df_shift["dE"]**2 + df_shift["dN"]**2)
    norm_mag = Normalize(vmin=0, vmax=5.0)
    cmap_mag = plt.cm.plasma
    vabs = max(abs(df_shift["dZ"].min()), abs(df_shift["dZ"].max()))
    norm_dz = Normalize(vmin=-vabs, vmax=vabs)

    with plt.rc_context({"font.size": 12}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
        for ax in (ax1, ax2):
            ax.set_facecolor("#f7f7f7")
            ax.set_xlim(0, W); ax.set_ylim(H, 0)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])

        for _, row in df_shift.iterrows():
            pid = int(row["Block_ID"])
            if pid not in bbox:
                continue
            x, y, w, h = bbox[pid]
            ax1.add_patch(patches.Rectangle((x, y), w, h, linewidth=0.8,
                                            edgecolor="#808080", facecolor="none",
                                            alpha=0.6, zorder=2))
            cx, cy = x + w/2.0, y + h/2.0
            mag = np.hypot(row["dE"], row["dN"])
            ax1.arrow(cx, cy, row["dE"]*scale, row["dN"]*scale, head_width=W/100,
                      color=cmap_mag(norm_mag(mag)), length_includes_head=True, zorder=3)
            if show_points:
                ax1.plot(cx, cy, "o", ms=point_size, mfc="none",
                         mec=point_color, mew=1.0, zorder=4)

        im_dz = ax2.imshow(dz_map, cmap=plt.cm.RdBu_r, norm=norm_dz, zorder=1)
        if show_points:
            xs = [bbox[int(r["Block_ID"])][0] + bbox[int(r["Block_ID"])][2]/2.0
                  for _, r in df_shift.iterrows() if int(r["Block_ID"]) in bbox]
            ys = [bbox[int(r["Block_ID"])][1] + bbox[int(r["Block_ID"])][3]/2.0
                  for _, r in df_shift.iterrows() if int(r["Block_ID"]) in bbox]
            ax2.plot(xs, ys, "o", ms=point_size, mfc="none", mec="k", mew=0.8, zorder=4)

        def _cb(mappable, ax, label):
            d = make_axes_locatable(ax)
            cax = d.append_axes("right", size="5%", pad=0.1)
            cb = plt.colorbar(mappable, cax=cax)
            if label:
                cb.set_label(label, fontsize=16)
            cb.ax.tick_params(labelsize=14)

        _cb(plt.cm.ScalarMappable(norm=norm_mag, cmap=cmap_mag), ax1,
            "Horizontal Shift (meters)")
        _cb(im_dz, ax2, "Vertical Bias dz (meters)")
        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)


def apply_smooth_field_correction(ref, sec, slope, aspect, df_shift, partitions,
                                  shape=None, method="tps", smooth=0.1, variogram=None):
    """一步完成「分块偏移 → 平滑场 → 全局校正」。

    method="tps"      : 薄板样条，smooth 为平滑强度；
    method="kriging"  : 普通克里金，variogram=(nugget, sill, range) 由半变异函数拟合得到。
    返回 (field, dh_corrected)。
    """
    field = fit_offset_field(df_shift, partitions, shape, method=method,
                             smooth=smooth, variogram=variogram)
    dh = apply_field_correction(ref - sec, slope, aspect, field)
    return field, dh


def visualize_blockwise_offsets_3panel(partitions, df_shift, save_path, dpi=300,
                                       figsize=(15, 10), colorbar_label="Offset (m)"):
    """复刻 bottom-up notebook cell 20 的三面板图：dx / dy / dz（逐块）。

    每个面板把该块的偏移值铺满块的区域掩膜，RdBu_r，colorbar 标 Offset (m)。
    """
    from scipy import ndimage as ndi
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        H, W = partitions.shape
        masks = {}
        for rid, sl in enumerate(ndi.find_objects(partitions), start=1):
            if sl is not None:
                m = np.zeros((H, W), bool)
                m[sl] = (partitions[sl] == rid)
                masks[rid] = m
    else:
        H = max(y+h for (x, y, w, h) in partitions)
        W = max(x+w for (x, y, w, h) in partitions)
        masks = {}
        for i, (x, y, w, h) in enumerate(partitions):
            m = np.zeros((H, W), bool)
            m[y:y+h, x:x+w] = True
            masks[i+1] = m

    maps = {}
    for col, key in [("dE", "dx"), ("dN", "dy"), ("dZ", "dz")]:
        arr = np.full((H, W), np.nan)
        for _, row in df_shift.iterrows():
            pid = int(row["Block_ID"])
            if pid in masks:
                arr[masks[pid]] = row[col]
        maps[key] = arr

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, key, title in zip(axes, ["dx", "dy", "dz"],
                              ["dx (per block)", "dy (per block)", "dz (per block)"]):
        v = maps[key]
        vmax = np.nanmax(np.abs(v)) or 1.0
        im = ax.imshow(v, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        _d = make_axes_locatable(ax)
        _cax = _d.append_axes("right", size="4%", pad=0.08)
        cb = fig.colorbar(im, cax=_cax)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=14)
        cb.ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def variogram_from_points(cx, cy, values, n_bins=12, max_frac=0.5):
    """由控制点上的偏移值拟合变差函数（球状模型），返回 (nugget, sill, range)。

    与「残差的半变异函数」不同：这里刻画的是【偏移场本身】的空间结构。
    """
    from scipy.optimize import least_squares
    cx = np.asarray(cx, float); cy = np.asarray(cy, float)
    v = np.asarray(values, float)
    n = v.size
    iu = np.triu_indices(n, 1)
    d = np.hypot(cx[:, None]-cx[None, :], cy[:, None]-cy[None, :])[iu]
    g = 0.5*(v[:, None]-v[None, :])**2
    g = g[iu]
    keep = np.isfinite(d) & np.isfinite(g) & (d > 0)
    d, g = d[keep], g[keep]
    if d.size < 50:
        return (0.0, float(np.var(v)) + 1e-9, float(np.median(d) if d.size else 1.0))
    dmax = np.percentile(d, 100*max_frac)
    edges = np.linspace(0, dmax, n_bins+1)
    lags, gams = [], []
    for i in range(n_bins):
        m = (d >= edges[i]) & (d < edges[i+1])
        if m.sum() >= 20:
            lags.append(0.5*(edges[i]+edges[i+1])); gams.append(g[m].mean())
    lags = np.asarray(lags); gams = np.asarray(gams)
    if lags.size < 4:
        return (0.0, float(np.var(v)) + 1e-9, float(dmax))

    def sph(h, c0, c1, a):
        r = np.asarray(h, float)/a
        return c0 + c1*np.where(r < 1.0, 1.5*r - 0.5*r**3, 1.0)

    vmax = float(np.nanmax(gams))
    best = None
    for a0 in (dmax*0.2, dmax*0.5, dmax):
        for cf in (0.05, 0.2):
            p0 = [gams[0]*cf, max(vmax - gams[0]*cf, 1e-9), a0]
            try:
                sol = least_squares(lambda p: sph(lags, *p) - gams, p0,
                                    bounds=([0, 0, 1e-3], [vmax*1.5, vmax*2, dmax*3]))
            except Exception:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
    if best is None:
        return (0.0, vmax, float(dmax))
    c0, c1, a = [float(x) for x in best.x]
    return (c0, c0+c1, a)


def build_offset_field(df_shift, partitions, shape=None, method="tps", smooth=0.1,
                       residual_variogram=None):
    """统一入口：构建连续偏移场。

    method:
      "tps"              薄板样条（smooth 控制平滑强度）
      "kriging_residual" 普通克里金，变差函数来自【残差】半变异函数
                         residual_variogram=(nugget, sill, range)
      "kriging_offset"   普通克里金，变差函数由【429 个偏移值】直接拟合（推荐）
    """
    if method == "tps":
        return fit_offset_field(df_shift, partitions, shape, method="tps", smooth=smooth)

    pts = block_control_points(df_shift, partitions)
    cx = np.array([p[0] for p in pts], float)
    cy = np.array([p[1] for p in pts], float)

    if method == "kriging_residual":
        if residual_variogram is None:
            raise ValueError("kriging_residual 需要 residual_variogram=(nugget, sill, range)")
        vg = tuple(float(x) for x in residual_variogram)
    elif method == "kriging_offset":
        vg = {k: variogram_from_points(cx, cy, np.array([p[i] for p in pts], float))
              for k, i in [("e", 2), ("n", 3), ("z", 4)]}
    else:
        raise ValueError(f"未知 method: {method}")
    return fit_offset_field(df_shift, partitions, shape, method="kriging", variogram=vg)


def evaluate_correction(dh_before, dh_after, partitions, valid):
    """统一评价一次校正：残差 + 空间结构 + 边界跳变。

    返回 dict: nmad, mean, median, rmse, nugget, sill, struct, range,
               boundary, boundary_p99, interior
    """
    from metrics import residual_metrics, semivariogram_stats
    m = residual_metrics(dh_after, valid)
    sv = semivariogram_stats(dh_after, valid)
    j = boundary_jump_stats(_arr(dh_before) - _arr(dh_after), partitions)
    return dict(nmad=m["nmad"], mean=m["mean"], median=m["median"], rmse=m["rmse"],
                nugget=sv["nugget"], sill=sv["sill"],
                struct=sv["sill"] - sv["nugget"], range=sv["a1"],
                boundary=j["boundary_mean"], boundary_p99=j["boundary_p99"],
                interior=j["interior_mean"])


def print_metric_table(rows, title=None):
    """按统一格式打印多组 evaluate_correction 的结果。rows: {标签: dict}"""
    labels = list(rows.keys())
    keys = [("nmad", "NMAD"), ("nugget", "nugget"), ("sill", "sill"),
            ("struct", "结构方差"), ("range", "range(px)"),
            ("boundary", "边界跳变"), ("boundary_p99", "边界p99")]
    if title:
        print(title)
    w = max(12, max(len(l) for l in labels) + 2)
    print(f"{'':<12}" + "".join(f"{l:>{w}}" for l in labels))
    for k, name in keys:
        vals = "".join(f"{rows[l][k]:>{w}.3f}" for l in labels)
        print(f"{name:<12}{vals}")
