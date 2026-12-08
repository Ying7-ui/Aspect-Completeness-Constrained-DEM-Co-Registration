"""逐分区 Nuth & Kääb 迭代校正 + 偏差图绘制。

对应 Standard_quadtree_correction.ipynb 的 cell 6（校正）与 cell 10（偏差图）。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _as_float(x):
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, np.nan)
    return np.asarray(x, dtype=float).squeeze()


def _as_bool(x):
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, False)
    return np.asarray(x).astype(bool).squeeze()


def _region_masks(partitions, shape):
    """把分区（矩形列表或标签图）转成 [(id, bool_mask), ...]。"""
    H, W = shape
    out = []
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        lab = partitions
        slices = {}
        from scipy import ndimage
        for rid, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            slices[rid] = sl
        for rid in np.unique(lab):
            rid = int(rid)
            if rid <= 0:
                continue
            sl = slices.get(rid)
            if sl is None:
                continue
            m = np.zeros((H, W), bool)
            m[sl] = (lab[sl] == rid)
            out.append((rid, m))
    else:
        for i, (x, y, w, h) in enumerate(partitions):
            m = np.zeros((H, W), bool)
            m[y:y+h, x:x+w] = True
            out.append((i, m))
    return out


def apply_partition_correction(ref, sec, slope, aspect, partitions, valid,
                               stop_threshold_px=0.03, max_iter=15, min_valid_px=20,
                               pixel_res=1.0):
    """逐分区迭代 Nuth & Kääb 偏移求解并校正残差。

    参数
    ----
    ref, sec      : 参考/待配准 DEM（xdem.DEM 或 ndarray）
    slope, aspect : 坡度、坡向（同上，aspect 单位度）
    partitions    : [(x,y,w,h), ...] 或二维标签图
    valid         : 稳定区掩膜（True=有效）

    返回
    ----
    df_stats : DataFrame(Block_ID, dE, dN, dZ, Iter, Total_Mag_px)
    dh_corr  : (H, W) float，逐块校正后的残差（未参与拟合的像素保持原值）
    """
    ref_a = _as_float(ref); sec_a = _as_float(sec)
    slope_a = _as_float(slope); asp_a = _as_float(aspect)
    valid_a = _as_bool(valid)
    H, W = ref_a.shape

    dh = ref_a - sec_a
    slp_rad = np.deg2rad(slope_a)
    asp_rad = np.deg2rad(asp_a)
    tan_s = np.tan(slp_rad)
    tan_s = np.where(tan_s < 0.001, 0.001, tan_s)
    ok = valid_a & np.isfinite(dh)

    dh_corr = dh.copy()
    rows = []
    for pid, mask in _region_masks(partitions, (H, W)):
        sel = mask & ok
        if int(sel.sum()) < min_valid_px:
            continue
        sub_dh = dh[sel].astype(float)
        sub_tan = tan_s[sel]; sub_asp = asp_rad[sel]
        acc_de = acc_dn = acc_dz = 0.0
        it = 0
        for it in range(max_iter):
            A = np.vstack([np.sin(sub_asp)*sub_tan,
                           np.cos(sub_asp)*sub_tan,
                           np.ones_like(sub_dh)]).T
            try:
                x, *_ = np.linalg.lstsq(A, sub_dh, rcond=None)
            except Exception:
                break
            dE, dN, dZ = float(x[0]), float(x[1]), float(x[2])
            acc_de += dE; acc_dn += dN; acc_dz += dZ
            sub_dh = sub_dh - (sub_tan*(dE*np.sin(sub_asp) + dN*np.cos(sub_asp)) + dZ)
            if np.hypot(dE, dN)/pixel_res < stop_threshold_px:
                break
        rows.append({"Block_ID": pid, "dE": acc_de, "dN": acc_dn, "dZ": acc_dz,
                     "Iter": it+1, "Total_Mag_px": np.hypot(acc_de, acc_dn)/pixel_res})
        # 把该块的校正量作用到整块（含无效像素，保持视觉连续）
        corr = tan_s*(acc_de*np.sin(asp_rad) + acc_dn*np.cos(asp_rad)) + acc_dz
        dh_corr[mask] = dh[mask] - corr[mask]

    return pd.DataFrame(rows), dh_corr


def nmad_mask(dh, factor=3.0):
    """按 factor×NMAD 掩膜（复刻 cell 10 的 3×NMAD 逻辑）。"""
    d = np.asarray(dh, float)
    v = d[np.isfinite(d)]
    if v.size == 0:
        return np.zeros_like(d, bool), np.nan, np.nan
    med = float(np.median(v))
    nmad = float(1.4826*np.median(np.abs(v - med)))
    return np.abs(d - med) <= factor*nmad, med, nmad


def plot_corrected_deviation(dh_corr, save_path, vmin=-60, vmax=60, factor=3.0,
                             dpi=300, figsize=(5, 6), mask=None,
                             slope=None, slope_min=0.1,
                             show_points=False, points=None, point_size=2.0,
                             point_color="k", add_colorbar=True,
                             colorbar_label="Elevation difference (m)"):
    """偏差图：复刻 Global_correction.ipynb 的 plot_NMAD3_diff 口径。

    保留条件（与 plot_NMAD3_diff 一致）：
        |dh - median| <= factor×NMAD  且  slope >= slope_min  且  mask 为 True。
    NMAD 与 median 由【全部有效像元】统计（不是子集），再逐像素筛选。

    mask        : 额外保留掩膜（True=保留），通常传入
                  build_ice_slope_le90_mask(..., slope_range=(0.1, 90), le90_factor=3.0)
                  的结果，即「非冰川 + 坡度 + 3NMAD」。
    show_points : 是否叠加控制点小圆圈。
    add_colorbar: 是否加 colorbar（label 由 colorbar_label 指定）。
    返回 (median, nmad)。
    """
    d = _as_float(dh_corr)
    fin = np.isfinite(d)
    v = d[fin]
    if v.size == 0:
        med, nmad = np.nan, np.nan
    else:
        med = float(np.median(v))
        nmad = float(1.4826*np.median(np.abs(v - med)))

    keep = fin
    if np.isfinite(nmad) and nmad > 0:
        keep &= np.abs(d - med) <= factor*nmad
    if slope is not None:
        keep &= (_as_float(slope) >= slope_min)
    if mask is not None:
        keep &= _as_bool(mask)

    data = np.where(keep, d, np.nan)
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("white")
    im = ax.imshow(data, cmap="jet", vmin=vmin, vmax=vmax)
    if show_points and points is not None and len(points):
        ax.scatter([p[0] for p in points], [p[1] for p in points],
                   s=point_size, facecolors="none", edgecolors=point_color,
                   linewidths=0.5, zorder=3)
    if add_colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        if colorbar_label:
            cb.set_label(colorbar_label, fontsize=11)
        cb.ax.tick_params(labelsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return med, nmad


def nmad_mask(dh, factor=3.0):
    """按 factor×NMAD 掩膜（复刻 cell 10 的 3×NMAD 逻辑）。"""
    d = np.asarray(dh, float)
    v = d[np.isfinite(d)]
    if v.size == 0:
        return np.zeros_like(d, bool), np.nan, np.nan
    med = float(np.median(v))
    nmad = float(1.4826*np.median(np.abs(v - med)))
    return np.abs(d - med) <= factor*nmad, med, nmad


def visualize_block_shifts(df_shifts, partitions, save_path, map_shape=None, dpi=300,
                          scale=50, show_points=False, point_size=4.0):
    """各分区偏移量可视化（左：水平位移矢量；右：垂直偏差 dz）。

    scale     : 箭头长度缩放（Alps 数据用 25，ZTS 用 50）。
    show_points: 是否在块质心画小圆圈。
    colorbar 与图框等高（figsize 按数据长宽比设置，避免 equal aspect 压缩坐标轴）。
    """
    import matplotlib.patches as patches
    from matplotlib.colors import Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    df = df_shifts.copy()
    df["Mag_m"] = np.sqrt(df["dE"]**2 + df["dN"]**2)

    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        from scipy import ndimage
        H, W = partitions.shape
        sls = ndimage.find_objects(partitions)
        bbox = {}
        for rid, sl in enumerate(sls, start=1):
            if sl is not None:
                bbox[rid] = (sl[1].start, sl[0].start,
                             sl[1].stop-sl[1].start, sl[0].stop-sl[0].start)
    else:
        bbox = {i: tuple(r) for i, r in enumerate(partitions)}
        if map_shape is None:
            H = max(y+h for (x, y, w, h) in bbox.values())
            W = max(x+w for (x, y, w, h) in bbox.values())
        else:
            H, W = map_shape[-2], map_shape[-1]

    # 按数据长宽比设定画布，保证坐标轴不被 equal aspect 压缩 → colorbar 与图框等高
    ratio = H / max(W, 1)
    pw = 4.2
    ph = pw * ratio
    figsize = (2*pw*1.25 + 0.5, ph + 0.7)

    fs = {"font.family": "serif", "font.serif": ["Times New Roman"],
          "font.size": 14, "axes.unicode_minus": False}
    with plt.rc_context(fs):
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        ax1 = axes[0]
        ax1.add_patch(patches.Rectangle((0, 0), W, H, color="#f5f5f5"))
        norm_mag = Normalize(vmin=0, vmax=max(df["Mag_m"].max(), 1e-9))
        cmap_mag = plt.cm.plasma
        for _, row in df.iterrows():
            pid = int(row["Block_ID"])
            if pid not in bbox:
                continue
            x, y, w, h = bbox[pid]
            de, dn, mag_m = row["dE"], row["dN"], row["Mag_m"]
            ax1.add_patch(patches.Rectangle((x, y), w, h, linewidth=0.5,
                                            edgecolor="gray", facecolor="none", alpha=0.2))
            cx, cy = x + w/2, y + h/2
            if mag_m > 0:
                ax1.arrow(cx, cy, de*scale, dn*scale, head_width=W/80,
                          color=cmap_mag(norm_mag(mag_m)), alpha=0.9)
            if show_points:
                ax1.plot(cx, cy, "o", ms=point_size, mfc="none", mec="k", mew=0.4)
        ax1.set_xlim(0, W); ax1.set_ylim(H, 0); ax1.set_aspect("equal")
        ax1.set_xticks([]); ax1.set_yticks([])
        d1 = make_axes_locatable(ax1)
        c1 = d1.append_axes("right", size="4%", pad=0.08)
        sm1 = plt.cm.ScalarMappable(norm=norm_mag, cmap=cmap_mag); sm1.set_array([])
        cb1 = plt.colorbar(sm1, cax=c1); cb1.set_label("Horizontal Shift (meters)", fontsize=14)
        cb1.ax.tick_params(labelsize=12)

        ax2 = axes[1]
        ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([])
        v_max = max(abs(df["dZ"].min()), abs(df["dZ"].max()), 1e-9)
        norm_dz = Normalize(vmin=-v_max, vmax=v_max)
        cmap_dz = plt.cm.RdBu_r
        for _, row in df.iterrows():
            pid = int(row["Block_ID"])
            if pid not in bbox:
                continue
            x, y, w, h = bbox[pid]
            ax2.add_patch(patches.Rectangle((x, y), w, h, linewidth=0.5,
                                            edgecolor="white",
                                            facecolor=cmap_dz(norm_dz(row["dZ"])), alpha=0.8))
        ax2.set_xlim(0, W); ax2.set_ylim(H, 0)
        d2 = make_axes_locatable(ax2)
        c2 = d2.append_axes("right", size="4%", pad=0.08)
        sm2 = plt.cm.ScalarMappable(norm=norm_dz, cmap=cmap_dz); sm2.set_array([])
        cb2 = plt.colorbar(sm2, cax=c2); cb2.set_label("Vertical Shift (meters)", fontsize=14)
        cb2.ax.tick_params(labelsize=12)
        fig.tight_layout()
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def nmad3_keep_mask(dh, slope, glacier_mask=None, slope_min=0.1, factor=3.0):
    """复刻 Global_correction.ipynb 的 plot_NMAD3_diff 掩膜口径。

    keep = |dh − median| ≤ factor×NMAD  且  slope ≥ slope_min  且  非冰川。
    NMAD 与 median 由全部有效像元统计。

    返回 (keep, median, nmad)。
    """
    d = _as_float(dh)
    v = d[np.isfinite(d)]
    if v.size == 0:
        return np.zeros_like(d, bool), np.nan, np.nan
    med = float(np.median(v))
    nmad = float(1.4826*np.median(np.abs(v - med)))
    keep = np.isfinite(d)
    if nmad > 0:
        keep &= np.abs(d - med) <= factor*nmad
    if slope is not None:
        keep &= _as_float(slope) >= slope_min
    if glacier_mask is not None:
        keep &= ~_as_bool(glacier_mask)
    return keep, med, nmad


def save_dh_tif(dh, template, path, valid=None, nodata=-9999.0):
    """把校正后的 dh 保存为 GeoTIFF（沿用 template 的 CRS / transform / 网格）。

    dh       : (H, W) 校正后残差数组
    template : xdem.DEM / geoutils.Raster（如 diff_before），提供地理参考
    valid    : 可选掩膜（True=有效）；无效像元写成 nodata
    """
    import xdem
    arr = _as_float(dh)
    if valid is not None:
        keep = _as_bool(valid) & np.isfinite(arr)
    else:
        keep = np.isfinite(arr)
    arr = np.where(keep, arr, nodata)
    out = template.copy(new_array=arr)
    try:
        out.set_nodata(nodata)
    except Exception:
        pass
    out.to_file(str(path))
    return out
