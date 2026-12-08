import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

def _to_array(x):
    """把 xdem.DEM / geoutils.Raster / MaskedArray / ndarray 统一转成 float ndarray。"""
    if hasattr(x, "data"):
        x = x.data
    if np.ma.isMaskedArray(x):
        x = np.ma.filled(x, np.nan)
    return np.asarray(x, dtype=float)


def visualize_adaptive_results(slope_data, valid_mask, partitions, save_path, dpi=300):
    """先对 slope_data 掩膜，再显示分块结果。

    partitions 支持两种形式：
      - [(x, y, w, h), ...] 矩形列表（标准/坡向四叉树 do_merge=False）
      - 二维整数标签图（aspect_quadtree(do_merge=True) / bottom_up_partition）
    """
    # 标签图自动转交给 visualize_label_map，避免解包报错
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        return visualize_label_map(partitions, slope_data, valid_mask, save_path, dpi=dpi)

    slope_data = _to_array(slope_data)
    valid_mask = np.asarray(np.ma.filled(valid_mask, False) if np.ma.isMaskedArray(valid_mask) else valid_mask).astype(bool)
    fig, ax = plt.subplots(figsize=(5, 6))    
    # --- 3. 显示前掩膜处理 ---
    # 将无效区域设为白色（通过 masked array 实现）
    masked_slope = np.ma.masked_where(~valid_mask, slope_data)
    # 设置背景色为白色
    ax.set_facecolor('white')
    # 绘制底图
    im = ax.imshow(masked_slope, cmap='RdYlGn_r') 
    # 绘制分块边框
    for (x, y, w, h) in partitions:
        rect = patches.Rectangle((x, y), w, h, linewidth=0.6, edgecolor='red', facecolor='none', alpha=0.7)
        ax.add_patch(rect)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")



def _region_outlines(label_map, smooth_iter=3):
    """提取每个分区的轮廓线段（矢量），供描边使用。"""
    from scipy import ndimage
    from skimage.measure import find_contours
    segs = []
    for rid, sl in enumerate(ndimage.find_objects(label_map), start=1):
        if sl is None:
            continue
        m = label_map[sl] == rid
        if not m.any():
            continue
        m = np.pad(m, 3, mode="constant")
        if smooth_iter:
            m = ndimage.binary_closing(m, structure=np.ones((3, 3)), iterations=smooth_iter)
        m = ndimage.binary_fill_holes(m)
        for c in find_contours(m.astype(float), 0.5):
            segs.append(np.column_stack([c[:, 1] - 3 + sl[1].start,
                                         c[:, 0] - 3 + sl[0].start]))
    return segs

def visualize_label_map(label_map, slope_data, valid_mask, save_path, dpi=300,
                        line_color="red", line_width=0.6, line_alpha=0.7,
                        smooth_iter=4):
    """绘制不规则分区标签图，视觉风格与 visualize_adaptive_results 完全一致。

    每个分区的轮廓提取成矢量路径，用 LineCollection 描边（线宽/透明度与
    visualize_adaptive_results 的 patches.Rectangle 一致），不填充、不叠加图像层。

    参数
    ----
    label_map  : 整数标签图 (0=无效, 1..N=分区)
    slope_data : 底图（坡度），xdem.DEM / MaskedArray / ndarray 均可
    valid_mask : 有效区掩膜（True=有效）
    save_path  : 输出路径
    dpi        : 输出分辨率
    """
    import numpy as np
    from scipy import ndimage
    from skimage.measure import find_contours
    from matplotlib.collections import LineCollection

    slope_data = _to_array(slope_data)
    valid_mask = np.asarray(
        np.ma.filled(valid_mask, False) if np.ma.isMaskedArray(valid_mask) else valid_mask
    ).astype(bool)
    label_map = np.asarray(label_map)
    # 标签图若有 0（无效像素/掩膜孔洞），按最近区域填掉再描边，
    # 否则每个空洞的边都会被描出来，在白色区域里长出乱枝。
    if (label_map == 0).any() and (label_map > 0).any():
        _idx = ndimage.distance_transform_edt(label_map == 0, return_distances=False,
                                              return_indices=True)
        label_map = label_map[tuple(_idx)].astype(label_map.dtype, copy=False)

    # 1. 画布与底图（与原函数完全一致）
    fig, ax = plt.subplots(figsize=(5, 6))
    masked_slope = np.ma.masked_where(~valid_mask, slope_data)
    ax.set_facecolor("white")
    ax.imshow(masked_slope, cmap="RdYlGn_r")

    # 2. 逐区域提取轮廓，作为矢量线段收集
    segs = _region_outlines(label_map, smooth_iter)

    # 3. 一次性描边（线宽/透明度与原函数一致）
    if segs:
        ax.add_collection(LineCollection(segs, colors=line_color,
                                         linewidths=line_width, alpha=line_alpha))

    # 4. 坐标轴与保存（与原函数一致）
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ==========================================================================
# 坡向审计（兼容矩形列表 / 标签图），与你 notebook 里的版本输出格式一致
# ==========================================================================
_PAIRS = [(0, 4), (1, 5), (2, 6), (3, 7)]
_PAIR_NAMES = ["N_S", "NE_SW", "E_W", "SE_NW"]


def _audit_one(aspect_vals, balance_threshold, min_pair_frac=0.05, min_pairs=2):
    """单块坡向审计，返回 (is_passed, balanced_count, details)。"""
    total = len(aspect_vals)
    details = ["Fail"] * 4
    if total == 0:
        return False, 0, details
    hist, _ = np.histogram(aspect_vals, bins=8, range=(0, 360))
    balanced = 0
    for idx, (ia, ib) in enumerate(_PAIRS):
        pa, pb = hist[ia], hist[ib]
        s = pa + pb
        if s > total * min_pair_frac and abs(pa - pb) / (s + 1e-6) <= balance_threshold:
            balanced += 1
            details[idx] = "OK"
    return balanced >= min_pairs, balanced, details


def verify_aspect_compliance(partitions, aspect_data, balance_threshold=0.5,
                             valid_mask=None, min_pair_frac=0.0, min_pairs=2,
                             verbose=True):
    """坡向合格审计，返回 DataFrame（列与你 notebook 版本一致）。

    partitions 支持两种形式：
      - [(x, y, w, h), ...] 矩形列表（do_merge=False）
      - 二维整数标签图（do_merge=True / bottom_up_partition）

    valid_mask 为 None 时与你 notebook 一致：只用有限且在 0–360 的坡向像素；
    传入 valid_mask 则只统计有效区内的像素。
    """
    import pandas as pd

    asp = _to_array(aspect_data)
    if valid_mask is None:
        vm = np.ones(asp.shape, bool)
    else:
        vm = np.asarray(np.ma.filled(valid_mask, False)
                        if np.ma.isMaskedArray(valid_mask) or hasattr(valid_mask, "data")
                        else valid_mask).astype(bool)

    rows = []
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        for rid in np.unique(partitions):
            if rid == 0:
                continue
            sel = (partitions == rid) & vm & np.isfinite(asp) & (asp >= 0) & (asp <= 360)
            passed, nb, det = _audit_one(asp[sel], balance_threshold, min_pair_frac, min_pairs)
            ys, xs = np.where(partitions == rid)
            if len(xs) == 0:
                continue
            rows.append({"Patch_ID": int(rid),
                         "X": int(xs.min()), "Y": int(ys.min()),
                         "W": int(xs.max() - xs.min() + 1), "H": int(ys.max() - ys.min() + 1),
                         "Is_Passed": passed, "Balanced_Pairs": nb,
                         **{n: d for n, d in zip(_PAIR_NAMES, det)}})
    else:
        for i, (x, y, w, h) in enumerate(partitions):
            patch = asp[y:y + h, x:x + w]
            sel = vm[y:y + h, x:x + w] & np.isfinite(patch) & (patch >= 0) & (patch <= 360)
            passed, nb, det = _audit_one(patch[sel], balance_threshold, min_pair_frac, min_pairs)
            rows.append({"Patch_ID": i, "X": x, "Y": y, "W": w, "H": h,
                         "Is_Passed": passed, "Balanced_Pairs": nb,
                         **{n: d for n, d in zip(_PAIR_NAMES, det)}})

    df = pd.DataFrame(rows)
    # 标签图审计的结果挂到 attrs 上，visualize_audit_map 会自动取回，
    # 避免退化成“外接矩形”导致重叠混色
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        df.attrs["label_map"] = partitions
    if verbose:
        print("-" * 30)
        print("【坡向审计简报】")
        print(f"合格分区: {int(df['Is_Passed'].sum())} / {len(df)}")
        print(f"合格率: {(df['Is_Passed'].mean() * 100):.2f}%")
        print("-" * 30)
    return df


def _blend_on_white(color, alpha):
    """把颜色按 alpha 与白底预混合，得到不透明色（避免重叠叠加出深浅）。"""
    from matplotlib.colors import to_rgb
    c = np.asarray(to_rgb(color), float)
    return tuple((1.0 - alpha) + alpha * c)


def visualize_audit_map(report_df, map_shape, save_path, label_map=None, dpi=300,
                        pass_color="#7de37d", fail_color="#ed5454",
                        fill_alpha=0.6, edge_color="white", edge_width=0.7):
    """坡向审计图。矩形版逐块画矩形；标签图版按区域填色（均与你 notebook 配色一致）。

    map_shape 可以是 (H, W)，也可以直接传标签图（此时自动识别）。
    """
    # 优先用审计时挂载的标签图，其次用显式传入的，最后才按矩形画
    if label_map is None:
        label_map = getattr(report_df, "attrs", {}).get("label_map")
    if label_map is None and isinstance(map_shape, np.ndarray) and map_shape.ndim == 2:
        label_map = map_shape
    if label_map is not None:
        lab_arr = np.asarray(label_map)
        # 标签图里若有 0（无效像素/掩膜孔洞），按最近区域填掉，保证色块是实心的；
        # 只影响显示，不影响审计统计（统计仍按 valid_mask）。
        if (lab_arr == 0).any() and (lab_arr > 0).any():
            from scipy import ndimage as _nd
            idx = _nd.distance_transform_edt(lab_arr == 0, return_distances=False,
                                             return_indices=True)
            lab_arr = lab_arr[tuple(idx)].astype(lab_arr.dtype, copy=False)
        label_map = lab_arr
        map_shape = label_map.shape
    H, W = map_shape
    c_pass = _blend_on_white(pass_color, fill_alpha)
    c_fail = _blend_on_white(fail_color, fill_alpha)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    with plt.rc_context({"font.size": 16}):
        fig, ax = plt.subplots(figsize=(5, 6))
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_facecolor("white")

        if label_map is not None:
            from matplotlib.colors import to_rgb
            lab = np.asarray(label_map)
            rgba = np.ones((H, W, 4), float)
            rgba[..., 3] = 0.0
            for _, row in report_df.iterrows():
                m = lab == int(row["Patch_ID"])
                if not m.any():
                    continue
                rgba[m, :3] = c_pass if row["Is_Passed"] else c_fail
                rgba[m, 3] = 1.0
            ax.imshow(rgba, interpolation="nearest")
            # 区域分隔用矢量描边，任何 dpi/缩放都连续（像素级白线会被降采样丢掉）
            if edge_width > 0:
                from matplotlib.collections import LineCollection
                segs = _region_outlines(lab, smooth_iter=3)
                if segs:
                    ax.add_collection(LineCollection(segs, colors=edge_color,
                                                     linewidths=edge_width))
        else:
            for _, row in report_df.iterrows():
                f_color = c_pass if row["Is_Passed"] else c_fail
                ax.add_patch(patches.Rectangle(
                    (row["X"], row["Y"]), row["W"], row["H"],
                    linewidth=edge_width, edgecolor=edge_color,
                    facecolor=f_color, alpha=1.0))

        ax.set_xticks([])
        ax.set_yticks([])
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
