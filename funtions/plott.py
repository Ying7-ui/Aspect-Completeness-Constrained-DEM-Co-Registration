import numpy as np
from match_info_txt import extract_statistic_value
from matplotlib import cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde


def plot_ice_slope_le90_mask(combined_mask,path,ref=None,glacier_vector=None,dpi=300,figsize=(6, 8),add_legend=False):
    """绘制 0/1 二值掩膜，0 和 1 都显示。"""
    # 0 → 浅蓝（排除），1 → 浅绿（保留）
    colors = [cm.Pastel1.colors[1], cm.Pastel1.colors[2]]
    cmap_binary = mcolors.ListedColormap(colors)

    fig, ax = plt.subplots(figsize=figsize)
    # 关键：只传 vmin/vmax，不传 norm
    combined_mask.plot(
        cmap=cmap_binary,
        vmin=-0.5, vmax=1.5,
        add_cbar=False, ax=ax,
    )

    if ref is not None and glacier_vector is not None:
        glacier_vector.plot(ref, fc="none", ec="k", lw=0.3, ax=ax)

    ax.set_xticks([])
    ax.set_yticks([])

    if add_legend:
        handles = [
            Patch(facecolor=colors[1], edgecolor="k", label="1 = 保留"),
            Patch(facecolor=colors[0], edgecolor="k", label="0 = 排除"),
        ]
        ax.legend(handles=handles, loc="lower right",
                  fontsize=8, framealpha=0.9)

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_NMAD3_diff(diff_dem,slope,path,inlier_mask=None,nmad_factor=3.0,dpi=300,figsize=(6, 8),slope_min=0.1,close=True, verbose=True):
    """
    根据 NMAD 阈值 + 坡度阈值 + 可选 inlier_mask 对 DEM 差值进行掩膜。

    Parameters
    ----------
    diff_dem : xdem.DEM
        DEM 差值对象（含 .data 属性，单位为米）。
    slope : xdem.DEM
        坡度对象（单位为度）。
    inlier_mask : ndarray / masked array / None
        额外需要保留的区域（True = 保留）。
    nmad_factor : float
        阈值倍数，默认 3.0（即 Median ± 3×NMAD）。
    slope_min : float
        最小坡度阈值（度），低于该值的像元被排除，默认 0.5。
    verbose : bool
        是否打印统计信息。

    Returns
    -------
    diff_final : xdem.DEM
        掩膜后的 DEM 差值。
    final_mask : ndarray (bool)
        True = 被排除，False = 保留。
    """
    # 1. 提取统计信息
    info = diff_dem.info(stats=True, verbose=False)
    nmad = extract_statistic_value(info, "NMAD")
    median = extract_statistic_value(info, "Median")
    threshold = nmad_factor * nmad
    lower_limit = median - threshold
    upper_limit = median + threshold
    if verbose:
        print(f"[mask] NMAD={nmad:.2f}, Median={median:.2f}")
        print(f"[mask] {nmad_factor}×NMAD = {threshold:.2f} m")
        print(f"[mask] 保留范围: {lower_limit:.2f} ~ {upper_limit:.2f} m")

    # 2. 读取数值（masked array → NaN 便于统一判断）
    diff_data = np.ma.filled(diff_dem.data, np.nan).astype(np.float64)
    slope_data = np.ma.filled(slope.data, np.nan).astype(np.float64)
    # 3. NMAD 范围判断
    within_range = (diff_data >= lower_limit) & (diff_data <= upper_limit)
    # 4. 坡度判断
    slope_ok = slope_data >= slope_min
    # 5. 合并 + 排除 NaN
    valid = within_range & slope_ok
    valid &= np.isfinite(diff_data)
    valid &= np.isfinite(slope_data)
    # 6. 叠加 inlier_mask
    if inlier_mask is not None:
        if hasattr(inlier_mask, "data"):
            inlier_bool = np.ma.filled(inlier_mask.data, False).astype(bool)
        else:
            inlier_bool = np.asarray(inlier_mask, dtype=bool)
        valid &= inlier_bool
    # 7. 构建最终掩膜并生成 DEM
    final_mask = ~valid
    final_data = np.ma.masked_array(diff_data, mask=final_mask)
    diff_final = diff_dem.copy(new_array=final_data)
    # 8. 统计信息
    if verbose:
        original_valid = int(np.isfinite(diff_data).sum())
        final_valid = int((~final_mask).sum())
        excluded = original_valid - final_valid
        ratio = final_valid / original_valid * 100 if original_valid else 0.0
        print("========== Masking Result ==========")
        print(f"原始有效像元: {original_valid:,}")
        print(f"最终保留像元: {final_valid:,}")
        print(f"排除像元:     {excluded:,}")
        print(f"保留比例:     {ratio:.2f}%")
        print("====================================")
   
    # 9. 绘图
    fig, ax = plt.subplots(figsize=figsize)
    diff_final.plot(cmap="jet", vmin=-60, vmax=60, add_cbar=False, ax=ax)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig) 
    
    return diff_final

def extract_valid_data(data):
    """
    从 xdem.DEM / Raster / ndarray / masked array 中提取有效值。

    返回
    -------
    np.ndarray[float] (1D)
        已剔除 NaN / Inf 的有限值。
    """
    if data is None:
        return np.array([])
    if hasattr(data, "data"):
        data = data.data
    if isinstance(data, np.ma.MaskedArray):
        data = np.ma.filled(data, np.nan)
    arr = np.asarray(data, dtype=np.float64).flatten()
    return arr[np.isfinite(arr)]


