import numpy as np
import geoutils as gu

from match_info_txt import extract_statistic_value


def _to_float_nan(a):
    """
    将栅格 / 掩码数组 / 普通数组统一转为 float ndarray，masked 位置变 NaN。

    支持三种输入：
      - geoutils.Raster / xdem.DEM（有 .data 属性）
      - np.ma.MaskedArray（masked → NaN）
      - 普通 np.ndarray

    返回
    -------
    np.ndarray[float]
        无值区已转为 NaN，可直接用 np.isfinite 判断有效性。
    """
    if hasattr(a, "data") and not isinstance(a, (np.ndarray, np.ma.MaskedArray)):
        a = a.data
    if isinstance(a, np.ma.MaskedArray):
        a = np.ma.filled(a, np.nan)
    return np.asarray(a, dtype=float)


def build_ice_slope_le90_mask(ref,diff_dem,glacier_vector,slope_range=(5.0, 50.0),le90_factor=1.645,verbose=True):
    """
    构建 "非冰川 + 坡度区间 + LE90" 三层综合掩膜。

    筛选逻辑
    --------
    第 1 层（数据有效性）：
        valid_data = isfinite(dh) & isfinite(slope)
        要求差值 DEM 与坡度栅格在同位置都有值。

    第 2 层（空间筛选）：
        spatial_ok = (~冰川) & (slope_range[0] ≤ slope ≤ slope_range[1])
        冰川矢量经 create_mask(ref) 转栅格后取反；
        坡度只保留用户指定区间内的像素。

    第 3 层（统计筛选 / LE90）：
        在 valid_data & spatial_ok 的子集上计算 median 和 NMAD，
        statistical_ok = |dh - median| ≤ le90_factor × NMAD
        默认 le90_factor=1.645，对应 90% 置信区间。

    三层取交集得到最终保留掩膜：
        keep = valid_data & spatial_ok & statistical_ok

    参数
    ----------
    ref : xdem.DEM / geoutils.Raster
        参考 DEM。用于计算坡度，并作为输出掩膜的网格模板。
    diff_dem : xdem.DEM
        高程差（ref - target），必须与 ref 同网格。
    glacier_vector : geoutils.Vector
        冰川矢量。多边形内部的像素会被排除。
    slope_range : tuple of float, 默认 (5.0, 50.0)
        保留坡度的下限与上限（单位：度）。
    le90_factor : float, 默认 1.645
        LE90 半宽 = le90_factor × NMAD。1.645 对应正态分布 90% 置信区间。
    verbose : bool, 默认 True
        是否打印三层筛选后的像元数及 LE90 统计量。

    返回
    -------
    keep_raster : geoutils.Raster
        uint8 二值掩膜，底层为 masked array，**不设 nodata**：
            1        → 保留（三层都通过）
            0        → 排除（dh 有值但被某层规则筛掉）
            masked   → 原始 dh 无值（画图时自动空白）
        画图时 0 和 1 都会着色，只有 masked 区域空白。
    dhy : xdem.DEM
        仅经过"数据有效性 + 空间筛选"的中间差值 DEM，
        mask 范围 = ~(valid_data & spatial_ok)。
        供下游做二次统计（如 3×NMAD trim）使用。
    stats : dict
        本次 LE90 使用的统计量：
            {"nmad": float, "median": float, "le90": float}
        le90 = nmad × le90_factor。

    注意
    ----
    1. keep_raster 的 mask 只对应 `~isfinite(dh)`，即只把原始 DEM 无值区
       标记为空白；slope 无值但 dh 有值的像素会显示为 0（排除色），
       而不是空白。若希望 slope 无值也变空白，把输出处的
       `mask=~np.isfinite(dh)` 改为 `mask=~valid_data`。
    2. dhy 的 mask 与 keep_raster 的 mask 范围不同，下游不要混用。
    3. 统计量 median / NMAD 是在第 1、2 层筛选后的子集上计算的，
       不是全局，也不是最终 keep 子集。
    """
    # ---- 读取：masked → NaN ----
    dh    = _to_float_nan(diff_dem)
    slope = _to_float_nan(ref.slope())

    # ---- 第 1 层：数据有效性 ----
    valid_data = np.isfinite(dh) & np.isfinite(slope)
    if verbose:
        print(f"[1/3] 数据有效像元: {int(valid_data.sum()):,}")

    # ---- 第 2 层：空间筛选 ----
    # 冰川掩膜：create_mask 的 True 在多边形内部，取反得"非冰川"
    gm = glacier_vector.create_mask(ref).data
    if np.ma.isMaskedArray(gm):
        gm = np.ma.filled(gm, False)
    not_glacier = ~np.asarray(gm, dtype=bool)

    slope_ok = (slope >= slope_range[0]) & (slope <= slope_range[1])
    spatial_ok = not_glacier & slope_ok
    if verbose:
        print(f"[2/3] 空间筛选后像元: {int((valid_data & spatial_ok).sum()):,}")

    # ---- 第 3 层：LE90 ----
    # 在第 1、2 层筛选后的子集上计算 median / NMAD
    subset = valid_data & spatial_ok
    dh_subset = np.ma.masked_array(dh, mask=~subset)
    dhy = diff_dem.copy(new_array=dh_subset)

    info = dhy.info(stats=True, verbose=False)
    nmad   = extract_statistic_value(info, "NMAD")
    median = extract_statistic_value(info, "Median")
    le90 = nmad * le90_factor
    statistical_ok = np.isfinite(dh) & (np.abs(dh - median) <= le90)
    if verbose:
        print(f"[LE90] NMAD={nmad:.4f}, Median={median:.4f}, LE90={le90:.4f}")
        print(f"[3/3] 最终保留像元: "
              f"{int((valid_data & spatial_ok & statistical_ok).sum()):,}")

    # ========== 合并三层 ==========
    keep = valid_data & spatial_ok & statistical_ok

    # ========== 输出：0 = 排除，1 = 保留，mask = 原始无值 ==========
    values = np.ma.masked_array(
        keep.astype(np.uint8),
        mask=~np.isfinite(dh),      # dh 无值 → masked → 画图时空白
    )
    keep_raster = gu.Raster.from_array(
        values,
        transform=ref.transform,
        crs=ref.crs,
    )

    return keep_raster, dhy, {
        "nmad": float(nmad),
        "median": float(median),
        "le90": float(le90),
    }