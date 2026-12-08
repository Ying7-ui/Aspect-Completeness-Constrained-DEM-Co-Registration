import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import matplotlib.font_manager as fm

# 强行加载 Times New Roman
FONT_PATH = "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"
fm.fontManager.addfont(FONT_PATH)
font_name = fm.FontProperties(fname=FONT_PATH).get_name()

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [font_name]
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = font_name
plt.rcParams["mathtext.it"] = f"{font_name}:italic"
plt.rcParams["mathtext.bf"] = f"{font_name}:bold"
plt.rcParams["axes.unicode_minus"] = False 


def extract_valid_data(data):
    if data is None:
        return np.array([])
    if hasattr(data, "data"):
        data = data.data
    if isinstance(data, np.ma.MaskedArray):
        data = np.ma.filled(data, np.nan)
    arr = np.asarray(data, dtype=np.float64).flatten()
    return arr[np.isfinite(arr)]


def plot_fitted_curves_hist(
    dh_g, dh, save_path=None,
    xlim=(-60, 60),
    bins=100, 
    sigma=3, 
    figsize=(3, 4), 
    dpi=300,
    color_global="r", 
    color_local="b",
    close=True,
    ylim_top=None
):
    with plt.rc_context({'font.size': 6}):
        dh_g_flat = extract_valid_data(dh_g)
        dh_flat   = extract_valid_data(dh)
        
        # 1. 直方图与平滑
        counts_dh, edges = np.histogram(dh_flat, bins=bins, range=xlim)
        counts_dh_g, _   = np.histogram(dh_g_flat, bins=bins, range=xlim)
        
        # 保证首尾贴合 -60 和 60
        centers = 0.5 * (edges[:-1] + edges[1:])
        centers[0] = xlim[0]
        centers[-1] = xlim[1]
        
        # 只做高斯平滑，不除以 bin 宽度，直接是像素数量
        y_dh   = gaussian_filter1d(counts_dh.astype(np.float64),   sigma=sigma)
        y_dh_g = gaussian_filter1d(counts_dh_g.astype(np.float64), sigma=sigma)

        # ================= 动态计算 Y 轴量级 =================
        max_y = max(y_dh.max(), y_dh_g.max())
        
        # 根据峰值决定是用 10^5 还是 10^6
        import math
        # 例如 max_y = 250000，exp = 5；max_y = 1700000，exp = 6
        exp = int(math.floor(math.log10(max_y))) 
        
        # 设置上限为峰值的 1.2 倍，留点顶部空白（可由调用方指定，用于同组图共纵轴）
        if ylim_top is None:
            ylim_top = max_y * 1.2
        
        # 设置刻度步长（分成 5 份，取整十的倍数）
        raw_step = ylim_top / 5
        # 例如 raw_step = 50000，化成漂亮的 50000；如果正好是 52000，也能应付
        y_tick_step = round(raw_step, -exp+1) 
        
        if y_tick_step == 0:
            y_tick_step = raw_step # 防止极小值导致 round 成 0
        # =====================================================

        # 2. 绘图
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(centers, y_dh,   color=color_global, linewidth=1)
        ax.plot(centers, y_dh_g, color=color_local,  linewidth=1)

        ax.set_ylim(bottom=0, top=ylim_top)
        y_ticks = np.arange(0, ylim_top, y_tick_step)
        ax.set_yticks(y_ticks)
        
        # 动态除以 10 的 exp 次方，并格式化为一位小数
        ax.set_yticklabels([f"{t / (10**exp):.1f}" for t in y_ticks])
        
        ax.tick_params(axis="both", labelsize=12)
        
        # 左上角动态显示 ×10^exp
        ax.text(0.02, 0.98, rf"$\times 10^{{{exp}}}$", transform=ax.transAxes, fontsize=12, va="top", ha="left")

        ax.set_xlabel("Elevation Difference (m)", fontsize=12)
        ax.set_ylabel("Pixel Count", fontsize=12)

        xticks = [-60, -30, 0, 30, 60]
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(x) for x in xticks])
        
        # 不设 ax.set_xlim()，保留左右自动留白
        plt.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

        if close:
            plt.close(fig)

        return {"fig": fig, "ax": ax, "x": centers}