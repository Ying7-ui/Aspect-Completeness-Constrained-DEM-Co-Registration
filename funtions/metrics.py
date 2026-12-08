"""校正结果的评价指标：残差统计、位移场指标、空间误差结构（半变异函数）。

三类指标：
1. residual_metrics      : mean / median / RMSE / STD / NMAD
2. shift_field_metrics   : coherence（位移场空间连贯性）
                           gap（泛化差距：用邻居位移校正的 NMAD − 用自身位移校正的 NMAD）
                           completeness（坡向合格块占比）
3. semivariogram_stats + plot_semivariograms : 校正前/后残差的半变异函数
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- 工具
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


def _nmad(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    return float(1.4826*np.median(np.abs(v - np.median(v))))


def _bboxes(partitions, shape=None):
    """返回 {id: (x, y, w, h)}（支持矩形列表与标签图）。"""
    if isinstance(partitions, np.ndarray) and partitions.ndim == 2:
        from scipy import ndimage
        out = {}
        for rid, sl in enumerate(ndimage.find_objects(partitions), start=1):
            if sl is not None:
                out[rid] = (sl[1].start, sl[0].start,
                            sl[1].stop-sl[1].start, sl[0].stop-sl[0].start)
        return out
    return {i: tuple(r) for i, r in enumerate(partitions)}


# ---------------------------------------------------------------- 1. 残差指标
def residual_metrics(dh, mask=None, trim_sigma=None):
    """残差统计：n / mean / median / RMSE / STD / NMAD（可选 trim_sigma 截断）。"""
    d = _arr(dh)
    m = np.isfinite(d)
    if mask is not None:
        m &= _bool(mask)
    v = d[m]
    if v.size == 0:
        return dict(n=0, mean=np.nan, median=np.nan, rmse=np.nan,
                    std=np.nan, nmad=np.nan)
    if trim_sigma is not None:
        med = np.median(v); n0 = _nmad(v)
        v = v[np.abs(v - med) <= trim_sigma*n0]
    return dict(n=int(v.size), mean=float(np.mean(v)), median=float(np.median(v)),
                rmse=float(np.sqrt(np.mean(v*v))), std=float(np.std(v)),
                nmad=_nmad(v))


# ---------------------------------------------------------------- 2. 位移场指标
def shift_field_metrics(df_shift, partitions, dh, slope, aspect, valid,
                        balance_thresh=0.25):
    """位移场三个指标。

    coherence    : 相邻块位移的一致性（1=完全一致，0=纯噪声）。
    gap          : 泛化差距，NMAD(用邻居位移校正) − NMAD(用自身位移校正)，越大越不可迁移。
    completeness : 坡向合格（≥2 对向对平衡）的块占比，单位 %。
    """
    dh_a = _arr(dh); slp = np.deg2rad(_arr(slope)); asp = np.deg2rad(_arr(aspect))
    valid_a = _bool(valid)
    tan_s = np.where(np.tan(slp) < 0.001, 0.001, np.tan(slp))

    bbox = _bboxes(partitions, dh_a.shape)
    is_lab = isinstance(partitions, np.ndarray) and partitions.ndim == 2
    rows = []
    for _, r in df_shift.iterrows():
        pid = int(r["Block_ID"])
        if pid not in bbox:
            continue
        x, y, w, h = bbox[pid]
        rows.append((x + w/2, y + h/2, float(r["dE"]), float(r["dN"]), float(r["dZ"]), pid))
    if len(rows) < 5:
        return dict(coherence=np.nan, gap=np.nan, completeness=np.nan, n=len(rows))

    P = np.array([[a, b] for a, b, *_ in rows])
    V = np.array([[c, d] for _, _, c, d, *_ in rows])
    nn = cKDTree(P).query(P, k=2)[1][:, 1]

    cohs = [max(0.0, 1.0 - np.var(V[:, k] - V[nn, k]) / (2*np.var(V[:, k]) + 1e-9))
            for k in range(2)]
    coherence = float(np.mean(cohs))

    own = np.zeros(dh_a.shape); nei = np.zeros(dh_a.shape)
    for i, (_, _, dE, dN, dZ, pid) in enumerate(rows):
        x, y, w, h = bbox[pid]
        reg = (partitions[y:y+h, x:x+w] == pid) if is_lab else np.ones((h, w), bool)
        m = valid_a[y:y+h, x:x+w] & reg
        st = tan_s[y:y+h, x:x+w]; sa = asp[y:y+h, x:x+w]
        own[y:y+h, x:x+w] = np.where(m, st*(dE*np.sin(sa) + dN*np.cos(sa)) + dZ, 0)
        j = nn[i]
        dEn, dNn, dZn = rows[j][2], rows[j][3], rows[j][4]
        nei[y:y+h, x:x+w] = np.where(m, st*(dEn*np.sin(sa) + dNn*np.cos(sa)) + dZn, 0)
    own_nmad = _nmad((dh_a - own)[valid_a])
    nei_nmad = _nmad((dh_a - nei)[valid_a])

    # completeness
    p = t = 0
    for pid, (x, y, w, h) in bbox.items():
        reg = (partitions[y:y+h, x:x+w] == pid) if is_lab else np.ones((h, w), bool)
        m = valid_a[y:y+h, x:x+w] & reg
        if m.sum() < 10:
            continue
        hist = np.histogram(_arr(aspect)[y:y+h, x:x+w][m], bins=8, range=(0, 360))[0]
        n1, n2 = hist[:4], hist[4:]
        s = n1 + n2
        okcnt = int(((s > 0) & (np.abs(n1-n2)/np.maximum(s, 1e-9) <= balance_thresh)).sum())
        t += 1; p += int(okcnt >= 2)
    return dict(coherence=coherence, gap=float(nei_nmad - own_nmad),
                completeness=100.0*p/max(t, 1), n=len(rows),
                own_nmad=float(own_nmad), nei_nmad=float(nei_nmad))


# ---------------------------------------------------------------- 3. 半变异函数
def _spherical(h, a):
    r = np.asarray(h, float)/a
    return np.where(r < 1.0, 1.5*r - 0.5*r**3, 1.0)


def _model(h, c0, c1, a1, c2, a2):
    return c0 + c1*_spherical(h, a1) + c2*_spherical(h, a2)


LAG_CANDIDATES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)


def lags_upto(max_lag):
    """返回不超过 max_lag 的标准 lag 序列。"""
    return tuple(l for l in LAG_CANDIDATES if l <= int(max_lag))


def semivariogram_stats(residual, mask, lags=None, max_lag=96, model="spherical",
                        nsample=40000, seed=0, trim=3.0):
    """实验半变异函数 + 双层球状模型拟合，返回 nugget / sill / 变程。"""
    if lags is None:
        lags = lags_upto(max_lag)
    lags = tuple(lags)
    res = _arr(residual); mask = _bool(mask)
    H, W = res.shape
    v0 = res[mask]; v0 = v0[np.isfinite(v0)]
    if v0.size == 0:
        raise ValueError("no valid pixels")
    med = np.median(v0); sd = 1.4826*np.median(np.abs(v0 - med))
    good = mask & np.isfinite(res) & (np.abs(res - med) <= trim*sd)
    ys, xs = np.where(good)
    rng = np.random.default_rng(seed)
    if len(ys) > nsample:
        idx = rng.choice(len(ys), nsample, replace=False)
        ys, xs = ys[idx], xs[idx]

    gammas = []
    for h in lags:
        okx = (xs + h < W) & good[ys, np.minimum(xs+h, W-1)]
        dx = res[ys[okx], xs[okx]+h] - res[ys[okx], xs[okx]]
        oky = (ys + h < H) & good[np.minimum(ys+h, H-1), xs]
        dy = res[ys[oky]+h, xs[oky]] - res[ys[oky], xs[oky]]
        d = np.concatenate([dx, dy])
        gammas.append(0.5*np.mean(d*d) if d.size else np.nan)
    lags = np.asarray(lags, float); gammas = np.asarray(gammas, float)

    ok = np.isfinite(gammas) & (lags > 0)
    nugget = sill = a1 = np.nan
    _fit = None
    c_short = c_long = np.nan      # 短程/长程结构方差
    a_short = a_long = np.nan      # 短程/长程变程
    fit_rmse = np.nan
    if ok.sum() >= 4:
        lg = lags[ok]; gm = gammas[ok]
        vmax = float(np.nanmax(gm))
        if model == "nested":
            def _f(h, c0, c1, a1_, c2, a2_):
                hh = np.asarray(h, float)
                return c0 + c1*_spherical(hh, a1_) + c2*_spherical(hh, a2_)
            scale = 1.0
            best = None
            for a10 in (2.0, 4.0, 8.0, 16.0):
                for a20 in (32.0, 64.0, 128.0, 256.0):
                    for cf in (0.1, 0.3):
                        p0 = [gm[0]*cf, (vmax - gm[0]*cf)*0.7, a10,
                              (vmax - gm[0]*cf)*0.3, a20]
                        lb = [0, 0, 1e-3, 0, 1e-3]
                        ub = [vmax, vmax*2, lg.max()*3, vmax*2, lg.max()*20]
                        try:
                            sol = least_squares(lambda p: _f(lg, *p) - gm, p0, bounds=(lb, ub))
                        except Exception:
                            continue
                        if best is None or sol.cost < best.cost:
                            best = sol
            if best is not None:
                c0, c1_, a1_, c2_, a2_ = [float(v) for v in best.x]
                nugget, sill, a1 = c0, c0 + c1_ + c2_, a2_
                c_short, a_short = c1_, a1_
                c_long, a_long = c2_, a2_
                _fit = dict(c0=c0, c1=c1_, a1=a1_, c2=c2_, a2=a2_)
                fit_rmse = float(np.sqrt(np.mean((_f(lg, *best.x) - gm)**2)))
        elif model == "exponential":
            def _f(h, c0, c1, a):
                return c0 + c1*(1.0 - np.exp(-np.asarray(h, float)/a))
            scale = 3.0            # 指数模型的有效变程 = 3a
        else:
            def _f(h, c0, c1, a):
                return c0 + c1 * _spherical(h, a)
            scale = 1.0
        if model == "nested":
            pass
        best = best if model == "nested" else None
        for a0 in ((2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0) if model != "nested" else ()):
            for cf in (0.05, 0.2, 0.4):
                p0 = [gm[0]*cf, max(vmax - gm[0]*cf, 1e-6), min(a0, 5*lg.max())]
                try:
                    sol = least_squares(lambda p: _f(lg, *p) - gm, p0,
                                        bounds=([0, 0, 1e-3], [vmax, vmax*2, 20*lg.max()]))
                except Exception:
                    continue
                if best is None or sol.cost < best.cost:
                    best = sol
        if model != "nested" and best is not None:
            nugget, c1, a1 = [float(v) for v in best.x]
            sill = nugget + c1
            c_short, a_short = c1, a1
            _fit = dict(c0=nugget, c1=c1, a1=a1)
            a1 = a1 * scale
            fit_rmse = float(np.sqrt(np.mean((_f(lg, *best.x) - gm)**2)))
    return dict(lags=lags, gamma=gammas, nugget=float(nugget), sill=float(sill),
                a1=float(a1), model=model, fit_rmse=float(fit_rmse),
                c_short=float(c_short), a_short=float(a_short),
                c_long=float(c_long), a_long=float(a_long), fit=_fit)


def plot_semivariograms(before, after, save_path, dpi=300, figsize=(6, 4.5), title=None):
    """校正前/后残差的半变异函数对比图。before/after 为 semivariogram_stats 的返回。"""
    fig, ax = plt.subplots(figsize=figsize)
    for sv, c, lab in [(before, "#999999", "Before"), (after, "#d62728", "After")]:
        ax.plot(sv["lags"], sv["gamma"], "o-", color=c, lw=1.5, ms=4, label=lab)
        if np.isfinite(sv["sill"]):
            ax.axhline(sv["sill"], color=c, ls=":", lw=1, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Lag (pixels)", fontsize=11)
    ax.set_ylabel("Semivariance (m²)", fontsize=11)
    ax.set_title(title if title else "Spatial error structure", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_semivariograms_multi(series, save_path, dpi=300, figsize=(9.6, 4.4),
                              colors=None, equal_spacing=True, linestyles=None,
                              show_fit=True, title=None, legend=True):
    """多条半变异函数曲线画在一张图。

    series : dict，{标签: semivariogram_stats 的返回}
    equal_spacing : True 时横轴用等间距位置（0,1,2,...）并标真实 lag 值，
                    解决 lag 不等距（1,2,3,4,6,8,12,16,24,32,48,64）时的挤堆问题。
    """
    labels = list(series.keys())
    if linestyles is None:
        linestyles = {}
    elif not isinstance(linestyles, dict):
        linestyles = {l: linestyles[i % len(linestyles)] for i, l in enumerate(labels)}
    lags = np.asarray(next(iter(series.values()))["lags"], float)
    x = np.arange(len(lags)) if equal_spacing else lags
    if colors is None:
        colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

    fig, ax = plt.subplots(figsize=figsize)
    for i, lab in enumerate(labels):
        sv = series[lab]
        c = colors.get(lab, "#000000") if isinstance(colors, dict) else colors[i % len(colors)]
        ls = linestyles.get(lab, "-")
        ax.plot(x, sv["gamma"], marker="o", ls=ls, color=c, lw=1.6, ms=4.0, label=lab)
        if show_fit:
            yc = model_curve(sv, lags)
            if yc is not None:
                ax.plot(x, yc, ls=":", color=c, lw=1.0, alpha=0.75, zorder=1)
        if np.isfinite(sv["sill"]):
            ax.axhline(sv["sill"], color=c, ls=":", lw=0.9, alpha=0.5)

    if equal_spacing:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(l)}" if float(l).is_integer() else f"{l:.0f}" for l in lags])
    ax.set_xlabel("Lag (pixels)", fontsize=11)
    ax.set_ylabel("Semivariance (m²)", fontsize=11)
    if title is None:
        models = {sv.get("model") for sv in series.values() if sv.get("model")}
        title = "Spatial error structure"
        if models:
            title += f"  (model={', '.join(sorted(models))})"
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def model_curve(sv, h):
    """用 semivariogram_stats 的拟合参数重建模型曲线。"""
    f = sv.get("fit")
    if not f:
        return None
    h = np.asarray(h, float)
    m = sv.get("model", "spherical")
    if m == "nested":
        return f["c0"] + f["c1"]*_spherical(h, f["a1"]) + f["c2"]*_spherical(h, f["a2"])
    if m == "exponential":
        return f["c0"] + f["c1"]*(1.0 - np.exp(-h/max(f["a1"], 1e-9)))
    return f["c0"] + f["c1"]*_spherical(h, f["a1"])
