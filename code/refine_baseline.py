"""第 6 步：量"简单插值"离真实 1 m 地形差多少，并给出真实地形各项指标的"正常范围"（同一地区各 1 km 块的最小～最大）。
做法：真实 1 m 激光雷达 → 25×25 块平均成 25 m（模拟第 12 步交来的地块）→ 用插值放回 1 m → 与真实 1 m 比较。
运行：.venv/bin/python -I planet-generation/microtopography/tools/refine_baseline.py <输出json> <名字=tif> [<名字=tif> ...]
指标（检验标准见 HANDOFF_MICROTOPOGRAPHY.md 第 6 步，数值依据见 PARAM_AUDIT 13.2）：
  1 地形功率谱（Perron, Kirchner & Dietrich 2008：去平面趋势、Hann 窗、二维 DFT、按波长径向分箱）；
  2 坡度-汇水面积（Montgomery & Foufoula-Georgiou 1993；Landlab D8 + Barnes 填洼，同 slope_area_real.py），面积 ≤1e4 m² 段；
  3 坡度分布（中心差分梯度的模，10/25/50/75/90 分位）；
  5 切向曲率随汇水面积的变化（每个面积箱的中位数）；
  6 切向曲率超过门槛 0.1 m⁻¹ 的面积比例（Pelletier 2013 的沟谷判据，Clubb 等 2014 在 1 m 激光雷达上对照野外实测验证）。
  5、6 的曲率先用最优维纳滤波去掉微地形噪声（Pelletier 2013，转述自 Clubb 等 2014 式 2），再按 Mitášová & Hofierka 1993（Clubb 式 3）计算。
  第 4 条（块平均回 25 m 与输入一致）只对细化结果有意义，插值按构造满足，这里不算。
真实地形取每个文件最多 N_WIN 个完全有效的 1000×1000 窗口；插值基线只算前 N_CUBIC 个窗口（本机时间限制）。
只测量，不生成、不调参。
"""
import json
import sys
import time

import numpy as np
from PIL import Image
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import curve_fit
from landlab import RasterModelGrid
from landlab.components import FlowAccumulator

Image.MAX_IMAGE_PIXELS = None
K = 25               # 第 12 步输出格距 25 m（PIPELINE 第 12、13 步分工）
W = 1000             # 窗口边长（1 m 格），= 40 个 25 m 格
N_WIN = 10           # 每个文件取的真实窗口数（用户 2026-12-07 定）
N_CUBIC = 3          # 插值基线只算前 3 个窗口（E-1207-H6 已用 3 个；本机 10 分钟限制）
QS = (10, 25, 50, 75, 90)
BINS_PER_DECADE = 5  # 同 slope_area_real.py
MIN_SAMPLES = 30     # 同 slope_area_real.py
A_MAX = 1e4          # 坡度-面积只看到 1e4 m²（25 m 格本身 625 m²；更大面积归第 12 步）
NODATA_BELOW = -1e5  # 3DEP 的 nodata 是 −999999
KT = 0.1             # 切向曲率门槛 m⁻¹（Pelletier 2013 建议值，Clubb 等 2014 第 3.3.2、4.1 节验证）


def windows(z):
    """非重叠网格上完全有效的窗口，按行列顺序，等间隔取 N_WIN 个。"""
    ok = []
    for r in range(0, z.shape[0] - W + 1, W):
        for c in range(0, z.shape[1] - W + 1, W):
            w = z[r:r + W, c:c + W]
            if np.isfinite(w).all() and w.min() > NODATA_BELOW:
                ok.append((r, c))
    if len(ok) <= N_WIN:
        return ok
    return [ok[int(round(i))] for i in np.linspace(0, len(ok) - 1, N_WIN)]


def upsample(z, order):
    """块平均后在块中心用样条插值回 1 m；只返回块中心包围的内部，避免外推。"""
    n = z.shape[0] // K
    zc = z[:n * K, :n * K].reshape(n, K, n, K).mean(axis=(1, 3))
    ctr = np.arange(n) * K + (K - 1) / 2.0
    lo, hi = int(np.ceil(ctr[0])), int(np.floor(ctr[-1]))
    x = np.arange(lo, hi + 1, dtype=float)
    f = RectBivariateSpline(ctr, ctr, zc, kx=order, ky=order, s=0)
    return f(x, x), lo, hi


def slope_q(z):
    gy, gx = np.gradient(z)
    return np.percentile(np.hypot(gx, gy), QS).tolist()


def detrend(z):
    n0, n1 = z.shape
    yy, xx = np.mgrid[0:n0, 0:n1]
    G = np.column_stack([xx.ravel(), yy.ravel(), np.ones(n0 * n1)])
    coef = np.linalg.lstsq(G, z.ravel(), rcond=None)[0]
    t = (G @ coef).reshape(n0, n1)
    return z - t, t


def radial(P, n):
    """二维功率按波长对数分箱平均，返回（波长中心, 平均功率, 每个格点所属箱号）。"""
    f = np.fft.fftfreq(n)
    fr = np.hypot(*np.meshgrid(f, f))
    lw = np.full(fr.shape, np.nan)
    lw[fr > 0] = np.log10(1.0 / fr[fr > 0])
    edges = np.arange(np.log10(2.0), np.log10(n) + 1e-9, 1.0 / BINS_PER_DECADE)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (lw >= a) & (lw < b)
        if s.sum():
            out.append((10 ** ((a + b) / 2), float(P[s].mean())))
    return out, fr


def spectrum(z):
    n = z.shape[0]
    d, _ = detrend(z)
    h = np.hanning(n)
    return radial(np.abs(np.fft.fft2(d * np.outer(h, h))) ** 2, n)[0]


def wiener(z):
    """最优维纳滤波：信号谱取幂律 a·f^-b，噪声谱取常数 c（Clubb 等 2014 式 2 的描述），
    三者用对数功率的最小二乘同时拟合实测径向谱（Press 等《数值方法》13.3 节的做法），不需要人为设定滤波强度。
    为避免周期边界的跳变，先去平面趋势再镜像成 2n×2n。"""
    d, t = detrend(z)
    n = z.shape[0]
    m = np.block([[d, d[:, ::-1]], [d[::-1, :], d[::-1, ::-1]]])
    F = np.fft.fft2(m)
    rad, fr = radial(np.abs(F) ** 2, 2 * n)
    lam = np.array([r[0] for r in rad])
    p = np.array([r[1] for r in rad])
    fit = lambda f, la, b, lc: np.log(np.exp(la) * f ** (-b) + np.exp(lc))
    f = 1.0 / lam
    popt, _ = curve_fit(fit, f, np.log(p), p0=(np.log(p[-1]) + 2 * np.log(f[-1]), 2.0, np.log(p[0])), maxfev=20000)
    la, b, lc = popt
    frs = np.where(fr > 0, fr, np.inf)
    H2 = np.exp(la) * frs ** (-b)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.where(fr > 0, H2 / (H2 + np.exp(lc)), 1.0)
    zf = np.real(np.fft.ifft2(F * phi))[:n, :n] + t
    return zf, {"signal_exponent": float(b), "noise_power": float(np.exp(lc))}


def tangential_curvature(z):
    """Mitášová & Hofierka 1993（Clubb 等 2014 式 3）；正值 = 等高线向上游凸出的沟谷。"""
    zy, zx = np.gradient(z)
    zxy, zxx = np.gradient(zx)
    zyy, _ = np.gradient(zy)
    p = zx ** 2 + zy ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (zxx * zy ** 2 - 2 * zxy * zx * zy + zyy * zx ** 2) / (p * np.sqrt(1 + p))
    k[p == 0] = np.nan
    return k


def flow(z):
    g = RasterModelGrid(z.shape, xy_spacing=1.0)
    g.add_field("topographic__elevation", z[::-1].ravel().copy(), at="node")
    g.set_closed_boundaries_at_grid_edges(False, False, False, False)
    FlowAccumulator(g, flow_director="D8", depression_finder="LakeMapperBarnes", method="D8",
                    redirect_flow_steepest_descent=True, track_lakes=True).run_one_step()
    A = g.at_node["drainage_area"].reshape(z.shape)[::-1]
    S = g.at_node["topographic__steepest_slope"].reshape(z.shape)[::-1]
    core = np.zeros(z.shape, bool)
    core[1:-1, 1:-1] = True
    return A, S, core


def binned(A, v, mask):
    ok = mask & (A > 0) & (A <= A_MAX) & np.isfinite(v)
    lg, vv = np.log10(A[ok]), v[ok]
    edges = np.arange(0.0, np.log10(A_MAX) + 1e-9, 1.0 / BINS_PER_DECADE)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lg >= a) & (lg < b)
        if m.sum() >= MIN_SAMPLES:
            out.append((10 ** ((a + b) / 2), float(np.median(vv[m]))))
    return out


def measure(s):
    A, S, core = flow(s)
    zf, wp = wiener(s)
    kt = tangential_curvature(zf)
    inner = np.isfinite(kt)
    return {"slope_q": slope_q(s), "spectrum": spectrum(s),
            "slope_area": binned(A, S, core & (S > 0)),
            "curv_area": binned(A, kt, core),
            "valley_frac": float((kt[inner] > KT).mean()),
            "wiener": wp}


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    for arg in sys.argv[2:]:
        name, path = arg.split("=", 1)
        z = np.array(Image.open(path), dtype=np.float32)
        ws = windows(z)
        print("%s：%d 个有效窗口 %s（%.0fs）" % (name, len(ws), ws, time.time() - t0), flush=True)
        res[name] = []
        for i, (r, c) in enumerate(ws):
            w = z[r:r + W, c:c + W].astype(np.float64)
            cub, lo, hi = upsample(w, 3)
            real = w[lo:hi + 1, lo:hi + 1]
            rec = {"row": r, "col": c, "relief_m": float(real.max() - real.min()), "real": measure(real)}
            msg = "  窗口 (%d,%d) 起伏 %.0f m，沟谷比例 真实 %.3f" % (r, c, rec["relief_m"], rec["real"]["valley_frac"])
            if i < N_CUBIC:
                rec["cubic"] = measure(cub)
                msg += " 三次 %.3f" % rec["cubic"]["valley_frac"]
            res[name].append(rec)
            print(msg + "（%.0fs）" % (time.time() - t0), flush=True)
        del z
        json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    print("完成 %.0fs" % (time.time() - t0))
