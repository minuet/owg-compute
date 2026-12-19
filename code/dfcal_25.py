"""由 25 m 输入地形的坡度-面积曲线联合反推流水 K 和泥石流 k_df（PARAM_AUDIT 13.7）。
在 tif 的指定窗口上块平均成 25 m，D8 + Barnes 填洼测坡度-面积分箱中位数；对每箱解稳态
  E = K·A^m·S + k_df·t_p·S^α·h^β·Θ
得预测坡度，在 A ≥ A_init 的箱上使 log10 坡度的均方根误差最小（网格搜索）。同时报"只有流水"（k_df = 0）的最优，供判定。
运行：.venv/bin/python -I -W ignore planet-generation/microtopography/tools/dfcal_25.py <输出json> <tif> <行,列> <边长m> <地点> [α] [M0,γ] [A_init]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from landlab import RasterModelGrid
from landlab.components import FlowAccumulator

import refine_baseline as rb
from refine_lem import SITES, N_SP, block_mean

Image.MAX_IMAGE_PIXELS = None
# 泥石流参数（PARAM_AUDIT 13.7）
DF = dict(ALPHA=6.0, BETA=1.0, M0=18770.0, GAMMA=0.28, C1=0.135, C2=0.78, RHO=1800.0, G=9.81,
          MU=1500.0, TAUY=1000.0, KW=0.05, BW=0.3, A_INIT=1000.0)
# 搜索范围（13.7：文献 k_df 1e-6～1e-3 两端各外扩一个数量级；K 足够宽）与步长（每十倍 20 档）
LOG_KDF = np.arange(-7.0, -1.999, 0.05)
LOG_K = np.arange(-9.0, -1.999, 0.05)


def df_rate(A, S, kdf, p=DF):
    """泥石流下切速率 m/年（McGuire 2023 式 6、12～17；Θ 逐格局部、下限 0）。A m²，S 无量纲（可为数组）。"""
    A = np.maximum(A, 1.0)
    S = np.maximum(S, 1e-6)
    M = p["M0"] * (1e-6 * A) ** p["GAMMA"]
    Q = p["C1"] * M ** p["C2"]
    w = p["KW"] * A ** p["BW"]
    h = (3.0 * p["MU"] * Q / (p["RHO"] * p["G"] * S * w)) ** (1.0 / 3.0)
    tp = M / Q
    rh = w * h / (w + 2.0 * h)
    tau = p["RHO"] * p["G"] * rh * np.sin(np.arctan(S))
    th = np.clip(1.0 - p["TAUY"] / tau, 0.0, None)
    e = kdf * tp * S ** p["ALPHA"] * h ** p["BETA"] * th   # 直接当作 m/年（文献约定，见 PARAM_AUDIT 13.7 补充）
    return np.where(A >= p["A_INIT"], e, 0.0)


def solve_S(A, E, K, kdf, m, p=DF):
    """稳态坡度：E = K·A^m·S + df_rate(A,S)，对数二分（两项都随 S 单调增）。"""
    lo = np.full(A.shape, -6.0); hi = np.full(A.shape, 1.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        S = 10.0 ** mid
        f = K * A ** m * S ** N_SP + df_rate(A, S, kdf, p) - E
        lo = np.where(f < 0, mid, lo); hi = np.where(f < 0, hi, mid)
    return 10.0 ** (0.5 * (lo + hi))


def slope_area_25(zc):
    g = RasterModelGrid(zc.shape, xy_spacing=float(rb.K))
    g.add_field("topographic__elevation", zc.ravel().copy(), at="node")
    g.set_closed_boundaries_at_grid_edges(False, False, False, False)
    FlowAccumulator(g, flow_director="D8", depression_finder="LakeMapperBarnes", method="D8",
                    redirect_flow_steepest_descent=True).run_one_step()
    A, S = g.at_node["drainage_area"], g.at_node["topographic__steepest_slope"]
    c = (g.status_at_node == g.BC_NODE_IS_CORE) & (S > 0)
    lg = np.log10(A[c])
    edges = np.arange(np.floor(lg.min()), lg.max() + 1e-9, 1.0 / rb.BINS_PER_DECADE)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (lg >= a) & (lg < b)
        if s.sum() >= rb.MIN_SAMPLES:
            out.append((10 ** ((a + b) / 2), float(np.median(S[c][s])), int(s.sum())))
    return np.array(out)


def main():
    out, tif, rc, size, site = sys.argv[1:6]
    p = dict(DF)
    if len(sys.argv) > 6:
        p["ALPHA"] = float(sys.argv[6])
    if len(sys.argv) > 7:
        p["M0"], p["GAMMA"] = (float(v) for v in sys.argv[7].split(","))
    if len(sys.argv) > 8:
        p["A_INIT"] = float(sys.argv[8])
    r, c = (int(v) for v in rc.split(",")); size = int(size)
    E, m = SITES[site]["E"], SITES[site]["THETA"] * N_SP
    z = np.array(Image.open(tif), dtype=np.float32)[r:r + size, c:c + size].astype(np.float64)
    assert z.min() > -1e5, "窗口含 nodata"
    sa = slope_area_25(block_mean(z))
    fit = sa[sa[:, 0] >= p["A_INIT"]]   # 拟合段从泥石流起点开始（PARAM_AUDIT 13.7 补充 2，原为 rb.A_MAX）
    A, Sobs = fit[:, 0], np.log10(fit[:, 1])
    best, best_f = (np.inf, None, None), (np.inf, None)
    for lk in LOG_K:
        rms0 = float(np.sqrt(np.mean((np.log10(solve_S(A, E, 10 ** lk, 0.0, m, p)) - Sobs) ** 2)))
        if rms0 < best_f[0]:
            best_f = (rms0, lk)
        for ld in LOG_KDF:
            rms = float(np.sqrt(np.mean((np.log10(solve_S(A, E, 10 ** lk, 10 ** ld, m, p)) - Sobs) ** 2)))
            if rms < best[0]:
                best = (rms, lk, ld)
    rms, lk, ld = best
    edge = ld <= LOG_KDF[0] + 1e-9 or ld >= LOG_KDF[-1] - 1e-9 or lk <= LOG_K[0] + 1e-9 or lk >= LOG_K[-1] - 1e-9
    gain = 1.0 - rms / best_f[0]
    Spred = solve_S(sa[:, 0], E, 10 ** lk, 10 ** ld, m, p)
    Sfl = solve_S(sa[:, 0], E, 10 ** best_f[1], 0.0, m, p)
    res = dict(site=site, window=[r, c, size], params=p, E=E, m=m, n_fit_bins=int(len(fit)),
               K=10 ** lk, kdf=10 ** ld, rms=rms, K_fluvial_only=10 ** best_f[1], rms_fluvial_only=best_f[0],
               rms_gain=gain, at_edge=bool(edge),
               verdict="可用" if (not edge and gain >= 0.10) else "推不出 k_df（停下汇报）",
               bins=[[float(a), float(s), int(n), float(sp), float(sf)] for (a, s, n), sp, sf in zip(sa, Spred, Sfl)])
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print("%s (%d,%d) %d m：K=%.3g k_df=%.3g rms=%.3f；只有流水 K=%.3g rms=%.3f；改善 %.0f%%；边界 %s → %s" % (
        site, r, c, size, res["K"], res["kdf"], rms, res["K_fluvial_only"], best_f[0], 100 * gain, edge, res["verdict"]))
    for a, s, n, sp, sf in res["bins"]:
        print("  A=%9.0f 实测 %.3f（%d） 泥石流+流水 %.3f 只有流水 %.3f" % (a, s, n, sp, sf))


if __name__ == "__main__":
    main()
