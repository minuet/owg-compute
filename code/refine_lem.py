"""第 6 项步骤 3：用过程模拟把 25 m 地形细化到 1 m（河流下切 + 非线性坡面蠕移），并按 refine_baseline.py 的指标检验。
做法和每个数值的依据见 PARAM_AUDIT 13.3；检验标准见 HANDOFF_MICROTOPOGRAPHY.md 第 6 步。
运行：.venv/bin/python -I planet-generation/microtopography/tools/refine_lem.py <输出前缀> <tif> <地点 oregon|gabilan|tennessee> <K 来源 ksn|dk|df> <窗口序号> <块数NB> <T_MAX年> <种子> <扰动m> [沟头门槛C m²，0=不用] [窗口左上 行,列（代替窗口序号）] [df 时：dfcal_25.py 输出json]
沟头开关（PARAM_AUDIT 13.5，M&FG 1993 式 5）：只在 A·S² > C 的格上算流水下切，其余格只有坡面蠕移。
输出：<前缀>.json（各检查点的指标、块平均误差）、<前缀>_final.npy（最终 1 m 地形，供目测）。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy.interpolate import RectBivariateSpline
from landlab import RasterModelGrid
from landlab.components import FlowAccumulator, FastscapeEroder, LinearDiffuser, TaylorNonLinearDiffuser

import refine_baseline as rb

TV_LAPH = 0.0518  # Tennessee Valley 山顶曲率 |∇²z_h| m⁻¹，hilltop_curv.py 4 个 500 m 子块中位数的中位（PARAM_AUDIT 13.5，E-1212-H1）
# 各地点参数（依据见 PARAM_AUDIT 13.3）。kmode：ksn = K 由 25 m 输入推出（星球上的做法）；dk = 用文献实测的 D/K（只作对照）
SITES = {
    # 俄勒冈海岸山脉：Struble & Roering 2021（E、D、ρs/ρr），Roering 1999（Sc，经 Foufoula-Georgiou 2010 转述），Wobus 2006（θ）
    "oregon": dict(E=1e-4, D=0.5 * 0.003, SC=1.25, THETA=0.45),
    # 加州 Gabilan Mesa：Perron 等 2009 表 1（∇²z_h = −11.8×10⁻³ m⁻¹、D/K = 124 m^(2m+1)、m = 0.35），线性扩散；
    # D 只定时间快慢（稳态形状只取决于 U/D 和 D/K），取 0.003 m²/年；U = −D·∇²z_h
    "gabilan": dict(E=0.003 * 11.8e-3, D=0.003, SC=None, THETA=0.35, DK=124.0),
    # 加州 Tennessee Valley：E = −D·∇²z_h，∇²z_h 由 hilltop_curv.py 在本地激光雷达上实测（PARAM_AUDIT 13.5）；线性扩散，参考凹度 0.45
    "tennessee": dict(E=0.003 * TV_LAPH, D=0.003, SC=None, THETA=0.45),
}
N_SP = 1.0        # 流水功率坡度指数
DT = 100.0        # 主时间步 年
T_CHECK = 1e5     # 检查点间隔 年
K = rb.K          # 25
TOL = 0.01        # 块平均约束容差 m（检验第 4 条 0.1 m 的十分之一）
MAX_ITER = 20     # 约束迭代上限（防死循环；达不到 TOL 会在块平均误差里显示）


def block_mean(z):
    n = z.shape[0] // K
    return z[:n * K, :n * K].reshape(n, K, n, K).mean(axis=(1, 3))


def spline_full(zc, size):
    """过块中心的三次样条，在整个 size×size 方格上取值（边缘 12 m 为外推）。"""
    ctr = np.arange(zc.shape[0]) * K + (K - 1) / 2.0
    x = np.arange(size, dtype=float)
    return RectBivariateSpline(ctr, ctr, zc, kx=3, ky=3, s=0)(x, x)


def ksn_25(zc, THETA):
    """25 m 输入上汇水面积 ≥ A_MAX 的格的 S·A^θ 中位数。"""
    g = RasterModelGrid(zc.shape, xy_spacing=float(K))
    g.add_field("topographic__elevation", zc.ravel().copy(), at="node")
    g.set_closed_boundaries_at_grid_edges(False, False, False, False)
    FlowAccumulator(g, flow_director="D8", depression_finder="LakeMapperBarnes", method="D8",
                    redirect_flow_steepest_descent=True).run_one_step()
    A = g.at_node["drainage_area"]
    S = g.at_node["topographic__steepest_slope"]
    m = g.status_at_node == g.BC_NODE_IS_CORE
    m &= (A >= rb.A_MAX) & (S > 0)
    return float(np.median(S[m] * A[m] ** THETA)), int(m.sum())


def main():
    out, tif, site, kmode, iwin, nb, t_max, seed, noise = sys.argv[1:10]
    iwin, nb, t_max, seed, noise = int(iwin), int(nb), float(t_max), int(seed), float(noise)
    chc = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
    rc = tuple(int(v) for v in sys.argv[11].split(",")) if len(sys.argv) > 11 else None
    P = SITES[site]
    E, D, SC, THETA = P["E"], P["D"], P["SC"], P["THETA"]
    t0 = time.time()
    z = np.array(Image.open(tif), dtype=np.float32)
    r, c = rc if rc else rb.windows(z)[iwin]
    size = nb * K
    real_full = z[r:r + size, c:c + size].astype(np.float64)
    ksn, nk = ksn_25(block_mean(z[r:r + rb.W, c:c + rb.W].astype(np.float64)), THETA)  # K 按整个 1 km 窗口定（区域性质）
    del z
    zc = block_mean(real_full)
    init = spline_full(zc, size)
    kk = D / P["DK"] if kmode == "dk" else E / ksn
    dfc = None
    if kmode == "df":  # 泥石流 + 流水：K 和 k_df 取 dfcal_25.py 由 25 m 输入联合反推的结果（PARAM_AUDIT 13.7）
        from dfcal_25 import df_rate
        dfc = json.load(open(sys.argv[12]))
        kk = dfc["K"]
    lo =int(np.ceil((K - 1) / 2.0)); hi = int(np.floor((nb - 1) * K + (K - 1) / 2.0))
    real = real_full[lo:hi + 1, lo:hi + 1]

    g = RasterModelGrid((size, size), xy_spacing=1.0)
    zz = g.add_field("topographic__elevation", init.ravel().copy(), at="node")
    g.set_closed_boundaries_at_grid_edges(False, False, False, False)
    core = g.status_at_node == g.BC_NODE_IS_CORE
    rng = np.random.default_rng(seed)
    zz[core] += rng.normal(0.0, noise, core.sum())
    fa = FlowAccumulator(g, flow_director="D8", depression_finder="DepressionFinderAndRouter")
    kf = g.add_field("K_sp_node", np.full(g.number_of_nodes, kk), at="node")
    sp = FastscapeEroder(g, K_sp="K_sp_node", m_sp=THETA * N_SP, n_sp=N_SP)
    if SC is None:
        hd = LinearDiffuser(g, linear_diffusivity=D)
    else:
        hd = TaylorNonLinearDiffuser(g, linear_diffusivity=D, slope_crit=SC, dynamic_dt=True)

    rec = {"site": site, "channel_head_C": chc, "kmode": kmode, "D_over_K_ksn": D * ksn / E, "window": [r, c], "nb": nb, "seed": seed, "noise": noise, "ksn_25": ksn, "ksn_cells": nk,
           "K_sp": kk, "debris": dfc and {"kdf": dfc["kdf"], "cal": sys.argv[12]}, "real": rb.measure(real), "checks": []}
    print("窗口 (%d,%d) %d m，k_sn=%.3g（%d 格），K=%.3g（%.0fs）" % (r, c, size, ksn, nk, kk, time.time() - t0), flush=True)
    t, nstep = 0.0, 0
    while t < t_max - 1e-6:
        zz[core] += E * DT
        fa.run_one_step()
        if chc > 0:  # 沟头开关：门槛以下的格不下切
            kf[:] = np.where(g.at_node["drainage_area"] * g.at_node["topographic__steepest_slope"] ** 2 > chc, kk, 0.0)
        if dfc is not None:  # 泥石流下切，显式；每步不超过本格与下游格高差
            rcv = g.at_node["flow__receiver_node"]
            ed = df_rate(g.at_node["drainage_area"], g.at_node["topographic__steepest_slope"], dfc["kdf"], dfc["params"]) * DT
            ed = np.minimum(ed, np.maximum(zz - zz[rcv], 0.0))
            zz[core] -= ed[core]
        sp.run_one_step(DT)
        hd.run_one_step(DT)
        for _ in range(MAX_ITER):  # 样条修正不精确保持块平均，迭代到误差 < TOL
            res = zc - block_mean(zz.reshape(size, size))
            if np.abs(res).max() < TOL:
                break
            zz[core] += spline_full(res, size).ravel()[core]
        t += DT
        nstep += 1
        if t % T_CHECK < DT / 2 or t >= t_max - 1e-6:
            s = zz.reshape(size, size)
            m = rb.measure(s[lo:hi + 1, lo:hi + 1].copy())
            m["t"] = t
            m["block_err_max"] = float(np.abs(zc - block_mean(s)).max())
            if chc > 0:
                m["channel_frac"] = float((kf > 0).mean())
            rec["checks"].append(m)
            print("  t=%.0f 年 沟谷比例 %.3f（真实 %.3f） 坡度中位 %.3f（真实 %.3f） 块平均误差 %.3f m（%.0fs）" % (
                t, m["valley_frac"], rec["real"]["valley_frac"], m["slope_q"][2], rec["real"]["slope_q"][2],
                m["block_err_max"], time.time() - t0), flush=True)
            json.dump(rec, open(out + ".json", "w"), ensure_ascii=False, indent=1)
    np.save(out + "_final.npy", zz.reshape(size, size).astype(np.float32))
    print("完成 %d 步 %.0fs" % (nstep, time.time() - t0))


if __name__ == "__main__":
    main()
