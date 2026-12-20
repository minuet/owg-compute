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
    # 加州 Tennessee Valley，土层 + 浅层滑坡版（PARAM_AUDIT 13.8）：E 为 Heimsath 1997 表 1 三个流域样平均，D 为 Dietrich 1995 / Heimsath 1997 区域值
    "tv_soil": dict(E=7.73e-5, D=0.005, SC=None, THETA=0.45, SOIL=dict(
        P0=7.7e-5, KP=2.3, RS_RR=0.5, H_INIT=0.3, NSUB=4,                 # 土壤生成 Heimsath 1997 图 3；ρs/ρr；初始土厚 Dietrich 1995；蠕移子步
        C=1000.0, PHI=40.0, RHO_S=2000.0, RHO_W=1000.0, G=9.81, K1=17.28,  # 失稳判据 Dietrich 1995（K1 m/天 = 2e-4 m/s）
        AMS=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "earth", "climate",
                         "noaa_atlas14_tv_dl", "ams_depth_metric.csv"))),
}
AMS_T = np.array([2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0])  # NOAA Atlas 14 表头重现期 年（1/AEP）


def ams_24h(path):
    """NOAA Atlas 14 年最大值序列表中 24 小时雨深（m），对应 AMS_T。云端打包后文件在脚本目录或当前目录。"""
    if not os.path.exists(path):
        cand = [os.path.join(d, os.path.basename(path)) for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd())]
        path = next(c for c in cand if os.path.exists(c))
    for line in open(path):
        if line.startswith("24-hr:"):
            return np.array([float(v) for v in line.split(",")[1:]]) / 1000.0
    raise ValueError("无 24-hr 行：" + path)


def max_daily_rain(rng, depth, n_years):
    """n_years 年里最大一场日雨量（m/天）：F_n = u，F = u^(1/n)，T = 1/(1−F)，在 log T 上插值（PARAM_AUDIT 13.8）。"""
    F = rng.random() ** (1.0 / n_years)
    lt = np.log(max(1.0 / max(1.0 - F, 1e-12), AMS_T[0]))
    x = np.log(AMS_T)
    if lt <= x[-1]:
        return float(np.interp(lt, x, depth))
    return float(depth[-1] + (depth[-1] - depth[-2]) / (x[-1] - x[-2]) * (lt - x[-1]))


def creep_soil(g, zz, h, D, dt):
    """线性蠕移 q = −D∇z，按可用土量封顶（Dietrich 1995）；返回土厚变化（m）。"""
    q = -D * g.calc_grad_at_link(zz)
    q[g.status_at_link != g.BC_LINK_IS_ACTIVE] = 0.0
    up = np.where(q > 0, g.node_at_link_tail, g.node_at_link_head)
    out = np.bincount(up, weights=np.abs(q) * dt, minlength=g.number_of_nodes)  # 格宽 1 m
    r = np.where(out > h, h / np.maximum(out, 1e-30), 1.0)
    q *= r[up]
    return -g.calc_flux_div_at_node(q) * dt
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

    SO = P.get("SOIL")
    if SO is not None:  # 土层（PARAM_AUDIT 13.8）：z = e + h
        h = np.where(core, SO["H_INIT"], 0.0)
        ebed = zz - h
        rain = ams_24h(SO["AMS"])
        tphi = np.tan(np.radians(SO["PHI"]))
        n_fail = 0
    rec = {"site": site, "channel_head_C": chc, "kmode": kmode, "D_over_K_ksn": D * ksn / E, "window": [r, c], "nb": nb, "seed": seed, "noise": noise, "ksn_25": ksn, "ksn_cells": nk,
           "K_sp": kk, "debris": dfc and {"kdf": dfc["kdf"], "cal": sys.argv[12]}, "real": rb.measure(real), "checks": []}
    print("窗口 (%d,%d) %d m，k_sn=%.3g（%d 格），K=%.3g（%.0fs）" % (r, c, size, ksn, nk, kk, time.time() - t0), flush=True)
    t, nstep = 0.0, 0
    while t < t_max - 1e-6:
        zz[core] += E * DT
        if SO is not None:
            ebed[core] += E * DT
        fa.run_one_step()
        if SO is not None:  # 浅层滑坡：本步最大日雨量下 FS < 1 的格，土层滑走、移出计算区（PARAM_AUDIT 13.8）
            S_ = g.at_node["topographic__steepest_slope"]
            th = np.arctan(S_)
            sn, cs = np.sin(th), np.cos(th)
            qr = max_daily_rain(rng, rain, DT)
            W = np.minimum(qr * g.at_node["drainage_area"] / (SO["K1"] * np.maximum(h, 1e-6) * np.maximum(sn, 1e-9)), 1.0)
            fs = (SO["C"] + (SO["RHO_S"] - W * SO["RHO_W"]) * SO["G"] * h * cs ** 2 * tphi) / (
                SO["RHO_S"] * SO["G"] * np.maximum(h, 1e-9) * np.maximum(sn * cs, 1e-12))
            fail = core & (h > 0) & (fs < 1.0)
            n_fail += int(fail.sum())
            zz[fail] -= h[fail]
            h[fail] = 0.0
            z0 = zz.copy()
        if chc > 0:  # 沟头开关：门槛以下的格不下切
            kf[:] = np.where(g.at_node["drainage_area"] * g.at_node["topographic__steepest_slope"] ** 2 > chc, kk, 0.0)
        if dfc is not None:  # 泥石流下切，显式；每步不超过本格与下游格高差
            rcv = g.at_node["flow__receiver_node"]
            ed = df_rate(g.at_node["drainage_area"], g.at_node["topographic__steepest_slope"], dfc["kdf"], dfc["params"]) * DT
            ed = np.minimum(ed, np.maximum(zz - zz[rcv], 0.0))
            zz[core] -= ed[core]
        sp.run_one_step(DT)
        if SO is None:
            hd.run_one_step(DT)
        else:
            dz = np.maximum(z0 - zz, 0.0)  # 流水 + 泥石流下切：先剥土再切基岩
            take = np.minimum(dz, h)
            h -= take
            ebed -= dz - take
            dts = DT / SO["NSUB"]
            sec = np.sqrt(1.0 + g.at_node["topographic__steepest_slope"] ** 2)  # 1/cosθ（PARAM_AUDIT 13.8 补充 1）
            for _ in range(SO["NSUB"]):  # 土壤生成（沿界面法向，换成竖直分量）+ 按土量封顶的线性蠕移
                pr = SO["P0"] * np.exp(-SO["KP"] * h / sec) * sec * dts
                ebed[core] -= pr[core]
                h[core] += pr[core] / SO["RS_RR"]
                zz[:] = ebed + h
                h[core] += creep_soil(g, zz, h, D, dts)[core]
                h[:] = np.maximum(h, 0.0)
            zz[:] = ebed + h
        for _ in range(MAX_ITER):  # 样条修正不精确保持块平均，迭代到误差 < TOL
            res = zc - block_mean(zz.reshape(size, size))
            if np.abs(res).max() < TOL:
                break
            cor = spline_full(res, size).ravel()[core]
            zz[core] += cor
            if SO is not None:
                ebed[core] += cor
        t += DT
        nstep += 1
        if t % T_CHECK < DT / 2 or t >= t_max - 1e-6:
            s = zz.reshape(size, size)
            m = rb.measure(s[lo:hi + 1, lo:hi + 1].copy())
            m["t"] = t
            m["block_err_max"] = float(np.abs(zc - block_mean(s)).max())
            if chc > 0:
                m["channel_frac"] = float((kf > 0).mean())
            if SO is not None:
                hs = h.reshape(size, size)[lo:hi + 1, lo:hi + 1]
                m["soil"] = {"mean": float(hs.mean()), "q": np.percentile(hs, (10, 50, 90, 99)).tolist(),
                             "bare_frac": float((hs < 0.01).mean()), "fail_cells_per_kyr": n_fail / (T_CHECK / 1000.0)}
                n_fail = 0
                print("    土厚 均值 %.2f m 中位 %.2f p90 %.2f 裸岩 %.3f 滑坡格/千年 %.0f" % (
                    m["soil"]["mean"], m["soil"]["q"][1], m["soil"]["q"][2], m["soil"]["bare_frac"], m["soil"]["fail_cells_per_kyr"]), flush=True)
            rec["checks"].append(m)
            print("  t=%.0f 年 沟谷比例 %.3f（真实 %.3f） 坡度中位 %.3f（真实 %.3f） 块平均误差 %.3f m（%.0fs）" % (
                t, m["valley_frac"], rec["real"]["valley_frac"], m["slope_q"][2], rec["real"]["slope_q"][2],
                m["block_err_max"], time.time() - t0), flush=True)
            json.dump(rec, open(out + ".json", "w"), ensure_ascii=False, indent=1)
    np.save(out + "_final.npy", zz.reshape(size, size).astype(np.float32))
    if SO is not None:
        np.save(out + "_soil.npy", h.reshape(size, size).astype(np.float32))
    print("完成 %d 步 %.0fs" % (nstep, time.time() - t0))


if __name__ == "__main__":
    main()
