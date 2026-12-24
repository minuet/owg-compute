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
SITES["tv_soil_md"] = dict(SITES["tv_soil"], SOIL=dict(SITES["tv_soil"]["SOIL"], MD=True))  # 成片滑坡版（PARAM_AUDIT 13.8 补充 2）
SITES["tv_soil_mdr"] = dict(SITES["tv_soil"], SOIL=dict(SITES["tv_soil"]["SOIL"], MD="rect"))  # 矩形滑块搜索版（补充 3）
SITES["tv_soil_mdh"] = dict(SITES["tv_soil"], SOIL=dict(SITES["tv_soil"]["SOIL"], MD="rect", HYD="d95",   # + Dietrich 1995 水文（补充 5）
                           N1=0.5, K2=3.456, N2=1.4, H0=1.5))   # 1/m、m/天（4e-5 m/s）、1/m、m：Dietrich 1995 第 395 页 TV 实测
SITES["tv_soil_ovf"] = dict(SITES["tv_soil_mdh"], SOIL=dict(SITES["tv_soil_mdh"]["SOIL"], OVF_C=2000.0))  # + 坡面流冲刷门槛 A·S² > C（补充 6，C 同 13.5）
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


def sat_d95(qr, A, th, h, SO):
    """稳态饱和度 m = (h − y_w)/h（Dietrich 1995 式 12～15，TV 实测）：渗透率随深度指数衰减，h0 = min(h, H0) 以上
    k = K1·e^(−N1·y·cosθ)，以下（含厚坡积物下部与基岩）k = K2·e^(−N2·y·cosθ)；坡面平行流，q·a = b·sinθ·∫k·cosθ dy（b = 1 m 格宽）。
    qr m/天，A m²，K1、K2 m/天（PARAM_AUDIT 13.8 补充 5）。"""
    c = np.cos(th)
    rhs = qr * A / np.maximum(np.sin(th), 1e-9)
    h0 = np.minimum(h, SO["H0"])
    bed = SO["K2"] / SO["N2"] * np.exp(-SO["N2"] * h0 * c)                 # h0 以下的输水能力
    arg = (rhs - bed) * SO["N1"] / SO["K1"] + np.exp(-SO["N1"] * h0 * c)
    yw_up = -np.log(np.clip(arg, 1e-300, None)) / (SO["N1"] * c)            # 水位在 h0 以上
    yw_lo = -np.log(np.clip(rhs * SO["N2"] / SO["K2"], 1e-300, None)) / (SO["N2"] * c)   # 水位在 h0 以下
    yw = np.where(rhs > bed, yw_up, yw_lo)
    return np.clip((h - yw) / np.maximum(h, 1e-6), 0.0, 1.0)


def creep_soil(g, zz, h, D, dt):
    """线性蠕移 q = −D∇z，按可用土量封顶（Dietrich 1995）；返回土厚变化（m）。"""
    q = -D * g.calc_grad_at_link(zz)
    q[g.status_at_link != g.BC_LINK_IS_ACTIVE] = 0.0
    up = np.where(q > 0, g.node_at_link_tail, g.node_at_link_head)
    out = np.bincount(up, weights=np.abs(q) * dt, minlength=g.number_of_nodes)  # 格宽 1 m
    r = np.where(out > h, h / np.maximum(out, 1e-30), 1.0)
    q *= r[up]
    return -g.calc_flux_div_at_node(q) * dt


def rankine_k(th, phi, a):
    """坡地黏性土 Rankine 主动/被动土压力系数（Milledge 2014 式 8，Mazindrani & Ganjali 1997）。a = C/(γs z)。
    坡度超过摩擦角且黏聚力不足时根号内为负（原文：此时土压力不确定），取 0，即主动 = 被动。"""
    c2t, cp, sp = np.cos(th) ** 2, np.cos(phi), np.sin(phi)
    rt = np.sqrt(np.maximum(4 * c2t * (c2t - cp ** 2) + 4 * a ** 2 * cp ** 2 + 8 * a * c2t * sp * cp, 0.0))
    base = 2 * c2t + 2 * a * cp * sp
    return (base - rt) / cp ** 2 - 1.0, (base + rt) / cp ** 2 - 1.0   # Ka, Kp


def mdstab_fail(n, cand, z, th, m, ux, uy, SO, return_fs=False):
    """成片浅层滑坡（PARAM_AUDIT 13.8 补充 2）：候选 = 无限坡 FS < 1 的格按四邻接连成的片；每片按 Milledge 2014 下限解
    （式 7、12、15、19，δ = θ）算整体安全系数：底面摩擦 + 黏聚，两侧静止土压力摩擦 + 黏聚，坡脚被动土压力，坡顶主动土压力；
    驱动力按各格向量相加（Bellugi 2015）。返回 (失稳格布尔数组, 各失稳片面积 m²)。所有二维数组 n×n，格宽 1 m。"""
    from scipy.ndimage import label
    lab, nl = label(cand.reshape(n, n))
    if nl == 0:
        return (lab.ravel(), np.array([np.inf]), np.array([0])) if return_fs else (np.zeros(n * n, bool), np.array([]))
    lab = lab.ravel()
    gs, gw, phi = SO["RHO_S"] * SO["G"], SO["RHO_W"] * SO["G"], np.radians(SO["PHI"])
    tphi, C = np.tan(phi), SO["C"]
    sel = lab > 0
    L = lab[sel]
    zs, ts, ms = z[sel], th[sel], m[sel]
    fd = gs * zs * np.sin(ts) * np.cos(ts)                                  # 式 3，单格 1 m²
    Dx = np.bincount(L, fd * ux[sel], nl + 1); Dy = np.bincount(L, fd * uy[sel], nl + 1)
    Dm = np.hypot(Dx, Dy)
    dx, dy = Dx / np.maximum(Dm, 1e-30), Dy / np.maximum(Dm, 1e-30)
    R = np.bincount(L, C + np.cos(ts) ** 2 * zs * (gs - gw * ms) * tphi, nl + 1)   # 式 15 底面（δ = θ 时无附加法向力）
    ka, kp = rankine_k(ts, phi, C / (gs * np.maximum(zs, 1e-6)))
    p2 = 0.5 * zs ** 2 * (gs - gw * ms ** 2)
    cross = (1.0 - np.sin(phi)) * p2 * np.cos(ts) * tphi + C * zs * np.cos(ts)    # 式 7 每米边长；K0 = 1 − sinφ（式 5）
    lab2 = lab.reshape(n, n)
    idx = np.nonzero(sel)[0]
    r0, c0 = idx // n, idx % n
    for drow, dcol in ((0, 1), (0, -1), (1, 0), (-1, 0)):               # 四条边，外法向 (x=列, y=行)
        rr, cc = r0 + drow, c0 + dcol
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        nb = np.zeros(len(idx), np.int64)
        nb[ok] = lab2[rr[ok], cc[ok]]
        edge = nb != L
        cth = dcol * dx[L] + drow * dy[L]                                 # 外法向与滑动方向夹角余弦
        sth = np.abs(dcol * dy[L] - drow * dx[L])
        fr = np.abs(cth) / np.maximum(np.abs(cth) + sth, 1e-12)            # 边长分给坡脚/坡顶的比例（Milledge 2014 第 3.6 节）
        updown = np.where(cth > 0, kp * p2, -ka * p2)                     # 坡脚被动阻力（式 12，δ = θ），坡顶主动推力
        R += np.bincount(L[edge], (fr * updown + (1 - fr) * cross)[edge], nl + 1)
    fs = R / np.maximum(Dm, 1e-30)
    fs[0] = np.inf
    area = np.bincount(L, minlength=nl + 1)
    if return_fs:
        return lab, fs, area
    bad = fs < 1.0
    return bad[lab], area[bad]


RECT_SIDES = 2.0 ** (np.arange(2, 14) / 2.0)   # 矩形边长 2～90.5 m，按 √2 递增（PARAM_AUDIT 13.8 补充 3）
RECT_AMIN, RECT_AMAX, RECT_LW = 4.0, 1e4, 5.0     # 面积 m² 与长宽比上限（同上）


def _box(cs, a, b):
    """二维累加和 cs（前补一行一列 0）上所有 a×b 窗口之和，结果形状 (n−a+1, n−b+1)。"""
    return cs[a:, b:] - cs[:-a, b:] - cs[a:, :-b] + cs[:-a, :-b]


def mdstab_rect_fail(n, ok, z, th, m, ux, uy, SO):
    """矩形滑块搜索（PARAM_AUDIT 13.8 补充 3）：所有位置、所有登记尺寸的沿网格矩形，按 Milledge 2014 下限解算整体 FS
    （格边按与滑动方向夹角分配，同原文第 3.6 节）；FS < 1 的矩形按 FS 从小到大、互不重叠地选取（Bellugi 2015 去重，重叠门槛 0）。
    ok：可参与的格（核心格）。返回 (失稳格布尔数组, 各滑块面积)。"""
    gs, gw, phi = SO["RHO_S"] * SO["G"], SO["RHO_W"] * SO["G"], np.radians(SO["PHI"])
    tphi, C = np.tan(phi), SO["C"]
    zz_, t_, m_ = z.reshape(n, n), th.reshape(n, n), m.reshape(n, n)
    okk = ok.reshape(n, n)
    fd = np.where(okk, gs * zz_ * np.sin(t_) * np.cos(t_), 0.0)
    ka, kp = rankine_k(t_, phi, C / (gs * np.maximum(zz_, 1e-6)))
    p2 = 0.5 * zz_ ** 2 * (gs - gw * m_ ** 2)
    fields = dict(B=np.where(okk, C + np.cos(t_) ** 2 * zz_ * (gs - gw * m_) * tphi, 0.0),
                  FX=fd * ux.reshape(n, n), FY=fd * uy.reshape(n, n))
    edgef = dict(CR=(1.0 - np.sin(phi)) * p2 * np.cos(t_) * tphi + C * zz_ * np.cos(t_), KP=kp * p2, KA=ka * p2)
    cs2 = {k: np.pad(v, ((1, 0), (1, 0))).cumsum(0).cumsum(1) for k, v in fields.items()}
    csr = {k: np.pad(v, ((0, 0), (1, 0))).cumsum(1) for k, v in edgef.items()}   # 沿行累加（上下边）
    csc = {k: np.pad(v, ((1, 0), (0, 0))).cumsum(0) for k, v in edgef.items()}   # 沿列累加（左右边）
    bad_ok = np.pad(~okk, ((1, 0), (1, 0))).astype(np.int32).cumsum(0).cumsum(1)
    def one(ab):
        a, b = ab
        S = {k: _box(v, a, b) for k, v in cs2.items()}
        inside = _box(bad_ok, a, b) == 0
        Dm = np.hypot(S["FX"], S["FY"])
        dx, dy = S["FX"] / np.maximum(Dm, 1e-30), S["FY"] / np.maximum(Dm, 1e-30)
        R = S["B"].copy()
        H, Wd = n - a + 1, n - b + 1
        # 上边（行 r，外法向 drow = −1）、下边（行 r+a−1，+1）：沿行求 b 个格之和
        for rr, drow in ((slice(0, H), -1), (slice(a - 1, a - 1 + H), 1)):
            seg = {k: (v[:, b:] - v[:, :-b])[rr, :Wd] for k, v in csr.items()}
            cth, sth = drow * dy, np.abs(drow * dx)
            fr = np.abs(cth) / np.maximum(np.abs(cth) + sth, 1e-12)
            R += fr * np.where(cth > 0, seg["KP"], -seg["KA"]) + (1 - fr) * seg["CR"]
        # 左边（列 c，dcol = −1）、右边（列 c+b−1，+1）：沿列求 a 个格之和
        for cc, dcol in ((slice(0, Wd), -1), (slice(b - 1, b - 1 + Wd), 1)):
            seg = {k: (v[a:, :] - v[:-a, :])[:H, cc] for k, v in csc.items()}
            cth, sth = dcol * dx, np.abs(dcol * dy)
            fr = np.abs(cth) / np.maximum(np.abs(cth) + sth, 1e-12)
            R += fr * np.where(cth > 0, seg["KP"], -seg["KA"]) + (1 - fr) * seg["CR"]
        fs = np.where(inside & (Dm > 0), R / np.maximum(Dm, 1e-30), np.inf)
        r0, c0 = np.nonzero(fs < 1.0)
        return np.stack([fs[r0, c0], r0, c0, np.full(len(r0), a), np.full(len(r0), b)], 1) if len(r0) else None
    sides = np.round(RECT_SIDES).astype(int)
    sizes = [(a, b) for a in sides for b in sides
             if RECT_AMIN <= a * b <= RECT_AMAX and max(a, b) <= RECT_LW * min(a, b) and a <= n and b <= n]
    nth = int(os.environ.get("OWG_THREADS", "1"))  # 线程数：本机 1（单进程约定），云端可设 4；结果与线程数无关
    if nth > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(nth) as ex:
            cands = [c for c in ex.map(one, sizes) if c is not None]
    else:
        cands = [c for c in map(one, sizes) if c is not None]
    fail = np.zeros((n, n), bool)
    areas = []
    if cands:
        cd = np.concatenate(cands)
        for f_, r_, c_, a_, b_ in cd[np.argsort(cd[:, 0])]:
            r_, c_, a_, b_ = int(r_), int(c_), int(a_), int(b_)
            if not fail[r_:r_ + a_, c_:c_ + b_].any():
                fail[r_:r_ + a_, c_:c_ + b_] = True
                areas.append(a_ * b_)
    return fail.ravel(), np.array(areas, float)


N_SP = 1.0      # 流水功率坡度指数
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
        slide_areas = []
        n_ovf = 0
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
            if SO.get("HYD") == "d95":
                W = sat_d95(qr, g.at_node["drainage_area"], th, h, SO)
            else:
                W = np.minimum(qr * g.at_node["drainage_area"] / (SO["K1"] * np.maximum(h, 1e-6) * np.maximum(sn, 1e-9)), 1.0)
            fs = (SO["C"] + (SO["RHO_S"] - W * SO["RHO_W"]) * SO["G"] * h * cs ** 2 * tphi) / (
                SO["RHO_S"] * SO["G"] * np.maximum(h, 1e-9) * np.maximum(sn * cs, 1e-12))
            fail = core & (h > 0) & (fs < 1.0)
            if SO.get("MD"):  # 成片判定：无限坡失稳格连成片，整片按 Milledge 2014 力平衡再判（PARAM_AUDIT 13.8 补充 2）
                gyy, gxx = np.gradient(zz.reshape(size, size))
                gm = np.maximum(np.hypot(gxx, gyy), 1e-12)
                if SO["MD"] == "rect":
                    fail, areas = mdstab_rect_fail(size, core & (h > 0), h, th, W, (-gxx / gm).ravel(), (-gyy / gm).ravel(), SO)
                else:
                    fail, areas = mdstab_fail(size, fail, h, th, W, (-gxx / gm).ravel(), (-gyy / gm).ravel(), SO)
                fail &= core
                slide_areas.extend(areas.tolist())
            if os.environ.get("OWG_DIAG_NOLS"):  # 诊断开关：关掉浅层滑坡（E-1221-H1 对照）
                fail = np.zeros(zz.shape, dtype=bool)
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
            if SO.get("OVF_C"):  # 坡面流冲刷坡积物：A·S² > C 的格，坡面流剪应力超过地表临界剪应力，土被冲走（PARAM_AUDIT 13.8 补充 6）
                ov = core & (g.at_node["drainage_area"] * g.at_node["topographic__steepest_slope"] ** 2 > SO["OVF_C"])
                n_ovf += int((ov & (h > 0)).sum())
                h[ov] = 0.0
                zz[ov] = ebed[ov]
            dts = DT / SO["NSUB"]
            sec = np.sqrt(1.0 + g.at_node["topographic__steepest_slope"] ** 2)  # 1/cosθ（PARAM_AUDIT 13.8 补充 1）
            if os.environ.get("OWG_DIAG_NOSEC"):  # 诊断开关：恢复竖直方向生成（E-1221-H1 对照）
                sec = np.ones_like(sec)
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
                if SO.get("MD"):
                    sa = np.array(slide_areas)
                    m["soil"]["slides_per_kyr"] = len(sa) / (T_CHECK / 1000.0)
                    m["soil"]["slide_area_q"] = np.percentile(sa, (10, 50, 90)).tolist() if len(sa) else []
                    print("    成片滑坡 %d 次/千年，面积 p10/50/90 %s m²" % (m["soil"]["slides_per_kyr"], m["soil"]["slide_area_q"]), flush=True)
                    slide_areas = []
                if SO.get("OVF_C"):
                    m["soil"]["ovf_strip_cells_per_kyr"] = n_ovf / (T_CHECK / 1000.0)
                    n_ovf = 0
                print("    土厚 均值 %.2f m 中位 %.2f p90 %.2f 裸岩 %.3f 滑坡格/千年 %.0f" % (
                    m["soil"]["mean"], m["soil"]["q"][1], m["soil"]["q"][2], m["soil"]["bare_frac"], m["soil"]["fail_cells_per_kyr"]), flush=True)
            rec["checks"].append(m)
            if SO is not None and SO.get("MD") == "rect":  # 检查点快照，供谱方法核对（PARAM_AUDIT 13.8 补充 3）
                np.savez_compressed("%s_snap%07d.npz" % (out, int(t)), z=s.astype(np.float32), h=h.reshape(size, size).astype(np.float32))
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
