"""NACA 2312：升力、前缘力矩与薄翼理论对比。直接运行本文件即可。"""
from pathlib import Path
import argparse
import csv
import os
import sys

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
HERE = Path(__file__).resolve().parent
ANGLES = np.arange(-5, 11)
GRIDS = (320, 640)
THICKNESSES = (0.03, 0.06, 0.09, 0.12)


# 小组合并时沿用第一部分。单独提交时使用本文件末尾的同版求解函数。
PART1 = HERE.parent / "part1_vortex_panel"
USE_PART1 = all((PART1 / f).is_file() for f in ("geometry.py", "vortex_panel.py"))


# 一、薄翼理论、压力积分与数据处理
def thin_constants(m=0.02, p=0.30, order=40):
    """在最大弯度处分段做 Gauss-Legendre 积分，避免跨越斜率导数的跳变。"""
    if m == 0.0 or p == 0.0:
        return dict(I0=0.0, I1=0.0, I2=0.0, A1=0.0, A2=0.0,
                    alpha0_rad=0.0, alpha0_deg=0.0,
                    Cm_c4=0.0, slope_per_deg=np.pi**2/90)
    z, w = np.polynomial.legendre.leggauss(order)
    split = np.arccos(1 - 2*p)
    I = np.zeros(3)
    for lo, hi, denominator in [(0., split, p**2), (split, np.pi, (1-p)**2)]:
        theta = (hi + lo)/2 + z*(hi - lo)/2
        u = (1 - np.cos(theta))/2
        slope = 2*m*(p-u)/denominator
        for n in range(3):
            I[n] += (hi-lo)/(2*np.pi) * np.dot(w, slope*np.cos(n*theta))
    I0, I1, I2 = I
    A1, A2 = 2*I1, 2*I2
    return dict(I0=I0, I1=I1, I2=I2, A1=A1, A2=A2,
                alpha0_rad=I0-I1, alpha0_deg=np.rad2deg(I0-I1),
                Cm_c4=np.pi/4*(A2-A1), slope_per_deg=np.pi**2/90)


def thin(alpha_deg, k):
    cl = 2*np.pi*(np.deg2rad(alpha_deg)-k["alpha0_rad"])
    return cl, k["Cm_c4"]-cl/4


def panel(nodes, alpha_deg, details=None):
    """坐标及面元长度已用弦长归一化。法向朝内，俯仰力矩以抬头为正。"""
    r = solve_full(nodes, alpha_deg)
    cp, ds = r["cp"], r["lengths"]
    nx, ny = r["normals"].T
    x, y = r["centers"].T
    dCx, dCy = cp*nx*ds, cp*ny*ds
    Cx, Cy = np.sum(dCx), np.sum(dCy)
    alpha = np.deg2rad(alpha_deg)
    CL = -Cx*np.sin(alpha) + Cy*np.cos(alpha)
    dCm = y*dCx - x*dCy
    Cm_LE = np.sum(dCm)
    # 直接按面元对 c/4 取矩，再与前缘移矩结果独立对照。
    Cm_c4 = np.sum(y*dCx - (x-.25)*dCy)
    CL_KJ = -2*r["circulation"]
    # 独立写法检查内法向、力臂及取矩点转换。
    dx, dy = np.diff(nodes, axis=0).T
    alt = [cp @ (dy*np.sin(alpha)+dx*np.cos(alpha)),
           -cp @ (x*dx + y*dy), Cm_LE + 0.25*Cy]
    np.testing.assert_allclose([CL, Cm_LE, Cm_c4], alt, rtol=0, atol=2e-12)
    if max(r["normal_error"], r["kutta_error"]) > 1e-9:
        raise ArithmeticError("边界条件残差过大")
    if details is not None:
        for j in range(len(ds)):
            details.append(dict(alpha_deg=alpha_deg, panel_id=j+1,
                                surface="upper" if j<len(ds)//2 else "lower",
                                x_c=x[j], y_c=y[j], ds_c=ds[j], nx=nx[j], ny=ny[j],
                                Cp=cp[j], dCx=dCx[j], dCy=dCy[j], dCm_LE=dCm[j]))
    return dict(alpha_deg=alpha_deg, N=len(ds), Cx=Cx, Cy=Cy, CL=CL, Cm_LE=Cm_LE,
                Cm_c4=Cm_c4, Gamma=r["circulation"], CL_KJ=CL_KJ,
                abs_CL_KJ_gap=abs(CL-CL_KJ), vn_res=r["normal_error"],
                kutta_res=r["kutta_error"])


def moment_terms(row, constants):
    """以面元法减薄翼理论。两项使用相同的 c/4 参考点。"""
    cl_t, cm_t = thin(row["alpha_deg"], constants)
    quarter = row["Cm_c4"] - constants["Cm_c4"]
    transfer = -(row["Cy"] - cl_t)/4
    total = row["Cm_LE"] - cm_t
    np.testing.assert_allclose(quarter + transfer, total, rtol=0, atol=2e-12)
    return dict(delta_Cm_c4=quarter, delta_Cm_transfer=transfer, delta_Cm_LE=total)


def fit(rows, thickness):
    a = np.array([r["alpha_deg"] for r in rows])
    cl = np.array([r["CL"] for r in rows])
    cm = np.array([r["Cm_LE"] for r in rows])
    k, b = np.polyfit(a, cl, 1)
    km, bm = np.polyfit(a, cm, 1)
    ky = np.polyfit(a, [r["Cy"] for r in rows], 1)[0]
    k4 = np.polyfit(a, [r["Cm_c4"] for r in rows], 1)[0]
    # 对同一组角度等权拟合，线性运算和移矩可交换。
    k_th = np.pi**2/90
    km_th = -k_th/4
    transfer = -(ky-k_th)/4
    np.testing.assert_allclose(k4+transfer, km-km_th, rtol=0, atol=2e-12)
    if not np.all(np.diff(cl)>0) or not cl[0]<0<cl[-1]:
        raise ValueError("请检查升力单调性与零点区间")
    return dict(t_c=thickness, N=rows[0]["N"], CL_per_deg=k, CL_per_rad=np.rad2deg(k),
                intercept_CL=b, CL_fit_R2=1-np.sum((cl-k*a-b)**2)/np.sum((cl-cl.mean())**2),
                alpha0_fit_deg=-b/k, alpha0_interp_deg=np.interp(0., cl, a),
                slope_gap_pct=(k/(np.pi**2/90)-1)*100,
                Cm_LE_per_deg=km, intercept_Cm_LE=bm,
                Cm_LE_fit_R2=1-np.sum((cm-km*a-bm)**2)/np.sum((cm-cm.mean())**2),
                Cy_per_deg=ky, Cm_c4_per_deg=k4, Cm_LE_thin_per_deg=km_th,
                delta_Cm_transfer_per_deg=transfer, delta_Cm_LE_per_deg=km-km_th,
                Cm_LE_slope_gap_pct=100*(abs(km)/abs(km_th)-1))


def save(folder, name, rows):
    with (folder/name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, figures=True, svg=False):
    folder = out/"计算数据"
    folder.mkdir(parents=True, exist_ok=True)
    k = thin_constants()
    np.testing.assert_allclose(list(k.values()), list(thin_constants(order=80).values()),
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(thin(0, thin_constants(m=0)), [0, 0], atol=1e-13)
    profiles, fits, panels, details = {}, [], [], []
    for thickness in THICKNESSES:
        for N in GRIDS:
            nodes = panel_nodes(N//2, thickness=thickness)
            keep = details if thickness == .12 and N == 320 else None
            series = [panel(nodes, int(a), keep) for a in ANGLES]
            for r in series:
                r.update(moment_terms(r, k))
            fits.append(fit(series, thickness))
            if thickness == .12:
                profiles[N] = series
            for row in series:
                panels.append(dict(t_c=thickness, **row))
    comparison = []
    for r, fine in zip(profiles[320], profiles[640]):
        a = r["alpha_deg"]
        cl, cm = thin(a, k)
        comparison.append(dict(alpha_deg=a, CL_320=r["CL"], CL_thin=cl,
                               Cm_LE_320=r["Cm_LE"], Cm_LE_thin=cm,
                               delta_CL=r["CL"]-cl, delta_Cm_LE=r["Cm_LE"]-cm,
                               CL_640=fine["CL"], Cm_LE_640=fine["Cm_LE"],
                               abs_dCL_grid=abs(fine["CL"]-r["CL"]),
                               abs_dCm_grid=abs(fine["Cm_LE"]-r["Cm_LE"]),
                               CL_KJ_320=r["CL_KJ"], Cm_c4_320=r["Cm_c4"],
                               Cm_c4_thin=k["Cm_c4"], Cy_320=r["Cy"],
                               delta_Cm_c4=r["delta_Cm_c4"],
                               delta_Cm_transfer=r["delta_Cm_transfer"]))
    # 与第 3 部分同攻角的原始记录交叉核对。160 面元也对应第 1、2 部分示例。
    reference = [(160, .7190561777691874, .7234222782856792),
                 (320, .7213242472087724, .7235217640649658),
                 (640, .7224439567766041, .7235462825397456)]
    checks = []
    for N, cl_p, cl_g in reference:
        res = panel(panel_nodes(N//2), 4)
        np.testing.assert_allclose([res["CL"], res["CL_KJ"]], [cl_p, cl_g], rtol=0, atol=1e-9)
        checks.append(dict(N=N, alpha_deg=4, CL=res["CL"], ref_pressure=cl_p,
                           CL_KJ=res["CL_KJ"], ref_KJ=cl_g, Cm_LE=res["Cm_LE"]))
    save(folder, "气动参数对比数据.csv", comparison)
    save(folder, "计算结果.csv", panels)
    save(folder, "面元载荷数据.csv", details)
    save(folder, "线性拟合结果.csv", fits)
    save(folder, "薄翼理论常数.csv", [k])
    save(folder, "第三部分验证数据.csv", checks)
    # 以最大弯度位置分组，检查零升力附近的前后段载荷及力矩。
    regions = []
    for a in ANGLES:
        load = [r for r in details if r["alpha_deg"] == a]
        for front in (True, False):
            group = [r for r in load if (r["x_c"] < .30) == front]
            regions.append(dict(alpha_deg=a, region="x/c<0.30" if front else "x/c>=0.30",
                                count=len(group), **{k:sum(r[k] for r in group)
                                for k in ("dCx","dCy","dCm_LE")}))
    save(folder, "弦向分段载荷.csv", regions)
    if figures:
        plot_all(comparison, fits, out/"计算图片", panels, svg)
    print("NACA 2312 | 16 个攻角计算完成，4° 三档升力复核通过")
    print(f"320 面元 4°   CL = {checks[1]['CL']:.8f}   Cm_LE = {checks[1]['Cm_LE']:.8f}")
    print("输出目录", out)


# 二、绘制报告中的五张图
def plot_all(comparison, fits, dest, cases, svg=False):
    """默认保存 PNG。仅当需要矢量图时额外保存 SVG。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import MultipleLocator

    BLUE, ORANGE, INK, GREEN = "#13577e", "#b04616", "#172d3b", "#087565"
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                             "Source Han Sans SC", "PingFang SC", "WenQuanYi Zen Hei")
                 if f in available), None)


    def txt(cn, en):
        return cn if font else en


    def style(ax):
        ax.grid(axis="y", color="#dce3e7", linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, pad=4, labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ("bottom", "left"):
            ax.spines[s].set_color("#8fa1ab")


    def export(fig, dest, name):
        png_names = {
            "01_lift": "升力系数随攻角变化及薄翼理论对比.png",
            "02_moment": "前缘力矩系数随攻角变化及薄翼理论对比.png",
            "03_thickness": "翼型厚度对升力线斜率的影响.png",
            "04_grid": "320与640面元的网格加密复核.png",
            "05_moment_gap": "前缘力矩差值分解与四分之一弦长力矩.png",
        }
        fig.savefig(dest / png_names[name], dpi=360, facecolor="white")
        if svg:
            fig.savefig(dest / f"{name}.svg", dpi=360, facecolor="white")
        plt.close(fig)

    dest.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family":font or "DejaVu Sans", "font.size":11,
                         "axes.unicode_minus":False, "mathtext.fontset":"stix",
                         "axes.labelcolor":INK, "text.color":INK, "xtick.color":INK,
                         "ytick.color":INK, "svg.fonttype":"path"})
    def v(key):
        return np.array([float(r[key]) for r in comparison])
    a = v("alpha_deg")
    xlabel = txt("攻角 ", "Angle of attack ") + r"$\alpha$ (°)"
    for key, symbol, name, loc in [("CL","C_L","01_lift","upper left"),
                                   ("Cm_LE","C_{m,\\mathrm{LE}}","02_moment","upper right")]:
        fig, (main, diff) = plt.subplots(2, 1, sharex=True, figsize=(7.3,4.7),
                gridspec_kw={"height_ratios":[3.25,1]})
        fig.subplots_adjust(left=.144, right=.972, bottom=.135, top=.963, hspace=.14)
        for ax in (main, diff):
            style(ax)
            ax.set_xlim(-5.25,10.25)
            ax.axhline(0, lw=.8, c="#8496a0", zorder=1)
            ax.axvline(0, lw=.7, c="#b3c0c7", zorder=1)
        main.plot(a, v(key+"_320"), "-o", c=BLUE, ms=4.8, mfc="white", mew=1.25, lw=1.8,
                  label=txt("涡面元法（320 面元）","Vortex panels (320)"))
        main.plot(a, v(key+"_thin"), "--", c=ORANGE, lw=1.8,
                  label=txt("薄翼理论","Thin airfoil theory"))
        main.margins(y=.08)
        main.set_ylabel("$"+symbol+"$", fontsize=15)
        main.legend(loc=loc, frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=10, handlelength=3)
        diff.vlines(a, 0, v("delta_"+key), lw=1.2, color=GREEN)
        diff.scatter(a, v("delta_"+key), color=GREEN, s=15, zorder=3)
        diff.margins(y=.14)
        diff.set_xticks(a)
        diff.set_ylabel(r"$\Delta "+symbol+"$", fontsize=13)
        diff.set_xlabel(xlabel)
        diff.yaxis.set_major_locator(MultipleLocator(.06 if key=="CL" else .02))
        export(fig, dest, name)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.35,3.55), gridspec_kw={"width_ratios":[1,1.12]})
    fig.subplots_adjust(left=.03, bottom=.19, right=.967, top=.89, wspace=.40)
    left.set_title(txt("固定中弧线的翼型剖面", "Profiles at fixed camber"), fontsize=11)
    left.axis("off")
    left.set_aspect("equal", adjustable="datalim")
    for j, t in enumerate((.12,.09,.06,.03)):
        x, y = panel_nodes(160, thickness=t).T
        offset = .665 - .22*j
        left.fill(x, y+offset, color="#d8e8ef", edgecolor=BLUE, lw=1.1)
        left.plot([0,1],[offset,offset],lw=.65,ls="--",c="#8999a5")
        left.text(-.05,offset, f"{t:.0%}", va="center",ha="right", fontsize=10)
    left.set_xlim(-.32,1.04)
    style(right)
    right.set_title(txt("全攻角区间拟合斜率", "Fitted lift slope"), fontsize=11)
    for N,c,mark in [(640,ORANGE,"s"),(320,BLUE,"o")]:
        group = [f for f in fits if int(f["N"])==N]
        right.plot([100*float(f["t_c"]) for f in group],
                   [float(f["CL_per_deg"]) for f in group],
                   "-"+mark,c=c,lw=1.35,ms=6 if N==640 else 3.5,
                   mfc="white" if N==640 else c, label=f"{N} "+txt("面元","panels"))
    right.axhline(np.pi**2/90,ls="--",lw=1.4,c=GREEN,label=txt("薄翼理论","Thin airfoil"))
    right.set_xticks([3,6,9,12])
    right.set_ylim(.1085,.1216)
    right.set_xlabel(txt("相对厚度 ", "Thickness ")+r"$t/c$ (%)")
    right.set_ylabel(r"$\mathrm{d}C_L/\mathrm{d}\alpha$  "+txt("（每度）","(per degree)"))
    right.legend(frameon=False,fontsize=9,loc="upper left")
    export(fig,dest,"03_thickness")
    fig, axes=plt.subplots(1,2,figsize=(7.35,2.85))
    fig.subplots_adjust(left=.085,right=.98,bottom=.235,top=.82,wspace=.27)
    for ax,key,factor,label in zip(axes,("abs_dCL_grid","abs_dCm_grid"),(1e3,1e4),
                                    (r"$|C_{L,640}-C_{L,320}|\ \ (\times 10^{-3})$",
                                     r"$|C_{m,\mathrm{LE},640}-C_{m,\mathrm{LE},320}|\ \ (\times 10^{-4})$")):
        style(ax)
        ax.plot(a, v(key)*factor, "-o", lw=1.6, color=BLUE, ms=3.7)
        ax.set_title(label,fontsize=13)
        ax.set_ylim(0, max(v(key))*factor*1.12)
        ax.set_xticks([-5,-2,1,4,7,10])
        ax.set_xlabel(xlabel)
    export(fig,dest,"04_grid")
    # 左图将前缘差值拆分为两项，右图比较相同中弧线下 c/4 力矩的变化。
    fig, (ax, q) = plt.subplots(1,2,figsize=(8.0,3.60))
    fig.subplots_adjust(left=.092, right=.982, top=.77, bottom=.19, wspace=.31)
    for axis in (ax, q):
        style(axis)
        axis.set_xticks([-5,-2,1,4,7,10])
        axis.set_xlim(-5.45, 10.45)
        axis.set_xlabel(xlabel)
    ax.set_title(txt("前缘力矩系数差值（12% 厚度）","Moment differences at 12%"), fontsize=11, y=1.24)
    q.set_title(txt("四分之一弦长力矩系数","Quarter-chord moment"), fontsize=11, y=1.24)
    ax.axhline(0, lw=.8, color="#8999a5")
    for key,lab,c,fmt in [
            ("delta_Cm_LE",txt("总差值","Total"),INK,"-o"),
            ("delta_Cm_transfer",txt("移矩项","Transfer"),BLUE,"--s"),
            ("delta_Cm_c4",txt("c/4 力矩项","c/4 term"),ORANGE,"-.^")]:
        ax.plot(a,v(key),fmt,lw=1.7,ms=4,markevery=2,color=c,mfc="white",label=lab)
    ax.set_ylim(-.047,.015)
    ax.yaxis.set_major_locator(MultipleLocator(.01))
    for t,fmt,c in [(.03,"-o","#77569c"),(.06,"--s",GREEN),(.09,"-.^",ORANGE),(.12,"-D",BLUE)]:
        group = [r for r in cases if int(r["N"])==320 and float(r["t_c"])==t]
        q.plot([float(r["alpha_deg"]) for r in group],[float(r["Cm_c4"]) for r in group],
               fmt,lw=1.6,ms=3.7,markevery=3,mfc="white",c=c,label=f"{t:.0%}")
    q.axhline(v("Cm_c4_thin")[0],lw=1.25,c=INK,ls=(0,(3,2)))
    q.set_ylim(-.063,-.036)
    q.text(9.9,-.0419,txt("薄翼理论","Thin airfoil"),ha="right",va="center",fontsize=9,color=INK)
    for axis,ncol in ((ax,3),(q,4)):
        axis.legend(ncol=ncol,loc="lower center",bbox_to_anchor=(.5,1.005),frameon=False,
                    fontsize=9,handlelength=2.1,columnspacing=.9,handletextpad=.45)
    export(fig,dest,"05_moment_gap")


def redraw(out, svg=False):
    """只读取已有数据并重画，不改动 CSV。"""
    def read(name):
        with (out / "计算数据" / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    plot_all(read("气动参数对比数据.csv"), read("线性拟合结果.csv"),
             out / "计算图片", read("计算结果.csv"), svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"计算结果", help="指定结果目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-figures", action="store_true", help="只计算，不绘图")
    mode.add_argument("--plot-only", action="store_true", help="只用已有数据重画")
    parser.add_argument("--svg", action="store_true", help="额外导出 SVG 矢量图")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.plot_only:
        redraw(out, args.svg)
        print("图片已更新", out / "计算图片")
    else:
        print("求解器", PART1 if USE_PART1 else "第一部分随附函数")
        run(out, figures=not args.no_figures, svg=args.svg)


# 三、第一部分的几何与线性涡面元函数
# 来源 https://github.com/SunYifan-IrV/NACA2312/tree/43e8606/part1_vortex_panel
# 单独运行时只载入 geometry.py、vortex_panel.py 中本题用到的函数。
if USE_PART1:
    sys.path.insert(0, str(PART1.parent))
    from part1_vortex_panel.geometry import panel_nodes
    from part1_vortex_panel.vortex_panel import solve_full
else:
    def naca4_coordinates(n, m=0.02, p=0.30, thickness=0.12):
        """返回 NACA 2312 的中弧线与上、下表面坐标（前缘→后缘，弦长归一化）。

        参数
        ----
        n : int
            单表面离散点数（返回 n+1 个点，含前后缘）。
        m, p, thickness : float
            NACA 四位数字参数：最大弯度 m、最大弯度位置 p、最大厚度 thickness。
            NACA 2312 对应 m=0.02、p=0.30、thickness=0.12。

        返回
        ----
        (camber, upper, lower) : 每个为 (n+1, 2) 的 ndarray，列 [x, y]。
        """
        x = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
        yc = np.where(x <= p, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p)**2 * (1 - 2 * p + 2 * p * x - x**2))
        slope = np.where(x <= p, 2 * m / p**2 * (p - x),
                         2 * m / (1 - p)**2 * (p - x))
        yt = 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                              + 0.2843 * x**3 - 0.1036 * x**4)
        yt[-1] = 0.0  # 闭合尾缘
        theta = np.arctan(slope)
        offset = np.column_stack((-yt * np.sin(theta), yt * np.cos(theta)))
        camber = np.column_stack((x, yc))
        return camber, camber + offset, camber - offset


    def panel_nodes(n, m=0.02, p=0.30, thickness=0.12):
        """生成面元节点：上表面尾缘→前缘→下表面尾缘（逆时针），共 2n 个面元、2n+1 个节点。

        返回 (2n+1, 2) 的 ndarray。
        """
        _, upper, lower = naca4_coordinates(n, m, p, thickness)
        return np.vstack((upper[::-1], lower[1:]))


    def panel_geometry(nodes):
        """由节点坐标计算面板几何量。

        参数
        ----
        nodes : (N+1, 2) array_like
            逆时针排序的节点坐标。

        返回
        ----
        (centers, lengths, tangents, normals)
            centers  : (N, 2)  控制点（面元中点）
            lengths  : (N,)    面元长度
            tangents : (N, 2)  单位切向
            normals  : (N, 2)  左法向（指向翼型内部；流体在轮廓右侧）
        """
        nodes = np.asarray(nodes, dtype=float)
        delta = np.diff(nodes, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        tangents = delta / lengths[:, None]
        normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        centers = (nodes[:-1] + nodes[1:]) / 2
        return centers, lengths, tangents, normals


    def _local_coordinates(eval_points, nodes, tangents, normals, lengths):
        """计算评价点相对各面元的局部坐标 (x, y) 以及 angle、log_ratio。

        返回 (x, y, angle, log_ratio)，均为 (M, N)。
        """
        displacement = eval_points[:, None, :] - nodes[None, :-1, :]  # (M, N, 2)
        x = np.einsum("mjk,jk->mj", displacement, tangents)
        y = np.einsum("mjk,jk->mj", displacement, normals)
        angle = np.arctan2(y, x - lengths) - np.arctan2(y, x)
        log_ratio = np.log(np.hypot(x, y) / np.hypot(x - lengths, y))
        return x, y, angle, log_ratio


    def _assemble_velocity(x, y, angle, log_ratio, tangents, normals, lengths):
        """由 (x, y, angle, log_ratio) 组装速度影响矩阵（内部工具）。

        返回 velocity[m, k, :] = 评价点 m 处由节点 k 的单位尖顶基函数诱导的速度，形状 (M, N+1, 2)。
        """
        u_const = -angle
        v_const = log_ratio
        u_ramp = -(x * angle - y * log_ratio) / lengths
        v_ramp = (x * log_ratio - lengths + y * angle) / lengths
        const_vec = (u_const[..., None] * tangents + v_const[..., None] * normals) / (2 * np.pi)
        ramp_vec = (u_ramp[..., None] * tangents + v_ramp[..., None] * normals) / (2 * np.pi)
        m, n = angle.shape
        velocity = np.zeros((m, n + 1, 2))
        velocity[:, :-1] = const_vec - ramp_vec
        velocity[:, 1:] += ramp_vec
        return velocity


    def influence_velocity(nodes):
        """速度影响矩阵（控制点版本）。

        返回 velocity[i, k, :] = 控制点 i 处由节点 k 的单位尖顶基函数诱导的速度，
        形状 (N, N+1, 2)。对控制点落在自身面元上的情况施加自诱导修正 angle = -π
        （详见《影响系数推导.md》第 8 节）。
        """
        nodes = np.asarray(nodes, dtype=float)
        centers, lengths, tangents, normals = panel_geometry(nodes)
        x, y, angle, log_ratio = _local_coordinates(centers, nodes, tangents, normals, lengths)
        diag = np.diag_indices(len(lengths))
        x[diag] = lengths / 2
        y[diag] = 0.0
        angle[diag] = -np.pi
        log_ratio[diag] = 0.0
        return _assemble_velocity(x, y, angle, log_ratio, tangents, normals, lengths)


    def assemble_system(nodes):
        """组装 (N+1)x(N+1) 线性方程组。

        前 N 行为法向零穿透条件，末行为 Kutta 条件 gamma_0 + gamma_N = 0。

        返回 (system, velocity, tangents, normals)
            system   : (N+1, N+1) 影响系数矩阵（含 Kutta 行）
            velocity : (N, N+1, 2) 速度影响矩阵
        """
        nodes = np.asarray(nodes, dtype=float)
        _, _, tangents, normals = panel_geometry(nodes)
        velocity = influence_velocity(nodes)
        normal_matrix = np.einsum("ijk,ik->ij", velocity, normals)  # (N, N+1)
        system = np.vstack((normal_matrix, np.zeros(normal_matrix.shape[1])))
        system[-1, [0, -1]] = 1.0  # Kutta 条件
        return system, velocity, tangents, normals


    def solve_full(nodes, alpha_deg):
        """完整求解，返回结构化结果字典，供第 3/4/5 部分调用。

        返回 dict 字段：
            gamma       : (N+1,) 节点涡强
            system      : (N+1, N+1) 影响系数矩阵（含 Kutta 行）
            velocity    : (N, N+1, 2) 速度影响矩阵
            tangents    : (N, 2)  面元切向
            normals     : (N, 2)  面元左法向
            lengths     : (N,)    面元长度
            centers     : (N, 2)  控制点
            speed       : (N,)    V_t / V_inf
            cp          : (N,)    压力系数
            normal_error: float   法向残差
            kutta_error : float   Kutta 残差
            circulation : float   总环量 Γ = ∮γ ds（逆时针为正；弦长归一、V_inf=1 下 C_L = -2Γ）
        """
        nodes = np.asarray(nodes, dtype=float)
        system, velocity, tangents, normals = assemble_system(nodes)
        centers, lengths, _, _ = panel_geometry(nodes)
        alpha = np.deg2rad(alpha_deg)
        freestream = np.array([np.cos(alpha), np.sin(alpha)])
        normal_matrix = system[:-1]
        rhs = np.r_[-normals @ freestream, 0.0]
        gamma = np.linalg.solve(system, rhs)
        speed = tangents @ freestream + np.einsum("ijk,j,ik->i", velocity, gamma, tangents)
        cp = 1.0 - speed**2
        normal_error = float(np.max(np.abs(normal_matrix @ gamma + normals @ freestream)))
        kutta_error = float(abs(gamma[0] + gamma[-1]))
        circulation = float(np.sum((gamma[:-1] + gamma[1:]) / 2 * lengths))
        return {
            "gamma": gamma,
            "system": system,
            "velocity": velocity,
            "tangents": tangents,
            "normals": normals,
            "lengths": lengths,
            "centers": centers,
            "speed": speed,
            "cp": cp,
            "normal_error": normal_error,
            "kutta_error": kutta_error,
            "circulation": circulation,
        }


if __name__ == "__main__":
    main()
