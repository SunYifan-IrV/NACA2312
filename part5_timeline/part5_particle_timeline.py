# -*- coding: utf-8 -*-
"""NACA 2312 第 5 部分：流体质点时间线。

主算例采用第 3 部分推荐的 N=320 个面元、α=4°；从驻点沿上下两条表面流线
各前进 s0=0.005c 后同时释放质点，比较到达后缘的时间。表面速度来自第 1 部分
线性涡面元求解器。另用第 1 部分的 `induced_velocity` 在流场中做二维近壁
质点追踪，作为表面时间积分的独立校验。

时间无量纲化：t* = t U_inf / c。坐标、弧长均按弦长归一化。
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "_mplconfig"))

try:
    import matplotlib
except ImportError:  # 本工作区自带的离线绘图依赖
    sys.path.insert(0, str(PROJECT / "_pylibs"))
    import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from part1_vortex_panel.geometry import panel_nodes
from part1_vortex_panel.vortex_panel import panel_geometry, solve_full
import timeline_core as core

BLUE = "#17558b"
RED = "#c54b20"
TEAL = "#00786c"
INK = "#20364a"
GRID = "#d7dee5"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "Source Han Sans SC", "PingFang SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
    "font.size": 10.5,
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#92a1af",
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.unicode_minus": False,
    "legend.frameon": False,
    "axes.axisbelow": True,
})


def solve_case(n_panels, alpha_deg):
    """求解一个工况并返回几何、速度、驻点和压力积分升力。"""
    n = n_panels // 2
    nodes = panel_nodes(n)
    centers, lengths, tangents, normals = panel_geometry(nodes)
    s_nodes = np.r_[0.0, np.cumsum(lengths)]
    s_centers = s_nodes[:-1] + lengths / 2
    result = solve_full(nodes, alpha_deg)
    s_le = float(s_nodes[n])
    i_stag, s_stag = core.locate_stagnation(s_centers, result["speed"], s_le)
    x_stag, y_stag = core.surface_position([s_stag], nodes, s_nodes)[0]
    alpha = np.deg2rad(alpha_deg)
    lift_axis = np.array([-np.sin(alpha), np.cos(alpha)])
    cl_pressure = float(np.sum(
        result["cp"] * lengths * (normals @ lift_axis)
    ))
    return {
        "n_panels": n_panels,
        "n": n,
        "alpha": alpha_deg,
        "nodes": nodes,
        "centers": centers,
        "lengths": lengths,
        "tangents": tangents,
        "normals": normals,
        "s_nodes": s_nodes,
        "s_centers": s_centers,
        "s_le": s_le,
        "result": result,
        "i_stag": i_stag,
        "s_stag": s_stag,
        "x_stag": float(x_stag),
        "y_stag": float(y_stag),
        "cl_pressure": cl_pressure,
        "cl_kj": float(-2.0 * result["circulation"]),
    }


def make_branches(case, s0):
    bu = core.integrate_branch(
        core.make_branch(
            case["s_centers"], case["result"]["speed"], case["s_nodes"],
            case["s_stag"], "U",
        ),
        s0,
    )
    bl = core.integrate_branch(
        core.make_branch(
            case["s_centers"], case["result"]["speed"], case["s_nodes"],
            case["s_stag"], "L",
        ),
        s0,
    )
    return bu, bl


def branch_summary(case, bu, bl, s0):
    tu, tl = float(bu.t[-1]), float(bl.t[-1])
    path_u = float(bu.tau_end - s0)
    path_l = float(bl.tau_end - s0)
    return {
        "alpha_deg": case["alpha"],
        "N": case["n_panels"],
        "s0_over_c": s0,
        "t_u": tu,
        "t_l": tl,
        "dt": tl - tu,
        "t_u_over_t_l": tu / tl,
        "relative_dt_pct": 100.0 * (tl - tu) / tl,
        "path_u_over_c": path_u,
        "path_l_over_c": path_l,
        "mean_speed_u": path_u / tu,
        "mean_speed_l": path_l / tl,
        "stagnation_x_c": case["x_stag"],
        "stagnation_y_c": case["y_stag"],
        "Gamma": float(case["result"]["circulation"]),
        "CL_KJ": case["cl_kj"],
        "CL_pressure": case["cl_pressure"],
    }


def write_rows(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_dict_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compute_2d_verification(case, bu, bl, eps_values, s0):
    rows = []
    for eps in eps_values:
        value = {"eps_over_c": eps}
        for name, branch in (("u", bu), ("l", bl)):
            p_surf = core.branch_position(
                branch, [branch.tau0], case["nodes"], case["s_nodes"]
            )[0]
            s_start = (
                case["s_stag"] - branch.tau0 if name == "u"
                else case["s_stag"] + branch.tau0
            )
            outward = core.branch_outward_normal_at_s(
                s_start, case["lengths"], case["tangents"]
            )
            start = p_surf + eps * outward
            _, _, t_cross = core.track_from_surface(
                start, case["nodes"], case["result"]["gamma"],
                case["alpha"], step=0.002, max_tau=10.0,
            )
            value[f"t_{name}_2d"] = t_cross
            value[f"t_{name}_surface"] = float(branch.t[-1])
        value["dt_2d"] = value["t_l_2d"] - value["t_u_2d"]
        value["dt_surface"] = value["t_l_surface"] - value["t_u_surface"]
        value["err_dt"] = value["dt_2d"] - value["dt_surface"]
        rows.append(value)
    return rows


def timeline_curve(branch, nodes, s_nodes):
    tau = branch.tau_grid
    v = np.interp(tau, branch.tau, branch.v)
    xy = core.branch_position(branch, tau, nodes, s_nodes)
    return {
        "t": branch.t,
        "tau": tau,
        "l": tau - branch.tau0,
        "x": xy[:, 0],
        "y": xy[:, 1],
        "v": v,
    }


def marker_positions(branch, times, nodes, s_nodes):
    tau = np.interp(times, branch.t, branch.tau_grid)
    xy = core.branch_position(branch, tau, nodes, s_nodes)
    return tau, xy


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def figure_speed(case, out):
    fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    n = case["n"]
    speed = np.abs(case["result"]["speed"])
    centers = case["centers"]
    for label, color, sl in (
        ("上表面", BLUE, slice(0, n)),
        ("下表面", RED, slice(n, None)),
    ):
        x = centers[sl, 0]
        v = speed[sl]
        order = np.argsort(x)
        ax.plot(x[order], v[order], color=color, lw=1.8, label=label)
    ax.scatter(
        [case["x_stag"]], [0.0], marker="*", s=120, color=INK, zorder=5,
        edgecolor="white", linewidth=0.5,
    )
    ax.annotate(
        "驻点", (case["x_stag"], 0.0), xytext=(8, 14),
        textcoords="offset points", color=INK, fontsize=9.5,
    )
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, max(speed) * 1.08)
    ax.set_xlabel("$x/c$")
    ax.set_ylabel("$|V_t|/V_\\infty$")
    ax.set_title(
        f"NACA 2312 表面切向速度（$\\alpha={case['alpha']:g}^\\circ$，"
        f"$N={case['n_panels']}$）"
    )
    ax.grid(True, color=GRID, lw=0.6, alpha=0.6)
    ax.legend(loc="upper right", ncol=2)
    save(fig, out, "图1_表面速度与驻点")


def figure_timeline(case, bu, bl, out, s0):
    fig = plt.figure(figsize=(10.4, 6.5), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.72, 1.35])
    ax_airfoil = fig.add_subplot(gs[0])
    ax_time = fig.add_subplot(gs[1])
    nodes = case["nodes"]
    s_nodes = case["s_nodes"]
    tu, tl = float(bu.t[-1]), float(bl.t[-1])
    common_times = np.linspace(0.0, tu, 11)
    cu = timeline_curve(bu, nodes, s_nodes)
    cl = timeline_curve(bl, nodes, s_nodes)

    # ---------------------------- 上：翼型上的等时标记
    ax_airfoil.plot(nodes[:, 0], nodes[:, 1], color="#8493a0", lw=1.15, zorder=1)
    ax_airfoil.scatter(
        [case["x_stag"]], [case["y_stag"]], marker="*", s=95, color=INK,
        zorder=6, edgecolor="white", linewidth=0.4,
    )
    for times, branch, color in (
        (common_times, bu, BLUE),
        (common_times, bl, RED),
    ):
        _, xy = marker_positions(branch, times, nodes, s_nodes)
        ax_airfoil.scatter(
            xy[:, 0], xy[:, 1], s=28, marker="o", color=color,
            edgecolor="white", linewidth=0.45, zorder=4,
        )
    ax_airfoil.set_aspect("equal", adjustable="box")
    ax_airfoil.set_xlim(-0.04, 1.04)
    ax_airfoil.set_ylim(-0.065, 0.115)
    ax_airfoil.set_xlabel("$x/c$")
    ax_airfoil.set_ylabel("$y/c$")
    ax_airfoil.set_title("标记质点位置（蓝：上分支（经前缘），红：下分支；★：驻点；圆点间隔 $0.1t_u^*$）",
                         fontsize=10.5)
    ax_airfoil.grid(True, color=GRID, lw=0.5, alpha=0.45)

    # ---------------------------- 下：路程—时间曲线
    ax_time.plot(cu["t"], cu["l"], color=BLUE, lw=1.9, zorder=2)
    ax_time.plot(cl["t"], cl["l"], color=RED, lw=1.9, zorder=2)
    for times, branch, color in (
        (common_times[:-1], bu, BLUE),
        (common_times, bl, RED),
    ):
        tau, _ = marker_positions(branch, times, nodes, s_nodes)
        ax_time.scatter(times, tau - s0, s=24, color=color, edgecolor="white",
                        linewidth=0.45, zorder=4)
    ax_time.scatter([tu], [cu["l"][-1]], s=48, marker="s", color=BLUE,
                    edgecolor="white", linewidth=0.5, zorder=5)
    ax_time.scatter([tl], [cl["l"][-1]], s=48, marker="s", color=RED,
                    edgecolor="white", linewidth=0.5, zorder=5)
    y_arrow = max(cu["l"][-1], cl["l"][-1]) * 1.06
    ax_time.axvline(tu, color=BLUE, lw=0.9, ls="--", alpha=0.55)
    ax_time.axvline(tl, color=RED, lw=0.9, ls="--", alpha=0.55)
    ax_time.annotate(
        "", xy=(tl, y_arrow), xytext=(tu, y_arrow),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9),
    )
    ax_time.text((tu + tl) / 2, y_arrow * 1.005, "$\\Delta t^*$",
                 ha="center", va="bottom", color=INK, fontsize=9.5)
    box_text = (f"$t_u^*={tu:.4f}$\n$t_l^*={tl:.4f}$\n"
                f"$\\Delta t^*={tl-tu:.4f}$")
    ax_time.text(
        0.02, 0.97, box_text, transform=ax_time.transAxes, ha="left", va="top",
        color=INK, fontsize=10, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#c6d0da", alpha=0.95),
    )
    ax_time.set_xlim(0, tl * 1.07)
    ax_time.set_ylim(0, y_arrow * 1.16)
    ax_time.set_xlabel("$t^*=tU_\\infty/c$")
    ax_time.set_ylabel("$\\ell/c$（自释放点起算）")
    ax_time.set_title("表面路程随时间的变化（方块：到达后缘）", fontsize=10.5)
    ax_time.grid(True, color=GRID, lw=0.5, alpha=0.45)
    fig.suptitle(
        f"流体质点时间线（$\\alpha={case['alpha']:g}^\\circ$，$N={case['n_panels']}$，"
        f"$s_0={s0:g}c$）",
        fontsize=11.5, color=INK,
    )
    save(fig, out, "图2_流体质点时间线")


def compute_alpha_sweep(N, s0):
    rows = []
    for alpha in range(-5, 11):
        case = solve_case(N, alpha)
        bu, bl = make_branches(case, s0)
        rows.append(branch_summary(case, bu, bl, s0))
    return rows


def figure_alpha(rows, out, alpha_main):
    alphas = np.array([r["alpha_deg"] for r in rows], dtype=float)
    tu = np.array([r["t_u"] for r in rows], dtype=float)
    tl = np.array([r["t_l"] for r in rows], dtype=float)
    dt = np.array([r["dt"] for r in rows], dtype=float)
    # 到达时间差过零点
    zero_alpha = None
    for i in range(len(alphas) - 1):
        if dt[i] == 0 or dt[i] * dt[i + 1] < 0:
            zero_alpha = alphas[i] - dt[i] * (alphas[i + 1] - alphas[i]) / (dt[i + 1] - dt[i])
            break
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    ax1.plot(alphas, tu, "o-", color=BLUE, lw=1.7, ms=4)
    ax1.plot(alphas, tl, "s--", color=RED, lw=1.7, ms=4)
    ax1.set_xlim(-5.3, 12.8)
    ax1.set_ylim(0.80, 1.36)
    ax1.set_xticks(range(-5, 11, 2))
    ax1.annotate("上表面分支", xy=(10, tu[-1]), xytext=(7, 0),
                 textcoords="offset points", va="center", color=BLUE, fontsize=9.5)
    ax1.annotate("下表面分支", xy=(10, tl[-1]), xytext=(7, 0),
                 textcoords="offset points", va="center", color=RED, fontsize=9.5)
    ax1.set_xlabel("攻角 $\\alpha$ / (°)")
    ax1.set_ylabel("到达后缘的无量纲时间 $t^*$")
    ax1.set_title("两条表面分支的到达时间")
    ax1.grid(True, color=GRID, lw=0.5, alpha=0.45)
    if zero_alpha is not None:
        ax1.axvline(zero_alpha, color=INK, lw=0.8, ls=":", alpha=0.7)
    ax1.axvline(alpha_main, color=TEAL, lw=0.9, ls="--", alpha=0.7)
    ax1.text(alpha_main + 0.25, 1.345, "主算例", color=TEAL, fontsize=9, va="top")

    ax2.axhline(0, color="#8795a1", lw=0.9)
    ax2.plot(alphas, dt, "o-", color=INK, lw=1.7, ms=4)
    if zero_alpha is not None:
        ax2.axvline(zero_alpha, color=INK, lw=0.8, ls=":")
        ax2.scatter([zero_alpha], [0], color=TEAL, s=55, zorder=5, edgecolor="white")
        ax2.annotate(f"$\\alpha\\approx{zero_alpha:.2f}^\\circ$", (zero_alpha, 0),
                     xytext=(-6, 18), textcoords="offset points", ha="right", fontsize=9)
    ax2.axvline(alpha_main, color=TEAL, lw=0.9, ls="--", alpha=0.7)
    ax2.text(alpha_main + 0.25, 0.515, "主算例", color=TEAL, fontsize=9, va="top")
    ax2.set_xlim(-5.3, 10.6)
    ax2.set_ylim(-0.16, 0.53)
    ax2.set_xlabel("攻角 $\\alpha$ / (°)")
    ax2.set_ylabel("$\\Delta t^*=t_l^*-t_u^*$")
    ax2.set_title("到达时间差（正值表示上表面先到）")
    ax2.grid(True, color=GRID, lw=0.5, alpha=0.45)
    save(fig, out, "图3_到达时间随攻角变化")


def compute_grid(N_values, alpha, s0):
    rows = []
    for N in N_values:
        case = solve_case(N, alpha)
        bu, bl = make_branches(case, s0)
        s = branch_summary(case, bu, bl, s0)
        rows.append({
            "N": N, "t_u": s["t_u"], "t_l": s["t_l"], "dt": s["dt"],
            "stagnation_x_c": s["stagnation_x_c"], "stagnation_y_c": s["stagnation_y_c"],
        })
    finest = rows[-1]["dt"]
    for row in rows:
        row["dt_deviation_from_finest_pct"] = 100.0 * (row["dt"] - finest) / finest
    return rows


def compute_s0_sensitivity(N, alpha, s0_values):
    case = solve_case(N, alpha)
    rows = []
    for s0 in s0_values:
        bu, bl = make_branches(case, s0)
        s = branch_summary(case, bu, bl, s0)
        rows.append({
            "s0_over_c": s0, "t_u": s["t_u"], "t_l": s["t_l"], "dt": s["dt"],
            "path_u_over_c": s["path_u_over_c"], "path_l_over_c": s["path_l_over_c"],
            "mean_speed_u": s["mean_speed_u"], "mean_speed_l": s["mean_speed_l"],
        })
    return rows


def figure_sensitivity(grid_rows, s0_rows, out, s0_main, alpha_main):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), layout="constrained")
    Ns = np.array([r["N"] for r in grid_rows], dtype=float)
    dts = np.array([r["dt"] for r in grid_rows], dtype=float)
    ax1.plot(Ns, dts, "o-", color=BLUE, lw=1.7, ms=5)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(Ns, [str(int(n)) for n in Ns])
    ax1.set_xlabel("总面元数 $N$")
    ax1.set_ylabel("$\\Delta t^*$")
    ax1.set_title(f"网格收敛性（$\\alpha={alpha_main:g}^\\circ$）")
    ax1.grid(True, color=GRID, lw=0.5, alpha=0.45)
    ax1.margins(y=0.28)
    row_320 = next(r for r in grid_rows if r["N"] == 320)
    row_finest = grid_rows[-1]
    deviation = 100.0 * abs(row_320["dt"] - row_finest["dt"]) / abs(row_finest["dt"])
    ax1.scatter([320], [row_320["dt"]], s=70, color=RED, zorder=6,
                edgecolor="white", linewidth=0.5)
    ax1.text(
        0.97, 0.08,
        f"N=320（第3部分推荐）\n$\\Delta t^*={row_320['dt']:.4f}$\n"
        f"与 $N={int(row_finest['N'])}$ 相差 {deviation:.2f}%",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.8,
        color=INK, linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#c6d0da", alpha=0.95),
    )

    s0s = np.array([r["s0_over_c"] for r in s0_rows], dtype=float)
    dt0 = np.array([r["dt"] for r in s0_rows], dtype=float)
    ax2.plot(s0s, dt0, "o-", color=RED, lw=1.7, ms=5)
    ax2.set_xscale("log")
    ax2.set_xticks(s0s, [f"{v:g}" for v in s0s])
    ax2.set_xlabel("释放点距驻点的弧长 $s_0/c$")
    ax2.set_ylabel("$\\Delta t^*$")
    ax2.set_title("释放起点敏感性")
    ax2.grid(True, color=GRID, lw=0.5, alpha=0.45)
    ax2.margins(y=0.23)
    row_s0 = min(s0_rows, key=lambda r: abs(r["s0_over_c"] - s0_main))
    ax2.scatter([s0_main], [row_s0["dt"]], s=70, color=INK, zorder=6,
                edgecolor="white", linewidth=0.5)
    ax2.text(
        0.97, 0.96,
        f"本报告取 $s_0={s0_main:g}c$\n$\\Delta t^*={row_s0['dt']:.4f}$",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.8,
        color=INK, linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#c6d0da", alpha=0.95),
    )
    save(fig, out, "图4_网格与起点敏感性")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=4.0, help="主算例攻角（度）")
    parser.add_argument("--panels", type=int, default=320, help="主算例总面元数（偶数）")
    parser.add_argument("--s0", type=float, default=0.005, help="距驻点的释放弧长（c 的倍数）")
    parser.add_argument("--eps", type=float, default=0.0005, help="二维校验的离壁距离（c 的倍数）")
    parser.add_argument("--out", type=Path, default=HERE / "计算结果",
                        help="结果目录")
    parser.add_argument("--no-sweep", action="store_true", help="跳过攻角扫描和敏感性计算")
    args = parser.parse_args()
    if args.panels < 8 or args.panels % 2:
        parser.error("--panels 必须是不小于 8 的偶数")
    if not np.isfinite(args.alpha):
        parser.error("--alpha 必须是有限数值")
    if not (np.isfinite(args.s0) and 0.0 < args.s0 < 1.0):
        parser.error("--s0 必须是 (0, 1) 内的有限数值")
    if not (np.isfinite(args.eps) and 0.0 < args.eps):
        parser.error("--eps 必须是有限正数")

    data_dir = args.out / "数据"
    fig_dir = args.out / "图表"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    case = solve_case(args.panels, args.alpha)
    bu, bl = make_branches(case, args.s0)
    summary = branch_summary(case, bu, bl, args.s0)
    summary["eps_2d_over_c"] = args.eps

    # 二维近壁追踪校验
    eps_values = sorted(set([0.0005, 0.001, 0.002, 0.005, 0.01, args.eps]))
    verification = compute_2d_verification(case, bu, bl, eps_values, args.s0)
    main_2d = min(verification, key=lambda r: abs(r["eps_over_c"] - args.eps))
    summary["t_u_2d"] = main_2d["t_u_2d"]
    summary["t_l_2d"] = main_2d["t_l_2d"]
    summary["dt_2d"] = main_2d["dt_2d"]
    summary["dt_2d_minus_surface"] = main_2d["err_dt"]

    write_dict_rows(data_dir / "到达时间_主算例.csv", [summary])
    write_dict_rows(data_dir / "二维追踪验证.csv", verification)

    # 主算例的速度分布
    n = case["n"]
    v_rows = []
    for i in range(case["n_panels"]):
        v_rows.append((
            i + 1, "upper" if i < n else "lower",
            *case["centers"][i], case["lengths"][i],
            case["result"]["speed"][i], case["result"]["cp"][i],
        ))
    write_rows(
        data_dir / "表面速度_主算例.csv",
        ["panel_id", "surface", "x_c", "y_c", "length_c", "vt_over_uinf", "cp"],
        v_rows,
    )

    # 时间线曲线和等时标记
    for name, branch in (("上分支", bu), ("下分支", bl)):
        curve = timeline_curve(branch, case["nodes"], case["s_nodes"])
        rows = []
        for j in range(len(curve["t"])):
            rows.append((
                curve["t"][j], curve["tau"][j], curve["l"][j],
                curve["x"][j], curve["y"][j], curve["v"][j],
            ))
        write_rows(
            data_dir / f"时间线_{name}.csv",
            ["t_star", "tau_over_c", "l_over_c", "x_c", "y_c", "speed_over_uinf"],
            rows,
        )

    marker_rows = []
    marker_times = np.linspace(0.0, float(bu.t[-1]), 11)
    for times, branch, label in (
        (marker_times[:-1], bu, "upper"),
        (marker_times, bl, "lower"),
    ):
        tau, xy = marker_positions(branch, times, case["nodes"], case["s_nodes"])
        for t, q, p in zip(times, tau, xy):
            marker_rows.append((label, "mark", t, q, p[0], p[1]))
    for times, branch, label in (
        ([float(bu.t[-1])], bu, "upper"),
        ([float(bl.t[-1])], bl, "lower"),
    ):
        tau, xy = marker_positions(branch, times, case["nodes"], case["s_nodes"])
        for t, q, p in zip(times, tau, xy):
            marker_rows.append((label, "arrival", t, q, p[0], p[1]))
    write_rows(
        data_dir / "等时标记.csv",
        ["branch", "kind", "t_star", "tau_over_c", "x_c", "y_c"],
        marker_rows,
    )

    figure_speed(case, fig_dir)
    figure_timeline(case, bu, bl, fig_dir, args.s0)

    if not args.no_sweep:
        alpha_rows = compute_alpha_sweep(args.panels, args.s0)
        write_dict_rows(data_dir / "到达时间_攻角扫描.csv", alpha_rows)
        figure_alpha(alpha_rows, fig_dir, args.alpha)

        grid_rows = compute_grid([80, 160, 320, 640, 1280], args.alpha, args.s0)
        write_dict_rows(data_dir / "网格收敛.csv", grid_rows)
        s0_rows = compute_s0_sensitivity(args.panels, args.alpha,
                                         [0.001, 0.002, 0.005, 0.01, 0.02])
        write_dict_rows(data_dir / "起点敏感性.csv", s0_rows)
        figure_sensitivity(grid_rows, s0_rows, fig_dir, args.s0, args.alpha)

    print("=" * 62)
    print(f"主算例：N={args.panels}, alpha={args.alpha:g}°, s0={args.s0:g}c")
    print(f"  上表面分支  t_u* = {summary['t_u']:.6f}")
    print(f"  下表面分支  t_l* = {summary['t_l']:.6f}")
    print(f"  到达时间差  Δt*  = {summary['dt']:.6f}（正值=上表面先到）")
    print(f"  上/下时间比       = {summary['t_u_over_t_l']:.6f}")
    print(f"  上分支路程  L_u/c = {summary['path_u_over_c']:.6f}")
    print(f"  下分支路程  L_l/c = {summary['path_l_over_c']:.6f}")
    print(f"  二维校验（eps={main_2d['eps_over_c']:g}c）Δt* = {summary['dt_2d']:.6f}")
    print(f"  二维与表面 Δt* 之差 = {summary['dt_2d_minus_surface']:+.3e}")
    print(f"  结果目录：{args.out.resolve()}")
    print("=" * 62)


if __name__ == "__main__":
    main()
