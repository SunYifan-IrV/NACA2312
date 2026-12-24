"""NACA 2312：网格加密、升力计算、收敛分析、计时及绘图。"""

import argparse
import csv
import math
import os
import sys
from statistics import median
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "part1_vortex_panel"))
from geometry import panel_nodes
from vortex_panel import solve_full


def relative_percent(value, reference):
    """以细网格值或环量法值为分母，分母接近零时留空。"""
    if abs(reference) < 1e-12:
        return None
    return 100 * abs(value - reference) / abs(reference)


def calculate(count, alpha_deg, tables):
    """每档只求解一次，输出逐点记录并返回轻量汇总。"""
    half = count // 2
    nodes = panel_nodes(half)
    result = solve_full(nodes, alpha_deg)
    cp = result["cp"]
    lengths = result["lengths"]
    normals = result["normals"]
    gamma = result["gamma"]
    centers = result["centers"]

    # 第一部分使用内法向，压力作用方向与其一致，坐标已按弦长归一化。
    alpha = np.deg2rad(alpha_deg)
    lift_axis = np.array([-np.sin(alpha), np.cos(alpha)])
    panel_lift = cp * lengths * (normals @ lift_axis)
    cl_pressure = float(panel_lift.sum())

    # 线性涡强的精确分段积分。首末尾缘节点各自只分配一段的半长。
    mean_gamma = (gamma[:-1] + gamma[1:]) / 2
    panel_circulation = mean_gamma * lengths
    weights = np.zeros(count + 1)
    weights[:-1] += lengths / 2
    weights[1:] += lengths / 2
    node_circulation = gamma * weights
    circulation = result["circulation"]
    cl_kj = -2 * circulation

    checks = [cl_pressure, circulation, result["normal_error"], result["kutta_error"]]
    if not np.all(np.isfinite(checks)):
        raise ValueError(f"N={count} 出现非有限结果")
    np.testing.assert_allclose(
        [node_circulation.sum(), panel_circulation.sum()],
        circulation, rtol=1e-11, atol=1e-12,
    )

    for i in range(count):
        side = "upper" if i < half else "lower"
        key = (count, alpha_deg, i + 1, side)
        tables["压力系数分布"].append(
            (*key, *centers[i], result["speed"][i], cp[i])
        )
        tables["面元几何与环量"].append((
            *key, i, i + 1, *nodes[i], *nodes[i + 1], lengths[i],
            *normals[i], mean_gamma[i], panel_circulation[i], panel_lift[i],
        ))
    for i, point in enumerate(nodes):
        contribution = node_circulation[i]
        tables["节点涡强与环量贡献"].append((
            count, alpha_deg, i, *point, gamma[i], abs(gamma[i]),
            contribution, abs(contribution),
        ))

    peak = int(np.argmin(cp[:half]))
    return {
        "N": count, "alpha_deg": alpha_deg, "circulation": circulation,
        "cl_pressure": cl_pressure, "cl_kj": cl_kj,
        "pressure_change_pct": None, "kj_change_pct": None,
        "abs_difference": abs(cl_pressure - cl_kj),
        "difference_pct": relative_percent(cl_pressure, cl_kj),
        "upper_cp_min": cp[peak], "peak_x_c": centers[peak, 0],
        "normal_error": result["normal_error"], "kutta_error": result["kutta_error"],
        "recommended": False, "comparison_group": False,
    }


def assess(rows, tolerance):
    """从第二档起记录相邻变化率，候选档后至少保留一次加密复核。"""
    last_failed = 0
    for index in range(1, len(rows)):
        coarse, fine = rows[index - 1], rows[index]
        for method in ("pressure", "kj"):
            key = "cl_" + method
            change = relative_percent(coarse[key], fine[key])
            fine[method + "_change_pct"] = change
            if change is None or change >= tolerance:
                last_failed = index

    candidate = last_failed + 1
    if candidate + 1 >= len(rows):
        return "尚无满足连续加密判据的推荐档，请继续加密。"
    rows[candidate]["recommended"] = True
    count = rows[candidate]["N"]
    if candidate + 2 >= len(rows):
        return f"推荐 N={count}，三档对比尚需补算 N={4 * count}。"
    for row in rows[candidate:candidate + 3]:
        row["comparison_group"] = True
    return f"推荐 N={count}，重点对比 {count}、{2 * count}、{4 * count}。"


def export(folder, tables, rows):
    headers = {
        "压力系数分布": "N alpha_deg panel_id surface x_c y_c vt_over_uinf cp",
        "节点涡强与环量贡献": (
            "N alpha_deg node_id x_c y_c gamma abs_gamma "
            "circulation_contribution abs_circulation_contribution"
        ),
        "面元几何与环量": (
            "N alpha_deg panel_id surface start_node end_node x_start_c y_start_c "
            "x_end_c y_end_c length_c nx ny gamma_mean circulation_panel cl_contribution"
        ),
    }
    folder.mkdir(parents=True, exist_ok=True)
    # 先写完四张表，再替换目标文件。目标被 Excel 占用时提前检查。
    with TemporaryDirectory(dir=folder) as staging:
        for name, records in tables.items():
            with (Path(staging) / (name + ".csv")).open(
                "w", encoding="utf-8-sig", newline=""
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(headers[name].split())
                writer.writerows(records)
        summary = Path(staging) / "网格收敛与升力对比.csv"
        with summary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        files = list(Path(staging).glob("*.csv"))
        for file in files:
            target = folder / file.name
            if target.exists():
                with target.open("r+b"):
                    pass
        for file in files:
            file.replace(folder / file.name)


def write(folder, name, header, rows):
    with (folder / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def analyze(folder):
    with (folder / "网格收敛与升力对比.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    counts = [int(r["N"]) for r in rows]
    if counts != [20, 40, 80, 160, 320, 640, 1280] or any(float(r["alpha_deg"]) != 4 for r in rows):
        raise ValueError("请先运行默认 4° 七档算例")
    for row in rows:
        for key in ("cl_pressure", "cl_kj"):
            row[key] = float(row[key])

    estimates = []
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        for key in ("cl_pressure", "cl_kj"):
            coarse, mid, fine = a[key], b[key], c[key]
            d1, d2 = mid - coarse, fine - mid
            if d1 * d2 <= 0 or abs(d1) <= abs(d2):
                continue
            order = math.log2(d1 / d2)
            limit = fine + d2 / (2**order - 1)
            estimates.append([a["N"], b["N"], c["N"], key, order, limit,
                              100 * abs(coarse - limit) / abs(limit)])
    sensitivity = []
    for tol in (2, 1, .5, .2, .1):
        trial = [dict(r, recommended=False, comparison_group=False) for r in rows]
        assess(trial, tol)
        sensitivity.append([tol, next((r["N"] for r in trial if r["recommended"]), "待加密")])

    timings = []
    for count, row in zip(counts, rows):
        nodes = panel_nodes(count // 2)
        warmup = solve_full(nodes, 4)
        np.testing.assert_allclose(-2 * warmup["circulation"], row["cl_kj"], atol=1e-10, rtol=0)
        del warmup
        samples = []
        for _ in range(7):
            start = perf_counter()
            result = solve_full(nodes, 4)
            samples.append((perf_counter() - start) * 1000)
            del result
        timings.append([count, median(samples), *samples])
    write(folder, "观测收敛阶与外推.csv", "N N2 N4 method p cl_extrapolated deviation_N_pct", estimates)
    write(folder, "判据敏感性.csv", "tolerance_pct recommended_N", sensitivity)
    write(folder, "求解耗时.csv", "N median_ms " + " ".join(f"run{i}_ms" for i in range(1,8)), timings)


BLUE, RED, TEAL, INK = "#17558b", "#c54b20", "#00786c", "#20364a"
COLORS = ["#b93e1c", "#cc7b00", "#9650a0", "#107f70", "#3477b6", "#5961aa", "#122f50"]
STYLES = ["--", "-.", ":", "--", "-.", ":", "-"]
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "Source Han Sans SC", "PingFang SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
    "font.size": 11, "mathtext.fontset": "stix", "axes.spines.top": False,
    "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#92a1af", "xtick.color": INK, "ytick.color": INK,
    "axes.unicode_minus": False, "legend.frameon": False, "axes.axisbelow": True,
})


def read_table(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def mesh_figure(groups, folder):
    fig, axes = plt.subplots(len(groups), 2, figsize=(11, 1.58 * len(groups) + 1),
                             width_ratios=[2.25, 1], squeeze=False)
    fig.subplots_adjust(top=.92, bottom=.06, hspace=.25, wspace=.18)
    for index, (count, (nodes, panels, pressure)) in enumerate(groups.items()):
        x, y = column(nodes, "x_c"), column(nodes, "y_c")
        xc, yc = column(pressure, "x_c"), column(pressure, "y_c")
        np.testing.assert_allclose(x[:-1], column(panels, "x_start_c"))
        np.testing.assert_allclose(y[:-1], column(panels, "y_start_c"))
        for j, ax in enumerate(axes[index]):
            if j == 0:
                ax.set_aspect("equal", adjustable="box")
            ax.set_xlim((-.012, 1.012) if j == 0 else (-.002, .033))
            ax.set_ylim((-.065, .102) if j == 0 else (-.029, .038))
            ax.axhline(0, color="#c4cdd5", lw=.6)
            ax.plot(x, y, color=BLUE, lw=.95)
            size = max(1.1, 3.6 - .47 * index) + j
            ax.plot(x, y, "o", color=BLUE, ms=size, mew=0, label="面元节点")
            ax.plot(xc, yc, ".", color=RED, ms=size*1.15, mew=0, label="控制点")
            if j == 0:
                ax.set_ylabel(f"N = {count}", rotation=0, ha="right", va="center", labelpad=10)
                ax.set_yticks([-.05, 0, .05])
            else:
                ax.set_xticks([0, .01, .02, .03])
                ax.set_yticks([-.02, 0, .02])
            ax.tick_params(labelsize=8, length=2, labelbottom=index == len(groups)-1)
            if index == len(groups)-1:
                ax.set_xlabel("$x/c$")
    axes[0, 0].set_title("翼型轮廓", pad=10)
    axes[0, 1].set_title("前缘局部（横向放大）", pad=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, markerscale=1.6)
    fig.text(.01, .975, "纵坐标  $y/c$", fontsize=10)
    save(fig, folder, "图1_翼型建模与面元划分")


def pressure_figure(groups, folder, alpha):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(top=.83, bottom=.09, left=.08, right=.98, wspace=.23, hspace=.4)
    for index, (count, (_, _, pressure)) in enumerate(groups.items()):
        for j, side in enumerate(("upper", "lower")):
            rows = [row for row in pressure if row["surface"] == side]
            x, cp = column(rows, "x_c"), column(rows, "cp")
            color = COLORS[index % len(COLORS)]
            for i, ax in enumerate(axes[:, j]):
                ax.plot(x, cp, STYLES[index % len(STYLES)], color=color, lw=1.4,
                        label=str(count), marker="o" if i and count <= 160 else None, ms=3)
                if i and j == 0:
                    peak = cp.argmin()
                    ax.scatter(x[peak], cp[peak], color=color, s=28, zorder=4,
                               edgecolor="white", linewidth=.5)
    for j, side in enumerate(("上表面", "下表面")):
        for i, ax in enumerate(axes[:, j]):
            ax.set(xlabel="$x/c$", ylabel="$C_p$")
            ax.grid(alpha=.23)
            if i == 0:
                ax.set(xlim=(-.01, 1.01), ylim=(1.1, -1.45), title=side+"压力系数")
            elif j == 0:
                ax.set(xlim=(0, .08), ylim=(-1.0, -1.37), title="上表面前缘吸力峰")
            else:
                ax.set(xlim=(0, .08), ylim=(1.05, -.05), title="下表面前缘")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=len(groups),
               loc="upper center", title=rf"$\alpha={alpha:g}^\circ$    总面元数 $N$")
    save(fig, folder, "图2_压力系数分布对比")


def base_axis(ax, counts):
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [str(int(n)) for n in counts])
    ax.set_xlabel("总面元数 $N$")
    ax.grid(alpha=.23)


def lift_figures(rows, folder, alpha, tol):
    counts = column(rows, "N")
    selected = np.array([r["comparison_group"] == "True" for r in rows])
    methods = [("pressure", BLUE, "o-", "压强积分法"), ("kj", RED, "s--", "茹科夫斯基定理")]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), width_ratios=[1.6, 1], layout="constrained")
    for ax, mask in zip(axes, [np.ones(len(rows), dtype=bool), selected]):
        base_axis(ax, counts[mask])
        ax.set_ylabel("升力系数 $C_L$")
        for method, color, style, label in methods:
            ax.plot(counts[mask], column(rows, "cl_"+method)[mask], style, color=color,
                    label=label, lw=1.8, ms=6)
    axes[0].legend(loc="lower right")
    axes[0].set_title(rf"全部网格（$\alpha={alpha:g}^\circ$）")
    axes[1].set_title("三组对比网格局部放大")
    save(fig, folder, "图3_升力系数收敛曲线")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    base_axis(ax, counts[1:])
    ax.set_yscale("log")
    ax.set_ylabel("相邻网格变化率（%）")
    ax.set_xticks(counts[1:], [f"{a:.0f}→{b:.0f}" for a,b in zip(counts, counts[1:])])
    ax.set_xlabel("面元数加密区间")
    for method, color, style, label in methods:
        ax.plot(counts[1:], column(rows[1:], method+"_change_pct"), style, color=color,
                lw=1.8, ms=6, label=label)
    ax.axhline(tol, color=TEAL, ls=":", lw=2, label=f"判据 {tol:g}%")
    ax.legend(ncol=3, loc="lower left")
    ax.set_ylim(bottom=ax.get_ylim()[0]/3)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    save(fig, folder, "图4_网格加密相对变化率")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    base_axis(ax, counts)
    diff = column(rows, "difference_pct")
    ax.set_yscale("log", base=2)
    ax.set_yticks([.0625,.125,.25,.5,1,2,4], ["0.0625","0.125","0.25","0.5","1","2","4"])
    ax.set_ylabel("两种升力算法的相对差异（%）")
    ax.plot(counts, diff, "o-", lw=1.8, color=BLUE, label="全部网格")
    ax.scatter(counts[selected], diff[selected], s=75, color=RED, zorder=4, label="重点对比网格")
    for n, value, chosen in zip(counts, diff, selected):
        ax.annotate(f"{value:.4f}%", (n,value), xytext=(0,10), textcoords="offset points",
                    ha="center", color=RED if chosen else BLUE, fontsize=10)
    ax.margins(x=.08, y=.13)
    ax.legend(loc="upper right")
    save(fig, folder, "图5_两种升力算法相对差异")


def plot(data, output, tol):
    rows = read_table(data, "网格收敛与升力对比")
    if sum(row["comparison_group"] == "True" for row in rows) != 3:
        raise ValueError("需要含三组对比网格的完整计算数据。")
    alpha = float(rows[0]["alpha_deg"])
    tables = [read_table(data, name) for name in
              ("节点涡强与环量贡献", "面元几何与环量", "压力系数分布")]
    groups = {int(row["N"]): [[r for r in table if r["N"] == row["N"]] for table in tables]
              for row in rows}
    output.mkdir(parents=True, exist_ok=True)
    mesh_figure(groups, output)
    pressure_figure(groups, output, alpha)
    lift_figures(rows, output, alpha, tol)


def calculate_all(args):
    tables = {name: [] for name in ("压力系数分布", "节点涡强与环量贡献", "面元几何与环量")}
    rows = []
    for count in args.panels:
        row = calculate(count, args.alpha, tables)
        rows.append(row)
        print(f"N={count:4d}  CL(p)={row['cl_pressure']:.8f}  CL(KJ)={row['cl_kj']:.8f}")
    message = assess(rows, args.tol)
    export(args.data, tables, rows)
    print(message)
    print("输出目录", args.data.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=4.0, help="攻角（度）")
    parser.add_argument("--panels", type=int, nargs="+",
                        default=[20, 40, 80, 160, 320, 640, 1280])
    parser.add_argument("--tol", type=float, default=0.5, help="百分数，默认 0.5")
    parser.add_argument("--stage", choices=["all", "compute", "analyze", "plot"],
                        help="默认完整复现；自定义攻角或网格时默认只计算")
    parser.add_argument("--out", "--data", dest="data", type=Path, help="数据目录")
    parser.add_argument("--figures", type=Path, help="图片目录")
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("攻角须为有限值，容差须为有限正数")
    if args.panels[0] < 8 or args.panels[0] % 2 or any(
        fine != 2 * coarse for coarse, fine in zip(args.panels, args.panels[1:])
    ):
        parser.error("总面元数须从不小于 8 的偶数开始，按顺序逐级加倍")


    standard = args.alpha == 4 and args.panels == [20, 40, 80, 160, 320, 640, 1280]
    stage = args.stage or ("all" if standard and args.tol == 0.5 else "compute")
    if stage == "all" and not standard:
        parser.error("完整报告使用 4° 七档算例，其他工况请使用 --stage compute")
    figures = args.figures or (args.data / "图表" if args.data else HERE / "计算结果" / "图表")
    args.data = args.data or HERE / "计算结果" / "数据"
    if stage in ("all", "compute"):
        calculate_all(args)
    if stage in ("all", "analyze"):
        analyze(args.data)
        print("收敛分析及计时已完成", args.data.resolve())
    if stage in ("all", "plot"):
        plot(args.data, figures, args.tol)
        print("图表已生成", figures.resolve())


if __name__ == "__main__":
    main()
