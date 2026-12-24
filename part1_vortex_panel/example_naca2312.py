"""示例算例：NACA 2312 涡面元法求解。

运行：
    python example_naca2312.py --panels 160 --alpha 0 4 8 --out results

说明：
    - 生成 NACA 2312 几何（余弦分布、闭合尾缘），组装影响系数矩阵并求解；
    - 打印每个攻角下的升力系数（C_L=-2Γ）、上/下表面最低 Cp 及位置、残差；
    - 输出 Cp 分布图与 CSV（Cp 数据、涡强分布、影响系数矩阵）。
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry import panel_nodes
from vortex_panel import assemble_system, panel_geometry, solve_full


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panels", type=int, default=160, help="总面元数（偶数，每面 80）")
    cli.add_argument("--alpha", type=float, nargs="+", default=[0, 4, 8], help="攻角（度）")
    cli.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = cli.parse_args()
    if args.panels < 8 or args.panels % 2:
        cli.error("--panels 必须为不小于 8 的偶数")
    args.out.mkdir(parents=True, exist_ok=True)

    n = args.panels // 2
    nodes = panel_nodes(n)
    centers, lengths, _, _ = panel_geometry(nodes)

    # 组装一次影响系数矩阵（与攻角无关），展示其维度
    system, velocity, tangents, normals = assemble_system(nodes)
    print("=" * 64)
    print("NACA 2312 涡面元法示例算例")
    print("=" * 64)
    print(f"面元数 N           = {args.panels}")
    print(f"节点数 N+1         = {nodes.shape[0]}")
    print(f"影响系数矩阵维度    = {system.shape}（前 N 行法向条件 + 1 行 Kutta 条件）")
    print(f"速度影响矩阵维度    = {velocity.shape}")

    # 保存完整影响系数矩阵（含 Kutta 条件行，(N+1) x (N+1)）供检查
    np.savetxt(args.out / "影响系数矩阵A.csv", system, delimiter=",",
               header="A[i,k] = n_i · V_ik，末行为 Kutta 条件行（无表头行号）",
               comments="", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7, 5))
    summary_rows = []
    for alpha in args.alpha:
        res = solve_full(nodes, alpha)
        cp = res["cp"]
        gamma = res["gamma"]
        cl = -2 * res["circulation"]  # C_L = -2Γ：逆时针环量 Γ<0 对应正升力
        upper_cp = cp[:n]
        lower_cp = cp[n:]
        upper_min_idx = int(np.argmin(upper_cp))
        lower_min_idx = int(np.argmin(lower_cp))
        te_dcp = abs(cp[0] - cp[-1])

        print("-" * 64)
        print(f"攻角 α = {alpha:g}°")
        print(f"  升力系数 C_L = -2Γ       = {cl:+.5f}")
        print(f"  上表面最低 Cp             = {upper_cp[upper_min_idx]:+.5f}"
              f"  @ x/c = {centers[upper_min_idx, 0]:.4f}")
        print(f"  下表面最低 Cp             = {lower_cp[lower_min_idx]:+.5f}"
              f"  @ x/c = {centers[n + lower_min_idx, 0]:.4f}")
        print(f"  尾缘相邻 Cp 差            = {te_dcp:.3e}")
        print(f"  法向残差 max|Vn|/V_inf    = {res['normal_error']:.3e}")
        print(f"  Kutta 残差 |γ0+γN|        = {res['kutta_error']:.3e}")
        summary_rows.append((alpha, cl, res["circulation"], res["normal_error"],
                             res["kutta_error"], te_dcp))

        # Cp 分布图（负 Cp 画在上方，与第 2 部分一致）
        ax.plot(centers[:n, 0], cp[:n], label=f"upper, α={alpha:g}°")
        ax.plot(centers[n:, 0], cp[n:], label=f"lower, α={alpha:g}°")

        # 保存该攻角的 Cp 与涡强数据
        write_csv(args.out / f"cp_alpha{alpha:g}.csv",
                  ["panel_id", "surface", "x_c", "y_c", "vt_over_uinf", "cp"],
                  [(i + 1, "upper" if i < n else "lower", *centers[i], res["speed"][i], cp[i])
                   for i in range(len(cp))])
        write_csv(args.out / f"gamma_alpha{alpha:g}.csv",
                  ["node_id", "x", "y", "gamma"],
                  [(i, *nodes[i], gamma[i]) for i in range(len(gamma))])

    ax.axhline(0, color="#59676f", lw=0.8, ls="--")
    ax.set(xlabel="$x/c$", ylabel="$C_p$", title=f"NACA 2312 · {args.panels} panels")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "cp_distribution.png", dpi=200)
    plt.close(fig)

    write_csv(args.out / "summary.csv",
              ["alpha_deg", "cl", "circulation", "normal_error", "kutta_error",
               "adjacent_te_cp_difference"], summary_rows)
    print("=" * 64)
    print(f"输出已写入目录：{args.out}")


if __name__ == "__main__":
    main()
