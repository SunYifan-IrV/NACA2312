"""涡面元法求解器自检与回归测试。

可直接运行（python tests/test_vortex_panel.py），也可用 pytest 收集。
"""

import sys
from pathlib import Path

import numpy as np

# 将本目录的父目录加入 sys.path，以便导入 vortex_panel / geometry
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry import panel_nodes                             # noqa: E402
from vortex_panel import (                                   # noqa: E402
    assemble_system,
    induced_velocity,
    solve_full,
)

# 第 2 部分压力系数数据（回归基准，若存在）
PART2_CP = Path(__file__).resolve().parents[2] / "part2" / "计算结果" / "压力系数数据.csv"


def test_dimensions():
    n = 40  # 80 个面元
    nodes = panel_nodes(n)
    system, velocity, _, _ = assemble_system(nodes)
    N = 2 * n
    assert nodes.shape == (N + 1, 2)
    assert system.shape == (N + 1, N + 1)
    assert velocity.shape == (N, N + 1, 2)
    res = solve_full(nodes, 4.0)
    assert res["gamma"].shape == (N + 1,)
    assert res["cp"].shape == (N,)


def test_normal_and_kutta_residuals():
    nodes = panel_nodes(60)
    for alpha in (0.0, 4.0, 8.0):
        res = solve_full(nodes, alpha)
        assert res["normal_error"] < 1e-10, (alpha, res["normal_error"])
        assert res["kutta_error"] < 1e-12, (alpha, res["kutta_error"])


def _load_part2_cp(alpha_deg, path):
    import csv
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if abs(float(row["alpha_deg"]) - alpha_deg) < 1e-9:
                rows.append((int(row["panel_id"]), float(row["cp"])))
    rows.sort()
    return np.array([cp for _, cp in rows])


def test_regression_vs_part2():
    """与第 2 部分 160 面元、α=0/4/8° 的 Cp 数据回归比对（存在 CSV 时）。"""
    if not PART2_CP.exists():
        msg = f"未找到第 2 部分数据：{PART2_CP}"
        try:
            import pytest
            pytest.skip(msg)
        except ImportError:
            print(f"[skip] {msg}")
            return
    nodes = panel_nodes(80)  # 160 面元，与第 2 部分一致
    for alpha in (0.0, 4.0, 8.0):
        res = solve_full(nodes, alpha)
        ref = _load_part2_cp(alpha, PART2_CP)
        assert ref.shape == res["cp"].shape, (alpha, ref.shape, res["cp"].shape)
        assert np.allclose(res["cp"], ref, atol=1e-9), (
            alpha, np.max(np.abs(res["cp"] - ref)))


def test_far_field_decay():
    """远场诱导速度应近似 |Γ|/(2πR)，验证 induced_velocity 与总环量自洽。"""
    nodes = panel_nodes(40)
    res = solve_full(nodes, 4.0)
    gamma_circ = res["circulation"]
    centroid = nodes.mean(axis=0)
    for R in (50.0, 100.0):
        p = np.array([[centroid[0] + R, centroid[1]]])
        v = induced_velocity(p, nodes, res["gamma"])
        vmag = float(np.linalg.norm(v))
        expected = abs(gamma_circ) / (2 * np.pi * R)
        assert vmag > 0 and abs(vmag - expected) < 0.02 * expected, (R, vmag, expected)


def test_lift_slope_order():
    """升力系数 C_L=-2Γ 随攻角近似线性，斜率与薄翼理论 2π 同量级（定性自检）。"""
    nodes = panel_nodes(60)
    alphas_deg = np.array([-2.0, 0.0, 2.0, 4.0, 6.0])
    cl = np.array([-2 * solve_full(nodes, a)["circulation"] for a in alphas_deg])
    slope_per_rad = np.polyfit(np.deg2rad(alphas_deg), cl, 1)[0]
    assert 4.0 < slope_per_rad < 9.0, slope_per_rad  # 2π ≈ 6.28 附近，留足裕度


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {t.__name__}: {e}")
    print("-" * 60)
    print(f"{len(tests) - failures}/{len(tests)} 通过")
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
