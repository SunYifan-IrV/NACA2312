"""NACA 四位数字翼型坐标生成（与第 2 部分一致的最小实现）。

说明：翼型几何与面元划分由第 2 部分（`part2/翼型与压力系数计算.py`）负责，
本文件仅为让第 1 部分的示例算例与回归测试可独立运行而提供同式实现；
请以第 2 部分为准，勿在此处改动参数。

约定（与第 2 部分一致）：
- 坐标/长度按弦长归一化；
- x 采用余弦分布 x = (1 - cosθ)/2，θ∈[0,π]，前缘加密；
- 尾缘闭合（厚度 yt[-1] = 0）。
"""

import numpy as np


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
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        slope = np.zeros_like(x)
    else:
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
