"""WSN 覆盖优化问题建模。

问题：在 15×15（百米）农田的 225 个网格监测点中，从 40 个候选安装位置里
选择不超过 K=14 个位置部署传感器（感知半径 R=3.2 百米），使区域覆盖率最大。

核心加速技巧：把每个候选位置的覆盖范围预先算成一个 225 位的整数掩码，
个体适应度只需做按位或 + 统计 1 的个数，复杂度从 O(40×225) 降到 O(40)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

import config as C


@dataclass
class WSNProblem:
    """一个具体的问题实例（候选点、网格点、覆盖掩码）。"""

    cand: np.ndarray            # (N_CAND, 2) 候选位置坐标
    grid: np.ndarray            # (GRID_N**2, 2) 网格点坐标
    mask: List[int]             # 每个候选位置的覆盖位掩码
    n_cells: int
    R: float

    # ---------- 覆盖率计算 ----------
    def coverage_of(self, xs: Sequence[int]) -> float:
        """给定 0/1 部署向量，返回区域覆盖率（被覆盖网格点占比）。"""
        m = 0
        for i, x in enumerate(xs):
            if x:
                m |= self.mask[i]
        return m.bit_count() / self.n_cells

    # ---------- 约束与适应度 ----------
    def over_budget(self, xs: Sequence[int]) -> int:
        return max(0, int(np.sum(xs)) - C.K_BUDGET)

    def fitness(self, xs: Sequence[int]) -> float:
        """硬约束适应度：任意超预算解都严格劣于任意可行解。

        覆盖率位于 [0, 1]。对不可行解施加至少 1.0 的固定惩罚，
        再按超额节点数追加惩罚，避免固定小罚系数导致高覆盖的超预算解
        反而胜过低覆盖的可行解。
        """
        raw = self.coverage_of(xs)
        excess = self.over_budget(xs)
        return raw if excess == 0 else raw - 1.0 - excess


def build_problem(seed: int = C.DATA_SEED, R: float = C.R_SENSE) -> WSNProblem:
    """按固定种子生成候选点、网格点并预计算覆盖掩码。

    所有独立运行面对的是同一个问题实例（只有算法随机种子不同），
    这样统计对比才具备公平性。
    """
    rng = np.random.default_rng(seed)

    # 网格点：15×15 均匀分布，取每个网格单元的中心
    axis = (np.arange(C.GRID_N) + 0.5) * (C.AREA / C.GRID_N)
    gx, gy = np.meshgrid(axis, axis)
    grid = np.column_stack([gx.ravel(), gy.ravel()])          # (225, 2)

    # 候选位置：40 个随机勘察点，均匀分布在整个农田
    cand = rng.uniform(0.0, C.AREA, size=(C.N_CAND, 2))        # (40, 2)

    # 覆盖矩阵 c_ij = 1 ⇔ ‖p_j − q_i‖₂ ≤ R，压缩为位掩码
    d2 = ((grid[None, :, :] - cand[:, None, :]) ** 2).sum(-1)  # (40, 225)
    cover = d2 <= R * R
    mask = [int("".join("1" if v else "0" for v in row[::-1]), 2) for row in cover]

    n_cells = grid.shape[0]
    return WSNProblem(cand=cand, grid=grid, mask=mask, n_cells=n_cells, R=R)


if __name__ == "__main__":
    p = build_problem()
    print(f"候选位置 {len(p.mask)} 个，网格点 {p.n_cells} 个，感知半径 R={p.R}")
    print("每个候选位置平均可覆盖网格点数：",
          round(float(np.mean([m.bit_count() for m in p.mask])), 2))
    greedy = p.coverage_of([1] * C.K_BUDGET + [0] * (C.N_CAND - C.K_BUDGET))
    print("前 14 个候选点全选的覆盖率（一个可行解示例）：", round(greedy, 4))
