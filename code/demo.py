"""答辩现场演示脚本：现场跑真实算法，几秒内出结果。

用法：
    python demo.py          # 完整演示（约 10–30 秒，取决于机器）
    python demo.py fast     # 极简演示（约 2 秒，设备慢或时间紧时用）

演示内容（全部为现场实时计算，不是读预先存好的结果）：
    1. 普通 GA vs 双倍体 GA 逐代覆盖率进度条（肉眼可见双倍体前期更慢）
    2. 三种算法的解质量对比（普通 GA / 双倍体 GA / 贪心算法）
    3. 双倍体机制内部观测：A/B 链杂合度塌缩 vs 显性位串 F 维持多样性
    4. 传感器失效 → 覆盖率骤降 → 重优化恢复 的完整过程

注意：本脚本为演示用缩小规模（见下方 RUNS / GENS 参数），报告正文的数据来自
main.py 的完整实验（静态 70 次、动态 30 次、参数敏感性 9 组×10 次）。
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

import config as C
from ga import DiploidGA, SimpleGA
from problem import build_problem

# ---------------- 演示规模（缩小，保证现场 30 秒内跑完）----------------
FAST = len(sys.argv) > 1 and sys.argv[1] == "fast"
RUNS = 1 if FAST else 8           # 独立运行次数
GENS = 60 if FAST else 120        # 演化代数
RECOVER_GENS = 40                 # 失效后重优化代数
N_FAIL = 4                        # 失效节点数
BAR_LO, BAR_HI = 0.90, 1.00       # 进度条的覆盖率显示区间

SEP = "─" * 74


def bar(cov: float, width: int = 40) -> str:
    """把覆盖率画成进度条，便于现场肉眼观察搜索过程。"""
    k = (cov - BAR_LO) / (BAR_HI - BAR_LO)
    k = 0.0 if k < 0 else (1.0 if k > 1 else k)
    n = int(round(k * width))
    return "█" * n + "·" * (width - n)


def greedy_solution(prob, k: int = C.K_BUDGET):
    """贪心基线：每次选择边际覆盖增益最大的候选位置。"""
    chosen, mask = [], 0
    for _ in range(k):
        best_i, best_gain = -1, -1
        for i in range(len(prob.mask)):
            if i in chosen:
                continue
            gain = (mask | prob.mask[i]).bit_count() - mask.bit_count()
            if gain > best_gain:
                best_i, best_gain = i, gain
        chosen.append(best_i)
        mask |= prob.mask[best_i]
    return chosen


# ======================================================================
# 演示 1：两算法逐代进度条
# ======================================================================
def demo_race(prob) -> dict:
    print(SEP)
    print(f"演示 1  普通 GA vs 双倍体 GA 的逐代搜索过程（{GENS} 代，现场实时计算）")
    print(SEP)
    print("  每一行 = 第 10/20/... 代的种群历史最优覆盖率\n")
    result = {}
    for name, cls in (("普通 GA", SimpleGA), ("双倍体 GA", DiploidGA)):
        alg = cls(gens=GENS)
        t0 = time.perf_counter()
        res = alg.run(prob, seed=2024)
        dt = time.perf_counter() - t0
        curve = res["history"]["best"]
        result[name] = res
        print(f"  【{name}】")
        step = max(1, GENS // 6)
        shown = list(range(0, len(curve), step))
        if shown[-1] != len(curve) - 1:
            shown.append(len(curve) - 1)
        for g in shown:
            print(f"    第 {g:>3} 代  {bar(curve[g])}  {curve[g]:.4f}")
        print(f"    → 最终覆盖率 {res['best_coverage']:.4f}，"
              f"末代表型多样性 {res['history']['div'][-1]:.3f}，耗时 {dt:.2f} s\n")
    return result


# ======================================================================
# 演示 2：三算法解质量对比（含贪心基线）
# ======================================================================
def demo_three(prob) -> None:
    print(SEP)
    print(f"演示 2  解质量对比：普通 GA / 双倍体 GA / 贪心算法（各 {RUNS} 次独立运行）")
    print(SEP)
    chosen = greedy_solution(prob)
    gc = prob.coverage_of([1 if i in chosen else 0 for i in range(len(prob.mask))])
    print(f"  {'算法':<12}{'平均覆盖率':>12}{'最差':>10}{'平均收敛代数':>14}{'末代多样性':>12}")
    rows = [("贪心算法", gc, gc, "—", "—")]
    for name, cls in (("普通 GA", SimpleGA), ("双倍体 GA", DiploidGA)):
        covs, convs, divs = [], [], []
        for s in range(RUNS):
            res = cls(gens=GENS).run(prob, seed=1000 + s)
            covs.append(res["best_coverage"])
            divs.append(float(res["history"]["div"][-1]))
            ok = np.nonzero(res["history"]["best"] >= res["best_coverage"] * 0.99)[0]
            convs.append(int(ok[0]) if ok.size else len(res["history"]["best"]) - 1)
        rows.append((name, float(np.mean(covs)), float(np.min(covs)),
                     f"{np.mean(convs):.1f}", f"{np.mean(divs):.3f}"))
    for name, mean, worst, conv, div in rows:
        print(f"  {name:<12}{mean:>12.4f}{worst:>10.4f}{conv:>14}{div:>12}")
    print("\n  说明：贪心算法毫秒级出解但无回溯；双倍体 GA 的价值在于解的稳定性与多样性。\n")


# ======================================================================
# 演示 3：双倍体机制内部观测
# ======================================================================
def demo_mechanism(prob) -> None:
    print(SEP)
    print("演示 3  双倍体机制内部观测：隐性等位基因库是怎么工作的")
    print(SEP)
    print("  （数据来自真实演化过程，DiploidGA(observe=True) 每代记录）\n")
    alg = DiploidGA(gens=GENS, observe=True)
    alg.run(prob, seed=2024)
    st = alg.stats
    print(f"  {'代数':>5}{'A/B 链杂合度':>14}{'F 位多样性':>12}"
          f"{'表型多样性':>12}{'显性翻转位数':>14}")
    step = max(1, len(st) // 6)
    for i in range(0, len(st), step):
        s = st[i]
        print(f"  {s['gen']:>5}{s['het']:>14.4f}{s['f_div']:>12.3f}"
              f"{s['div']:>12.3f}{s['flips']:>14.0f}")
    print(f"\n  初始杂合度 {st[0]['het']:.4f} → 末代 {st[-1]['het']:.4f}"
          f"（快速收敛，约第 10 代后基本稳定）")
    print(f"  但同期表型多样性仍保持 {st[-1]['div']:.3f}，F 位多样性 {st[-1]['f_div']:.3f}；"
          f"全程 {sum(s['flips'] for s in st):.0f} 次显性翻转被触发。")
    print("  机制解释：在有限种群中，选择压力会迅速把 A、B 两条链推向一致（杂合度塌缩），")
    print("  真正长期维持表型多样性的是显性位串 F——它持续重排同一份基因型的表达方式，")
    print("  因此双倍体不是靠“两条链长期不同”，而是靠 F 提供可切换的备选表达方案。\n")


# ======================================================================
# 演示 4：传感器失效 → 重优化
# ======================================================================
def demo_failure(prob) -> None:
    print(SEP)
    print(f"演示 4  传感器失效事件与重优化（{N_FAIL} 个关键节点失效后继续演化 {RECOVER_GENS} 代）")
    print(SEP)
    basis = DiploidGA(gens=100).run(prob, seed=2024)
    x = basis["best_x"]
    cov_before = prob.coverage_of(x)

    # 挑边际覆盖贡献最大的 4 个已部署节点
    contrib = {}
    for i in np.nonzero(x)[0]:
        tmp = x.copy()
        tmp[i] = 0
        contrib[int(i)] = prob.coverage_of(tmp)
    fail_idx = sorted(contrib, key=lambda i: contrib[i])[:N_FAIL]

    x2 = x.copy()
    for i in fail_idx:
        x2[i] = 0
    cov_broken = prob.coverage_of(x2)
    print(f"  失效前覆盖率        {cov_before:.4f}  {bar(cov_before)}")
    print(f"  失效节点序号        {fail_idx}")
    print(f"  失效瞬间覆盖率      {cov_broken:.4f}  {bar(cov_broken)}   "
          f"↓ 损失 {(cov_before - cov_broken) * 225:.0f} 个网格点")

    dyn = np.ones(len(prob.mask), dtype=np.int8)
    for i in fail_idx:
        dyn[i] = 0
    ref = SimpleGA(gens=300).run(prob, seed=999, dyn=dyn)["best_coverage"]
    alg = DiploidGA(gens=RECOVER_GENS)
    alg.ref_coverage = float(ref)
    seed_pop = tuple(np.array([x] * 4, dtype=np.int8) for _ in range(3))
    res = alg.run(prob, seed=777, dyn=dyn, start_pop=seed_pop)
    curve = res["history"]["gens_best"]
    print(f"\n  重优化过程（参考可达覆盖率 {ref:.4f}）：")
    step = max(1, RECOVER_GENS // 4)
    shown = list(range(0, len(curve), step))
    if shown[-1] != len(curve) - 1:
        shown.append(len(curve) - 1)
    for g in shown:
        print(f"    第 {g:>3} 代  {bar(curve[g])}  {curve[g]:.4f}")
    print(f"\n  → 恢复代数 {res['recover_gen']}（重新达到参考可达覆盖率×98%），"
          f"最终覆盖率 {res['best_coverage']:.4f}")
    print("  → 关键点：热启动只注入失效前最优解、其余个体重新随机，")
    print("     与完全重启相比不损失解质量，且不需要中断在线服务。\n")


def main() -> None:
    print("\n" + "=" * 74)
    print("  基于双倍体遗传算法的无线传感器网络覆盖优化 —— 现场演示")
    print(f"  问题规模：候选位置 {C.N_CAND} 个 / 网格点 {C.GRID_N ** 2} 个 / "
          f"感知半径 R={C.R_SENSE} / 预算 K={C.K_BUDGET}")
    print(f"  本次演示规模：{RUNS} 次运行 × {GENS} 代（报告正文为 70 次 × 200 代）")
    print("=" * 74 + "\n")
    t0 = time.perf_counter()
    prob = build_problem()
    demo_race(prob)
    demo_three(prob)
    demo_mechanism(prob)
    demo_failure(prob)
    print(SEP)
    print(f"演示结束，总耗时 {time.perf_counter() - t0:.1f} 秒。")
    print("报告正文的完整结果由 python main.py all 生成（约 147 秒）：")
    print("  静态实验 70 次、动态实验 30 次、参数敏感性 9 组×10 次。")
    print(SEP)


if __name__ == "__main__":
    main()
