"""标准遗传算法（GA）与双倍体遗传算法（DGA）的实现。

两个算法共享同一套主循环、选择算子、精英策略与终止条件，
唯一差别在编码方式与相应算子，从而保证对比的公平性：

    GA  : 单条 40 位 0/1 染色体 + 单点交叉 + 位翻转变异
    DGA : 两条同源染色体 (A, B) + 显性位串 F + 减数分裂 + 显性翻转

动态场景支持：传入 dyn_mask（每个候选位置的“是否可用”掩码），
用掩码屏蔽失效节点，模拟传感器失效后的重优化。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

import config as C
from problem import WSNProblem


# ----------------------------------------------------------------------
# 公共工具
# ----------------------------------------------------------------------
def tournament_idx(fits: np.ndarray, k: int, rng: np.random.Generator) -> int:
    """锦标赛选择：随机抽 k 个个体，返回适应度最高者的下标。"""
    idx = rng.integers(0, fits.size, size=k)
    return int(idx[int(np.argmax(fits[idx]))])


def tournament(pop: np.ndarray, fits: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """锦标赛选择：返回被选中的个体副本。"""
    return pop[tournament_idx(fits, k, rng)].copy()


def phenotype_diversity(pop: np.ndarray) -> float:
    """表型多样性：种群中互不相同的 0/1 串占比。"""
    return len({row.tobytes() for row in pop}) / pop.shape[0]


def allele_heterozygosity(a: np.ndarray, b: np.ndarray) -> float:
    """等位基因杂合度：A、B 两条链取值不同的位点比例（仅双倍体有意义）。"""
    return float(np.mean(a != b))


def evaluate(pop: np.ndarray, prob: WSNProblem, dyn: Optional[np.ndarray]) -> np.ndarray:
    """批量适应度评估，兼容动态屏蔽掩码。"""
    fits = np.empty(pop.shape[0], dtype=float)
    if dyn is None:
        for i, ind in enumerate(pop):
            fits[i] = prob.fitness(ind)
    else:
        for i, ind in enumerate(pop):
            fits[i] = prob.fitness(ind * dyn)
    return fits


# ----------------------------------------------------------------------
# 标准 GA
# ----------------------------------------------------------------------
class SimpleGA:
    """标准单倍体 GA：单点交叉 + 位翻转变异 + 精英保留 + 锦标赛选择。"""

    name = "普通 GA"

    def __init__(self, pop_size: int = C.POP, gens: int = C.GENS,
                 pc: float = C.PC, pm: float = C.PM,
                 elite: int = C.ELITE, tournament_k: int = C.TOURNAMENT,
                 recover_tol: float = C.RECOVER_TOL) -> None:
        self.pop_size, self.gens = pop_size, gens
        self.pc, self.pm, self.elite, self.tk = pc, pm, elite, tournament_k
        self.recover_tol = recover_tol
        # 动态场景下由独立长跑参考解给出的“预算内可达覆盖率”
        self.ref_coverage: Optional[float] = None

    # ---- 算子 ----
    def _init(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=(self.pop_size, n)).astype(np.int8)

    def _crossover(self, p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator):
        if rng.random() >= self.pc:
            return p1.copy(), p2.copy()
        point = rng.integers(1, p1.size)          # 单点交叉
        c1 = np.concatenate([p1[:point], p2[point:]])
        c2 = np.concatenate([p2[:point], p1[point:]])
        return c1, c2

    def _mutate(self, child: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        flip = rng.random(child.size) < self.pm      # 位翻转变异
        child = child.copy()
        child[flip] ^= 1
        return child

    # ---- 主循环 ----
    def run(self, prob: WSNProblem, seed: int, dyn: Optional[np.ndarray] = None,
            gens: Optional[int] = None, fail_gen: Optional[int] = None,
            fail_idx: Optional[Sequence[int]] = None,
            start_pop: Optional[np.ndarray] = None) -> Dict:
        gens = self.gens if gens is None else gens
        rng = np.random.default_rng(seed)
        n = len(prob.mask)
        pop = self._init(n, rng) if start_pop is None else start_pop.copy()
        dyn_cur = None if dyn is None else dyn.copy()
        for i in (fail_idx or []):                  # 初始即失效的节点
            dyn_cur[i] = 0

        history = {"best": [], "gens_best": [], "mean": [], "div": [], "het": []}
        best_ever, best_x = -np.inf, None
        recover_target = self.ref_coverage      # 由 run() 调用方按场景注入
        recover_gen = None
        recover_gen_strict = None

        for g in range(gens + 1):
            # --- 动态事件：第 fail_gen 代注入节点失效 ---
            if dyn is not None and fail_gen is not None and g == fail_gen:
                for i in fail_idx:
                    dyn_cur[i] = 0

            fits = evaluate(pop, prob, dyn_cur)
            i_best = int(np.argmax(fits))
            gen_best = float(fits[i_best])
            if gen_best > best_ever:
                best_ever, best_x = gen_best, pop[i_best].copy()
            history["best"].append(best_ever)
            history["gens_best"].append(gen_best)
            history["mean"].append(float(np.mean(fits)))
            history["div"].append(phenotype_diversity(pop))
            history["het"].append(0.0)

            # --- 恢复代数：本代最优解达到“参考可达覆盖率”的 recover_tol 倍 ---
            if recover_target is not None:
                if recover_gen is None and gen_best >= self.recover_tol * recover_target:
                    recover_gen = g
                if recover_gen_strict is None and gen_best >= C.RECOVER_TOL_STRICT * recover_target:
                    recover_gen_strict = g

            if g == gens:
                break

            # --- 生成下一代 ---
            # Keep exactly elite population slots. The previous code inserted
            # the best once and then inserted top-k again, giving SimpleGA elite+1
            # survivors while DGA retained exactly elite.
            order = np.argsort(-fits)
            new_pop = [pop[j].copy() for j in order[:max(0, self.elite)]]
            while len(new_pop) < self.pop_size:
                p1 = tournament(pop, fits, self.tk, rng)
                p2 = tournament(pop, fits, self.tk, rng)
                c1, c2 = self._crossover(p1, p2, rng)
                new_pop.append(self._mutate(c1, rng))
                if len(new_pop) < self.pop_size:
                    new_pop.append(self._mutate(c2, rng))
            pop = np.array(new_pop, dtype=np.int8)

        best_x = (best_x * dyn_cur).astype(np.int8) if dyn_cur is not None else best_x
        return {
            "best_fitness": float(prob.fitness(best_x)),
            "best_coverage": float(prob.coverage_of(best_x)),
            "best_x": best_x,
            "history": {k: np.asarray(v) for k, v in history.items()},
            "recover_gen": recover_gen,
            "recover_gen_strict": recover_gen_strict,
            "final_pop": pop,
            "n_eval": (gens + 1) * self.pop_size,
        }


# ----------------------------------------------------------------------
# 双倍体 GA
# ----------------------------------------------------------------------
class DiploidGA(SimpleGA):
    """双倍体 GA：两条同源染色体 + 显性位串 + 减数分裂 + 显性翻转。

    - 显隐性规则：纯合位点 (A_i == B_i) 直接表达；杂合位点由 F_i 决定表达 A 还是 B，
      未被表达的等位基因以隐性形式保留，构成个体内部的“备件库”。
    - 减数分裂：亲本逐位以 0.5 概率随机分配 A 链或 B 链的等位基因，形成单倍体配子。
    - 显性翻转：以概率 pdf 翻转杂合位点的显性位，使被压制的隐性等位基因重新表达。
    """

    name = "双倍体 GA"

    def __init__(self, *args, pdf: float = C.PDF, observe: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pdf = pdf
        # 演化过程观测（开启后每代记录）：杂合度、显性翻转位数、隐性等位基因表达位数
        self.observe = observe
        self.stats: List[Dict[str, float]] = []

    # ---- 表达：由 (A, B, F) 得到实际部署方案 ----
    @staticmethod
    def express(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> np.ndarray:
        return np.where(a == b, a, np.where(f == 0, a, b)).astype(np.int8)

    def _init(self, n: int, rng: np.random.Generator):
        a = rng.integers(0, 2, size=(self.pop_size, n)).astype(np.int8)
        b = rng.integers(0, 2, size=(self.pop_size, n)).astype(np.int8)
        f = rng.integers(0, 2, size=(self.pop_size, n)).astype(np.int8)
        return (a, b, f)

    @staticmethod
    def _pop_matrix(pop) -> np.ndarray:
        """把种群表达成表型矩阵，便于复用多样性/精英等公共逻辑。"""
        a, b, f = pop
        return DiploidGA.express(a, b, f)

    # ---- 双倍体专用算子 ----
    def _meiosis(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """减数分裂：随机选择起始同源链，并以 pc 概率发生一次交叉。

        交叉点之后切换到另一条同源链，产生连续片段重组的单倍体配子。
        """
        if a.shape != b.shape:
            raise ValueError("同源染色体 A、B 的形状必须一致")
        if a.size < 2 or rng.random() >= self.pc:
            return (a if rng.random() < 0.5 else b).copy()
        point = int(rng.integers(1, a.size))
        first, second = (a, b) if rng.random() < 0.5 else (b, a)
        return np.concatenate((first[:point], second[point:])).astype(np.int8, copy=False)

    def _inherit_dominance(self, f1: np.ndarray, f2: np.ndarray,
                           rng: np.random.Generator, reciprocal: bool = False) -> np.ndarray:
        """从双亲继承显性方向位 F；有 pc 概率在双亲 F 串间单点重组。

        F 描述子代 A/B 两条链的表达方向，因此作为独立的调控位串，
        在两个亲本的 F 串之间进行重组；第二个子代采用互补方向。
        """
        if f1.shape != f2.shape:
            raise ValueError("双亲显性位串 F 的形状必须一致")
        if f1.size < 2 or rng.random() >= self.pc:
            source = f2 if reciprocal else f1
            return source.copy()
        point = int(rng.integers(1, f1.size))
        left, right = (f2, f1) if reciprocal else (f1, f2)
        return np.concatenate((left[:point], right[point:])).astype(np.int8, copy=False)

    def _dominant_flip(self, a: np.ndarray, b: np.ndarray, f: np.ndarray,
                       rng: np.random.Generator) -> None:
        """显性翻转：仅作用于杂合位点，原地翻转 F（概率 pdf）。

        每个被翻转的杂合位点都会把当前表达的等位基因换成另一条链上的等位基因，
        因此“翻转位数”即“隐性等位基因被重新表达的位数”（开启观测时记录）。
        """
        het = (a != b)
        flip = (rng.random(a.size) < self.pdf) & het
        if self.observe and self.stats:
            n = int(flip.sum())
            self.stats[-1]["flips"] += n
        f[flip] ^= 1

    def _breed(self, p1, p2, rng: np.random.Generator):
        """两个亲本 → 两个二倍体子代：减数分裂 → 配子融合 → 变异 → 显性翻转。"""
        a1, b1, f1 = p1
        a2, b2, f2 = p2

        # 每个子代各由双亲提供一个配子，确保发生真正的双亲遗传。
        g11 = self._mutate(self._meiosis(a1, b1, rng), rng)
        g12 = self._mutate(self._meiosis(a2, b2, rng), rng)
        g21 = self._mutate(self._meiosis(a1, b1, rng), rng)
        g22 = self._mutate(self._meiosis(a2, b2, rng), rng)

        c1 = (g11, g12, self._inherit_dominance(f1, f2, rng))
        c2 = (g21, g22, self._inherit_dominance(f1, f2, rng, reciprocal=True))
        self._dominant_flip(*c1, rng)
        self._dominant_flip(*c2, rng)
        return c1, c2

    # ---- 主循环 ----
    def run(self, prob: WSNProblem, seed: int, dyn: Optional[np.ndarray] = None,
            gens: Optional[int] = None, fail_gen: Optional[int] = None,
            fail_idx: Optional[Sequence[int]] = None,
            start_pop=None) -> Dict:
        gens = self.gens if gens is None else gens
        rng = np.random.default_rng(seed)
        n = len(prob.mask)
        pop = self._init(n, rng) if start_pop is None else (start_pop[0].copy(),
                                                           start_pop[1].copy(),
                                                           start_pop[2].copy())
        dyn_cur = None if dyn is None else dyn.copy()
        for i in (fail_idx or []):
            dyn_cur[i] = 0

        history = {"best": [], "gens_best": [], "mean": [], "div": [], "het": []}
        best_ever, best_x = -np.inf, None
        recover_target = self.ref_coverage
        recover_gen = None
        recover_gen_strict = None

        for g in range(gens + 1):
            if dyn is not None and fail_gen is not None and g == fail_gen:
                for i in fail_idx:
                    dyn_cur[i] = 0

            pheno = self._pop_matrix(pop)
            if dyn_cur is not None:
                pheno = pheno * dyn_cur
            fits = np.array([prob.fitness(ind) for ind in pheno])
            i_best = int(np.argmax(fits))
            gen_best = float(fits[i_best])
            if gen_best > best_ever:
                best_ever, best_x = gen_best, pheno[i_best].copy()
            history["best"].append(best_ever)
            history["gens_best"].append(gen_best)
            history["mean"].append(float(np.mean(fits)))
            history["div"].append(phenotype_diversity(pheno))
            history["het"].append(allele_heterozygosity(pop[0], pop[1]))
            if self.observe:
                f0 = float(np.mean(pop[2] == 0))
                self.stats.append({"gen": g, "het": history["het"][-1],
                                   "div": history["div"][-1],
                                   # F 位多样性：显性位取 0 与取 1 的均衡程度
                                   "f_div": 4.0 * f0 * (1.0 - f0),
                                   "flips": 0})

            if recover_target is not None:
                if recover_gen is None and gen_best >= self.recover_tol * recover_target:
                    recover_gen = g
                if recover_gen_strict is None and gen_best >= C.RECOVER_TOL_STRICT * recover_target:
                    recover_gen_strict = g

            if g == gens:
                break

            order = np.argsort(-fits)
            new_pop = [tuple(x[j].copy() for x in pop) for j in order[:self.elite]]
            while len(new_pop) < self.pop_size:
                i1 = tournament_idx(fits, self.tk, rng)
                i2 = tournament_idx(fits, self.tk, rng)
                p1 = tuple(x[i1] for x in pop)
                p2 = tuple(x[i2] for x in pop)
                c1, c2 = self._breed(p1, p2, rng)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)
            pop = (np.array([x[0] for x in new_pop], dtype=np.int8),
                   np.array([x[1] for x in new_pop], dtype=np.int8),
                   np.array([x[2] for x in new_pop], dtype=np.int8))

        best_x = (best_x * dyn_cur).astype(np.int8) if dyn_cur is not None else best_x
        return {
            "best_fitness": float(prob.fitness(best_x)),
            "best_coverage": float(prob.coverage_of(best_x)),
            "best_x": best_x,
            "history": {k: np.asarray(v) for k, v in history.items()},
            "recover_gen": recover_gen,
            "recover_gen_strict": recover_gen_strict,
            "final_pop": self._pop_matrix(pop),
            "n_eval": (gens + 1) * self.pop_size,
        }
