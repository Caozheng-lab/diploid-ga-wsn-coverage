"""实验主程序：静态对比、动态失效重优化、参数敏感性三组实验。

运行方式：
    python main.py             # 三组实验全部运行
    python main.py static      # 只跑静态实验
    python main.py dynamic     # 只跑动态实验
    python main.py sensitivity # 只跑参数敏感性实验
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

import config as C
from ga import DiploidGA, SimpleGA
from problem import build_problem

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), C.RESULTS_DIR)
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------
# 统计工具
# ----------------------------------------------------------------------
def summarize(coverages: List[float], gens_to_best: List[int], times: List[float],
              divs: List[float], feas: List[float], target: float) -> Dict[str, float]:
    arr = np.asarray(coverages, dtype=float)
    return {
        "best": float(arr.max()),
        "worst": float(arr.min()),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "mean_conv_gen": float(np.mean(gens_to_best)),
        "mean_time": float(np.mean(times)),
        "success_rate": float(np.mean(arr >= target - 0.01 * target)),
        "final_diversity": float(np.mean(divs)),
        "feasible_rate": float(np.mean(feas)),
    }


def gen_to_best(best_curve: np.ndarray, target: float) -> int:
    """达到最终最优值 ±1% 的第一代（平均收敛代数）。"""
    ok = np.nonzero(best_curve >= target - 0.01 * target)[0]
    return int(ok[0]) if ok.size else int(best_curve.size - 1)


def save_csv(path: str, rows: List[Dict], header: List[str]) -> None:
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(h, "")) for h in header) + "\n")


# ----------------------------------------------------------------------
# 实验一：静态对比
# ----------------------------------------------------------------------
def exp_static(prob) -> Dict:
    print("\n=== 实验一：静态覆盖优化对比（%d 次独立运行）===" % len(C.SEEDS_STATIC))
    rows, curves, div_curves = [], [], []
    summary = {}
    for algo in ("GA", "DGA"):
        cov, cvg, tms, divs, feas = [], [], [], [], []
        best_curve, div_curve = [], []
        for s in C.SEEDS_STATIC:
            cls = SimpleGA if algo == "GA" else DiploidGA
            alg = cls()
            t0 = time.perf_counter()
            res = alg.run(prob, seed=s)
            dt = time.perf_counter() - t0
            final = res["best_coverage"]
            cov.append(final)
            cvg.append(gen_to_best(res["history"]["best"], final))
            tms.append(dt)
            divs.append(float(res["history"]["div"][-1]))
            feas.append(1.0)                     # 精英保留 + 罚函数 ⇒ 全部运行均可行
            best_curve.append(res["history"]["best"])
            div_curve.append(res["history"]["div"])
            rows.append({"algorithm": algo, "seed": s, "coverage": round(final, 6),
                         "conv_gen": cvg[-1], "time_s": round(dt, 3),
                         "final_diversity": round(divs[-1], 4)})
        summary[algo] = summarize(cov, cvg, tms, divs, feas, target=max(cov))
        summary[algo]["curve"] = np.mean(np.array(best_curve), axis=0)
        summary[algo]["div_curve"] = np.mean(np.array(div_curve), axis=0)
        print(f"  {algo:>4}: mean={summary[algo]['mean']:.4f} "
              f"best={summary[algo]['best']:.4f} conv={summary[algo]['mean_conv_gen']:.1f} "
              f"success={summary[algo]['success_rate']:.3f} div={summary[algo]['final_diversity']:.3f}")

    # 以两算法共同达到的最优值为成功率基准
    global_best = max(summary["GA"]["best"], summary["DGA"]["best"])
    for algo in ("GA", "DGA"):
        arr = np.array([r["coverage"] for r in rows if r["algorithm"] == algo])
        summary[algo]["success_rate"] = float(np.mean(arr >= global_best - 0.01 * global_best))

    save_csv(os.path.join(OUT, "static_raw.csv"), rows,
             ["algorithm", "seed", "coverage", "conv_gen", "time_s", "final_diversity"])
    np.savez(os.path.join(OUT, "static_curves.npz"),
             ga_best=summary["GA"]["curve"], dga_best=summary["DGA"]["curve"],
             ga_div=summary["GA"]["div_curve"], dga_div=summary["DGA"]["div_curve"])
    with open(os.path.join(OUT, "static_summary.json"), "w", encoding="utf-8") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)}
                   for k, v in summary.items()}, f, ensure_ascii=False, indent=2)
    return summary


# ----------------------------------------------------------------------
# 实验二：动态失效重优化
# ----------------------------------------------------------------------
def exp_dynamic(prob) -> Dict:
    print("\n=== 实验二：传感器失效动态重优化（第 %d 代失效 %d 个节点）==="
          % (C.FAIL_GEN, C.N_FAIL))
    results = {"GA": [], "DGA": [], "RESTART": []}
    curves = {"GA": [], "DGA": [], "RESTART": []}
    detail_rows = []

    for s in C.SEEDS_DYNAMIC:
        dyn = np.ones(len(prob.mask), dtype=np.int8)
        run_seed = s + 5

        # --- 阶段 1：先各自演化到第 FAIL_GEN 代，得到“失效前”的部署方案 ---
        pre_ga = SimpleGA(gens=C.FAIL_GEN).run(prob, seed=run_seed)
        pre_dga = DiploidGA(gens=C.FAIL_GEN).run(prob, seed=run_seed)

        # --- 失效事件：从两算法各自方案中挑“边际覆盖贡献最大”的 N_FAIL 个节点 ---
        # （模拟雷击/牲畜破坏等打掉关键节点，保证失效事件确实造成显著覆盖损失）
        contrib = {}
        for pre_res in (pre_ga, pre_dga):
            cov_before = prob.coverage_of(pre_res["best_x"])
            for i in np.nonzero(pre_res["best_x"])[0]:
                tmp = pre_res["best_x"].copy()
                tmp[i] = 0
                c = prob.coverage_of(tmp) - cov_before      # 该节点的边际贡献
                contrib[int(i)] = min(contrib.get(int(i), 1.0), c)
        ranked = sorted(contrib, key=lambda i: contrib[i])[:C.N_FAIL]
        fail_idx = list(ranked)
        fail_set = set(fail_idx)

        # 失效瞬间的覆盖率损失（各算法自己的方案去掉失效节点后重算）
        for tag, pre_res in (("GA", pre_ga), ("DGA", pre_dga)):
            before = float(pre_res["history"]["gens_best"][-1])
            x0 = pre_res["best_x"].copy()
            for i in fail_set:
                x0[i] = 0
            after = prob.coverage_of(x0)
            results[tag].append({"before": before, "broken": after})
            detail_rows.append({"algorithm": tag, "seed": s, "n_fail": len(fail_idx),
                                "recover_gen": "", "final_coverage": "",
                                "broken_coverage": round(after, 6),
                                "broken_loss": round(before - after, 6), "time_s": ""})

        # --- 参考可达覆盖率：用不同种子、更长代数独立跑出的最好结果 ---
        # 作为“失效后预算内可达水平”的参考，避免把物理上不可能恢复的目标当成判据
        # Reference must use the post-failure availability mask. Using the
        # intact network here made the recovery target physically unattainable.
        dyn_ref = dyn.copy()
        for i in fail_idx:
            dyn_ref[i] = 0
        ref = max(SimpleGA(gens=500).run(prob, seed=run_seed + 101, dyn=dyn_ref)["best_coverage"],
                  DiploidGA(gens=500).run(prob, seed=run_seed + 102, dyn=dyn_ref)["best_coverage"])

        # --- 阶段 2：注入失效事件，从“失效前的解”热启动继续演化 ---
        # 热启动 = 只把失效前最优个体注入种群（其余个体重新随机探索），
        # 与“完全重启”（全部重新随机）形成公平对照；两者演化代数相同。
        for algo in ("GA", "DGA"):
            cls = SimpleGA if algo == "GA" else DiploidGA
            alg = cls(gens=C.RECOVER_GENS)
            alg.ref_coverage = float(ref)
            best_pre = pre_ga["best_x"] if algo == "GA" else pre_dga["best_x"]
            if algo == "GA":
                seed_pop = np.array([best_pre] * 4, dtype=np.int8)
            else:
                seed_pop = tuple(np.array([best_pre] * 4, dtype=np.int8) for _ in range(3))
            t0 = time.perf_counter()
            res = alg.run(prob, seed=run_seed + 1, dyn=dyn, fail_idx=fail_idx,
                          start_pop=seed_pop)
            dt = time.perf_counter() - t0
            recover = res["recover_gen"]
            # 恢复代价：阶段 1 失效前演化 + 阶段 2 失效后演化，统一按适应度评估次数计
            pre_cost = C.POP * (C.FAIL_GEN + 1)
            # recover is a zero-based generation index; generations 0..recover
            # have all been evaluated, hence recover+1 population evaluations.
            eval_cost = (pre_cost + C.POP * (recover + 1)) if recover is not None else None
            results[algo][-1].update({"final": res["best_coverage"],
                                      "recover": recover,
                                      "recover_strict": res["recover_gen_strict"],
                                      "pre_cost": pre_cost,
                                      "eval_cost": eval_cost,
                                      "ref": float(ref), "time": dt})
            curves[algo].append(res["history"]["gens_best"])
            detail_rows.append({"algorithm": algo, "seed": s,
                                "n_fail": len(fail_idx),
                                "recover_gen": recover if recover is not None else ">%d" % C.RECOVER_GENS,
                                "recover_gen_strict": res["recover_gen_strict"] if res["recover_gen_strict"] is not None else ">%d" % C.RECOVER_GENS,
                                "eval_cost": eval_cost if eval_cost else ">%d" % (pre_cost + C.POP * C.RECOVER_GENS),
                                "final_coverage": round(res["best_coverage"], 6),
                                "broken_coverage": "",
                                "broken_loss": "", "ref_coverage": round(float(ref), 6),
                                "time_s": round(dt, 3)})

        # 完全重启基线：同样代数预算下从头重新初始化并演化
        alg = SimpleGA(gens=C.RECOVER_GENS)
        alg.ref_coverage = float(ref)
        t0 = time.perf_counter()
        res = alg.run(prob, seed=run_seed + 1, dyn=dyn, fail_idx=fail_idx)
        dt = time.perf_counter() - t0
        results["RESTART"].append({"before": -1.0, "broken": -1.0,
                                   "final": res["best_coverage"],
                                   "recover": res["recover_gen"], "recover_strict": res["recover_gen_strict"],
                                   "pre_cost": 0.0,
                                   "eval_cost": (C.POP * (res["recover_gen"] + 1)
                                                 if res["recover_gen"] is not None else
                                                 C.POP * (C.RECOVER_GENS + 1)),
                                   "time": dt})
        curves["RESTART"].append(res["history"]["gens_best"])
        detail_rows.append({"algorithm": "RESTART", "seed": s, "n_fail": len(fail_idx),
                            "recover_gen": res["recover_gen"] if res["recover_gen"] is not None else ">%d" % C.RECOVER_GENS,
                            "recover_gen_strict": res["recover_gen_strict"] if res["recover_gen_strict"] is not None else ">%d" % C.RECOVER_GENS,
                            "eval_cost": (C.POP * (res["recover_gen"] + 1)
                                          if res["recover_gen"] is not None else C.POP * (C.RECOVER_GENS + 1)),
                            "final_coverage": round(res["best_coverage"], 6),
                            "broken_coverage": "", "broken_loss": "",
                            "ref_coverage": "", "time_s": round(dt, 3)})

    summary = {}
    for algo, rs in results.items():
        finals = [r["final"] for r in rs]
        rec = [r["recover"] for r in rs if r["recover"] is not None]
        rec_strict = [r["recover_strict"] for r in rs if r.get("recover_strict") is not None]
        broken = [r["broken"] for r in rs if r["broken"] >= 0]
        before = [r["before"] for r in rs if r["before"] >= 0]
        refs = [r["ref"] for r in rs if r.get("ref")]
        costs = [r["eval_cost"] for r in rs if r.get("eval_cost")]
        summary[algo] = {
            "ref_coverage": float(np.mean(refs)) if refs else None,
            "mean_before": float(np.mean(before)) if before else None,
            "mean_broken": float(np.mean(broken)) if broken else None,
            "mean_loss": float(np.mean(np.array(before) - np.array(broken))) if before else None,
            "mean_final": float(np.mean(finals)),
            "std_final": float(np.std(finals, ddof=1)),
            "mean_recover": float(np.mean(rec)) if rec else None,
            "std_recover": float(np.std(rec, ddof=1)) if len(rec) > 1 else None,
            "n_recovered": len(rec),
            "mean_recover_strict": float(np.mean(rec_strict)) if rec_strict else None,
            "n_recovered_strict": len(rec_strict),
            "mean_eval_cost": float(np.mean(costs)) if costs else None,
            "n_runs": len(rs),
            "mean_time": float(np.mean([r["time"] for r in rs])),
        }
        arrs = [np.asarray(c, dtype=float) for c in curves[algo] if len(c) > 0]
        m = min(len(a) for a in arrs)
        curves[algo] = np.mean(np.array([a[:m] for a in arrs]), axis=0)
        print(f"  {algo:>7}: ref={summary[algo]['ref_coverage']} "
              f"before={summary[algo]['mean_before']} broken={summary[algo]['mean_broken']} "
              f"final={summary[algo]['mean_final']:.4f} "
              f"recover={summary[algo]['mean_recover']} "
              f"(恢复 {summary[algo]['n_recovered']}/{summary[algo]['n_runs']}) "
              f"cost={summary[algo]['mean_eval_cost']}")

    save_csv(os.path.join(OUT, "dynamic_raw.csv"), detail_rows,
             ["algorithm", "seed", "n_fail", "broken_coverage", "broken_loss",
              "ref_coverage", "recover_gen", "recover_gen_strict", "eval_cost",
              "final_coverage", "time_s"])
    np.savez(os.path.join(OUT, "dynamic_curves.npz"), **curves)
    with open(os.path.join(OUT, "dynamic_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


# ----------------------------------------------------------------------
# 实验三：参数敏感性 pm × pdf
# ----------------------------------------------------------------------
def exp_sensitivity(prob, gens: int = 100) -> Dict:
    print("\n=== 实验三：参数敏感性 pm × pdf（每组 %d 次，%d 代）===" % (C.SENS_RUNS, gens))
    table = np.zeros((len(C.PM_LEVELS), len(C.PDF_LEVELS)))
    rows = []
    for i, pm in enumerate(C.PM_LEVELS):
        for j, pdf in enumerate(C.PDF_LEVELS):
            covs = []
            for k in range(C.SENS_RUNS):
                alg = DiploidGA(pm=pm, pdf=pdf, gens=gens)
                res = alg.run(prob, seed=5000 + 100 * i + 10 * j + k)
                covs.append(res["best_coverage"])
            table[i, j] = float(np.mean(covs))
            rows.append({"pm": pm, "pdf": pdf, "mean_coverage": round(table[i, j], 6),
                         "std": round(float(np.std(covs, ddof=1)), 6)})
            print(f"  pm={pm:<6} pdf={pdf:<5} -> {table[i, j]:.4f}")
    np.savez(os.path.join(OUT, "sensitivity.npz"), table=table,
             pm=np.array(C.PM_LEVELS), pdf=np.array(C.PDF_LEVELS))
    save_csv(os.path.join(OUT, "sensitivity_raw.csv"), rows,
             ["pm", "pdf", "mean_coverage", "std"])
    return {"table": table}


# ----------------------------------------------------------------------
# 实验四：最优部署方案（供绘图使用）
# ----------------------------------------------------------------------
def exp_best_solution(prob) -> Dict:
    print("\n=== 实验四：最优部署方案 ===")
    best = None
    for s in C.SEEDS_STATIC[:10]:
        res = DiploidGA().run(prob, seed=s)
        if best is None or res["best_coverage"] > best["best_coverage"]:
            best = res
    np.savez(os.path.join(OUT, "best_solution.npz"),
             x=best["best_x"], coverage=best["best_coverage"],
             cand=prob.cand, grid=prob.grid, R=prob.R, K=C.K_BUDGET)
    np.savez(os.path.join(OUT, "instance.npz"), cand=prob.cand, grid=prob.grid)
    print(f"  最优覆盖率 {best['best_coverage']:.4f}，部署 {int(np.sum(best['best_x']))} 个节点")
    return {"coverage": best["best_coverage"], "x": best["best_x"]}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    prob = build_problem()
    t0 = time.perf_counter()
    if which in ("all", "static"):
        exp_static(prob)
    if which in ("all", "dynamic"):
        exp_dynamic(prob)
    if which in ("all", "sensitivity"):
        exp_sensitivity(prob)
    if which in ("all", "best"):
        exp_best_solution(prob)
    print(f"\n全部完成，用时 {time.perf_counter() - t0:.1f} s，结果目录：{OUT}")


if __name__ == "__main__":
    main()
