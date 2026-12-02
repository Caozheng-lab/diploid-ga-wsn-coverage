"""双倍体原理速成脚本：30 秒看懂双倍体到底在做什么。

用法：
    python explain_diploid.py

内容：
    1. 用 8 位简化例子演示显隐性规则（跑出来的结果与讲稿里的数字完全一致）
    2. 演示"只改 F、不动 A 和 B，表型就换一套方案"
    3. 用本项目真实实验数据说明：A/B 链杂合度会塌缩，真正维持多样性的是 F
"""

from __future__ import annotations

import os

import numpy as np

from ga import DiploidGA

SEP = "=" * 76


def show(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def fmt(v: np.ndarray) -> str:
    return "[" + " ".join(str(int(x)) for x in v) + "]"


def part1_rule() -> None:
    show("第 1 步  显隐性规则：一个个体 = 两套方案 + 一个开关")
    A = np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    B = np.array([1, 1, 0, 1, 0, 1, 1, 0], dtype=np.int8)
    F = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    print("  把 40 位简化成 8 位来看：1 = 在这个位置装传感器，0 = 不装\n")
    print(f"  染色体 A   {fmt(A)}   ← 第 1 套部署方案")
    print(f"  染色体 B   {fmt(B)}   ← 第 2 套部署方案（藏起来的备胎）")
    het = (A != B).astype(int)
    print(f"  两链是否不同 {fmt(het)}   ← 1 表示这两套方案在这位不一致（杂合）")
    print(f"  显性位 F   {fmt(F)}   ← 0 表示听 A，1 表示听 B")
    print(f"\n  表达出来的方案 x = {fmt(DiploidGA.express(A, B, F))}")
    print("  → F 全是 0，所以表型就是 A 链；B 链被压制成隐性，但还留在个体内部。")


def part2_flip() -> None:
    show("第 2 步  只改 F，不动 A 和 B，表型就换成另一套方案（双倍体的核心）")
    A = np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    B = np.array([1, 1, 0, 1, 0, 1, 1, 0], dtype=np.int8)
    F1 = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    F2 = np.array([0, 1, 0, 0, 1, 0, 0, 1], dtype=np.int8)
    x1 = DiploidGA.express(A, B, F1)
    x2 = DiploidGA.express(A, B, F2)
    print(f"  原始：F = {fmt(F1)}")
    print(f"        表型 x = {fmt(x1)}")
    print(f"\n  翻转：F = {fmt(F2)}   ← 只动了这一条，A、B 一个字节没改")
    print(f"        表型 x = {fmt(x2)}   ← 变成完全不同的方案")
    changed = [i for i in range(8) if x1[i] != x2[i]]
    hom = [i for i in range(8) if A[i] == B[i]]
    print(f"\n  表型发生改变的位置：{changed}")
    print(f"  纯合位点（A==B）：{hom}  ← 即使翻转 F 也没有任何效果")
    print("\n  → 这就是双倍体的全部秘密：个体内部藏着备选方案，F 是切换开关。")
    print("     显性翻转算子（pdf=0.05）就是随机去拨这个开关，把备胎换上来。")


def part3_data() -> None:
    show("第 3 步  真实实验数据：多样性到底靠什么维持的？")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results", "heterozygosity.npz")
    if not os.path.exists(path):
        print("  未找到 results/heterozygosity.npz，请先运行 main.py all 生成实验数据。")
        return
    d = np.load(path)
    het, fdiv = d["het"], d["f_div"]
    s = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "results", "static_curves.npz"))
    ga_div, dga_div = s["ga_div"], s["dga_div"]
    print("  （70 次独立运行的平均，项目真实实验数据）\n")
    print(f"  {'代数':>5}{'A/B链杂合度':>14}{'F位多样性':>12}{'双倍体表型多样性':>18}{'普通GA表型多样性':>18}")
    for g in (0, 5, 10, 25, 50, 100, 200):
        print(f"  {g:>5}{het[g]:>14.4f}{fdiv[g]:>12.3f}{dga_div[g]:>18.3f}{ga_div[g]:>18.3f}")
    print("\n  读这张表要知道的三件事：")
    print(f"   1) A/B 链杂合度从 {het[0]:.3f} 在 10 代内掉到 {het[10]:.3f} ——"
          f"两条链很快就变得一样了，")
    print("      所以“双倍体靠两条链保持差异”这个常见说法是【错误】的。")
    print(f"   2) 真正长期维持多样性的是显性位串 F：它的多样性到末代仍有 {fdiv[-1]:.3f}，"
          f"几乎没被清洗。")
    print(f"   3) 结果是双倍体表型多样性 {dga_div[-1]:.3f}，普通 GA 只有 {ga_div[-1]:.3f} "
          f"（高 {(dga_div[-1]/ga_div[-1]-1)*100:.0f}%）。")
    print("\n  → 讲稿里那句加分的话：")
    print("     “我先按直觉理解是两条链保持差异，但逐代观测数据推翻了这一点——")
    print("       杂合度 10 代就塌了，真正起作用的是显性位 F 的重组能力，图 5-7 是证据。”")


def main() -> None:
    print(SEP)
    print("  双倍体 GA 原理速成  —— 30 秒看懂每个个体在做什么")
    print(SEP)
    part1_rule()
    part2_flip()
    part3_data()
    print(f"\n{SEP}\n  看完了。核心就三句话：\n"
          "   1. 每个个体带两套部署方案（A、B）+ 一个切换开关（F）\n"
          "   2. 对外只表现一套，另一套藏在身上当备胎\n"
          "   3. 显性翻转 = 拨开关换备胎；真正维持多样性的是 F，不是两条链的差异\n"
          f"{SEP}\n")


if __name__ == "__main__":
    main()
