# 双倍体遗传算法求解无线传感器网络覆盖优化

**Diploid Genetic Algorithm for Wireless Sensor Network Coverage Optimization**

用双倍体（diploid）编码的遗传算法，在预算约束下为农田无线传感器网络挑选部署位置，最大化 225 个监测点的覆盖率；并对比普通 GA，验证双倍体在“节点失效后重优化”动态场景下的稳定性优势。

纯 Python + NumPy 实现，全部实验固定随机种子，**可一键复现**；单次静态实验约 0.2–0.4 秒，全量实验 110–140 秒。

![普通 GA 与双倍体 GA 收敛曲线](figures/fig-5-1-convergence.png)

## 结果一览（静态实验，70 次独立运行）

| 指标 | 普通 GA | 双倍体 GA |
|---|---|---|
| 平均覆盖率 | 0.9931 | **0.9943** |
| 覆盖率标准差 | 0.0035 | **0.0021** |
| 达到 99% 覆盖的成功率 | 97.1% | **100%** |
| 平均收敛代数 | **17.7** | 29.6 |
| 末代种群表型多样性 | 0.629 | **0.863** |
| 单次运行耗时 | **0.21 s** | 0.34 s |

> 结论要诚实地说：**静态问题上双倍体优势很小**（覆盖率 +0.12 个百分点，换来代替价是收敛慢约 12 代、耗时多 60%）。它真正的价值在动态场景——4 个关键节点失效后覆盖率从 0.99 掉到约 0.79，热启动重优化能把覆盖率恢复到 0.987，且恢复代数的波动明显更小（标准差 13.8 vs 20.4 代）；完全重启基线只到 0.9867 且 0/30 次达到恢复判据。

![最优部署方案与覆盖情况](figures/fig-5-4-deployment.png)

## 双倍体机制

每个候选位置用两条等位基因链 `A`、`B` 和一个显性位 `F` 表示，表达规则：

```text
x_i = (A_i == B_i) ? A_i : (F_i == 0 ? A_i : B_i)
```

- 纯合位点直接表达；
- 杂合位点由显性位决定表达哪条链；
- **未被表达的等位基因不会丢失**，作为隐性基因留在个体内部，在环境变化（节点失效）时可以重新被“表达”出来。

这正是它在动态重优化中比普通 GA 更稳的原因：普通 GA 一旦收敛，多样性塌缩，失效后没有可用的备用基因；双倍体把多样性藏在基因型里，表型收敛但基因型不塌缩。

![隐藏多样性的维持机制](figures/fig-5-7-mechanism.png)

## 快速开始

```bash
git clone https://github.com/Caozheng-lab/diploid-ga-wsn-coverage.git
cd diploid-ga-wsn-coverage/code

pip install -r ../requirements.txt

python demo.py fast          # 2 秒看效果
python main.py all           # 复现全部实验（110–140 秒）
python make_figures.py       # 用新数据重画 figures/
```

单独跑某组实验：

```bash
python main.py static        # 70 次 × 2 算法的静态对比
python main.py dynamic       # 30 次 × 3 方案的失效重优化
python main.py sensitivity   # pm × pdf 共 9 组 × 10 次
python main.py best          # 导出最优部署方案
python demo.py               # 答辩式现场演示（结果实时计算，不读缓存）
python explain_diploid.py    # 8 位例子 + 真实数据，30 秒讲清双倍体
```

> 入口只有 `main.py`、`demo.py`、`explain_diploid.py`、`make_figures.py`；`ga.py` / `problem.py` / `config.py` 是被导入的模块，直接运行没有意义。

## 目录结构

```text
.
├── code/
│   ├── config.py          # 全部参数与随机种子
│   ├── problem.py         # WSN 覆盖建模：网格点、覆盖位掩码、适应度与罚函数
│   ├── ga.py              # SimpleGA / DiploidGA
│   ├── main.py            # 实验主程序（static / dynamic / sensitivity / best / all）
│   ├── demo.py            # 现场演示脚本
│   ├── explain_diploid.py # 双倍体原理速成
│   ├── make_figures.py    # 生成全部图表（Pillow）
│   └── results/           # 实验输出：CSV 原始数据 + JSON 汇总 + NPZ 曲线
├── figures/               # 8 张 300 dpi 图表
├── docs/                  # 代码导读（GA 实现细节 / main 流程）
├── requirements.txt
└── LICENSE
```

## 实验设置

| 类别 | 配置 |
|---|---|
| 问题实例 | 农田 15×15（百米）、候选位置 40 个、监测网格 225 点、感知半径 R=3.2、预算 K=14 |
| 问题种子 | `DATA_SEED=42`，所有对比共用同一实例 |
| GA 参数 | pop=60、gens=200、pc=0.8、pm=0.02、pdf=0.05、elite=2、锦标赛规模 3、惩罚系数 2.0 |
| 评估预算 | 12000 次/运行（60×200），两算法完全相同 |
| 静态实验 | 70 次独立运行，种子 1000–1069 |
| 动态实验 | 30 次独立运行，种子 3000–3029；第 100 代注入 4 个关键节点失效，之后演化 120 代 |
| 参数敏感性 | pm∈{0.005, 0.02, 0.05} × pdf∈{0.01, 0.05, 0.10}，每组 10 次，100 代 |

所有随机过程均由固定种子驱动，重复运行结果完全一致。

## 实现要点

**位掩码加速覆盖计算**。每个候选位置的覆盖范围预先算成一个 225 位整数掩码，个体覆盖集合为按位或，覆盖率用 `int.bit_count()` 数 1，单次适应度评估从 O(40×225) 降到 O(40)。

**公平的动态实验设计**。热启动只把失效前最优个体注入种群（其余重新随机），完全重启则全部随机；失效后演化代数都是 120 代，所以差异只能归因于“是否利用了历史信息”。

**恢复判据的口径**。以“预算内可达覆盖率”（独立长跑参考解）的 98% 为目标，而不是失效前覆盖率——4 个关键节点失效后原覆盖率物理上已不可达，用旧目标会把不可能任务当成失败。

## 引用

如果这个项目对你有帮助：

```bibtex
@misc{mao2026diploidga,
  title  = {Diploid Genetic Algorithm for Wireless Sensor Network Coverage Optimization},
  author = {Mao},
  year   = {2026},
  url    = {https://github.com/Caozheng-lab/diploid-ga-wsn-coverage}
}
```

## License

[MIT](LICENSE)
