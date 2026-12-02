"""用 Pillow 绘制报告所需的全部图表（运行环境未提供 matplotlib）。

运行：
    python make_figures.py
输出：../figures/fig-*.png（300 dpi 等效分辨率，可直接插入 Word）
"""

from __future__ import annotations

import csv
import math
import os
from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as C

FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)


def _resolve_results_dir() -> str:
    """定位 results 目录：优先当前工作目录，其次脚本所在目录。

    这样无论在 PyCharm 里直接把工作目录设成 code/，还是设成上层目录，
    脚本都能找到实验数据。
    """
    candidates = [C.RESULTS_DIR,
                  os.path.join(os.path.dirname(os.path.abspath(__file__)), C.RESULTS_DIR)]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "static_curves.npz")):
            return c
    return candidates[0]


RES_DIR = _resolve_results_dir()

# 统一配色
BLUE = (43, 94, 168)
RED = (192, 60, 55)
GREEN = (58, 138, 92)
ORANGE = (222, 138, 42)
GRAY = (120, 120, 120)
LGRAY = (200, 200, 200)
GRIDC = (228, 228, 228)
BLACK = (30, 30, 30)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc",
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc",
             r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"] if bold else FONT_CANDIDATES
    for p in names:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


class Canvas:
    """极简绘图画布：坐标轴、折线、柱状、散点、热力图。

    所有对外 API 都以未缩放的像素坐标为准，内部统一乘缩放系数 s 并取整，
    避免 Pillow 对浮点坐标进行隐式取整带来的偏移。
    """

    def __init__(self, w: int = 1600, h: int = 1000, dpi_scale: int = 2):
        self.s = dpi_scale
        self.W, self.H = w * dpi_scale, h * dpi_scale
        self.img = Image.new("RGB", (self.W, self.H), "white")
        self.d = ImageDraw.Draw(self.img)
        self.f_title = font(34 * self.s, True)
        self.f_label = font(24 * self.s)
        self.f_tick = font(20 * self.s)
        self.f_legend = font(21 * self.s)

    def P(self, v: float) -> int:
        return int(round(v * self.s))

    def box_px(self, x0, y0, x1, y1):
        return [self.P(x0), self.P(y0), self.P(x1), self.P(y1)]

    # ---------- 基础元素 ----------
    def text(self, xy, s, f=None, fill=BLACK, anchor="la"):
        self.d.text((self.P(xy[0]), self.P(xy[1])), s, font=f or self.f_label,
                    fill=fill, anchor=anchor)

    def title(self, s, sub: str = ""):
        self.text((self.W // (2 * self.s), 30), s, self.f_title, BLACK, "ma")
        if sub:
            self.text((self.W // (2 * self.s), 76), sub, self.f_tick, GRAY, "ma")

    def axes(self, box: Tuple[float, float, float, float], xlim, ylim,
             xlabel: str, ylabel: str, xticks=None, yticks=None,
             xfmt: str = "{:.0f}", yfmt: str = "{:.3f}"):
        """box = (left, top, right, bottom)，单位是画布逻辑像素。"""
        l, t, r, b = [self.P(v) for v in box]
        self.box = (l, t, r, b)
        self.xlim, self.ylim = xlim, ylim
        x0, x1 = xlim
        y0, y1 = ylim
        xticks = xticks if xticks is not None else np.linspace(x0, x1, 6)
        yticks = yticks if yticks is not None else np.linspace(y0, y1, 5)
        for xv in xticks:
            px = int(self.px(float(xv)))
            self.d.line([(px, t), (px, b)], fill=GRIDC, width=self.P(1))
        for yv in yticks:
            py = int(self.py(float(yv)))
            self.d.line([(l, py), (r, py)], fill=GRIDC, width=self.P(1))
        self.d.line([(l, b), (r, b)], fill=BLACK, width=self.P(2))
        self.d.line([(l, t), (l, b)], fill=BLACK, width=self.P(2))
        for xv in xticks:
            self.text((self.px(float(xv)) / self.s, b / self.s + 12),
                      xfmt.format(xv), self.f_tick, BLACK, "ma")
        for yv in yticks:
            self.text((l / self.s - 12, self.py(float(yv)) / self.s),
                      yfmt.format(yv), self.f_tick, BLACK, "rm")
        self.text(((l + r) / 2 / self.s, b / self.s + 54), xlabel, self.f_label, BLACK, "ma")
        self.text((l / self.s - 92, (t + b) / 2 / self.s), ylabel, self.f_label, BLACK, "mm")

    def px(self, x: float) -> float:
        l, t, r, b = self.box
        return l + (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (r - l)

    def py(self, y: float) -> float:
        l, t, r, b = self.box
        return b - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (b - t)

    def line(self, xs, ys, color=BLUE, width=3, dash=False):
        pts = [(int(self.px(float(x))), int(self.py(float(y)))) for x, y in zip(xs, ys)]
        if dash:
            for i in range(0, len(pts) - 1, 2):
                self.d.line([pts[i], pts[min(i + 1, len(pts) - 1)]], fill=color,
                            width=self.P(width))
        else:
            self.d.line(pts, fill=color, width=self.P(width), joint="curve")

    def vline(self, x, color=GRAY, width=2, dash=True):
        l, t, r, b = self.box
        px = int(self.px(x))
        if dash:
            y = t
            while y < b:
                self.d.line([(px, y), (px, min(y + self.P(12), b))], fill=color,
                            width=self.P(width))
                y += self.P(22)
        else:
            self.d.line([(px, t), (px, b)], fill=color, width=self.P(width))

    def bar(self, x, y, w, color=BLUE, base=0.0):
        """x/y 为数据坐标，w 为数据单位宽度。"""
        x0, x1 = self.P(self.px(x - w / 2) / self.s), self.P(self.px(x + w / 2) / self.s)
        y0, y1 = self.P(self.py(base) / self.s), self.P(self.py(y) / self.s)
        self.d.rectangle([x0, min(y0, y1), x1, max(y0, y1)], fill=color)

    def scatter(self, xs, ys, r=4, color=BLUE, outline=None):
        for x, y in zip(xs, ys):
            cx, cy = int(round(self.px(float(x)))), int(round(self.py(float(y))))
            rr = self.P(r)
            self.d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                           fill=color, outline=outline,
                           width=self.P(1.5) if outline else 0)

    def dtext(self, x, y, s, f=None, fill=BLACK, anchor="la"):
        """在设备像素坐标处绘制文字（供 px()/py() 的返回值直接使用）。"""
        self.d.text((int(round(x)), int(round(y))), s, font=f or self.f_label,
                    fill=fill, anchor=anchor)

    def box(self, x, y, w, h, label, color, fc=(255, 255, 255), f=None):
        """逻辑像素坐标的圆角矩形 + 居中文字（用于架构图）。"""
        self.d.rectangle(self.box_px(x, y, x + w, y + h), fill=fc, outline=color,
                         width=self.P(3))
        self.text((x + w / 2, y + h / 2), label, f or self.f_label, color, "mm")

    def arrow(self, x1, y1, x2, y2, color=GRAY):
        self.d.line([(self.P(x1), self.P(y1)), (self.P(x2), self.P(y2))], fill=color,
                    width=self.P(3))
        ang = math.atan2(y2 - y1, x2 - x1)
        for sgn in (2.6, -2.6):
            self.d.line([(self.P(x2), self.P(y2)),
                         (self.P(x2 + 18 * math.cos(ang + sgn)),
                          self.P(y2 + 18 * math.sin(ang + sgn)))], fill=color,
                        width=self.P(3))

    def legend(self, items: Sequence[Tuple[str, Tuple[int, int, int]]],
               xy=(0.62, 0.94), gap: float = 46, boxed: bool = False):
        x = xy[0] * self.W
        y = xy[1] * self.H
        xi, yi, g = int(round(x)), int(round(y)), self.P(gap)
        if boxed:
            w = max(len(lbl) for lbl, _ in items) * self.f_legend.size + self.P(90)
            top = yi - g // 2
            self.d.rectangle([xi - self.P(16), top, xi - self.P(16) + w,
                              top + g * len(items) + self.P(8)],
                             fill=(255, 255, 255), outline=LGRAY, width=self.P(1))
        for label, color in items:
            self.d.line([(xi, yi), (xi + self.P(34), yi)], fill=color, width=self.P(4))
            self.text((x / self.s + 46, y / self.s), label, self.f_legend, BLACK, "lm")
            y += gap
            yi += g

    def save(self, name: str):
        path = os.path.join(FIG_DIR, name)
        self.img = self.img.resize((self.W // self.s, self.H // self.s), Image.LANCZOS)
        self.img.save(path, dpi=(300, 300))
        print("已生成", path)
        return path


# ======================================================================
# 图 1：收敛曲线
# ======================================================================
def fig_convergence():
    d = np.load(os.path.join(RES_DIR, "static_curves.npz"))
    ga, dga = d["ga_best"], d["dga_best"]
    n = min(len(ga), len(dga))
    ga, dga = ga[:n], dga[:n]

    c = Canvas()
    c.title("图 5-1  普通 GA 与双倍体 GA 的平均收敛曲线（70 次独立运行）",
            "纵轴为种群历史最优覆盖率；两条曲线在最优评估次数下比较")
    c.axes((130, 150, 1520, 850), (0, n - 1), (0.93, 1.0),
           "迭代代数", "历史最优覆盖率", (0, 25, 50, 75, 100, 125, 150, 175, 200),
           (0.93, 0.95, 0.97, 0.99, 1.0), yfmt="{:.2f}")
    c.line(range(n), ga, BLUE, 4)
    c.line(range(n), dga, RED, 4)
    c.legend([("普通 GA", BLUE), ("双倍体 GA（本文）", RED)], (0.42, 0.34))
    # 标注：DGA 初期更慢
    c.text((c.px(30), c.py(0.955)), "双倍体前期收敛更慢（显性表达稀释选择压力）",
           c.f_legend, RED, "la")
    return c.save("fig-5-1-convergence.png")


# ======================================================================
# 图 2：多样性曲线
# ======================================================================
def fig_diversity():
    d = np.load(os.path.join(RES_DIR, "static_curves.npz"))
    ga, dga = d["ga_div"], d["dga_div"]
    n = min(len(ga), len(dga))
    ga, dga = ga[:n], dga[:n]
    c = Canvas()
    c.title("图 5-2  种群表型多样性随代数的变化（70 次平均）",
            "表型多样性 = 种群中互不相同的 0/1 串占比")
    c.axes((130, 150, 1520, 850), (0, n - 1), (0.0, 1.0),
           "迭代代数", "表型多样性", (0, 25, 50, 75, 100, 125, 150, 175, 200),
           (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), yfmt="{:.1f}")
    c.line(range(n), ga, BLUE, 4)
    c.line(range(n), dga, RED, 4)
    c.legend([("普通 GA", BLUE), ("双倍体 GA（本文）", RED)], (0.42, 0.34))
    return c.save("fig-5-2-diversity.png")


# ======================================================================
# 图 3：参数敏感性热力图
# ======================================================================
def fig_sensitivity():
    d = np.load(os.path.join(RES_DIR, "sensitivity.npz"))
    tab, pms, pdfs = d["table"], d["pm"], d["pdf"]
    c = Canvas(1400, 1000)
    c.title("图 5-3  参数敏感性：变异率 pm × 显性翻转率 pdf 的平均覆盖率",
            "每组参数独立运行 10 次、演化 100 代；单元格数值为 10 次运行的平均覆盖率")
    l, t, r, b = 300, 220, 1120, 800
    cw, ch = (r - l) / len(pdfs), (b - t) / len(pms)
    vmin, vmax = float(tab.min()), float(tab.max())
    for i in range(len(pms)):
        for j in range(len(pdfs)):
            v = float(tab[i, j])
            k = (v - vmin) / max(vmax - vmin, 1e-9)
            color = (int(238 - 120 * k), int(244 - 90 * k), int(250 - 60 * k))
            x0, y0 = l + j * cw, t + i * ch
            c.d.rectangle(c.box_px(x0, y0, x0 + cw, y0 + ch), fill=color,
                          outline=(255, 255, 255), width=c.P(3))
            star = " ★" if v == vmax else ""
            c.text((x0 + cw / 2, y0 + ch / 2), f"{v:.4f}{star}", font(26 * c.s, True),
                   BLACK, "mm")
    for j, p in enumerate(pdfs):
        c.text((l + (j + 0.5) * cw, t - 26), f"pdf={p:g}", c.f_label, BLACK, "ma")
    for i, p in enumerate(pms):
        c.text((l - 24, t + (i + 0.5) * ch), f"pm={p:g}", c.f_label, BLACK, "rm")
    c.text(((l + r) / 2, b + 52), "显性翻转率 pdf", c.f_label, BLACK, "ma")
    c.text((l - 150, (t + b) / 2), "变异率 pm", c.f_label, BLACK, "mm")
    c.text((l - 150, b + 130), "★ 表示 9 组参数中的最优组合；pm=0.02 一行整体最好，"
           "pdf 在 0.01–0.10 区间内变化温和（鲁棒）", c.f_legend, GRAY, "la")
    return c.save("fig-5-3-sensitivity.png")


# ======================================================================
# 图 4：最优部署方案与覆盖热力图
# ======================================================================
def fig_deployment():
    d = np.load(os.path.join(RES_DIR, "best_solution.npz"))
    cand, grid, R, x = d["cand"], d["grid"], float(d["R"]), d["x"]
    sel = np.nonzero(x)[0]
    cnt = np.zeros(grid.shape[0], dtype=int)
    for i in sel:
        cnt[(np.sum((grid - cand[i]) ** 2, axis=1) <= R * R)] += 1

    c = Canvas(1280, 1340)
    c.title("图 5-4  最优部署方案（14 个传感器）与覆盖情况",
            f"网格点 {grid.shape[0]} 个，感知半径 R={R} 百米，覆盖率 0.9956（仅 1 个网格点未被覆盖）")
    pad = R + 0.7
    c.axes((150, 250, 1180, 1220), (-pad, C.AREA + pad), (-pad, C.AREA + pad),
           "x / 百米", "y / 百米", (0, 3, 6, 9, 12, 15), (0, 3, 6, 9, 12, 15),
           yfmt="{:.0f}")
    for j, (gx, gy) in enumerate(grid):
        x0, y0 = c.px(gx - 0.5) / c.s, c.py(gy + 0.5) / c.s
        x1, y1 = c.px(gx + 0.5) / c.s, c.py(gy - 0.5) / c.s
        if cnt[j] == 0:
            fill = (255, 232, 230)
        else:
            k = min(cnt[j], 3) / 3
            fill = (int(206 - 110 * k), int(222 - 86 * k), int(240 - 36 * k))
        c.d.rectangle(c.box_px(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
                      fill=fill)
    for i in sel:
        cx, cy = c.px(cand[i, 0]) / c.s, c.py(cand[i, 1]) / c.s
        rr = (c.px(cand[i, 0] + R) - c.px(cand[i, 0])) / c.s
        c.d.ellipse(c.box_px(cx - rr, cy - rr, cx + rr, cy + rr),
                    outline=ORANGE, width=c.P(2))
    c.scatter(cand[:, 0], cand[:, 1], 5, (185, 185, 185), (255, 255, 255))
    c.scatter(cand[sel, 0], cand[sel, 1], 12, RED, BLACK)
    for j in range(grid.shape[0]):
        if cnt[j] == 0:
            c.text((c.px(grid[j, 0]) / c.s + 16, c.py(grid[j, 1]) / c.s - 16), "覆盖盲区",
                   c.f_legend, RED, "lm")
    c.legend([("已部署传感器（14 个）", RED),
              ("候选安装位置（40 个）", (185, 185, 185)),
              ("感知半径 R=3.2 百米（橙色圆）", ORANGE),
              ("方格颜色越深表示覆盖重数越高", (150, 180, 215))],
             (0.06, 0.88), gap=40, boxed=True)
    return c.save("fig-5-4-deployment.png")


# ======================================================================
# 图 5：评价指标对比
# ======================================================================
def fig_metrics():
    rows = list(csv.DictReader(open(os.path.join(RES_DIR, "static_raw.csv"),
                                    encoding="utf-8-sig")))
    def vals(algo, key):
        return np.array([float(r[key]) for r in rows if r["algorithm"] == algo])

    panels = [
        ("平均覆盖率", vals("GA", "coverage").mean(), vals("DGA", "coverage").mean(),
         0.992, 0.996, "{:.4f}"),
        ("最差覆盖率", vals("GA", "coverage").min(), vals("DGA", "coverage").min(),
         0.978, 0.992, "{:.4f}"),
        ("平均收敛代数", vals("GA", "conv_gen").mean(), vals("DGA", "conv_gen").mean(),
         0.0, 32.0, "{:.1f}"),
        ("末代种群多样性", vals("GA", "final_diversity").mean(),
         vals("DGA", "final_diversity").mean(), 0.0, 1.0, "{:.3f}"),
    ]
    c = Canvas(1600, 1080)
    c.title("图 5-5  普通 GA 与双倍体 GA 的关键指标对比（70 次独立运行）",
            "四个子图各自独立缩放；覆盖率与多样性越高越好，收敛代数越小越好")
    x0, w, gap = 150, 320, 40
    for i, (label, gv, dv, vmin, vmax, fmt) in enumerate(panels):
        left = x0 + i * (w + gap)
        c.axes((left, 230, left + w, 780), (-0.55, 0.55), (vmin, vmax),
               label, "数值" if i == 0 else "",
               [0], (vmin, vmin + (vmax - vmin) * 0.5, vmax), yfmt="{:.3f}")
        c.bar(-0.19, gv, 0.34, BLUE, base=vmin)
        c.bar(0.19, dv, 0.34, RED, base=vmin)
        c.dtext(c.px(-0.19), c.py(gv) - c.P(16), fmt.format(gv), c.f_legend, BLUE, "mb")
        c.dtext(c.px(0.19), c.py(dv) - c.P(16), fmt.format(dv), c.f_legend, RED, "mb")
    c.legend([("普通 GA", BLUE), ("双倍体 GA（本文）", RED)], (0.38, 0.90),
             gap=46, boxed=True)
    return c.save("fig-5-5-metrics.png")


# ======================================================================
# 图 6：动态失效重优化
# ======================================================================
def fig_dynamic():
    d = np.load(os.path.join(RES_DIR, "dynamic_curves.npz"))
    ga, dga, rs = d["GA"], d["DGA"], d["RESTART"]
    n = min(len(ga), len(dga), len(rs))
    c = Canvas()
    c.title("图 5-6  传感器失效后的重优化过程（30 次平均）",
            "第 100 代注入 4 个关键节点失效事件，覆盖率为各代种群当前最优解")
    c.axes((130, 150, 1520, 850), (90, 210), (0.6, 1.0),
           "迭代代数", "当前最优覆盖率", (100, 120, 140, 160, 180, 200),
           (0.6, 0.7, 0.8, 0.9, 1.0), yfmt="{:.2f}")
    c.vline(100, GRAY, 2, dash=True)
    c.line(range(100, 100 + n), ga[:n], BLUE, 4)
    c.line(range(100, 100 + n), dga[:n], RED, 4)
    c.line(range(100, 100 + n), rs[:n], GREEN, 3, dash=True)
    c.legend([("普通 GA 热启动", BLUE), ("双倍体 GA 热启动", RED),
              ("完全重启基线", GREEN)], (0.34, 0.30))
    c.text((c.px(101), c.py(0.655)), "第 100 代：4 个关键节点失效，覆盖率骤降约 0.20",
           c.f_legend, GRAY, "la")
    return c.save("fig-5-6-dynamic.png")


# ======================================================================
# 图 7：系统架构示意
# ======================================================================
def fig_architecture():
    c = Canvas(1600, 900)
    c.title("图 1-1  智慧农业环境监测物联网系统组成",
            "感知层部署方案由本文算法求解，数据经汇聚网关上传云平台")
    c.box(60, 360, 250, 110, "候选安装位置\n40 个", BLUE)
    c.box(60, 540, 250, 110, "监测网格点\n225 个", BLUE)
    c.box(420, 400, 300, 150, "双倍体 GA\n部署方案寻优", RED, (255, 246, 245))
    c.box(820, 340, 250, 110, "传感器节点\n≤14 个", GREEN)
    c.box(820, 530, 250, 110, "汇聚网关\n1 个", GREEN)
    c.box(1180, 420, 330, 130, "农业物联网云平台\n存储 / 分析 / 展示", ORANGE)
    c.box(420, 680, 300, 110, "现场勘测数据\n坐标 / 障碍物", GRAY)
    c.arrow(310, 415, 420, 455)
    c.arrow(310, 595, 420, 500)
    c.arrow(720, 475, 820, 400)
    c.arrow(1070, 395, 1180, 460)
    c.arrow(1070, 585, 1180, 520)
    c.arrow(570, 680, 570, 550)
    c.text((60, 165), "感知层：农田环境参数采集（温湿度、光照、土壤墒情）",
           c.f_legend, BLACK, "la")
    c.text((60, 212), "优化问题：在预算约束下选择部署位置，使 225 个网格监测点的区域覆盖率最大",
           c.f_legend, BLACK, "la")
    return c.save("fig-1-1-architecture.png")


# ======================================================================
# 图 5-7：双倍体机制内部观测（杂合度 vs 表型多样性）
# ======================================================================
def fig_mechanism():
    d = np.load(os.path.join(RES_DIR, "heterozygosity.npz"))
    het, fdiv = d["het"], d["f_div"]
    s = np.load(os.path.join(RES_DIR, "static_curves.npz"))
    ga_div, dga_div = s["ga_div"], s["dga_div"]
    n = min(len(het), len(ga_div), len(dga_div))
    het, fdiv, ga_div, dga_div = het[:n], fdiv[:n], ga_div[:n], dga_div[:n]

    c = Canvas(1500, 1180)
    c.title("图 5-7  双倍体机制的内部观测（70 次平均）",
            "左：A/B 两条同源链的等位基因杂合度；右：显性位串 F 的多样性与种群表型多样性")
    c.axes((150, 250, 720, 830), (0, n - 1), (0.0, 1.0),
           "迭代代数", "杂合度", (0, 50, 100, 150, 200),
           (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), yfmt="{:.1f}")
    c.line(range(n), het, RED, 4)
    c.legend([("A/B 链等位基因杂合度", RED)], (0.16, 0.80), gap=46, boxed=True)
    c.text((150, 975), "图 (a)  杂合度在约 10 代内塌缩到 0.07 后稳定：两条链趋于一致",
           c.f_legend, BLACK, "la")
    c.axes((900, 250, 1470, 830), (0, n - 1), (0.0, 1.0),
           "迭代代数", "", (0, 50, 100, 150, 200),
           (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), yfmt="{:.1f}")
    c.line(range(n), dga_div, BLUE, 4)
    c.line(range(n), fdiv, GREEN, 3, dash=True)
    c.line(range(n), ga_div, (175, 175, 175), 3)
    c.legend([("双倍体 GA 表型多样性", BLUE),
              ("显性位串 F 的多样性", GREEN),
              ("普通 GA 表型多样性", (175, 175, 175))], (0.64, 0.76), gap=46, boxed=True)
    c.text((900, 975), "图 (b)  F 多样性维持在 0.98，表型多样性全程保持高位",
           c.f_legend, BLACK, "la")
    return c.save("fig-5-7-mechanism.png")


if __name__ == "__main__":
    fig_convergence()
    fig_diversity()
    fig_mechanism()
    fig_sensitivity()
    fig_deployment()
    fig_metrics()
    fig_dynamic()
    fig_architecture()
