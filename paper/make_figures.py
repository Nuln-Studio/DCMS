"""生成论文插图（图1-图4），输出 300 dpi PNG 到当前目录。"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "bench_result.json").read_text(encoding="utf-8"))

SIMSUN = "C:/Windows/Fonts/simsun.ttc"
MSYH = "C:/Windows/Fonts/msyh.ttc"
fp_zh = fm.FontProperties(fname=SIMSUN)
fp_zh_b = fm.FontProperties(fname=MSYH)
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", fs=9, lw=1.0, font=None):
    patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle="round,pad=0.012,rounding_size=0.02",
                           linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontproperties=font or fp_zh, zorder=3, linespacing=1.5)
    return patch


def arrow(ax, p1, p2, style="-|>", ls="-", color="#333333", lw=1.0, rad=0.0):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, linestyle=ls, color=color,
                        linewidth=lw, mutation_scale=11, zorder=1,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def fig_arch():
    fig, ax = plt.subplots(figsize=(6.4, 8.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    cx, w, h = 0.402, 0.585, 0.076
    ys = [0.945, 0.845, 0.745, 0.645, 0.545, 0.445, 0.345, 0.245, 0.145, 0.045]
    labels = [
        "用户输入 $u_t$（第 $t$ 轮）",
        "历史缓冲 $H_t$\n（保留最近 10 条消息）",
        "权重自然衰减\n$w \\leftarrow \\gamma w$，下限 0.05",
        "路由触发判定\n$t=1$、$t\\ \\mathrm{mod}\\ N=0$ 或 force_route",
        "路由模型 $R$（低温采样）\n输出结构化 JSON",
        "JSON 清洗与 Schema 校验\n（RouterResponse）",
        "权重更新与新模块注入\n（模块上限 $M_{\\max}$）",
        "门控组装 $A(w)$\n阈值 0.1 + 软约束与静默声明",
        "System Prompt $s_t$\n（受 token 预算 $B$ 约束）",
        "主模型流式生成\n→ 状态持久化 $S$",
    ]
    for y, txt in zip(ys, labels):
        box(ax, cx, y, w, h, txt, fs=8.5)
    for i in range(len(ys) - 1):
        arrow(ax, (cx, ys[i] - h / 2), (cx, ys[i + 1] + h / 2))

    # 回环：持久化到下一轮输入
    ax.annotate("", xy=(cx - w / 2, ys[0]), xytext=(0.075, ys[-1]),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0,
                                connectionstyle="arc3,rad=0.0", linestyle=(0, (4, 3))))
    ax.text(0.045, 0.5, "跨会话状态恢复", rotation=90, va="center", ha="center",
            fontsize=8, color="#555555", fontproperties=fp_zh)

    # 侧支：路由失败降级
    box(ax, 0.845, 0.495, 0.26, 0.135,
        "连续 3 次失败：\n权重整体重置为 0.1\n并清空失败计数",
        fc="#F5F5F5", fs=7.6)
    arrow(ax, (0.688, 0.672), (0.838, 0.565), ls=(0, (3, 2)), color="#555555")
    ax.text(0.845, 0.415, "图例：实线＝每轮执行，虚线＝异常路径",
            ha="center", fontsize=7.2, color="#555555", fontproperties=fp_zh)

    plt.tight_layout(pad=0.2)
    fig.savefig(HERE / "fig1_architecture.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def fig_decay():
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    styles = {0.85: ("#111111", "-"), 0.90: ("#555555", "--"), 0.95: ("#999999", "-.")}
    for entry in DATA["decay"]["tracks"]:
        g = entry["gamma"]
        xs = [p["turn"] for p in entry["track"]]
        ys = [p["weight"] for p in entry["track"]]
        c, ls = styles[g]
        ax.plot(xs, ys, color=c, linestyle=ls, linewidth=1.4,
                label=f"$\\gamma={g}$（半衰期 {DATA['decay']['half_life'][str(g)]} 轮）"
                if str(g) in DATA["decay"]["half_life"]
                else f"$\\gamma={g}$（半衰期 {DATA['decay']['half_life'][g]} 轮）")
    ax.axhline(0.10, color="#333333", linestyle=(0, (2, 2)), linewidth=1.0)
    ax.axhline(0.05, color="#888888", linestyle=(0, (1, 2)), linewidth=1.0)
    ax.text(30.3, 0.105, "门控阈值 0.1", fontsize=8, va="bottom", ha="right",
            fontproperties=fp_zh)
    ax.text(30.3, 0.032, "权重下限 0.05", fontsize=8, va="bottom", ha="right",
            fontproperties=fp_zh, color="#666666")
    ax.set_xlabel("未获强化的轮次", fontproperties=fp_zh, fontsize=9)
    ax.set_ylabel("模块权重 $w$", fontproperties=fp_zh, fontsize=9)
    ax.set_xlim(1, 30); ax.set_ylim(0, 1.02)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.legend(prop=fp_zh, fontsize=8, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(HERE / "fig2_decay.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_active():
    rows = DATA["active_dynamics"]["rows"]
    mods = ["code", "emotion", "study"]
    zh = {"code": "code（编程）", "emotion": "emotion（情绪）", "study": "study（学习）"}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, m in enumerate(mods):
        xs, ys = [], []
        for r in rows:
            if m in r["active"]:
                xs.extend([r["turn"] - 0.42, r["turn"] + 0.42])
                ys.extend([i, i])
        if xs:
            ax.plot(xs, ys, color="#444444", linewidth=8, solid_capstyle="butt")
        ax.text(0.3, i, zh[m], ha="right", va="center", fontsize=8.5, fontproperties=fp_zh)
    drop = DATA["active_dynamics"]["dropout_turns"]
    for m, t in drop.items():
        y = mods.index(m)
        ax.annotate(f"第 {t} 轮掉出", xy=(t + 0.42, y), xytext=(t + 1.2, y + 0.42),
                    fontsize=7.5, fontproperties=fp_zh, color="#333333",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="#777777"))
    ax.set_xlim(-6.8, 41); ax.set_ylim(-0.7, 2.9)
    ax.set_yticks([]); ax.set_xlabel("轮次", fontproperties=fp_zh, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.axhline(-0.55, color="#BBBBBB", linewidth=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(HERE / "fig3_active.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_tokens():
    rows = DATA["module_tokens"]["rows"]
    ks = [r["active_modules"] for r in rows]
    dyn = [r["dyn_tokens"] for r in rows]
    static = [r["static_tokens"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(ks, dyn, marker="o", markersize=4, color="#222222", linewidth=1.4,
            label="DCMS 门控组装")
    ax.plot(ks, static, linestyle="--", color="#888888", linewidth=1.2,
            label="静态全量拼接")
    cross = None
    for i in range(len(ks) - 1):
        if dyn[i] <= static[i] and dyn[i + 1] > static[i + 1]:
            t = (static[i] - dyn[i]) / ((dyn[i + 1] - dyn[i]) - (static[i + 1] - static[i]))
            cross = ks[i] + t
    if cross:
        ax.axvline(cross, color="#BBBBBB", linestyle=":", linewidth=1.0)
        ax.text(cross + 0.12, 1560, f"临界点 $K\\approx{cross:.1f}$", fontsize=8,
                fontproperties=fp_zh, color="#444444")
    ax.set_xlabel("活跃模块数 $K$", fontproperties=fp_zh, fontsize=9)
    ax.set_ylabel("System Prompt 长度（token）", fontproperties=fp_zh, fontsize=9)
    ax.set_xticks(ks); ax.tick_params(labelsize=8)
    ax.set_ylim(300, 1650)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.legend(prop=fp_zh, fontsize=8, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(HERE / "fig4_tokens.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_arch()
    fig_decay()
    fig_active()
    fig_tokens()
    print("figures done")
