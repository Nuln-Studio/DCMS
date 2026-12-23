"""生成图 5：回归接续得分随间隔的变化（四条件分组柱状图），300 dpi。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
SIMSUN = "C:/Windows/Fonts/simsun.ttc"
fp_zh = fm.FontProperties(fname=SIMSUN)
plt.rcParams["axes.unicode_minus"] = False

CONDS = ("static", "hard", "dcms", "factcard")
LABEL = {"static": "静态全量", "hard": "轮次硬切", "dcms": "软调度", "factcard": "事实卡"}
COLOR = {"static": "#9aa5b1", "hard": "#6f8fbf", "dcms": "#c96a4f", "factcard": "#5c9e7a"}

D = json.loads((HERE / "eval_result_static_hard_dcms_factcard.json").read_text(encoding="utf-8"))

plain, probes = [], {}
for r in D["records"]:
    if not r["is_probe"]:
        if r["condition"] == "static":
            plain.append((r["conv"], r["topic"], r["turn"]))
        continue
    key = (r["conv"], r["turn"])
    probes.setdefault(key, {"conv": r["conv"], "turn": r["turn"], "topic": r["topic"]})
    probes[key][r["condition"]] = (r.get("judge") or {}).get("remember", -1)

for v in probes.values():
    prior = [t for c, tp, t in plain if c == v["conv"] and tp == v["topic"] and t < v["turn"]]
    v["gap"] = v["turn"] - max(prior)

gaps = sorted({v["gap"] for v in probes.values() if all(v.get(c, -1) >= 0 for c in CONDS)})

fig, ax = plt.subplots(figsize=(6.6, 3.5))
w = 0.2
for j, cond in enumerate(CONDS):
    xs, ys = [], []
    for i, g in enumerate(gaps):
        vals = [v[cond] for v in probes.values()
                if v.get("gap") == g and v.get(cond, -1) >= 0]
        if not vals:
            continue
        xs.append(i + (j - 1.5) * w)
        ys.append(sum(vals) / len(vals))
    ax.bar(xs, ys, width=w, color=COLOR[cond], label=LABEL[cond],
           edgecolor="white", linewidth=0.6)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.045, f"{y:.2f}", ha="center", va="bottom",
                fontsize=6.8, color="#444444", fontproperties=fp_zh)

ns = [len([v for v in probes.values() if v.get("gap") == g]) for g in gaps]
ax.set_xticks(range(len(gaps)))
ax.set_xticklabels([f"间隔 {g} 轮\n(n={n})" for g, n in zip(gaps, ns)],
                   fontproperties=fp_zh, fontsize=8.5)
ax.set_ylim(0, 2.3)
ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
ax.set_ylabel("接续复用得分（0–2）", fontproperties=fp_zh, fontsize=9)
ax.axhline(2.0, color="#bbbbbb", linestyle=":", linewidth=0.8, zorder=0)
ax.axvline(1.5, color="#999999", linestyle="--", linewidth=0.9, zorder=0)
ax.text(1.56, 1.35, "断崖", fontproperties=fp_zh, fontsize=8.5, color="#666666")
ax.grid(axis="y", color="#eeeeee", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(prop=fp_zh, fontsize=8, frameon=False, ncol=4,
          loc="upper center", bbox_to_anchor=(0.5, -0.16))

fig.tight_layout()
fig.savefig(HERE / "fig5_gap.png", dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", HERE / "fig5_gap.png")
for g in gaps:
    row = []
    for c in CONDS:
        vals = [v[c] for v in probes.values() if v.get("gap") == g and v.get(c, -1) >= 0]
        row.append(f"{c} {sum(vals)/len(vals):.2f}(n={len(vals)})")
    print(f"gap={g}: " + " ; ".join(row))
