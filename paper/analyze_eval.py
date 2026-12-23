# -*- coding: utf-8 -*-
"""汇总 eval_result.json：配对差分、符号检验、自助法区间、成本对照。"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = sys.argv[1] if len(sys.argv) > 1 else 'eval_result.json'
D = json.loads((HERE / SRC).read_text(encoding='utf-8'))
CONDS = ('static', 'hard', 'dcms')

probes = {}
for r in D['records']:
    key = (r['conv'], r['turn'])
    probes.setdefault(key, {})[r['condition']] = r

keys = sorted(k for k, v in probes.items()
              if all(c in v for c in CONDS) and v['static']['is_probe'])


def series(cond, field, sub='judge'):
    out = []
    for k in keys:
        r = probes[k][cond]
        if sub == 'judge':
            j = r.get('judge') or {}
            out.append(j.get(field, -1))
        else:
            out.append(r.get(field))
    return out


def mean(xs):
    xs = [x for x in xs if x is not None and x >= 0]
    return sum(xs) / len(xs) if xs else float('nan')


def bootstrap_ci(deltas, n=20000, seed=7):
    rnd = random.Random(seed)
    m = len(deltas)
    means = []
    for _ in range(n):
        s = [deltas[rnd.randrange(m)] for _ in range(m)]
        means.append(sum(s) / m)
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def sign_test(deltas):
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    ties = len(deltas) - pos - neg
    n = pos + neg
    if n == 0:
        return pos, neg, ties, 1.0
    # 双侧精确二项检验
    from math import comb
    k = min(pos, neg)
    p_one = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return pos, neg, ties, min(1.0, 2 * p_one)


lines = []
lines.append(f"探针组数：{len(keys)}（每条件）\n")
lines.append('| 条件 | 接续 remember | 切题 on_topic | 提示词 token | 回答 token | 记录延迟 s |')
lines.append('|---|---|---|---|---|---|')
for c in CONDS:
    rem = mean(series(c, 'remember'))
    ont = mean(series(c, 'on_topic'))
    s = D['summary'][c]
    lines.append(f"| {c} | {rem:.2f} | {ont:.2f} | {s['prompt_tokens_avg']} | "
                 f"{s['answer_tokens_avg']} | {s['latency_avg_s']} |")

lines.append('\n配对比较（同对话同轮次，n=%d）：\n' % len(keys))
lines.append('| 对比 | 指标 | 均值差 | 胜/负/平 | 符号检验 p | 自助法 95% 区间 |')
lines.append('|---|---|---|---|---|---|')
for a, b in (('dcms', 'static'), ('hard', 'static'), ('dcms', 'hard')):
    for field in ('remember', 'on_topic'):
        xa, xb = series(a, field), series(b, field)
        pairs = [(x, y) for x, y in zip(xa, xb) if x >= 0 and y >= 0]
        deltas = [x - y for x, y in pairs]
        if not deltas:
            continue
        pos, neg, ties, p = sign_test(deltas)
        lo, hi = bootstrap_ci(deltas)
        lines.append(f"| {a} − {b} | {field} | {sum(deltas)/len(deltas):+.2f} | {pos}/{neg}/{ties} | "
                     f"{p:.3f} | [{lo:+.2f}, {hi:+.2f}] |")

lines.append('\n接续评分分布（remember 0/1/2）：')
for c in CONDS:
    xs = [x for x in series(c, 'remember') if x >= 0]
    lines.append(f"- {c}: {sum(1 for x in xs if x==0)} / {sum(1 for x in xs if x==1)} / "
                 f"{sum(1 for x in xs if x==2)}（满分占比 {sum(1 for x in xs if x==2)/len(xs):.0%}）")

lines.append('\n接续完全失效（remember=0）的探针条数：')
for c in CONDS:
    xs = series(c, 'remember')
    lines.append(f"- {c}: {sum(1 for x in xs if x == 0)}/{len(xs)}")
    for k, x in zip(keys, xs):
        if x == 0:
            lines.append(f"  - {k[0]} 第 {k[1]} 轮（话题 {probes[k][c]['topic']}）")

# 暴露与违禁
lines.append('\n内部机制暴露与违禁词：')
for c in CONDS:
    leaks = [k for k in keys if (probes[k][c].get('judge') or {}).get('leak')]
    forb = [(k, probes[k][c].get('forbidden_hit')) for k in keys if probes[k][c].get('forbidden_hit')]
    lines.append(f"- {c}: 暴露 {len(leaks)} 条；违禁 {len(forb)} 条 {forb if forb else ''}")

# 权重轨迹：同一对话内各模块权重的极差
lines.append('\n软调度权重轨迹（每对话末轮的权重快照）：')
seen = {}
for r in D['records']:
    if r['condition'] == 'dcms' and r.get('weights'):
        seen[(r['conv'], r['turn'])] = r['weights']
for conv in sorted({k[0] for k in seen}):
    turns = sorted(t for c, t in seen if c == conv)
    last = seen[(conv, turns[-1])]
    lines.append(f"- {conv} 第 {turns[-1]} 轮：" + '，'.join(f'{k}={v}' for k, v in last.items()))

# 每对话的提示词开销
lines.append('\n每对话平均提示词 token（相对静态全量的变化）：')
lines.append('| 对话 | 轮数 | static | hard | dcms | dcms 相对 static |')
lines.append('|---|---|---|---|---|---|')
for conv in sorted({r['conv'] for r in D['records']}):
    row = {}
    n = 0
    for c in CONDS:
        vals = [r['prompt_tokens'] for r in D['records']
                if r['condition'] == c and r['conv'] == conv and r['prompt_tokens']]
        row[c] = sum(vals) / len(vals) if vals else float('nan')
        n = max(n, len(vals))
    rel = (row['dcms'] - row['static']) / row['static']
    lines.append(f"| {conv} | {n} | {row['static']:.0f} | {row['hard']:.0f} | {row['dcms']:.0f} | {rel:+.1%} |")

txt = '\n'.join(lines)
out_name = SRC.replace('.json', '_summary.md')
(HERE / out_name).write_text(txt, encoding='utf-8')
print(txt)
