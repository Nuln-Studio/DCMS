# -*- coding: utf-8 -*-
"""把 15 个回归探针按“话题搁置到回归的间隔”排序，看接续得分是否由间隔决定。"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDS = ('static', 'hard', 'dcms')

rows = {}
for name in ('eval_result.json', 'eval_result_k8.json'):
    D = json.loads((HERE / name).read_text(encoding='utf-8'))
    scale = D['meta'].get('modules', 4)
    for r in D['records']:
        if not r['is_probe']:
            continue
        key = (r['conv'], r['turn'], r['topic'])
        rows.setdefault(key, {'conv': r['conv'], 'turn': r['turn'], 'topic': r['topic']})
        j = r.get('judge') or {}
        rows[key][f'rem_{scale}_{r["condition"]}'] = j.get('remember', -1)
        rows[key][f'reason_{scale}_{r["condition"]}'] = (j.get('reason') or '')[:80]

# 话题搁置点：同一对话内该话题在探针之前最后一个非探针轮
plain = []
D0 = json.loads((HERE / 'eval_result.json').read_text(encoding='utf-8'))
for r in D0['records']:
    if r['condition'] == 'static' and not r['is_probe']:
        plain.append((r['conv'], r['topic'], r['turn']))

out = []
for v in rows.values():
    prior = [t for c, tp, t in plain if c == v['conv'] and tp == v['topic'] and t < v['turn']]
    v['gap'] = v['turn'] - max(prior) if prior else None
    out.append(v)
out.sort(key=lambda x: (x['gap'] is None, x['gap'], x['conv']))

print('对话\t轮次\t话题\t间隔\trem4(S/H/D)\trem8(S/H/D)')
for v in out:
    g4 = f"{v.get('rem_4_static')}/{v.get('rem_4_hard')}/{v.get('rem_4_dcms')}"
    g8 = f"{v.get('rem_8_static')}/{v.get('rem_8_hard')}/{v.get('rem_8_dcms')}"
    print(f"{v['conv']}\t{v['turn']}\t{v['topic']}\t{v['gap']}\t{g4}\t\t{g8}")

print('\n按间隔分组（四模块场景，三条件平均）：')
bands = [(1, 2), (3, 5), (6, 99)]
for lo, hi in bands:
    sel = [v for v in out if lo <= v['gap'] <= hi]
    if not sel:
        continue
    vals = [v.get(f'rem_4_{c}', -1) for v in sel for c in CONDS if v.get(f'rem_4_{c}', -1) >= 0]
    full = [v for v in sel for c in CONDS if v.get(f'rem_4_{c}', -1) == 2]
    print(f"间隔 {lo}–{hi}：n={len(vals)} 条评分，均分 {sum(vals)/len(vals):.2f}，满分率 {len(full)/len(vals):.0%}，"
          f"探针 {len(sel)} 个")

print('\n零分探针的间隔：')
for v in out:
    z = [c for c in CONDS if v.get(f'rem_4_{c}', -1) == 0]
    if z:
        print(f"  {v['conv']} 第 {v['turn']} 轮 {v['topic']}，间隔 {v['gap']}，零分条件 {z}")

print('\n满分的探针里最小间隔与最大间隔：')
s = [v for v in out if all(v.get(f'rem_4_{c}', -1) == 2 for c in CONDS)]
print('  全条件满分：', [(v['conv'], v['turn'], v['gap']) for v in s])
