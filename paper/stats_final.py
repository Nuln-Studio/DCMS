# -*- coding: utf-8 -*-
"""论文回填所需的最终统计：分档均值/满分率、配对差的自助法区间、逐轮 token 差。"""

import json
import random
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'eval_result_static_hard_dcms_factcard.json').read_text(encoding='utf-8'))
REC = D['records']
CONDS = ('static', 'hard', 'dcms', 'factcard')
random.seed(20261224)

table, plain = {}, []
for r in REC:
    if not r['is_probe']:
        if r['condition'] == 'static':
            plain.append((r['conv'], r['topic'], r['turn']))
        continue
    k = (r['conv'], r['turn'])
    t = table.setdefault(k, {'conv': r['conv'], 'turn': r['turn'], 'topic': r['topic']})
    j = r.get('judge') or {}
    t[r['condition']] = j.get('remember', -1)
    t['on_' + r['condition']] = j.get('on_topic', -1)

for v in table.values():
    prior = [x for c, tp, x in plain if c == v['conv'] and tp == v['topic'] and x < v['turn']]
    v['gap'] = v['turn'] - max(prior)
V = list(table.values())


def band(g):
    return '3-5' if g <= 5 else '6-8' if g <= 8 else '9+'


def boot(diffs, n=10000):
    m = [sum(random.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n)]
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n)]


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


print('== 分档（含满分率）==')
for b in ('3-5', '6-8', '9+'):
    sel = [v for v in V if band(v['gap']) == b]
    line = f'gap {b}｜探针 {len(sel)}'
    for c in CONDS:
        vals = [v[c] for v in sel if v.get(c, -1) >= 0]
        line += f'｜{c} {sum(vals)/len(vals):.2f} 满分{sum(1 for x in vals if x==2)/len(vals):.0%}'
    print(line)

print('\n== 配对（bootstrap 95% CI）==')
for c in CONDS:
    if c == 'static':
        continue
    for scope, sel in (('全部', V), ('gap6-8', [v for v in V if band(v['gap']) == '6-8']),
                       ('gap9+', [v for v in V if band(v['gap']) == '9+'])):
        d = [v[c] - v['static'] for v in sel if v.get(c, -1) >= 0 and v.get('static', -1) >= 0]
        if not d:
            continue
        lo, hi = boot(d)
        w = sum(1 for x in d if x > 0)
        l = sum(1 for x in d if x < 0)
        print(f'{c}-static {scope}｜n={len(d)} 均差{sum(d)/len(d):+.2f} '
              f'CI[{lo:+.2f},{hi:+.2f}] {w}/{l}/{len(d)-w-l} p={sign_p(w,l):.3f}')

print('\n== 逐轮提示词（全部 128 轮，非探针也算）==')
for c in CONDS:
    tok = [r['prompt_tokens'] for r in REC if r['condition'] == c]
    ans = [r['answer_tokens'] for r in REC if r['condition'] == c]
    print(f'{c}: 提示 {sum(tok)/len(tok):.0f}｜回答 {sum(ans)/len(ans):.0f}'
          f'｜合计 {(sum(tok)+sum(ans)):.0f}')

print('\n== 间隔与条件的两因子均值 ==')
for b in ('3-5', '6-8', '9+'):
    sel = [v for v in V if band(v['gap']) == b]
    print(b, 'n=', len(sel), {c: round(sum(v[c] for v in sel if v.get(c, -1) >= 0)
                                     / max(1, len([1 for v in sel if v.get(c, -1) >= 0])), 2)
                              for c in CONDS})
