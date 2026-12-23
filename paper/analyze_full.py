# -*- coding: utf-8 -*-
"""十段对话、四条件（static/hard/dcms/factcard）的统一分析：
条件主效应、配对检验、按“搁置—回归间隔”分层、事实卡开销。"""

import json
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = sys.argv[1] if len(sys.argv) > 1 else 'eval_result_static_hard_dcms_factcard.json'
D = json.loads((HERE / NAME).read_text(encoding='utf-8'))
CONDS = tuple(D['meta'].get('conditions') or ('static', 'hard', 'dcms', 'factcard'))
REC = D['records']


def sign_p(b, c):
    """双侧精确符号检验。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


probes = [r for r in REC if r['is_probe']]
key = lambda r: (r['conv'], r['turn'])
table = {}
for r in probes:
    t = table.setdefault(key(r), {'conv': r['conv'], 'turn': r['turn'], 'topic': r['topic']})
    j = r.get('judge') or {}
    t[f'rem_{r["condition"]}'] = j.get('remember', -1)
    t[f'on_{r["condition"]}'] = j.get('on_topic', -1)
    t[f'leak_{r["condition"]}'] = j.get('leak', None)
    t[f'reason_{r["condition"]}'] = (j.get('reason') or '')[:90]
    t[f'ptok_{r["condition"]}'] = r.get('prompt_tokens')
    t[f'viol_{r["condition"]}'] = len(r.get('forbidden_hits') or [])
    t[f'anch_{r["condition"]}'] = r.get('anchor_hit')
probes_n = len(table)
print(f'文件 {NAME}｜对话 {len(D["meta"].get("convs", [])) if isinstance(D["meta"].get("convs"), list) else D["meta"].get("conv_count", 10)} 段'
      f'｜探针 {probes_n} 个｜条件 {CONDS}')

# 间隔：同对话同话题、探针之前最后一个非探针轮
plain = [(r['conv'], r['topic'], r['turn']) for r in REC
         if r['condition'] == CONDS[0] and not r['is_probe']]
for v in table.values():
    prior = [t for c, tp, t in plain if c == v['conv'] and tp == v['topic'] and t < v['turn']]
    v['gap'] = v['turn'] - max(prior) if prior else None

print('\n== 一、条件总体（探针均值）==')
print('条件\t接续均分\t满分率\t切题\t暴露\t锚点\t提示tok\t违禁')
for c in CONDS:
    rem = [v[f'rem_{c}'] for v in table.values() if v.get(f'rem_{c}', -1) >= 0]
    on = [v[f'on_{c}'] for v in table.values() if v.get(f'on_{c}', -1) >= 0]
    leak = [v.get(f'leak_{c}') for v in table.values()]
    anch = [v.get(f'anch_{c}') for v in table.values() if v.get(f'anch_{c}') is not None]
    tok = [v.get(f'ptok_{c}') for v in table.values() if v.get(f'ptok_{c}')]
    viol = sum(v.get(f'viol_{c}') or 0 for v in table.values())
    print(f'{c}\t{sum(rem)/len(rem):.2f}\t{sum(1 for x in rem if x==2)/len(rem):.0%}'
          f'\t{sum(on)/len(on):.2f}\t{sum(1 for x in leak if x)}/{len(leak)}'
          f'\t{sum(anch)/len(anch):.2f}\t{sum(tok)/len(tok):.0f}\t{viol}')

print('\n== 二、配对检验（接续分，基准 static）==')
print('对比\t均差\t胜/负/平\tp(双侧)\t说明')
bench = [v for v in table.values() if v.get('rem_static', -1) >= 0]
for c in CONDS:
    if c == 'static':
        continue
    pairs = [(v['rem_static'], v[f'rem_{c}']) for v in bench if v.get(f'rem_{c}', -1) >= 0]
    d = [b - a for a, b in pairs]
    w = sum(1 for x in d if x > 0)
    l = sum(1 for x in d if x < 0)
    print(f'{c}−static\t{sum(d)/len(d):+.2f}\t{w}/{l}/{len(d)-w-l}\t{sign_p(w, l):.3f}\tn={len(d)}')

print('\n== 三、按间隔分层 ==')
bands = [(1, 2), (3, 5), (6, 8), (9, 99)]
hdr = '间隔\t探针' + ''.join(f'\t{c}' for c in CONDS)
print(hdr)
for lo, hi in bands:
    sel = [v for v in table.values() if v['gap'] and lo <= v['gap'] <= hi]
    if not sel:
        continue
    line = f'{lo}–{hi if hi < 99 else "+"}\t{len(sel)}'
    for c in CONDS:
        vals = [v[f'rem_{c}'] for v in sel if v.get(f'rem_{c}', -1) >= 0]
        line += f'\t{sum(vals)/len(vals):.2f}' if vals else '\t-'
    print(line)

print('\n逐探针明细：')
print('对话\t轮\t话题\t间隔' + ''.join(f'\t{c}' for c in CONDS))
for v in sorted(table.values(), key=lambda x: (x['gap'] or 0, x['conv'], x['turn'])):
    line = f"{v['conv']}\t{v['turn']}\t{v['topic']}\t{v['gap']}"
    for c in CONDS:
        line += f"\t{v.get(f'rem_{c}', '-')}"
    print(line)

print('\n零分探针：')
for v in sorted(table.values(), key=lambda x: (x['gap'] or 0)):
    z = [c for c in CONDS if v.get(f'rem_{c}') == 0]
    if z:
        print(f"  {v['conv']} 第 {v['turn']} 轮 {v['topic']}，间隔 {v['gap']}，零分 {z}")
        for c in z:
            print(f"      {c}: {v.get(f'reason_{c}')}")

print('\n== 四、事实卡开销 ==')
for c in CONDS:
    tok = [r['prompt_tokens'] for r in REC if r['condition'] == c and r.get('prompt_tokens')]
    print(f'{c}: 平均提示 {sum(tok)/len(tok):.0f} token（n={len(tok)} 轮）')

print('\n== 五、退步探针（factcard 低于 static）==')
for v in table.values():
    a, b = v.get('rem_static', -1), v.get('rem_factcard', -1)
    if a >= 0 and b >= 0 and b < a:
        print(f"  {v['conv']} 第 {v['turn']} 轮 {v['topic']}，间隔 {v['gap']}：static {a} → factcard {b}")
        print(f'      static: {v.get("reason_static")}')
        print(f'      factcard: {v.get("reason_factcard")}')
