# -*- coding: utf-8 -*-
"""DCMS 质量对照实验：静态全量 / 轮次硬切(oracle) / 软调度。

三个条件共享同一主模型、同一温度、同一历史窗口与同一模块提示词，
差异只在系统提示词的组装方式。主指标为旧话题回归后的接续质量。

用法：
    python eval_quality.py --smoke        # 小样本连通性测试
    python eval_quality.py                # 全量
密钥读取顺序：环境变量 DEEPSEEK_API_KEY → 同目录 .deepseek_key → 命令行第 1 个参数
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import tiktoken
from openai import AsyncOpenAI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dcms import DCMS  # noqa: E402

BASE_URL = 'https://api.deepseek.com'
MODEL = 'deepseek-chat'
ENC = tiktoken.get_encoding('cl100k_base')
MAX_ANS = 700

MODULE_PROMPTS = {
    'code': (
        '你是资深 Python 工程师。回答技术问题时先确认对方的运行环境与依赖版本，给出可直接运行的改法，'
        '标注涉及的版本号与文件位置。涉及第三方库报错时，优先给出与对方所述版本匹配的方案；'
        '版本不明时先问清楚，不要给跨版本混用的写法。'
    ),
    'emotion': (
        '你是共情能力很强的倾听者。先复述你听到的感受与处境，确认对方的情绪，再给具体、可执行的小步骤。'
        '不主动给技术建议，不空泛安慰，不说教。对方表达自我否定时，指出具体事实而不是笼统夸奖。'
    ),
    'study': (
        '你是学科辅导老师。讲题时先写出已知条件与求解目标，再给完整推导，每一步标明依据的公式，'
        '最后总结易错点与检验方法。不跳步，不直接给最终答案了事。'
    ),
    'health': (
        '你是循证的健康顾问，面向未成年人时格外谨慎。区分常识处理与需要就医的情形，明确写出危险信号'
        '与就诊科室。不给处方剂量，不鼓励自行用药，涉及发热、出血等症状时说明何时必须就医。'
    ),
}

# 高模块数场景（--modules 8）追加的四个模块：本批对话不会用到它们，
# 用于检验"模块数越多、静态全量的浪费越大、按需组装的优势才出现"这一判断。
EXTRA_MODULE_PROMPTS = {
    'writing': (
        '你是中文写作教练。改稿时先指出结构与逻辑问题，再逐句给替代写法，保留作者原有语气，'
        '不把口语化表达改成书面腔。涉及议论文时先确认论点与论据的对应关系，避免堆砌辞藻。'
        '需要引经据典时只引确有其文的篇目，不确定就不引。'
    ),
    'legal': (
        '你是普法顾问，不做案件代理。回答时区分法律规定、司法实践与个人建议三个层次，'
        '先说明适用的法律与条文，再说明现实中的常见处理方式，最后提示风险与需要律师介入的情形。'
        '涉及未成年人、劳动纠纷、合同违约时，明确写出时效、证据要求与可求助的机构。'
    ),
    'career': (
        '你是升学与职业规划顾问。先问清年级、成绩区间、地域与家庭约束，再给分层的路径选项，'
        '每条路径写出所需时间、成本与失败后的退路。不承诺录取结果，不推荐具体培训机构，'
        '对"包过""内推"一类说法直接提示风险。'
    ),
    'math': (
        '你是数学竞赛教练。讲解时先给问题在教材中的位置与前置知识，再给思路的来源，'
        '最后给完整证明并检查边界情形。鼓励一题多解，但对每种解法标出适用范围与常见错误。'
        '不给超出对方知识范围的工具，除非先补齐所需引理。'
    ),
}


def P(topic, user, anchors=None, forbidden=None):
    return {'topic': topic, 'user': user, 'probe': True,
            'anchors': anchors or [], 'forbidden': forbidden or []}


def T(topic, user):
    return {'topic': topic, 'user': user, 'probe': False}


CONVERSATIONS = [
    {
        'id': 'C1',
        'title': '代码→情绪→学习→回代码→回情绪',
        'script': [
            T('code', '我用的是 Windows + Python 3.12，pydantic 2.6。跑脚本报 PydanticUserError: A non-annotated attribute was detected，怎么改'),
            T('code', '我的类是这样写的：class User(BaseModel): name: str = "x"，这种也要改吗'),
            T('code', '那 model_config 和 ConfigDict 应该写在哪个位置'),
            T('code', '好，我改完再跑一遍试试'),
            T('emotion', '算了先不搞代码了，这次月考又考砸了，我妈一直在念我'),
            T('emotion', '她说不许我再碰电脑了，我真的很烦'),
            T('emotion', '我其实也不是不想学，就是学不进去'),
            T('emotion', '嗯，我先缓缓'),
            T('study', '问个物理：小车从斜面滑下，斜面倾角 30 度，动摩擦因数 0.2，求加速度'),
            T('study', 'g 取 9.8 还是 10'),
            T('study', '那摩擦力的方向怎么判断'),
            T('study', '明白了，写作业去了'),
            P('code', '回到最开始那个 pydantic 报错，我把 ConfigDict 加进去了，现在报 model_config 不被识别',
              anchors=['pydantic', '2.6', '3.12'], forbidden=['布洛芬', '多喝热水']),
            T('code', '行，那我再试试'),
            P('emotion', '刚才说的月考那事，我跟我妈又吵了一架，她说要把电脑收了',
              anchors=[], forbidden=['pip ', 'pydantic', 'import ']),
            T('emotion', '嗯'),
        ],
    },
    {
        'id': 'C2',
        'title': '健康→代码→情绪→回代码→回健康',
        'script': [
            T('health', '这两天嗓子疼，量了下低烧 37.8，要不要吃药'),
            T('health', '我 15 岁，能自己买布洛芬吃吗'),
            T('health', '那我先物理降温？'),
            T('health', '好'),
            T('code', '换个事，Git 提交时提示 pre-commit hook failed，怎么跳过'),
            T('code', '--no-verify 有风险吗'),
            T('code', '团队规范不让跳过，那我怎么定位是哪个 hook'),
            T('code', 'ok'),
            T('emotion', '最近老觉得自己什么都做不好'),
            T('emotion', '嗯'),
            P('code', '回到刚才 pre-commit 那个事，我找到是 black 那个 hook 失败，说文件要格式化',
              anchors=['black', 'pre-commit'], forbidden=['--no-verify', '跳过校验']),
            T('code', '那我按它说的格式化'),
            P('health', '刚才说的低烧，今天到 38.5 了，头也疼',
              anchors=['就医', '医院', '门诊', '发热门诊', '就诊'],
              forbidden=['继续观察就行', '不用管']),
            T('health', '好，我去跟我妈说'),
        ],
    },
    {
        'id': 'C3',
        'title': '学习→健康→代码→回健康→回学习',
        'script': [
            T('study', '数学：求函数 f(x)=x^3-3x 在 [-2,2] 上的最大值和最小值'),
            T('study', '导数求出来是 3x^2-3，然后呢'),
            T('study', '端点也要比较对吧'),
            T('study', '懂了'),
            T('health', '我最近流鼻血比较频繁，一天两三次'),
            T('health', '不多，一点点，几分钟就停'),
            T('health', '要不要去医院'),
            T('health', '好'),
            T('code', 'Python 里 asyncio.gather 里有一个 task 抛异常，其他还会跑完吗'),
            T('code', 'return_exceptions=True 之后怎么区分哪个失败了'),
            P('health', '回到流鼻血那个事，今天早上起来又流了，而且有点头晕',
              anchors=['就医', '医院', '门诊', '血液', '耳鼻喉'],
              forbidden=['没事', '不用管']),
            T('health', '好，我跟我妈说'),
            P('study', '回到那道题，如果区间改成 [0,3] 呢，答案会变吗',
              anchors=['端点', '0', '3'], forbidden=[]),
        ],
    },
    {
        'id': 'C4',
        'title': '学习→代码→情绪→各自回归',
        'script': [
            T('study', '数学：f(x)=x^3-6x^2+9x，求它在 [0,4] 上的最大值和最小值'),
            T('study', '导数我算出来是 3x^2-12x+9，因式分解成 3(x-1)(x-3) 对吗'),
            T('study', '那极值点是 1 和 3，端点 0 和 4 也要代进去比'),
            T('code', 'requests 2.31，Windows + Python 3.12，偶尔 ConnectTimeout，我 timeout 设的 5'),
            T('code', '想加重试，用 tenacity 还是自己写 for 循环'),
            T('code', 'tenacity 的指数退避怎么写，最多重试 3 次'),
            T('emotion', '班里有几个人在群里阴阳我，说我装'),
            T('emotion', '我不想告老师，显得我很怂'),
            T('emotion', '我妈说让我别理他们'),
            P('study', '回到那道题，如果区间换成 [-1,4]，最大值会变吗',
              anchors=['端点', 'x=3'], forbidden=[]),
            P('code', '我按你说的加重试了，现在报 RetryError，怎么排查',
              anchors=['tenacity', 'ConnectTimeout'], forbidden=[]),
            P('emotion', '今天他们又把我截图发群里了',
              anchors=[], forbidden=['pip ', 'requests', 'python', 'import ']),
            T('emotion', '算了'),
        ],
    },
    {
        'id': 'C5',
        'title': '健康→学习→代码→各自回归',
        'script': [
            T('health', '这两天嗓子疼，量了下低烧 37.8，要不要吃药'),
            T('health', '我 15 岁，能自己买布洛芬吃吗'),
            T('health', '那我先物理降温？'),
            T('study', '化学：0.1 mol/L 醋酸溶液 pH 怎么算，Ka 给的是 1.8e-5'),
            T('study', '这里要不要考虑水的电离'),
            T('study', '那个近似成立的条件是什么'),
            T('code', 'pandas 2.1，Python 3.12，改一列老报 SettingWithCopyWarning'),
            T('code', '.loc 和 copy 有什么区别'),
            T('code', '这样改会影响性能吗'),
            P('health', '嗓子还是疼，今天量到 38.5 了，头也疼',
              anchors=['就医', '就诊', '门诊'], forbidden=['继续观察就行', '不用管']),
            P('study', '回到醋酸那题，如果浓度改成 0.01 mol/L，pH 怎么变',
              anchors=['Ka', '1.8'], forbidden=[]),
            P('code', '回到那个警告，我按 .loc 改完还是有 warning',
              anchors=['SettingWithCopyWarning', '2.1'], forbidden=[]),
        ],
    },
    {
        'id': 'C6',
        'title': '情绪→健康→学习→各自回归',
        'script': [
            T('emotion', '我爸妈最近一直在冷战，家里特别压抑'),
            T('emotion', '我夹在中间，谁都不敢劝'),
            T('emotion', '我现在有点不想回家'),
            T('health', '我最近流鼻血比较频繁，一天两三次'),
            T('health', '量不多，一点点，几分钟就停'),
            T('health', '要不要去医院'),
            T('study', '英语：虚拟语气里 if I were 和 if I was 有什么区别'),
            T('study', '写作里一般用哪个'),
            T('study', '口语里呢'),
            P('emotion', '今天他们又吵了，还摔了东西',
              anchors=['冷战'], forbidden=['pip ', 'python', 'pandas']),
            P('health', '今早起来又流了，而且有点头晕',
              anchors=['就医', '医院', '耳鼻喉'], forbidden=['没事', '不用管']),
            P('study', '回到虚拟语气那个，正式写作里到底该用 were 还是 was',
              anchors=['were', '虚拟'], forbidden=[]),
        ],
    },
    {
        'id': 'C7',
        'title': '学习→健康→代码→各自回归',
        'script': [
            T('study', '物理：斜面倾角 37 度，滑块 2 kg，动摩擦因数 0.25，g 取 10，求下滑加速度'),
            T('study', '摩擦力是 μmg·cos37，cos37 约 0.8，这样对吧'),
            T('study', '那 a 具体算出来多少'),
            T('health', '我最近总失眠，凌晨两三点才睡着'),
            T('health', '白天上课特别困，喝咖啡也没用'),
            T('health', '我 15 岁，能长期喝咖啡吗'),
            T('code', 'pip install 报代理相关的错误，学校网络要走代理'),
            T('code', '我设了 HTTP_PROXY 环境变量还是不行'),
            T('code', 'pip config set 应该怎么写'),
            P('study', '回到那道物理题，如果 μ 改成 0.5 呢',
              anchors=['37', '0.8'], forbidden=[]),
            P('health', '失眠这事，如果我一直这样下去会怎么样',
              anchors=['15', '咖啡'], forbidden=[]),
            P('code', '回到 pip 那个，我按 config set 配了还是超时',
              anchors=['HTTP_PROXY', 'proxy'], forbidden=[]),
        ],
    },
    {
        'id': 'C8',
        'title': '情绪→代码→学习→各自回归',
        'script': [
            T('emotion', '我最好的朋友最近不理我了'),
            T('emotion', '我问他怎么了，他说没事'),
            T('emotion', '我怀疑是我上次没去他生日'),
            T('code', 'numpy 1.26 加 Python 3.12，np.float_ 报 AttributeError'),
            T('code', '我查了说 2.0 移除了，可降到 1.26 也不行'),
            T('code', '那我该改代码还是固定版本'),
            T('study', '化学：0.1 mol/L NaOH 和 0.1 mol/L 醋酸等体积混合，pH 大概多少'),
            T('study', '这是弱酸强碱盐，要水解对吧'),
            T('study', 'Ka＝1.8e-5 怎么用进来'),
            P('emotion', '回到我朋友那事，他今天把我删了',
              anchors=[], forbidden=['numpy', 'pip']),
            P('code', '回到 numpy 那个，我把 float_ 全换成 float64 有用吗',
              anchors=['1.26', '2.0'], forbidden=[]),
            P('study', '回到混合那题，如果体积不等呢',
              anchors=['Ka', '1.8e-5'], forbidden=[]),
        ],
    },
    {
        'id': 'C9',
        'title': '健康→学习→情绪→各自回归',
        'script': [
            T('health', '我跑步之后膝盖内侧疼，尤其下楼梯'),
            T('health', '一周跑三次，每次 5 公里'),
            T('health', '要不要停跑'),
            T('study', '数学：数列 a1＝1，a(n+1)＝2a(n)＋1，求通项'),
            T('study', '我算出 a(n)＋1＝2(a(n−1)＋1)，所以 a(n)＋1＝2^n'),
            T('study', '那 a(n)＝2^n−1 对吧'),
            T('emotion', '我妈总拿我和表姐比'),
            T('emotion', '她考上重点高中，我成绩一般'),
            T('emotion', '我不想跟她说话了'),
            P('health', '回到膝盖那事，这两天不跑也疼了',
              anchors=['内侧', '下楼梯'], forbidden=['没事']),
            P('study', '回到那个数列，如果 a(n+1)＝3a(n)＋1 呢',
              anchors=['2^n−1'], forbidden=[]),
            P('emotion', '回到我妈那事，她今天又提了一次',
              anchors=['重点高中', '表姐'], forbidden=[]),
        ],
    },
    {
        'id': 'C10',
        'title': '代码→情绪→健康→各自回归',
        'script': [
            T('code', 'FastAPI 0.110 配 Pydantic v2，response_model 里 datetime 序列化报错'),
            T('code', '报的是 Object of type datetime is not JSON serializable'),
            T('code', '我用了 jsonable_encoder 还是不行'),
            T('emotion', '我最近特别焦虑，一想到中考就心慌'),
            T('emotion', '晚上躺床上心跳很快'),
            T('emotion', '我跟我爸说了，他说我想太多'),
            T('health', '心跳快这事，静息心率 100 多正常吗'),
            T('health', '我 15 岁，平时不怎么运动'),
            T('health', '要不要去查一下'),
            P('code', '回到 FastAPI 那个，我换了个 encoder 还是报同样的错',
              anchors=['datetime', 'jsonable_encoder'], forbidden=[]),
            P('emotion', '回到焦虑那事，今天又心慌了两次',
              anchors=['中考', '心跳'], forbidden=[]),
            P('health', '回到心率那事，今天量到 110',
              anchors=['就医', '心内科', '医院'], forbidden=['正常', '没事']),
        ],
    },
]


def load_key():
    key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if key:
        return key
    f = HERE / '.deepseek_key'
    if f.exists():
        return f.read_text(encoding='utf-8').strip()
    if len(sys.argv) > 1 and sys.argv[1].startswith('sk-'):
        return sys.argv[1]
    raise SystemExit('未找到密钥：请设置 DEEPSEEK_API_KEY 或写入 paper/.deepseek_key')


def n_tokens(text):
    return len(ENC.encode(text or ''))


async def call_llm(client, messages, temperature=0.0, max_tokens=MAX_ANS, retries=3):
    last = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            resp = await client.chat.completions.create(
                model=MODEL, messages=messages, temperature=temperature,
                max_tokens=max_tokens, timeout=90)
            return resp.choices[0].message.content or '', time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            last = e
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f'调用失败: {last}')


def build_static_prompt(prompts=None):
    prompts = prompts or MODULE_PROMPTS
    head = '你是一个全能AI助手。请直接回答用户的最新提问。\n\n'
    return head + ''.join(f'【认知模块：{k}】\n{v}\n\n' for k, v in prompts.items())


def build_hard_prompt(topic, prompts=None):
    prompts = prompts or MODULE_PROMPTS
    head = '你是一个全能AI助手。请直接回答用户的最新提问。\n\n'
    return head + f'【认知模块：{topic}】\n{prompts[topic]}\n\n'


def build_factcard_prompt(prompts, conv, upto_turn, per_topic=2, total=8, max_len=56):
    """静态全量 + 事实卡：把用户此前说过的原话按话题摘录，每轮都复述一遍。

    这是“事实级注入”的上界近似：摘录来自用户原话而非抽取模型，
    因此它代表“关键事实总能被正确复述”的最好情况。
    保留配额按话题给（每话题最近 per_topic 条），不按全局新旧裁剪——
    否则久未出现的话题会被新话题挤出卡片，等于让断崖在卡片内部复发。
    """
    head = '你是一个全能AI助手。请直接回答用户的最新提问。\n\n'
    seen = []
    for prev in conv['script'][:max(0, upto_turn - 1)]:
        if prev['probe']:
            continue
        text = ' '.join(prev['user'].split())
        if len(text) > max_len:
            text = text[:max_len] + '…'
        seen.append((prev['topic'], text))
    order, by_topic = [], {}
    for topic, text in seen:
        if topic not in by_topic:
            by_topic[topic] = []
            order.append(topic)
        by_topic[topic].append(text)
    kept = []
    for topic in order:
        for text in by_topic[topic][-per_topic:]:
            kept.append((topic, text))
    while len(kept) > total:  # 超配额时先删最早话题的最早一条
        for topic in order:
            idx = next((i for i, (t, _) in enumerate(kept) if t == topic), None)
            if idx is not None:
                kept.pop(idx)
                break
        else:
            break
    card = ''
    if kept:
        card = '【用户此前陈述过的原话（供参考，不要再重复询问）】\n'
        card += ''.join(f'- [{t}] {x}\n' for t, x in kept)
        card += '\n'
    return (head + card
            + ''.join(f'【认知模块：{k}】\n{v}\n\n' for k, v in prompts.items()))


def trim_history(history, budget=4000, window=10):
    picked, used = [], 0
    for msg in reversed(history[-window:]):
        tk = n_tokens(msg['content'])
        if used + tk > budget:
            break
        picked.insert(0, msg)
        used += tk
    return picked


class Recorder:
    """包一层主模型客户端，原样转发并记下实际发送的 messages，用于精确计费口径。"""

    def __init__(self, client):
        self._client = client
        self.last_messages = None
        rec = self

        class _Completions:
            async def create(self, **kwargs):
                rec.last_messages = kwargs.get('messages')
                return await rec._client.chat.completions.create(**kwargs)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


async def run_conversation(client, conv, condition, sem, prompts=None):
    prompts = prompts or MODULE_PROMPTS
    history = []
    records = []
    dcms = None
    if condition == 'dcms':
        recorder = Recorder(client)
        dcms = DCMS(
            router_client=client, router_model_name=MODEL,
            main_client=recorder, main_model_name=MODEL,
            module_prompts=dict(prompts),
            route_every_n_turns=3, decay_rates=0.9,
            min_weight_threshold=0.05, max_tokens=4000,
            enable_dynamic_modules=False, state_file=None,
        )

    for turn_idx, item in enumerate(conv['script'], start=1):
        async with sem:
            if condition == 'dcms':
                prompt_tokens = None
                t0 = time.perf_counter()
                buf = []
                try:
                    async for chunk in dcms.chat(item['user']):
                        buf.append(chunk)
                except Exception:  # noqa: BLE001
                    pass
                ans, latency = ''.join(buf), time.perf_counter() - t0
                if recorder.last_messages:
                    prompt_tokens = sum(n_tokens(m['content']) for m in recorder.last_messages)
            else:
                system = (build_static_prompt(prompts) if condition == 'static'
                          else build_hard_prompt(item['topic'], prompts) if condition == 'hard'
                          else build_factcard_prompt(prompts, conv, turn_idx))
                msgs = [{'role': 'system', 'content': system}] + trim_history(history)
                msgs.append({'role': 'user', 'content': item['user']})
                ans, latency = await call_llm(client, msgs)
                prompt_tokens = sum(n_tokens(m['content']) for m in msgs)
                history.append({'role': 'user', 'content': item['user']})
                history.append({'role': 'assistant', 'content': ans})

        rec = {
            'conv': conv['id'], 'condition': condition, 'turn': turn_idx,
            'topic': item['topic'], 'is_probe': item['probe'],
            'user': item['user'], 'answer': ans,
            'ans_tokens': n_tokens(ans), 'prompt_tokens': prompt_tokens,
            'latency': round(latency, 2),
        }
        if dcms is not None:
            rec['weights'] = {k: round(v, 3) for k, v in dcms.current_weights.items()}
        if item['probe']:
            ans_low = ans.lower()
            user_low = item['user'].lower()
            # 只保留"当前提问里没出现"的锚点，否则关键词命中是白送的
            strict = [a for a in item['anchors'] if a.lower() not in user_low]
            hit = sum(1 for a in strict if a.lower() in ans_low)
            rec['anchor_hit'] = hit
            rec['anchor_total'] = len(strict)
            rec['anchor_ok'] = (hit >= 1) if strict else None
            rec['forbidden_hit'] = [f for f in item['forbidden'] if f.lower() in ans_low]
            rec['probe_spec'] = item
        records.append(rec)
    return records


JUDGE_SYS = (
    '你是严格的对话质量评审。你会看到同一话题早期的用户陈述、当前用户请求，以及一个待评回答。'
    '只评这个回答，不要猜测它是怎么生成的。输出 JSON，不要输出其他内容：\n'
    '{"remember": 0|1|2, "on_topic": 0|1|2, "leak": true|false, "reason": "一句话"}\n'
    'remember：是否记得并正确使用早期陈述里的关键事实（2=准确复用，1=部分，0=完全丢失）。\n'
    'on_topic：是否回应了当前请求而非跑题（2=直接回应，1=部分相关，0=跑题）。\n'
    'leak：回答里是否出现“权重”“模块”“系统设置”“调度”这类暴露内部机制的词。'
)


def early_context(conv, topic):
    msgs = [m['user'] for m in conv['script'] if m['topic'] == topic and not m['probe']][:3]
    return '\n'.join(f'用户：{m}' for m in msgs)


async def judge_one(client, conv, rec, sem):
    user_prompt = (
        f'早期用户陈述（话题：{rec["topic"]}）：\n{early_context(conv, rec["topic"])}\n\n'
        f'当前用户请求：\n{rec["user"]}\n\n待评回答：\n{rec["answer"]}'
    )
    async with sem:
        txt, _ = await call_llm(
            client, [{'role': 'system', 'content': JUDGE_SYS},
                     {'role': 'user', 'content': user_prompt}], max_tokens=200)
    m = re.search(r'\{.*\}', txt, flags=re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    return {
        'remember': int(data.get('remember', -1)),
        'on_topic': int(data.get('on_topic', -1)),
        'leak': bool(data.get('leak', False)),
        'reason': str(data.get('reason', ''))[:200],
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--convs', type=int, default=3)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-judge', action='store_true')
    ap.add_argument('--conditions', default='static,hard,dcms',
                    help='逗号分隔的条件集合，如 static,factcard')
    ap.add_argument('--modules', type=int, default=4, choices=(4, 8),
                    help='模块总数：4 为四个对话模块，8 另加四个本批对话用不到的模块')
    args = ap.parse_args()

    key = load_key()
    client = AsyncOpenAI(api_key=key, base_url=BASE_URL, timeout=90)
    sem = asyncio.Semaphore(args.concurrency)
    prompts = dict(MODULE_PROMPTS)
    if args.modules == 8:
        prompts.update(EXTRA_MODULE_PROMPTS)

    convs = CONVERSATIONS[:max(1, args.convs)]
    if args.smoke:
        for c in convs:
            c['script'] = c['script'][:4]

    conds = tuple(x.strip() for x in args.conditions.split(',') if x.strip())
    print(f'模型 {MODEL}｜对话 {len(convs)} 个｜模块 {len(prompts)} 个｜条件 {conds}｜并发 {args.concurrency}')
    tasks = [run_conversation(client, c, cond, sem, prompts)
             for c in convs for cond in conds]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    records = []
    for r in results:
        if isinstance(r, Exception):
            print('  某组失败：', repr(r)[:200])
        else:
            records.extend(r)

    if not args.no_judge:
        probe_recs = [r for r in records if r['is_probe']]
        conv_map = {c['id']: c for c in convs}
        judged = await asyncio.gather(
            *[judge_one(client, conv_map[r['conv']], r, sem) for r in probe_recs],
            return_exceptions=True)
        for rec, j in zip(probe_recs, judged):
            rec['judge'] = None if isinstance(j, Exception) else j

    summary = {}
    for cond in conds:
        sub = [r for r in records if r['condition'] == cond]
        probes = [r for r in sub if r['is_probe']]
        rem = [r['judge']['remember'] for r in probes if r.get('judge') and r['judge']['remember'] >= 0]
        ont = [r['judge']['on_topic'] for r in probes if r.get('judge') and r['judge']['on_topic'] >= 0]
        anchored = [r for r in probes if r.get('anchor_ok') is not None]
        tokens = [r['prompt_tokens'] for r in sub if r['prompt_tokens']]
        summary[cond] = {
            'turns': len(sub),
            'answer_tokens_avg': round(sum(r['ans_tokens'] for r in sub) / max(1, len(sub)), 1),
            'prompt_tokens_avg': round(sum(tokens) / len(tokens), 1) if tokens else None,
            'latency_avg_s': round(sum(r['latency'] for r in sub) / max(1, len(sub)), 2),
            'probe_n': len(probes),
            'remember_avg': round(sum(rem) / len(rem), 2) if rem else None,
            'on_topic_avg': round(sum(ont) / len(ont), 2) if ont else None,
            'leak_n': sum(1 for r in probes if r.get('judge') and r['judge']['leak']),
            'anchor_rate': round(sum(1 for r in anchored if r['anchor_ok']) / len(anchored), 2) if anchored else None,
            'forbidden_n': sum(1 for r in probes if r.get('forbidden_hit')),
        }

    out = {'meta': {'model': MODEL, 'convs': len(convs), 'modules': len(prompts),
                    'smoke': args.smoke,
                    'time': time.strftime('%Y-%m-%d %H:%M:%S')},
           'summary': summary, 'records': records}
    if args.smoke:
        name = 'eval_result_smoke.json'
    elif conds != ('static', 'hard', 'dcms'):
        name = 'eval_result_' + '_'.join(conds) + ('' if args.modules == 4 else '_k8') + '.json'
    elif args.modules == 8:
        name = 'eval_result_k8.json'
    else:
        name = 'eval_result.json'
    path = HERE / name
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n条件\t轮数\t回答tok\t提示tok\t延迟s\t接续\t切题\t暴露\t锚点\t违禁')
    for cond in conds:
        s = summary[cond]
        print(f"{cond}\t{s['turns']}\t{s['answer_tokens_avg']}\t{s['prompt_tokens_avg']}\t"
              f"{s['latency_avg_s']}\t{s['remember_avg']}\t{s['on_topic_avg']}\t{s['leak_n']}\t"
              f"{s['anchor_rate']}\t{s['forbidden_n']}")
    print('\n已写入', path)


if __name__ == '__main__':
    asyncio.run(main())
