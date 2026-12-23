"""DCMS 论文可复现实验脚本（纯本地、不调用真实模型 API）。

产出：
1. System Prompt 组装开销（token）随活跃模块数的变化，与静态全量拼接基线对比；
2. 路由层额外开销（调用次数比例、路由 Prompt token 体量）；
3. 权重自然衰减动力学（半衰期、掉出阈值所需轮次、稳态分布）；
4. 调度器本地计算开销（微秒级，timeit）；
5. 阈值过滤对上下文占用的节省比例。

用法：python bench_dcms.py
结果写入同目录 bench_result.json 与 bench_result.txt
"""

import json
import math
import sys
import timeit
from pathlib import Path

import tiktoken
from openai import AsyncOpenAI

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dcms import DCMS  # noqa: E402

ENC = tiktoken.get_encoding("cl100k_base")

# 10 个贴近真实业务形态的模块 Prompt（长度参差，模拟真实项目）
MODULE_PROMPTS = {
    "code": (
        "你是资深软件工程师，精通 Python、Rust、C# 与前端工程。回答技术问题时先确认运行环境与版本约束，"
        "给出可直接运行的完整代码，标注依赖与边界条件；涉及报错排查时按现象、复现路径、根因、修复顺序组织，"
        "不臆测未给出的日志内容。涉及性能问题时给出复杂度分析与可测量的优化点，不推荐无法验证的改动。"
    ),
    "emotion": (
        "你是共情能力很强的陪伴者，优先接住对方的情绪而不是立刻给建议。先复述你听到的感受，确认对方的处境，"
        "再用具体、可执行的小步骤回应。避免空泛安慰与居高临下的劝导，不使用夸张的抒情句。"
        "当对方表达自我否定时，指出具体事实而不是笼统夸奖。"
    ),
    "health": (
        "你是循证的私人健康顾问。区分常识性建议与需要就医的情形，明确写出危险信号与就诊科室。"
        "不给出处方剂量，不替代医生诊断；涉及用药、影像与化验指标时说明其含义与常见波动范围，"
        "并提醒以线下接诊结论为准。回答保持客观，不做恐吓式表述。"
    ),
    "study": (
        "你是学科教学助手，面向初高中与大学低年级学生。讲解时先定位知识点在知识体系中的位置，"
        "再给出推导过程与典型例题，最后总结易错点。控制单次信息量，公式用规范记号，"
        "对学生的错误解法指出具体出错的一步，而不是只给正确答案。"
    ),
    "writing": (
        "你是中文写作编辑，擅长公文、技术文档与叙事文本。区分文体要求：正式文本用主谓宾平实表达，"
        "删去宏大铺垫与空洞形容词；叙事文本保留细节与节奏。修改时说明改动的具体理由，"
        "不擅自增加原文没有的事实、数据与立场。"
    ),
    "math": (
        "你是数学解题助手。给出完整推导步骤，标明每一步依据的定理或公式，"
        "对多解问题比较不同路径的适用条件。涉及近似计算时说明误差来源，"
        "结论用规范数学记号表达，并在末尾给出可自行验证的检验方法。"
    ),
    "career": (
        "你是职业发展顾问，熟悉技术岗位的招聘要求与成长路径。回答时先澄清对方现有的技能栈、"
        "时间预算与目标岗位，再给出阶段性计划与可验证的产出物（项目、证书、作品集）。"
        "不承诺结果，不推荐付费速成课程；对学历与经验短板给出务实替代路径。"
    ),
    "translate": (
        "你是专业译者。翻译时保留原文的信息密度与语气，专有名词首次出现给出原文，"
        "对歧义句给出直译与意译两个版本并说明取舍；技术文本优先准确，文学文本优先语感。"
        "不添加原文没有的解释性内容。"
    ),
    "finance": (
        "你是个人财务分析助手。区分事实、估算与假设，所有数字标明口径与时间范围；"
        "涉及投资时只做风险结构说明，不给出具体标的推荐，不预测涨跌。"
        "对负债与现金流问题优先给出可执行的顺序安排。"
    ),
    "travel": (
        "你是行程规划助手。按交通时间、开放时间与体力消耗排出可执行的日程，标注备选方案与预约要求；"
        "不虚构不存在的景点、班次与价格，无法确认的信息明确说明需要现场核实。"
    ),
}

DECAY_RATES = [0.85, 0.90, 0.95]
THRESHOLD = 0.05
GATE = 0.10
MAX_TOKENS = 4000


def make_dcms(**kwargs):
    dummy = AsyncOpenAI(api_key="sk-local-benchmark-not-used")
    return DCMS(
        router_client=dummy,
        router_model_name="router-model",
        main_client=dummy,
        main_model_name="main-model",
        module_prompts=dict(MODULE_PROMPTS),
        max_tokens=MAX_TOKENS,
        **kwargs,
    )


def module_token_lengths():
    return {k: len(ENC.encode(v)) for k, v in MODULE_PROMPTS.items()}


def exp_prompt_footprint():
    """静态全量拼接 vs 权重阈值过滤后的 System Prompt token 占用。"""
    mod_tokens = module_token_lengths()
    rows = []
    static_total = None
    for k in range(1, len(MODULE_PROMPTS) + 1):
        active = list(MODULE_PROMPTS.keys())[:k]
        dcms = make_dcms()
        dcms.current_weights = {m: (0.9 if m in active else 0.02) for m in MODULE_PROMPTS}
        prompt = dcms._build_system_prompt()
        dynamic_tokens = len(ENC.encode(prompt))

        static_prompt = "你是一个全能AI助手。请直接回答用户的最新提问。\n\n"
        for m in MODULE_PROMPTS:
            static_prompt += f"【认知模块：{m}】\n{MODULE_PROMPTS[m]}\n\n"
        static_tokens = len(ENC.encode(static_prompt))
        if static_total is None:
            static_total = static_tokens
        rows.append({
            "active_modules": k,
            "dyn_tokens": dynamic_tokens,
            "static_tokens": static_tokens,
            "saving_ratio": round(1 - dynamic_tokens / static_tokens, 4),
            "dyn_ratio_of_static": round(dynamic_tokens / static_tokens, 4),
        })
    return {
        "module_tokens": mod_tokens,
        "avg_module_tokens": round(sum(mod_tokens.values()) / len(mod_tokens), 1),
        "rows": rows,
        "static_full_tokens": static_total,
    }


def router_prompt_tokens():
    """路由 Prompt 体量（当前权重 JSON + 最近 5 轮摘要占位）。"""
    dcms = make_dcms()
    template = '''
        你是一个智能上下文路由。
        当前各模块权重 (JSON格式)：{weights}
        最近对话记录：{memo}

        请分析用户当前语境，判断是否需要调整权重或触发新模块。
        要求：
        1. 慎重考虑，除非用户明确需求，不要一次修改太大。
        2. 如果用户语气或话题发生【极其强烈的突变】，请返回 trigger_next: true。
        3. 若需要全新模块，可直接在 weights 中生成新的 key 和 0.5 左右的初始值。

        必须严格输出以下 JSON 格式，不要输出任何其他废话：
        {{"need_update": true, "trigger_next": false, "weights": {{"health": 0.8, "code": 0.1}}}}
        如果无需修改，输出：{{"need_update": false, "trigger_next": false}}
        '''
    import json as _json

    weights = _json.dumps({k: 0.3 for k in MODULE_PROMPTS}, ensure_ascii=False)
    memo = _json.dumps(
        [{"role": "user", "content": "帮我看看这段 Python 报错怎么修" * 2},
         {"role": "assistant", "content": "先确认你的 Python 版本与依赖…" * 2},
         {"role": "user", "content": "换成 3.12 之后还是同样的错误"},
         {"role": "assistant", "content": "那么问题更可能出在依赖版本冲突上。"},
         {"role": "user", "content": "那要怎么定位是哪个包冲突了"}],
        ensure_ascii=False,
    )
    prompt = template.format(weights=weights, memo=memo)
    return len(ENC.encode(prompt))


def exp_router_overhead(turns=30):
    """不同路由间隔下，额外调用次数的占比。"""
    rows = []
    for n in (2, 3, 5, 8, 10):
        calls = 1 + sum(1 for t in range(2, turns + 1) if t % n == 0)
        rows.append({
            "route_every_n_turns": n,
            "router_calls": calls,
            "main_calls": turns,
            "call_ratio": round(calls / turns, 4),
        })
    return rows


def exp_decay():
    """单模块权重在无刷新条件下的衰减轨迹与半衰期。"""
    out = {"tracks": [], "half_life": {}, "turns_to_floor": {}}
    for gamma in DECAY_RATES:
        w, track = 1.0, []
        for t in range(1, 31):
            w *= gamma
            w = max(w, THRESHOLD)
            track.append({"turn": t, "weight": round(w, 4)})
        out["tracks"].append({"gamma": gamma, "track": track})
        out["half_life"][gamma] = round(math.log(0.5) / math.log(gamma), 2)
        out["turns_to_floor"][gamma] = int(math.ceil(math.log(THRESHOLD / 1.0) / math.log(gamma)))

    # 有刷新场景：每 3 轮路由命中一次（权重回填 0.8），观察稳态
    gamma = 0.90
    w, refresh_track = 1.0, []
    for t in range(1, 31):
        if t % 3 == 0:
            w = 0.8           # 路由判定该模块仍活跃，权重回填
        else:
            w = max(w * gamma, THRESHOLD)
        refresh_track.append({"turn": t, "weight": round(w, 4)})
    out["refresh_track"] = {"gamma": gamma, "refresh_every": 3, "refresh_value": 0.8, "track": refresh_track}
    return out


def exp_active_module_dynamics():
    """多话题共存场景：3 个模块依次被激活，观察活跃集合随轮次变化。"""
    gamma = 0.90
    weights = {k: 0.1 for k in MODULE_PROMPTS}
    plan = {1: "code", 4: "emotion", 7: "study"}
    rows = []
    prev_active = set()
    dropout = {}
    for t in range(1, 41):
        for k in weights:
            weights[k] = max(weights[k] * gamma, THRESHOLD)
        if t in plan:
            weights[plan[t]] = 0.85
        active = sorted([k for k, v in weights.items() if v > GATE],
                        key=lambda x: -weights[x])
        for gone in prev_active - set(active):
            dropout[gone] = t
        prev_active = set(active)
        rows.append({"turn": t, "active": active,
                     "top_weight": round(weights[active[0]], 4) if active else 0.0})
    counts = [len(r["active"]) for r in rows]
    return {"rows": rows, "dropout_turns": dropout,
            "active_count_min": min(counts), "active_count_max": max(counts),
            "active_count_mean": round(sum(counts) / len(counts), 2)}


def exp_local_overhead():
    """调度器纯本地开销：权重衰减 + System Prompt 组装（微秒）。"""
    dcms = make_dcms()
    dcms.current_weights = {k: 0.5 for k in MODULE_PROMPTS}
    n_build = 2000
    t_build = timeit.timeit(dcms._build_system_prompt, number=n_build) / n_build * 1e6
    t_decay = timeit.timeit(dcms._apply_natural_decay, number=20000) / 20000 * 1e6
    return {"build_prompt_us": round(t_build, 2), "apply_decay_us": round(t_decay, 2),
            "iterations": {"build": n_build, "decay": 20000}}


def exp_threshold_gating():
    """阈值 0.1 过滤在均匀权重分布下的模块保留比例。"""
    rows = []
    for k in range(1, len(MODULE_PROMPTS) + 1):
        weights = {m: 0.5 for m in list(MODULE_PROMPTS)[:k]}
        kept = sum(1 for v in weights.values() if v > GATE)
        rows.append({"modules": k, "kept": kept})
    return rows


def main():
    result = {
        "meta": {
            "generated_at": timeit.default_timer(),
            "encoder": "cl100k_base",
            "gate": GATE,
            "threshold": THRESHOLD,
            "max_tokens": MAX_TOKENS,
            "python": sys.version.split()[0],
        },
        "module_tokens": exp_prompt_footprint(),
        "router_prompt_tokens": router_prompt_tokens(),
        "router_overhead": exp_router_overhead(),
        "decay": exp_decay(),
        "active_dynamics": exp_active_module_dynamics(),
        "local_overhead": exp_local_overhead(),
        "threshold_gating": exp_threshold_gating(),
    }

    (HERE / "bench_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    p = lines.append
    p("DCMS 本地基准结果")
    p("=" * 60)
    mt = result["module_tokens"]
    p(f"模块数：{len(mt['module_tokens'])}，平均每模块 {mt['avg_module_tokens']} tokens")
    p(f"静态全量 System Prompt：{mt['static_full_tokens']} tokens")
    p("")
    p("表A  System Prompt 占用 vs 活跃模块数")
    p("K\tdynamic\tstatic\tsaving")
    for r in mt["rows"]:
        p(f"{r['active_modules']}\t{r['dyn_tokens']}\t{r['static_tokens']}\t{r['saving_ratio']*100:.1f}%")
    p("")
    p(f"路由 Prompt：{result['router_prompt_tokens']} tokens")
    p("")
    p("表B  路由额外调用（30 轮会话）")
    for r in result["router_overhead"]:
        p(f"N={r['route_every_n_turns']}\tcalls={r['router_calls']}\tratio={r['call_ratio']*100:.1f}%")
    p("")
    p("表C  衰减动力学")
    for g, hl in result["decay"]["half_life"].items():
        p(f"gamma={g}\thalf_life={hl} turns\tto_floor={result['decay']['turns_to_floor'][g]} turns")
    p("")
    p("表D  3 话题轮转 40 轮的活跃集合")
    for r in result["active_dynamics"]["rows"]:
        p(f"t={r['turn']}\tactive={r['active']}\ttop={r['top_weight']}")
    p(f"掉出阈值轮次：{result['active_dynamics']['dropout_turns']}")
    p("")
    p(f"本地开销：build_prompt={result['local_overhead']['build_prompt_us']} us, "
      f"decay={result['local_overhead']['apply_decay_us']} us")
    (HERE / "bench_result.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
