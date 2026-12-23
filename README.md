# DCMS
动态上下文模块调度组件（Dynamic Context Module Scheduler）｜零阑工坊(Nuln Studio)开发

> 注意：模块不是开关，而是有热度的资源。让话题自然流转，而不是生硬切换。

## 项目说明
基于 Python + Pydantic + OpenAI 异步 SDK。通过路由大模型分析对话上下文，动态输出各业务模块权重，主模型据此组装 System Prompt 完成流式生成。用「权重 + 自然衰减」模拟话题热度，替代静态 Prompt 与硬编码意图切换。

## 仓库说明
本仓库为独立可安装的 Python 库（PyPI：`dcms`），从 AI 陪伴客户端中抽离出的通用调度模块，可嵌入任意 AsyncOpenAI 异步聊天项目。
完整单元测试（23 case）覆盖路由容错、权重衰减、token 截断、会话持久化等分支。

## 解决的痛点
1. **静态 Prompt 范式**：System Prompt 写死，模块只能手动切换；没有话题热度，多话题无法共存，旧话题不会自然消退。
2. **硬编码意图/规则分类**：新增模块要改代码；模块只能开/关，无法多模块按程度混合生效。
3. **工程脏活**：双模型路由的 JSON 清洗、异常降级、token 截断、状态持久化，无需从零手写。

## 核心约束（使用前必读）
1. **单会话绑定**：一个 DCMS 实例对应单个会话；多用户/多房间必须各自实例化，禁止全局单实例复用，否则权重与历史互相污染。
2. **软调度**：权重仅作为主模型 System Prompt 内的参考，主模型理论上可忽略权重；关键业务需在模块 Prompt 内部强化约束，不能完全依赖权重。
3. **动态模块质量有限**：运行时自动生成的模块 Prompt 较简陋，正式生产建议 `enable_dynamic_modules=False`。
4. **自带持久化偏本地场景**：默认文件持久化更适合客户端；Web 服务端建议 `state_file=None`，自行接管状态序列化（内存/Redis）。

## 核心成本增加（选型前看清）
1. **额外 LLM 调用**：每 `route_every_n_turns` 轮会额外调用一次路由模型，带来 Token 消耗与网络延迟。
2. **上下文膨胀**：活跃模块会全部拼入 System Prompt，模块越多、Token 占用越高。
3. **架构复杂度**：需维护双 Client、双模型配置、会话状态与持久化，调参负担增加。
4. **路由不确定性**：依赖 LLM 输出 JSON，需监控日志确认路由是否工作正常，增加运维成本。

> 可通过调大路由触发间隔、关闭动态模块、业务侧仅在话题剧变时 `force_route=True` 手动触发，来压低额外成本。

## 安装
```bash
pip install dcms          # 基础安装
pip install dcms[tiktoken]  # 精确 Token 计数（推荐）
```
## 导入方式

无论使用哪种模式，统一从 `dcms` 顶层导入即可：

```python
from openai import AsyncOpenAI
from dcms import DCMS, WebSessionManager
```
## 快速上手
```python
import asyncio
from openai import AsyncOpenAI
from dcms import DCMS

async def main():
    router = AsyncOpenAI(api_key="xxx")
    main = AsyncOpenAI(api_key="xxx")

    dcms = DCMS(
        router_client=router, router_model_name="gpt-4o-mini",
        main_client=main, main_model_name="gpt-4o",
        module_prompts={"code": "你是资深程序员…", "emotion": "你是共情陪伴者…"},
        route_every_n_turns=3, decay_rates=0.9,
        enable_dynamic_modules=False, state_file=None,
    )
    async for chunk in dcms.chat("帮我写一个快速排序"):
        print(chunk, end="")

asyncio.run(main())
```
## 生产模式 / Web 多用户并发 (Production / Web Mode)

### 模式一：单机回环部署（单节点服务器 / 个人后端）
如果你的后端是**单体架构（比如单台云服务器、本地的 Web 服务）**，使用 `WebSessionManager`。
它在内存中维护了一个带有 TTL 的会话池，纯正的本地回环，无需任何外部数据库依赖。

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from dcms import WebSessionManager

app = FastAPI()

# 1. 应用启动时，全局初始化一次 Manager
manager = WebSessionManager(
    router_client=AsyncOpenAI(api_key="xxx"),
    router_model_name="gpt-4o-mini",
    main_client=AsyncOpenAI(api_key="xxx"),
    main_model_name="gpt-4o",
    module_prompts={"code": "你是资深程序员…", "health": "你是私人医生…"},
    state_file="./states/chat_{session_id}.json", # 可选：本地文件备份
    session_ttl_seconds=3600 # 1小时不活跃自动清理，防止内存泄漏
)

# 2. 在 API 路由中动态获取当前用户的专属 DCMS 实例
@app.get("/chat")
async def chat_endpoint(user_id: str, message: str):
    # 同步获取（无需 await）
    dcms = manager.get_session(session_id=f"{user_id}_main")
    
    async def generate():
        async for chunk in dcms.chat(message):
            yield chunk
            
    return StreamingResponse(generate())
```

### 模式二：分布式集群部署（多节点 / 无状态服务）
如果你用的是 **K8s、Docker Swarm 或多台服务器做负载均衡**，请求会被随意分配到不同机器。此时必须使用 `RedisSessionManager`。
它将用户的权重、历史记录统一序列化到 Redis，实现**前后端无状态化**。每次请求自动从 Redis 拉取上下文，并在对话完成后自动原子回写。

```python
import redis.asyncio as redis
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from dcms import RedisSessionManager

app = FastAPI()
redis_client = redis.Redis(host='localhost', port=6379, db=0)

manager = RedisSessionManager(
    redis_client=redis_client,
    router_client=AsyncOpenAI(api_key="xxx"),
    router_model_name="gpt-4o-mini",
    main_client=AsyncOpenAI(api_key="xxx"),
    main_model_name="gpt-4o",
    module_prompts={"code": "你是资深程序员…", "health": "你是私人医生…"},
    session_ttl_seconds=3600
)

@app.get("/chat")
async def chat_endpoint(user_id: str, message: str):
    # 注意：Redis 版本由于涉及网络 I/O，必须加 await
    dcms = await manager.get_session(session_id=f"{user_id}_main")
    
    async def generate():
        async for chunk in dcms.chat(message):
            yield chunk
            
    return StreamingResponse(generate())

```
## 许可说明

自本版本起，本项目采用 [MITNC-1.0（MIT + No Claude）](./LICENSE)，SPDX 标识 `LicenseRef-MITNC-1.0`。

- **怎么用**：除下方排除对象外，任何个人或组织都可以自由使用、修改、合并、发布、再许可和销售本作品，商业使用同样允许，条件是保留版权与许可声明，并把第 2 条一并传递给下游。
- **排除对象**：Anthropic, PBC 及其关联方，以及代表其运行或为其利益运行的爬虫、训练管线、评测框架与模型（含 Claude、Claude Code、ClaudeBot 等）不获授权；对该主体的任何再许可均自始无效。该条同时构成对文本与数据挖掘的明示保留（含欧盟 2019/790 第 4(3) 条）。
- **不受追溯的已发布版本**：PyPI 上已发布的 1.0.0 及更早版本以 MIT 授权发出，其接收者按 MIT 取得的权利不因本文件而改变；本许可只约束自此之后的版本。
- **它不是什么**：MITNC-1.0 不是 OSI 认证的开源协议，也不再是 SPDX 标准列表中的标识。仓库诚实地按 source-available 呈现，而不再自称 MIT。

核心调度逻辑与路由提示词为本项目私有实现，不在本仓库范围内。

## 支持项目
如果你觉得这个项目有帮助，可以在爱发电支持我们：https://afdian.com/a/bohhc1000