import pytest
import json
import os
import asyncio
from unittest.mock import AsyncMock, MagicMock
from dcms import DCMS, WebSessionManager, RedisSessionManager

class MockDelta:
    def __init__(self, content):
        self.content = content

class MockChoice:
    def __init__(self, content):
        self.delta = MockDelta(content)

class MockChunk:
    def __init__(self, content):
        self.choices = [MockChoice(content)]

class MockMessage:
    def __init__(self, content):
        self.content = content

class MockResponse:
    def __init__(self, content):
        self.choices = [MagicMock()]
        self.choices[0].message = MockMessage(content)

@pytest.fixture
def mock_clients():
    main_client = AsyncMock()
    async def mock_stream(*args, **kwargs):
        yield MockChunk("【AI回复】")
    main_client.chat.completions.create.side_effect = mock_stream

    router_client = AsyncMock()
    async def mock_router_decision(*args, **kwargs):
        prompt = kwargs.get('messages', [{}])[0].get('content', '')
        if "Python" in prompt:
            return MockResponse('{"need_update": true, "weights": {"code": 0.9, "health": 0.1}}')
        elif "头疼" in prompt:
            return MockResponse('{"need_update": true, "weights": {"code": 0.1, "health": 0.9}}')
        elif "乱码" in prompt:
            return MockResponse('这不是JSON { 瞎写的 }')
        elif "Timeout" in prompt:
            raise Exception("API Timeout")
        elif "强制路由" in prompt:
            return MockResponse('{"need_update": false, "trigger_next": true}')
        elif "动态模块" in prompt:
            return MockResponse('{"need_update": true, "weights": {"cooking": 0.8}}')
        elif "崩溃" in prompt:
            return MockResponse('{"need_update": "yes", "weights": "invalid"}')
        return MockResponse('{"need_update": false}')
    router_client.chat.completions.create.side_effect = mock_router_decision
    return router_client, main_client

@pytest.fixture
def mock_redis():
    redis_client = AsyncMock()
    redis_client.get = AsyncMock(return_value=None)
    redis_client.set = AsyncMock(return_value=True)
    return redis_client

def create_dcms(router_client, main_client, **kwargs):
    default_prompts = {"health": "health prompt", "code": "code prompt", "emotion": "emotion prompt"}
    return DCMS(
        router_client=router_client,
        router_model_name="mock-router",
        main_client=main_client,
        main_model_name="mock-main",
        module_prompts=kwargs.get("module_prompts", default_prompts),
        initial_weights=kwargs.get("initial_weights", {"health": 0.1, "code": 0.1, "emotion": 0.1}),
        route_every_n_turns=kwargs.get("route_every_n_turns", 3),
        decay_rates=kwargs.get("decay_rates", 0.9),
        min_weight_threshold=kwargs.get("min_weight_threshold", 0.05),
        max_modules=kwargs.get("max_modules", 10),
        max_tokens=kwargs.get("max_tokens", 4000),
        api_timeout=kwargs.get("api_timeout", 15.0),
        enable_dynamic_modules=kwargs.get("enable_dynamic_modules", True),
        dynamic_module_prompt_template=kwargs.get("dynamic_module_prompt_template", "你是关于【{mod}】的资深专家，请根据用户需求进行专业回答。"),
        router_prompt_template=kwargs.get("router_prompt_template", None),
        state_file=kwargs.get("state_file", None),
        session_id=kwargs.get("session_id", None)
    )

@pytest.mark.asyncio
async def test_init_defaults(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    assert dcms.current_weights == {"health": 0.1, "code": 0.1, "emotion": 0.1}
    assert dcms.decay_rates == {"health": 0.9, "code": 0.9, "emotion": 0.9}

@pytest.mark.asyncio
async def test_chat_stream_and_history(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    res = []
    async for chunk in dcms.chat("用户输入"):
        res.append(chunk)
    assert "".join(res) == "【AI回复】"
    assert dcms.turn_count == 1
    assert len(dcms.history) == 2

@pytest.mark.asyncio
async def test_router_trigger_debounce(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, route_every_n_turns=3)
    async for _ in dcms.chat("第一轮"): pass
    assert router.chat.completions.create.call_count == 1
    async for _ in dcms.chat("第二轮"): pass
    assert router.chat.completions.create.call_count == 1
    async for _ in dcms.chat("第三轮"): pass
    assert router.chat.completions.create.call_count == 2

@pytest.mark.asyncio
async def test_force_route_trigger(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, route_every_n_turns=10)
    async for _ in dcms.chat("第一轮"): pass
    assert router.chat.completions.create.call_count == 1
    async for _ in dcms.chat("强制打断", force_route=True): pass
    assert router.chat.completions.create.call_count == 2

@pytest.mark.asyncio
async def test_trigger_next_forces_route(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, route_every_n_turns=10)
    async for _ in dcms.chat("强制路由"): pass
    assert router.chat.completions.create.call_count == 1
    async for _ in dcms.chat("下一轮"): pass
    assert router.chat.completions.create.call_count == 2

@pytest.mark.asyncio
async def test_dynamic_new_module(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, dynamic_module_prompt_template="自定义【{mod}】模块")
    async for _ in dcms.chat("动态模块"): pass
    assert dcms.current_weights["cooking"] == 0.8
    assert "自定义【cooking】模块" in dcms.module_prompts["cooking"]

@pytest.mark.asyncio
async def test_disable_dynamic_module(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, enable_dynamic_modules=False)
    async for _ in dcms.chat("动态模块"): pass
    assert "cooking" not in dcms.current_weights
    assert "cooking" not in dcms.module_prompts

@pytest.mark.asyncio
async def test_max_modules_limit(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, max_modules=3)
    async for _ in dcms.chat("动态模块"): pass
    assert "cooking" not in dcms.current_weights

@pytest.mark.asyncio
async def test_router_clean_markdown_json(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    router.chat.completions.create.side_effect = None
    router.chat.completions.create.return_value = MockResponse('```json\n{"need_update": true, "weights": {"code": 0.8}}\n```')
    async for _ in dcms.chat("测试"): pass
    assert dcms.current_weights["code"] == 0.8

@pytest.mark.asyncio
async def test_router_fallback_on_api_exception(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    async for _ in dcms.chat("Timeout"): pass
    assert pytest.approx(dcms.current_weights["health"], 0.01) == 0.09

@pytest.mark.asyncio
async def test_router_fallback_on_invalid_json(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    async for _ in dcms.chat("乱码"): pass
    assert pytest.approx(dcms.current_weights["health"], 0.01) == 0.09

@pytest.mark.asyncio
async def test_router_fallback_reset(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, route_every_n_turns=1)
    for i in range(3):
        async for _ in dcms.chat("Timeout"): pass
    assert dcms._router_fail_count == 0
    assert dcms.current_weights == {"health": 0.1, "code": 0.1, "emotion": 0.1}

@pytest.mark.asyncio
async def test_natural_decay_uniform(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, initial_weights={"health": 1.0, "code": 0.5}, decay_rates=0.9, min_weight_threshold=0.01)
    async for _ in dcms.chat("第一轮"): pass
    assert pytest.approx(dcms.current_weights["health"], 0.01) == 0.9
    assert pytest.approx(dcms.current_weights["code"], 0.01) == 0.45

@pytest.mark.asyncio
async def test_natural_decay_custom_dict(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, initial_weights={"health": 1.0, "code": 1.0}, decay_rates={"health": 0.5, "code": 0.99}, min_weight_threshold=0.01)
    async for _ in dcms.chat("第一轮"): pass
    assert pytest.approx(dcms.current_weights["health"], 0.01) == 0.5
    assert pytest.approx(dcms.current_weights["code"], 0.01) == 0.99

@pytest.mark.asyncio
async def test_natural_decay_min_threshold(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, initial_weights={"health": 0.06}, decay_rates=0.5, min_weight_threshold=0.05)
    async for _ in dcms.chat("第一轮"): pass
    assert dcms.current_weights["health"] == 0.05

@pytest.mark.asyncio
async def test_manual_set_weights(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    dcms.set_weights({"health": 0.99, "not_exist": 1.0})
    assert dcms.current_weights["health"] == 0.99
    assert "not_exist" not in dcms.current_weights

@pytest.mark.asyncio
async def test_build_prompt_logic(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, initial_weights={"health": 0.9, "code": 0.05, "emotion": 0.5})
    prompt = dcms._build_system_prompt()
    assert "health: 0.90" in prompt
    assert "emotion: 0.50" in prompt
    assert "code: 0.05" not in prompt
    assert "绝对静默指令" in prompt

@pytest.mark.asyncio
async def test_prompt_truncation(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, initial_weights={"health": 1.0}, max_tokens=50)
    prompt = dcms._build_system_prompt()
    assert len(prompt) <= 70
    assert "已截断" in prompt

@pytest.mark.asyncio
async def test_history_truncation(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, max_tokens=30)
    dcms.history = [{"role": "user", "content": "很长很长的一段话"}] * 5
    async for _ in dcms.chat("新消息"): pass
    main_call_args = main.chat.completions.create.call_args
    assert len(main_call_args.kwargs['messages']) < 6

@pytest.mark.asyncio
async def test_main_model_exception_handling(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main)
    main.chat.completions.create.side_effect = Exception("Main API Down")
    res = []
    async for chunk in dcms.chat("测试"):
        res.append(chunk)
    assert "【系统提示：主模型当前开小差了，请稍后再试。】" in "".join(res)

@pytest.mark.asyncio
async def test_state_persistence(mock_clients, tmp_path):
    router, main = mock_clients
    state_file = tmp_path / "dcms_state_{session_id}.json"
    dcms = create_dcms(router, main, state_file=str(state_file), session_id="user_123")
    router.chat.completions.create.side_effect = None
    router.chat.completions.create.return_value = MockResponse('{"need_update": true, "weights": {"health": 0.9}}')
    async for _ in dcms.chat("测试持久化"): pass
    assert os.path.exists(tmp_path / "dcms_state_user_123.json")
    dcms2 = create_dcms(router, main, state_file=str(state_file), session_id="user_123")
    assert dcms2.current_weights["health"] == 0.9

def test_web_session_isolation(mock_clients):
    router, main = mock_clients
    manager = WebSessionManager(
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt"},
        state_file="./states/{session_id}.json"
    )
    session_a = manager.get_session("user1_chat1", user_id="user1")
    session_b = manager.get_session("user2_chat1", user_id="user2")
    assert session_a is not session_b
    assert isinstance(session_a, DCMS)
    assert manager.get_session("user1_chat1", user_id="user1") is session_a
    assert manager.get_active_sessions_count() == 2

def test_web_session_ttl_cleanup(mock_clients):
    router, main = mock_clients
    manager = WebSessionManager(
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt"},
        session_ttl_seconds=1
    )
    manager.get_session("session_1")
    manager._pool["session_1"]["last_active"] -= 2
    manager.get_session("session_2")
    assert manager.get_active_sessions_count() == 1
    assert "session_1" not in manager._pool

def test_manual_close_session(mock_clients):
    router, main = mock_clients
    manager = WebSessionManager(
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt"}
    )
    manager.get_session("test_close")
    manager.close_session("test_close")
    assert manager.get_active_sessions_count() == 0

@pytest.mark.asyncio
async def test_redis_session_init_and_recovery(mock_redis, mock_clients):
    router, main = mock_clients
    existing_state = {"current_weights": {"code": 0.8, "health": 0.2}, "history": [{"role": "user", "content": "old"}], "turn_count": 5}
    mock_redis.get.return_value = json.dumps(existing_state).encode('utf-8')
    manager = RedisSessionManager(
        redis_client=mock_redis, router_client=router, router_model_name="mock-router",
        main_client=main, main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"},
        session_ttl_seconds=3600
    )
    dcms = await manager.get_session("userX_chat")
    assert dcms.current_weights["code"] == 0.8
    assert dcms.turn_count == 5
    assert dcms.state_file is None

@pytest.mark.asyncio
async def test_redis_session_chat_and_save(mock_redis, mock_clients):
    router, main = mock_clients
    mock_redis.get.return_value = None
    manager = RedisSessionManager(
        redis_client=mock_redis, router_client=router, router_model_name="mock-router",
        main_client=main, main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"}
    )
    dcms = await manager.get_session("userY_chat")
    async for _ in dcms.chat("Python"): pass
    mock_redis.set.assert_called_once()
    call_args = mock_redis.set.call_args
    assert call_args[0][0] == "dcms:userY_chat"
    assert json.loads(call_args[0][1])["current_weights"]["code"] == 0.9

@pytest.mark.asyncio
async def test_redis_session_isolation(mock_redis, mock_clients):
    router, main = mock_clients
    mock_redis.get.return_value = None
    manager = RedisSessionManager(
        redis_client=mock_redis, router_client=router, router_model_name="mock-router",
        main_client=main, main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"}
    )
    dcms_a = await manager.get_session("session_A")
    dcms_b = await manager.get_session("session_B")
    assert dcms_a is not dcms_b
    async for _ in dcms_a.chat("Python"): pass
    async for _ in dcms_b.chat("头疼"): pass
    assert mock_redis.set.call_args_list[0][0][0] == "dcms:session_A"
    assert mock_redis.set.call_args_list[1][0][0] == "dcms:session_B"

@pytest.mark.asyncio
async def test_stress_rapid_fallbacks(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, route_every_n_turns=1)
    router.chat.completions.create.side_effect = Exception("Stress API Down")
    for _ in range(10):
        async for _ in dcms.chat("Timeout"): pass
    assert dcms._router_fail_count == 1
    assert dcms.current_weights["health"] <= 0.1

@pytest.mark.asyncio
async def test_stress_huge_history(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, max_tokens=100)
    dcms.history = [{"role": "user", "content": "A" * 1000}] * 50
    res = []
    async for chunk in dcms.chat("新消息"):
        res.append(chunk)
    assert "".join(res) == "【AI回复】"
    main_call_args = main.chat.completions.create.call_args
    assert len(main_call_args.kwargs['messages']) < 10


@pytest.mark.asyncio
async def test_stress_invalid_router_types(mock_clients):
    router, main = mock_clients
    dcms = create_dcms(router, main, route_every_n_turns=1)
    async for _ in dcms.chat("崩溃"): pass

    assert pytest.approx(dcms.current_weights["health"], 0.01) == 0.09
    assert pytest.approx(dcms.current_weights["code"], 0.01) == 0.09
    assert pytest.approx(dcms.current_weights["emotion"], 0.01) == 0.09

@pytest.mark.asyncio
async def test_integration_core_dcms(mock_clients, tmp_path):
    router, main = mock_clients
    state_file = tmp_path / "single.json"
    dcms = create_dcms(router, main, state_file=str(state_file))
    async for _ in dcms.chat("Python"): pass
    assert dcms.current_weights["code"] == 0.9
    assert state_file.exists()

@pytest.mark.asyncio
async def test_integration_web_manager(mock_clients, tmp_path):
    router, main = mock_clients
    state_dir = tmp_path / "web_states"
    state_dir.mkdir()
    manager = WebSessionManager(
        router_client=router, router_model_name="mock-router",
        main_client=main, main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"},
        state_file=str(state_dir / "chat_{session_id}.json")
    )
    dcms_a = manager.get_session("user_A")
    dcms_b = manager.get_session("user_B")
    async for _ in dcms_a.chat("Python"): pass
    assert dcms_a.current_weights["code"] == 0.9
    assert dcms_b.current_weights["code"] == 0.1

@pytest.mark.asyncio
async def test_integration_redis_manager(mock_clients, mock_redis):
    router, main = mock_clients
    manager = RedisSessionManager(
        redis_client=mock_redis, router_client=router, router_model_name="mock-router",
        main_client=main, main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"}
    )
    dcms = await manager.get_session("user_redis")
    async for _ in dcms.chat("Python"): pass
    assert dcms.current_weights["code"] == 0.9
    mock_redis.set.assert_called_once()