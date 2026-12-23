import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from dcms.redis_web import RedisSessionManager
from dcms.DCMS import DCMS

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
        yield MockChunk("【Redis AI回复】")
    main_client.chat.completions.create.side_effect = mock_stream

    router_client = AsyncMock()
    async def mock_router_decision(*args, **kwargs):
        prompt = kwargs.get('messages', [{}])[0].get('content', '')
        if "Python" in prompt:
            return MockResponse('{"need_update": true, "weights": {"code": 0.9, "health": 0.1}}')
        elif "头疼" in prompt:
            return MockResponse('{"need_update": true, "weights": {"code": 0.1, "health": 0.9}}')
        return MockResponse('{"need_update": false}')
    router_client.chat.completions.create.side_effect = mock_router_decision
    return router_client, main_client

@pytest.fixture
def mock_redis():
    redis_client = AsyncMock()
    redis_client.get = AsyncMock(return_value=None)
    redis_client.set = AsyncMock(return_value=True)
    return redis_client

@pytest.mark.asyncio
async def test_redis_session_init_and_recovery(mock_redis, mock_clients):
    router, main = mock_clients
    existing_state = {
        "current_weights": {"code": 0.8, "health": 0.2},
        "history": [{"role": "user", "content": "之前的对话"}],
        "turn_count": 5
    }
    mock_redis.get.return_value = json.dumps(existing_state).encode('utf-8')

    manager = RedisSessionManager(
        redis_client=mock_redis,
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"},
        session_ttl_seconds=3600
    )
    dcms = await manager.get_session("userX_chat")
    assert isinstance(dcms, DCMS)
    assert dcms.current_weights["code"] == 0.8
    assert dcms.turn_count == 5
    assert len(dcms.history) == 1
    assert dcms.state_file is None

@pytest.mark.asyncio
async def test_redis_session_chat_and_save(mock_redis, mock_clients):
    router, main = mock_clients
    mock_redis.get.return_value = None
    manager = RedisSessionManager(
        redis_client=mock_redis,
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"}
    )
    dcms = await manager.get_session("userY_chat")
    res = []
    async for chunk in dcms.chat("帮我写个 Python 代码"):
        res.append(chunk)

    assert "".join(res) == "【Redis AI回复】"
    mock_redis.set.assert_called_once()
    call_args = mock_redis.set.call_args
    key_arg = call_args[0][0]
    value_arg = json.loads(call_args[0][1])
    ex_arg = call_args[1].get("ex")

    assert key_arg == "dcms:userY_chat"
    assert ex_arg == 3600
    assert value_arg["current_weights"]["code"] == 0.9
    assert value_arg["turn_count"] == 1

@pytest.mark.asyncio
async def test_redis_session_isolation(mock_redis, mock_clients):
    router, main = mock_clients
    mock_redis.get.return_value = None
    manager = RedisSessionManager(
        redis_client=mock_redis,
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"}
    )
    dcms_a = await manager.get_session("session_A")
    dcms_b = await manager.get_session("session_B")
    assert dcms_a is not dcms_b

    async for _ in dcms_a.chat("帮我写个 Python 代码"): pass
    call_args_a = mock_redis.set.call_args_list[0]
    assert call_args_a[0][0] == "dcms:session_A"

    async for _ in dcms_b.chat("我头疼，可能感冒了"): pass
    call_args_b = mock_redis.set.call_args_list[1]
    assert call_args_b[0][0] == "dcms:session_B"
    state_b = json.loads(call_args_b[0][1])
    assert state_b["current_weights"]["health"] == 0.9