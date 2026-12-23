import pytest
import json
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
        yield MockChunk("【综合测试回复】")

    main_client.chat.completions.create.side_effect = mock_stream

    router_client = AsyncMock()

    async def mock_router(*args, **kwargs):
        prompt = kwargs.get('messages', [{}])[0].get('content', '')
        if "Python" in prompt:
            return MockResponse('{"need_update": true, "weights": {"code": 0.9, "health": 0.1}}')
        return MockResponse('{"need_update": false}')

    router_client.chat.completions.create.side_effect = mock_router
    return router_client, main_client


@pytest.fixture
def mock_redis():
    client = AsyncMock()
    client.get = AsyncMock(return_value=None)
    client.set = AsyncMock(return_value=True)
    return client


@pytest.mark.asyncio
async def test_integration_core_dcms(mock_clients, tmp_path):
    """综合测试：单机模式核心链路"""
    router, main = mock_clients
    state_file = tmp_path / "single.json"

    dcms = DCMS(
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"},
        state_file=str(state_file)
    )

    res = []
    async for chunk in dcms.chat("帮我写个 Python 代码"):
        res.append(chunk)

    assert "".join(res) == "【综合测试回复】"
    assert dcms.current_weights["code"] == 0.9
    assert state_file.exists()


@pytest.mark.asyncio
async def test_integration_web_manager(mock_clients, tmp_path):
    """综合测试：单机多用户 Web 模式"""
    router, main = mock_clients
    state_dir = tmp_path / "web_states"
    state_dir.mkdir()

    manager = WebSessionManager(
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"},
        state_file=str(state_dir / "chat_{session_id}.json")
    )

    dcms_a = manager.get_session("user_A")
    dcms_b = manager.get_session("user_B")

    async for _ in dcms_a.chat("帮我写个 Python 代码"): pass

    assert dcms_a.current_weights["code"] == 0.9
    assert dcms_b.current_weights["code"] == 0.1
    assert (state_dir / "chat_user_A.json").exists()


@pytest.mark.asyncio
async def test_integration_redis_manager(mock_clients, mock_redis):
    """综合测试：分布式 Redis 集群模式"""
    router, main = mock_clients

    manager = RedisSessionManager(
        redis_client=mock_redis,
        router_client=router,
        router_model_name="mock-router",
        main_client=main,
        main_model_name="mock-main",
        module_prompts={"code": "code prompt", "health": "health prompt"}
    )

    dcms = await manager.get_session("user_redis")
    async for _ in dcms.chat("帮我写个 Python 代码"): pass

    assert dcms.current_weights["code"] == 0.9

    mock_redis.set.assert_called_once()
    args, kwargs = mock_redis.set.call_args
    assert args[0] == "dcms:user_redis"
    assert json.loads(args[1])["current_weights"]["code"] == 0.9