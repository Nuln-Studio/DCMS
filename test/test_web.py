import pytest
from unittest.mock import AsyncMock
from dcms.web import WebSessionManager
from dcms.DCMS import DCMS

@pytest.fixture
def mock_clients():
    main_client = AsyncMock()
    router_client = AsyncMock()
    return router_client, main_client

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
    session_a_again = manager.get_session("user1_chat1", user_id="user1")
    assert session_a is session_a_again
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
    assert manager.get_active_sessions_count() == 1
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
    assert manager.get_active_sessions_count() == 1
    manager.close_session("test_close")
    assert manager.get_active_sessions_count() == 0