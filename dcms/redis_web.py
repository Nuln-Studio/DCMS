import json
from typing import Optional
import redis.asyncio as redis
from openai import AsyncOpenAI
from dcms.DCMS import DCMS


class RedisSessionManager:
    def __init__(
            self,
            redis_client: redis.Redis,
            router_client: AsyncOpenAI,
            router_model_name: str,
            main_client: AsyncOpenAI,
            main_model_name: str,
            module_prompts: dict,
            session_ttl_seconds: int = 3600,
            **dcms_kwargs
    ):
        self.redis = redis_client
        self.router_client = router_client
        self.router_model_name = router_model_name
        self.main_client = main_client
        self.main_model_name = main_model_name
        self.module_prompts = module_prompts
        self.session_ttl = session_ttl_seconds
        self.dcms_kwargs = dcms_kwargs

    async def get_session(self, session_id: str) -> DCMS:

        kwargs = self.dcms_kwargs.copy()
        kwargs["state_file"] = None

        dcms = DCMS(
            router_client=self.router_client,
            router_model_name=self.router_model_name,
            main_client=self.main_client,
            main_model_name=self.main_model_name,
            module_prompts=self.module_prompts,
            **kwargs
        )

        raw_state = await self.redis.get(f"dcms:{session_id}")
        if raw_state:
            state = json.loads(raw_state)
            dcms.current_weights = state.get("current_weights", dcms.current_weights)
            dcms.history = state.get("history", [])
            dcms.turn_count = state.get("turn_count", 0)


        original_chat = dcms.chat

        async def auto_save_chat(user_input: str, *args, **kwargs):
            try:
                async for chunk in original_chat(user_input, *args, **kwargs):
                    yield chunk
            finally:
                state_data = {
                    "current_weights": dcms.current_weights,
                    "history": dcms.history[-50:],  # 截断，防撑爆
                    "turn_count": dcms.turn_count
                }
                await self.redis.set(
                    f"dcms:{session_id}",
                    json.dumps(state_data),
                    ex=self.session_ttl
                )

        dcms.chat = auto_save_chat
        return dcms