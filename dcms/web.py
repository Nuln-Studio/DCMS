import time
from typing import Dict, Any, Optional
from openai import AsyncOpenAI
from .DCMS import DCMS


class WebSessionManager:
    def __init__(
            self,
            router_client: AsyncOpenAI,
            router_model_name: str,
            main_client: AsyncOpenAI,
            main_model_name: str,
            module_prompts: Dict[str, str],
            session_ttl_seconds: int = 3600,
            **dcms_kwargs
    ):
        self.router_client = router_client
        self.router_model_name = router_model_name
        self.main_client = main_client
        self.main_model_name = main_model_name
        self.module_prompts = module_prompts
        self.session_ttl = session_ttl_seconds
        self.dcms_kwargs = dcms_kwargs

        self._pool: Dict[str, dict] = {}

    def _cleanup_expired(self):
        now = time.time()
        expired_sessions = [
            sid for sid, data in self._pool.items()
            if now - data["last_active"] > self.session_ttl
        ]
        for sid in expired_sessions:
            del self._pool[sid]

    def get_session(self, session_id: str, user_id: Optional[str] = None) -> DCMS:
        self._cleanup_expired()

        if session_id in self._pool:
            self._pool[session_id]["last_active"] = time.time()
            return self._pool[session_id]["dcms"]

        kwargs = self.dcms_kwargs.copy()

        if "state_file" in kwargs and "{session_id}" in kwargs["state_file"]:
            kwargs["state_file"] = kwargs["state_file"].replace("{session_id}", session_id)

        new_dcms = DCMS(
            router_client=self.router_client,
            router_model_name=self.router_model_name,
            main_client=self.main_client,
            main_model_name=self.main_model_name,
            module_prompts=self.module_prompts,
            **kwargs
        )

        self._pool[session_id] = {
            "dcms": new_dcms,
            "last_active": time.time()
        }

        return new_dcms

    def close_session(self, session_id: str):
        if session_id in self._pool:
            del self._pool[session_id]

    def get_active_sessions_count(self) -> int:
        self._cleanup_expired()
        return len(self._pool)