# 大模型模块 - LLM 客户端与提示词管理
from .client import LLMClient, create_llm_client
from .prompts import (
    SYSTEM_PROMPT, STAGE_HEALTH_PROMPTS, STAGE_DESCRIPTIONS,
    HEALTH_STATES, build_chat_prompt, get_fallback_advice,
)

__all__ = [
    'LLMClient', 'create_llm_client',
    'SYSTEM_PROMPT', 'STAGE_HEALTH_PROMPTS', 'STAGE_DESCRIPTIONS',
    'HEALTH_STATES', 'build_chat_prompt', 'get_fallback_advice',
]
