"""
LLM 客户端模块
优先连接 Ollama 本地大模型，离线场景自动回退到内置知识库。
用于根据植物发育阶段和健康状态生成拟人化"吐槽"和养护建议。
"""

import json
import urllib.request
import urllib.error
from .prompts import build_chat_prompt


# Ollama 默认配置
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:1.5b"


class LLMClient:
    """
    LLM 客户端
    封装 Ollama API 调用，提供回退机制
    """

    def __init__(self, base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL, timeout=30):
        """
        参数:
            base_url: Ollama 服务地址
            model:    模型名称
            timeout:  请求超时时间（秒）
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._available = None  # 缓存可用性检查结果

    def is_available(self):
        """
        检查 Ollama 服务是否可用

        返回:
            bool: True 表示服务可连接
        """
        if self._available is not None:
            return self._available

        try:
            url = f"{self.base_url}/api/tags"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                self._available = resp.status == 200
        except Exception:
            self._available = False

        return self._available

    def chat(self, system_prompt, user_message, temperature=0.8):
        """
        发送对话请求到 Ollama

        参数:
            system_prompt: 系统提示词
            user_message:  用户消息
            temperature:   生成温度（越高越有创意）

        返回:
            response_text: 模型回复文本
        """
        if not self.is_available():
            return self._fallback_response(user_message)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 512,
            },
        }

        try:
            url = f"{self.base_url}/api/chat"
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url, data=data,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("message", {}).get("content", "")

        except urllib.error.URLError as e:
            print(f"  [LLM] Ollama 连接失败: {e}")
            return self._fallback_response(user_message)
        except Exception as e:
            print(f"  [LLM] 请求异常: {e}")
            return self._fallback_response(user_message)

    def _fallback_response(self, user_message):
        """
        内置知识库回退：当 Ollama 不可用时，返回预定义的养护建议

        参数:
            user_message: 用户原始消息

        返回:
            预定义的养护建议文本
        """
        from .prompts import get_fallback_advice
        return get_fallback_advice(user_message)


def create_llm_client(model=None, base_url=None):
    """
    工厂函数：创建 LLM 客户端实例

    参数:
        model:    模型名称（默认 OLLAMA_MODEL）
        base_url: 服务地址（默认 OLLAMA_BASE_URL）

    返回:
        LLMClient 实例
    """
    kwargs = {}
    if model:
        kwargs["model"] = model
    if base_url:
        kwargs["base_url"] = base_url

    client = LLMClient(**kwargs)

    if client.is_available():
        print(f"[OK] Ollama 已连接 ({client.model})")
    else:
        print("[WARN] Ollama 未连接，将使用内置知识库回退")

    return client
