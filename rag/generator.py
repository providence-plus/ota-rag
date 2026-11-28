"""生成层：把 Prompt 交给 LLM，拿回答案。

三个实现共用同一个接口（Protocol，等价于 C++ 的纯虚基类）：
    - EchoGenerator   ：不调模型，返回空答案。用于纯粹验证检索质量
    - OllamaGenerator ：本地 Ollama（OpenAI 兼容接口）
    - OpenAIGenerator ：任意 OpenAI 兼容的云端服务（DeepSeek / 通义 / 智谱 …）

关键事实：Ollama 和这些云端厂商**都实现了 OpenAI 兼容的 /v1/chat/completions**，
所以两个实现共用同一个 openai SDK，只换 base_url / api_key / model 三个字符串。
这意味着"本地 vs 云端"不是架构决策，而是配置决策。
"""

from __future__ import annotations

import os
from typing import Protocol

from rag.config import Config


class Generator(Protocol):
    """生成器接口。只有一个方法，方便随意替换实现。"""

    def generate(self, prompt: str) -> str:
        """把完整 Prompt 交给模型，返回答案文本。"""
        ...


class EchoGenerator:
    """不调用任何模型。

    它的价值在于：让你能先确认"检索到的东西是对的"，
    再去评估"答案写得好不好"。跳过这一步，很容易被流畅的话术掩盖检索错误。
    """

    def generate(self, prompt: str) -> str:  # noqa: ARG002 - 刻意忽略输入
        return ""


class _ChatCompletionsGenerator:
    """OpenAI 兼容接口的公共实现。

    Ollama 和云端厂商共用这一套逻辑，只有 base_url / api_key 不同。
    """

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float):
        from openai import OpenAI  # 局部导入：不调用 LLM 时不必付出导入开销

        self.model = model
        self.temperature = temperature
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=120.0)

    def generate(self, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        return (resp.choices[0].message.content or "").strip()


class OllamaGenerator(_ChatCompletionsGenerator):
    """本地 Ollama。api_key 是随便填的占位符，Ollama 不校验。"""

    def __init__(self, base_url: str, model: str, temperature: float):
        super().__init__(base_url=base_url, api_key="ollama", model=model, temperature=temperature)


class OpenAIGenerator(_ChatCompletionsGenerator):
    """云端服务。API Key 从环境变量读，绝不写进配置文件。"""

    def __init__(self, base_url: str, model: str, temperature: float, api_key_env: str):
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"环境变量 {api_key_env} 未设置，无法调用云端模型。\n"
                f"请先设置：export {api_key_env}=你的Key"
            )
        super().__init__(base_url=base_url, api_key=api_key, model=model, temperature=temperature)


def create_generator(cfg: Config) -> Generator:
    """按配置创建生成器。"""
    backend = cfg.generation.backend

    if backend == "echo":
        return EchoGenerator()
    if backend == "ollama":
        return OllamaGenerator(
            base_url=cfg.generation.ollama.base_url,
            model=cfg.generation.ollama.model,
            temperature=cfg.generation.ollama.temperature,
        )
    if backend == "openai":
        return OpenAIGenerator(
            base_url=cfg.generation.openai.base_url,
            model=cfg.generation.openai.model,
            temperature=cfg.generation.openai.temperature,
            api_key_env=cfg.generation.openai.api_key_env,
        )
    raise ValueError(f"未知的生成后端：{backend}（可选：echo / ollama / openai）")
