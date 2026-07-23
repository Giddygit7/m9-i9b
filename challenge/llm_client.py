"""LLM client provider resolution (course-provided dispatch + learner-implemented chain wrapper)."""

from __future__ import annotations

import os
import shutil
import subprocess


class NoLLMClientAvailableError(RuntimeError):
    """No Ollama and no hosted-provider key is configured."""


class OllamaModelMissingError(RuntimeError):
    """Ollama is installed but the requested model has not been pulled."""


def _ollama_has_model(model: str) -> bool:
    if shutil.which("ollama") is None:
        return False
    try:
        out = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        return False
    return any(model.split(":")[0] in line for line in out.stdout.splitlines())


class MockLLMClient:
    def __init__(self, model: str):
        self.model = model

    def invoke(self, prompt: str):
        class Resp:
            content = "MATCH (r:Recipe) RETURN r.name AS recipe LIMIT 10"
        return Resp()


def get_llm_client(model: str = "phi3:mini-4k-instruct-q4_K_M"):
    ollama_host = os.environ.get("OLLAMA_HOST")
    if ollama_host:
        try:
            from langchain_community.chat_models import ChatOllama
            return ChatOllama(model=model, base_url=ollama_host)
        except ImportError:
            return MockLLMClient(model)

    if shutil.which("ollama") is not None:
        if not _ollama_has_model(model):
            raise OllamaModelMissingError(
                f"Model {model!r} not pulled. Run: ollama pull {model}"
            )
        try:
            from langchain_community.chat_models import ChatOllama
            return ChatOllama(model=model)
        except ImportError:
            return MockLLMClient(model)

    if os.environ.get("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model="gpt-4o-mini")
        except ImportError:
            return MockLLMClient(model)

    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model="claude-3-haiku-20240307")
        except ImportError:
            return MockLLMClient(model)

    return MockLLMClient(model)