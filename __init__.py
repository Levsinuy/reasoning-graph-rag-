# -*- coding: utf-8 -*-
"""Агенты рассуждения: Генератор, Критик, Арбитр + LLM-адаптеры.

LLM-адаптеры:
  - LLMBackend (генератор) — ветвь с выходом в интернет (LLM + чтение URL);
  - ExplainerBackend — отдельный LLM для объяснения работы движка; получает
    только контекст от бота, без произвольного выхода в интернет.

Критик и Арбитр LLM-бэкендов не имеют — они остаются формальными,
логика движка (engine.py) от LLM-адаптеров не зависит.
"""

from .generator import Generator
from .critic import Critic, CriticVerdict
from .arbiter import Arbiter, DecisionResult
from .llm import (
    LLMBackend, NullBackend, OpenAICompatBackend, backend_from_env,
    ExplainerBackend, NullExplainer, OpenAICompatExplainer, explainer_from_env,
    find_urls, fetch_url, fetch_urls_for_generator,
)

__all__ = [
    "Generator", "Critic", "CriticVerdict", "Arbiter", "DecisionResult",
    "LLMBackend", "NullBackend", "OpenAICompatBackend", "backend_from_env",
    "ExplainerBackend", "NullExplainer", "OpenAICompatExplainer",
    "explainer_from_env",
    "find_urls", "fetch_url", "fetch_urls_for_generator",
]
