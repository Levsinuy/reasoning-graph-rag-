# -*- coding: utf-8 -*-
"""LLM-адаптеры рассуждения: Генератор (выход в интернет) + Объяснитель.

Два независимых LLM-интерфейса:

1. **Генератор** — `LLMBackend.propose(context) -> dict`. Используется
   агентом Generator. Этой ветви разрешён выход в интернет: помимо LLM-вызова,
   генератор может подгружать URL, которые встречаются во входных данных
   пользователя, через `fetch_url()` (HTTP-GET с таймаутом, только текст/plain
   и HTML). Критик и Арбитр LLM-бэкендов не имеют — они работают формально.

2. **Объяснитель** — `ExplainerBackend.explain(payload) -> str`. Читает
   итоговый результат движка (главный вопрос D1, финальный статус, ключевые
   суждения, формальные ограничения) и связную же текстовую «память вводных»
   и возвращает человекочитаемое объяснение работы движка для пользователя.
   Внутренний лог итераций (events) пользователю не выдаётся — только
   объяснение LLM + краткая сводка движка.

Все endpoint'ы берутся из переменных окружения (любой OpenAI-совместимый API):

    export RG_LLM_BASE_URL="https://api.z.ai/api/paas/v4"
    export RG_LLM_API_KEY="..."
    export RG_LLM_MODEL="glm-4.6"

По умолчанию оба бэкенда — заглушки (детерминированный режим);
логика движка при этом не меняется.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Protocol


# ---------------------------------------------------------------------------
# HTTP-хелпер для генератора (выход в интернет)
# ---------------------------------------------------------------------------

# Регулярка: ищет URL во входном тексте пользователя (http/https).
_URL_RE = re.compile(r"https?://[^\s)<>\"']+")


def find_urls(text: str) -> list:
    """Найти все URL в тексте пользователя (для ветви генератора)."""
    return [u.rstrip(".,;:!?") for u in _URL_RE.findall(text or "")]


def fetch_url(url: str, timeout: float = 15.0, max_bytes: int = 200_000) -> str:
    """HTTP-GET текстового содержимого URL (только для ветви генератора).

    Возвращает чистый текст (HTML-теги срезаются грубой эвристикой);
    бинарные ответы игнорируются. Используется ТОЛЬКО генератором —
    Критик и Арбитр к этой функции не обращаются.
    """
    import requests  # локальный импорт: ядро работает и без requests

    try:
        resp = requests.get(
            url, timeout=timeout,
            headers={"User-Agent": "rgraph-generator/1.0 (+research)"},
        )
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "")
        if not ctype.startswith(("text/", "application/json", "application/xml")):
            return ""
        # charset из заголовка достоверен; без него requests подставляет
        # ISO-8859-1 и UTF-8-страница превращается в mojibake — тогда
        # пробуем charset_normalizer (apparent_encoding), иначе UTF-8
        if "charset=" in ctype.lower() and resp.encoding:
            enc = resp.encoding
        else:
            enc = resp.apparent_encoding or "utf-8"
        raw = resp.content[:max_bytes].decode(enc, errors="replace")
    except Exception:
        return ""
    # грубая очистка HTML: убираем теги и скрипки
    raw = re.sub(r"<script[^>]*>.*?</script>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<style[^>]*>.*?</style>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw[:8000]  # ограничиваем размер контекста


def fetch_urls_for_generator(text: str, limit: int = 3) -> list:
    """Генератор: подгрузить текст до `limit` URL из входа пользователя.

    Возвращает список [{"url": ..., "text": ...}] — подключается в контекст
    LLM-предложения Генератора.
    """
    out = []
    for url in find_urls(text)[:limit]:
        snippet = fetch_url(url)
        if snippet:
            out.append({"url": url, "text": snippet[:4000]})
    return out


# ---------------------------------------------------------------------------
# LLM-бэкенд Генератора
# ---------------------------------------------------------------------------


class LLMBackend(Protocol):
    """Протокол бэкенда Генератора: контекст графа -> предложение ΔG в JSON."""

    def propose(self, context: dict) -> dict:
        ...


class NullBackend:
    """Заглушка: предложений нет (детерминированный режим)."""

    def propose(self, context: dict) -> dict:
        return {}


class OpenAICompatBackend:
    """Вызов OpenAI-совместимого chat/completions API (Z.ai, OpenAI, vLLM, ollama...).

    Ветвь генератора имеет выход в интернет: контекст, передаваемый в
    `propose()`, может содержать ключ `web_snippets` с текстом, подгруженным
    из URL входных данных (см. `fetch_urls_for_generator`).
    """

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.4, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def propose(self, context: dict) -> dict:
        import requests  # локальный импорт: ядро работает и без requests

        system = (
            "Ты — Генератор в системе формального рассуждения. Тебе дают состояние "
            "графа рассуждений, ограничения от Критика и (опц.) веб-факты из URL, "
            "присланных пользователем. Предложи ОДИН следующий шаг "
            "строго в JSON: {\"claims\": [{\"id\": \"P?\", \"type\": \"Claim\", "
            "\"formula\": \"...\", \"text\": \"...\", \"sources\": [...]}], "
            "\"inferences\": [{\"premises\": [\"P1\",\"P2\"], \"conclusion\": "
            "{\"id\": \"P?\", \"formula\": \"...\", \"text\": \"...\"}}], "
            "\"note\": \"...\"}. Формулы — на языке: ¬, &, |, ^, ->, <->, ∀x (...), "
            "∃x (...), предикаты вида P(x). Никакого текста вне JSON."
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload, timeout=self.timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return json.loads(content)


def backend_from_env() -> Optional[LLMBackend]:
    """Собрать бэкенд из переменных окружения RG_LLM_BASE_URL / RG_LLM_API_KEY / RG_LLM_MODEL."""
    base = os.environ.get("RG_LLM_BASE_URL")
    key = os.environ.get("RG_LLM_API_KEY")
    model = os.environ.get("RG_LLM_MODEL")
    if base and key and model:
        return OpenAICompatBackend(base_url=base, api_key=key, model=model)
    return None


# ---------------------------------------------------------------------------
# LLM-бэкенд Объяснителя (отдельная ветвь от генератора)
# ---------------------------------------------------------------------------


class ExplainerBackend(Protocol):
    """Протокол объяснителя: финальный результат движка -> текст для пользователя."""

    def explain(self, payload: dict) -> str:
        ...


class NullExplainer:
    """Заглушка: объяснения нет — пользователь получает только сводку движка."""

    def explain(self, payload: dict) -> str:
        return ""


class OpenAICompatExplainer:
    """OpenAI-совместимый объяснитель: читает результат движка + память вводных.

    Этой ветви НЕ разрешён произвольный выход в интернет: она получает только
    тот контекст, который ей передал движок/бот (главный вопрос, финальный
    статус, ключевые суждения, активные ограничения, связная память вводных).
    LLM генерирует связное человекочитаемое объяснение работы движка.

    Используется ТОЛЬКО в bot.py для формирования ответа пользователю;
    логика движка (engine.py) не меняется и не зависит от объяснителя.
    """

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.3, timeout: float = 60.0,
                 max_tokens: int = 1200):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens

    def explain(self, payload: dict) -> str:
        import requests  # локальный импорт

        system = (
            "Ты — объяснитель работы движка формального рассуждения. Тебе передают "
            "итоговое состояние графа рассуждений (главный вопрос D1, финальный "
            "статус, ключевые суждения и формулы, активные ограничения-критики), "
            "причину остановки и связную память вводных пользователя. Опиши "
            "кратко и понятным языком, как движок рассуждал и к чему пришёл. "
            "НЕ пересказывай внутренний журнал итераций и технические шаги — "
            "пользователь видит только твой итог. Отвечай на русском."
        )
        user = json.dumps(payload, ensure_ascii=False)
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body, timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("choices", [{}])[0]
                .get("message", {}).get("content", "") or "").strip()


def explainer_from_env() -> Optional[ExplainerBackend]:
    """Собрать объяснитель из переменных окружения.

    Если задан отдельный набор RG_EXPLAINER_BASE_URL / _API_KEY / _MODEL —
    используется он; иначе берутся те же, что и для генератора
    (RG_LLM_BASE_URL / RG_LLM_API_KEY / RG_LLM_MODEL).
    """
    base = (os.environ.get("RG_EXPLAINER_BASE_URL")
            or os.environ.get("RG_LLM_BASE_URL"))
    key = (os.environ.get("RG_EXPLAINER_API_KEY")
           or os.environ.get("RG_LLM_API_KEY"))
    model = (os.environ.get("RG_EXPLAINER_MODEL")
             or os.environ.get("RG_LLM_MODEL"))
    if base and key and model:
        return OpenAICompatExplainer(base_url=base, api_key=key, model=model)
    return None


# ---------------------------------------------------------------------------
# QA-бэкенд: ответы на вопросы по базе знаний (RAG) — режимы engine/docs/reasoning
# ---------------------------------------------------------------------------

_QA_SYSTEMS = {
    "engine": (
        "Ты — методист проекта reasoning-graph: отвечаешь, как устроен сам движок "
        "формального рассуждения и его агенты (Генератор, Критик, Арбитр), протокол "
        "итераций, откат, статусы T/F/U/⊥/∅, память вводных и RAG. Отвечай "
        "на русском, человеческим языком, с примерами. Опирайся ТОЛЬКО на "
        "переданный контекст (фрагменты базы знаний проекта); если чего-то в "
        "контексте нет — честно скажи, чего ты не знаешь. Не выдумывай команды, "
        "переменные окружения и внутренние механизмы."
    ),
    "docs": (
        "Ты — ассистент по документам проекта reasoning-graph. Тебе передают "
        "вопрос пользователя и найденные поиском фрагменты документов/памяти. "
        "Отвечай на русском, человеческим языком, строго по фрагментам; указывай "
        "источники в квадратных скобках вида [1]. Если фрагменты не содержат "
        "ответа — так и скажи."
    ),
    "reasoning": (
        "Ты — объяснитель конкретного прогона движка reasoning-graph. Тебе "
        "передают связный рассказ о том, как прошло рассуждение (итерации, "
        "замечания Критика, выбор Арбитра) и вопрос к нему. Ответь на вопрос "
        "по этому рассказу, на русском, человеческим языком; ничего не "
        "придумывай сверх рассказа."
    ),
}


class OpenAICompatQA:
    """Ответы на вопросы по RAG-контексту (режимы engine/docs/reasoning).

    Ветвь без произвольного выхода в интернет: получает только вопрос,
    найденные фрагменты базы знаний и (для reasoning) рассказ о прогоне.
    Endpoint — как у объяснителя: RG_QA_* поверх RG_EXPLAINER_* поверх RG_LLM_*.
    """

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.3, timeout: float = 60.0,
                 max_tokens: int = 1200):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens

    def answer(self, question: str, context: dict) -> str:
        import requests  # локальный импорт

        mode = context.get("mode") if isinstance(context, dict) else None
        system = _QA_SYSTEMS.get(mode or "docs", _QA_SYSTEMS["docs"])
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",
                 "content": json.dumps(context, ensure_ascii=False)},
            ],
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body, timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("choices", [{}])[0]
                .get("message", {}).get("content", "") or "").strip()


def qa_from_env() -> Optional[OpenAICompatQA]:
    """RG_QA_* -> RG_EXPLAINER_* -> RG_LLM_* (первый полный набор побеждает)."""
    for prefix in ("RG_QA", "RG_EXPLAINER", "RG_LLM"):
        base = os.environ.get(f"{prefix}_BASE_URL")
        key = os.environ.get(f"{prefix}_API_KEY")
        model = os.environ.get(f"{prefix}_MODEL")
        if base and key and model:
            return OpenAICompatQA(base_url=base, api_key=key, model=model)
    return None
