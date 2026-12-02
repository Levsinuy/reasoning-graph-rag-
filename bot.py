# -*- coding: utf-8 -*-
"""Telegram-бот поверх движка reasoning-graph (среда исполнения пользователя).

Запуск:
    python -m rgraph.bot                # токен из TG_BOT_TOKEN или config.json
    TG_BOT_TOKEN=... python -m rgraph.bot

Команды:
    /start, /help          — справка
    /scenarios             — список встроенных сценариев
    /run [имя]             — прогнать сценарий, прислать сводку + объяснение LLM
    /graph [имя]           — прогнать сценарий и прислать JSON-трейс файлом
    /parse <текст>         — показать, что парсер распознал (без прогона)
    /check <посылки> :: <заключение> — проверить следование формул
    /memory                — последние вводные (из памяти)
    /ask <вопрос>          — ответ по базе знаний проекта (RAG)
    /how [тема]            — как устроен сам движок/рассуждение (RAG + LLM)
    /explain [вопрос]      — связный рассказ о последнем прогоне в этом чате
    /rag                   — статистика базы знаний

Реальная работа без команд:
    * любое обычное сообщение парсится в сценарий (DSL rgraph.parser) и
      реально прогоняется через Генератора/Критика/Арбитра. Внутренний
      лог итераций пользователю НЕ выдаётся — бот присылает связное
      объяснение работы движка от LLM (OpenAI-compat, любой через env)
      + краткую формальную сводку (D1, статус, ветка, ограничения).
    * присланный документ (.txt/.md/.json/.docx) скачивается, разбирается
      в сценарий и прогоняется; в ответ — объяснение LLM, краткая сводка
      и (опц.) JSON-трейс файлом.
    * каждое обращение пользователя сохраняется в память out/memory.json
      (MemoryStore) — последние N записей передаются в объяснитель как
      контекст для доработки цикла ответа.

Ветвь генератора имеет выход в интернет: LLM-вызовы + чтение URL, которые
встречаются во входном тексте пользователя (fetch_url/fetch_urls_for_generator).
Критик и Арбитр остаются формальными и к LLM/интернету не обращаются.
Логика движка (engine.py) от LLM-адаптеров не зависит.

Реализация на чистом long polling (requests), без внешних фреймворков.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import requests

from .engine import Engine, format_event
from .reporting import write_json_trace
from .scenarios import load_scenario, available_scenarios
from .parser import (ParseError, parse_text, parse_file, worth_running,
                     describe_scenario)
from .memory import MemoryStore, build_explainer_payload
from .agents.llm import (
    NullExplainer, explainer_from_env, find_urls,
)
from . import explain as rag_explain

API = "https://api.telegram.org/bot{token}/{method}"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "out"
UPLOAD_DIR = OUT_DIR / "uploads"
MEMORY_PATH = OUT_DIR / "memory.json"
MAX_MESSAGE = 3800


def get_token() -> str:
    token = os.environ.get("TG_BOT_TOKEN")
    if token:
        return token.strip()
    if CONFIG_PATH.is_file():
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
        token = cfg.get("tg_bot_token")
        if token:
            return token.strip()
    print("Не найден токен: задайте TG_BOT_TOKEN или создайте config.json", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# Telegram API
# --------------------------------------------------------------------------

def call(token: str, method: str, **payload):
    resp = requests.post(API.format(token=token, method=method), json=payload, timeout=40)
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API {method}: {data.get('description')}")
    return data["result"]


def send_text(token: str, chat_id: int, text: str) -> None:
    """Отправить текст, при необходимости порезав на части."""
    for i in range(0, len(text), MAX_MESSAGE):
        call(token, "sendMessage", chat_id=chat_id,
             text=text[i:i + MAX_MESSAGE])
        if i + MAX_MESSAGE < len(text):
            time.sleep(0.3)  # анти-флуд


def send_file(token: str, chat_id: int, path: Path, caption: str = "") -> None:
    mime = "application/json" if path.suffix == ".json" else "text/plain"
    with open(path, "rb") as f:
        resp = requests.post(
            API.format(token=token, method="sendDocument"),
            data={"chat_id": chat_id, "caption": caption[:1000]},
            files={"document": (path.name, f, mime)},
            timeout=60,
        )
    if not resp.json().get("ok"):
        raise RuntimeError(f"sendDocument: {resp.text[:200]}")


def download_document(token: str, file_id: str) -> bytes:
    info = call(token, "getFile", file_id=file_id)
    url = f"https://api.telegram.org/file/bot{token}/{info['file_path']}"
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()
    return resp.content


# --------------------------------------------------------------------------
# Реальный прогон сценария (общее ядро для команд и сообщений)
# --------------------------------------------------------------------------

def _slug(name: str) -> str:
    raw = re.sub(r"\s+", "_", (name or "user").strip())[:40]
    return raw or "user"


# --------------------------------------------------------------------------
# LLM-объяснитель и память вводных
# --------------------------------------------------------------------------

# Один экземпляр объяснителя на процесс; если env не задан — NullExplainer.
_explainer = None


def get_explainer():
    """Вернуть LLM-объяснитель (синглтон); заглушка, если env не задан."""
    global _explainer
    if _explainer is None:
        _explainer = explainer_from_env() or NullExplainer()
    return _explainer


def reset_explainer():
    """Сбросить синглтон (для тестов с другим env)."""
    global _explainer
    _explainer = None


def get_memory() -> MemoryStore:
    """Память вводных (один файл out/memory.json по умолчанию)."""
    return MemoryStore(MEMORY_PATH)


def explain_result(scenario: dict, result: dict, input_text: str,
                   chat_id: int) -> str:
    """Сгенерировать связное объяснение работы движка для пользователя.

    Ветвь объяснителя НЕ имеет произвольного выхода в интернет: она получает
    только тот контекст, который ей передал бот (главный вопрос, финальный
    статус, ключевые суждения, активные ограничения, последние N вводных,
    RAG-фрагменты базы знаний по входному тексту).
    Внутренний лог итераций пользователю НЕ выдаётся.
    """
    backend = get_explainer()
    if isinstance(backend, NullExplainer):
        return ""  # без env-ключа объяснитель выключен
    try:
        payload = build_explainer_payload(
            scenario=scenario, result=result,
            input_text=input_text,
            memory=get_memory(), chat_id=chat_id,
            rag_context=rag_explain.grounding_for(input_text),
        )
        return backend.explain(payload) or ""
    except Exception as e:
        # объяснитель недоступен/ошибка — пользователь видит только сводку
        return f"[объяснитель недоступен: {e}]"


def short_summary(scenario: dict, result: dict, header: str = "") -> str:
    """Краткая формальная сводка для пользователя (без лога итераций).

    Внутренний events-лог движка сюда НЕ попадает — пользователь видит только:
      * заголовок (если есть),
      * главный вопрос D1 + финальный статус + уверенность,
      * выбранную Арбитром ветку,
      * активные/снятые ограничения-критики (кратко),
      * причину остановки,
      * полный текст финальной сводки движка.
    """
    g = result.get("graph")
    dr = result.get("decision_result")
    d1 = g.nodes.get("D1") if g is not None else None
    lines = []
    if header:
        lines.append(header)
        lines.append("")
    lines.append(f"Сценарий: {scenario.get('name', '?')}")
    if d1 is not None:
        lines.append(f"Главный вопрос {d1.id}: {d1.text}")
        lines.append(f"Статус: {d1.status}; уверенность: {d1.confidence:.2f}"
                     if isinstance(d1.confidence, (int, float)) else
                     f"Статус: {d1.status}; уверенность: {d1.confidence}")
    if dr is not None:
        lines.append(f"Выбранная ветка: {dr.chosen_branch}"
                     + (" (синтез)" if dr.synthesis else ""))
    pend = [c["id"] for c in (g.constraints if g else []) if not c["satisfied"]]
    done = [c["id"] for c in (g.constraints if g else []) if c["satisfied"]]
    lines.append(f"Ограничения-критики: активны {pend or '—'}; сняты {done or '—'}")
    lines.append(f"Остановка: {result.get('halted_reason', '?')}")
    lines.append("")
    lines.append(result.get("summary", ""))
    return "\n".join(lines)


def compose_reply(scenario: dict, result: dict, input_text: str,
                  chat_id: int, header: str = "",
                  explanation: Optional[str] = None) -> str:
    """Собрать итоговый ответ пользователю: объяснение LLM + краткая сводка.

    Внутренний лог (events, generator proposals, critic checks) НЕ выдаётся.
    `explanation` — уже полученное объяснение (например, из run_and_reply):
    без него объяснитель вызывался бы второй раз (двойной LLM-запрос, и в
    память сохранялся бы не тот текст, что получил пользователь).
    """
    if explanation is None:
        explanation = explain_result(scenario, result, input_text, chat_id)
    summary = short_summary(scenario, result, header)
    parts = []
    if explanation:
        parts.append(explanation.strip())
        parts.append("")
        parts.append("— " * 20)
        parts.append("")
    parts.append(summary)
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Реальный прогон сценария (общее ядро для команд и сообщений)
# --------------------------------------------------------------------------


def run_scenario(scenario: dict, trace_name: str = "",
                 input_text: str = "") -> dict:
    """Реальный прогон: движок + сохранение JSON-трейса в out/.

    `input_text` пробрасывается в движок как `meta_input_text` графа —
    доступно ветви генератора для подгрузки URL. Логика движка не меняется.
    """
    engine = Engine(scenario, verbose=False, input_text=input_text)
    result = engine.run()
    OUT_DIR.mkdir(exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = trace_name or f"{_slug(scenario.get('name', ''))}_{stamp}"
    result["trace_path"] = write_json_trace(
        result, str(OUT_DIR / f"trace_{base}.json"))
    return result


def save_input_to_memory(memory: MemoryStore, chat_id: int, kind: str,
                        input_text: str, scenario: dict, result: dict,
                        file_name: str = "", explanation: str = "") -> dict:
    """Сохранить вводное в память (для доработки цикла ответа).

    Сохраняется: исходный текст, имя сценария, главный вопрос D1 и его
    финальный статус, выбранная ветка, причина остановки, excerpt сводки
    и (опц.) LLM-объяснение.
    """
    g = result.get("graph")
    d1 = g.nodes.get("D1") if g is not None else None
    dr = result.get("decision_result")
    entry = {
        "chat_id": chat_id,
        "kind": kind,
        "file_name": file_name or None,
        "input_text": input_text,
        "scenario_name": scenario.get("name"),
        "decision_text": d1.text if d1 else "",
        "status": d1.status if d1 else "U",
        "confidence": (round(d1.confidence, 3)
                       if d1 and isinstance(d1.confidence, (int, float)) else None),
        "chosen_branch": dr.chosen_branch if dr else None,
        "halted_reason": result.get("halted_reason"),
        "summary_excerpt": result.get("summary", ""),
        "explanation": explanation,
        "trace_path": result.get("trace_path"),
    }
    return memory.append(entry)


def run_and_reply(token: str, chat_id: int, scenario: dict,
                  input_text: str = "",
                  header: str = "", send_trace: bool = False,
                  kind: str = "text", file_name: str = "") -> None:
    """Прогнать сценарий движком и ответить в чат (LLM-объяснение + сводка).

    Внутренний лог итераций пользователю НЕ выдаётся — только объяснение LLM
    и краткая формальная сводка движка. Все вводные сохраняются в память.
    `kind`/`file_name` — тип вводного («text»/«document») и имя файла,
    чтобы в памяти сохранялось происхождение документа.
    """
    result = run_scenario(scenario, input_text=input_text)
    explanation = explain_result(scenario, result, input_text, chat_id)
    # сохраняем вводное (и объяснение) в память; объяснение попадает в ответ
    # БЕЗ повторного LLM-вызова — compose_reply использует готовый текст
    save_input_to_memory(
        get_memory(), chat_id, kind=kind,
        input_text=input_text, scenario=scenario, result=result,
        file_name=file_name, explanation=explanation)
    text = compose_reply(scenario, result, input_text, chat_id, header,
                         explanation=explanation)
    send_text(token, chat_id, text)
    if send_trace:
        send_file(token, chat_id, Path(result["trace_path"]),
                  caption="JSON-трейс прогона (внутренний лог движка)")


# --------------------------------------------------------------------------
# Обработчики команд
# --------------------------------------------------------------------------

HELP = """Бот запускает версионный граф рассуждений (Генератор / Критик / Арбитр).

Команды:
/run [имя] — прогнать встроенный сценарий; в ответ — объяснение LLM
    и краткая сводка (внутренний лог итераций не выдаётся)
/scenarios — список встроенных сценариев
/graph [имя] — прогнать сценарий и прислать полный JSON-трейс файлом
/parse <текст> — показать, что распознал парсер, без прогона
/check <посылки> :: <заключение> — формальная проверка следования
    пример: /check A -> B; A :: B
    кванторы: /check ∀x (P(x)->Q(x)); ∀x (Q(x)->R(x)) :: ∀x (P(x)->R(x))
/memory — последние вводные из памяти (для доработки цикла ответа)
/ask <вопрос> — ответ по базе знаний проекта (RAG): документы, README,
    память вводных. Отвечает строго по найденным фрагментам
/how [тема] — как устроен сам движок и его рассуждение: агенты, итерации,
    откат, Арбитр, статусы T/⊥/∅. Пример: /how зачем нужен Арбитр
/explain [вопрос] — связный рассказ о последнем прогоне в этом чате:
    сколько итераций, что нашёл Критик, почему Арбитр выбрал ветку
/rag — статистика базы знаний (сколько чанков и откуда)

РЕАЛЬНАЯ РАБОТА БЕЗ КОМАНД:
• пришлите текст сценария — бот распознает его и запустит движок;
• пришлите документ (.txt, .md, .json, .docx) — бот скачает, разберёт
  и прогонит его. В ответ — связное объяснение LLM о работе движка
  и краткая формальная сводка. Внутренний лог итераций (events) скрыт.
• каждое обращение сохраняется в out/memory.json — последние записи
  передаются в LLM-объяснитель как контекст для доработки цикла ответа.

Ветвь генератора имеет выход в интернет (LLM-вызовы + чтение URL из
входного текста пользователя); Критик и Арбитр остаются формальными и
к LLM/сети не обращаются. Логика движка от LLM не зависит.

LLM включается переменными окружения (любой OpenAI-совместимый API):
    RG_LLM_BASE_URL, RG_LLM_API_KEY, RG_LLM_MODEL
(для объяснителя можно отдельно: RG_EXPLAINER_BASE_URL / _API_KEY / _MODEL;
по умолчанию берётся тот же endpoint, что и для генератора).
Без этих переменных объяснитель выключен — бот отдаёт только сводку.

Формат сценария (любое из этого необязательно):
Вопрос: какова причина инфляции?
Домен: x=[e1, e2]
Источник: ЦБ РФ, надёжность 0.45, предвзятость high
P1: forall x (WageGrowth(x) -> CostGrowth(x)) | текст | ЦБ РФ | 0.6
P2: Рост издержек вызывает инфляцию | Статслужба
I1: P1, P2 => P3 | транзитивность
Ветка B1 из CP0: перепроигрываем после критики
Синтез: <текст синтеза> / Ответ: <итоговый ответ>

Сегменты через « | ». Дизъюнкция в формулах: || или ∨.
Кванторы: forall x (...) / exists x (...). Посылки и заключение вывода
объявляются в одном шаге; после критики шаг переигрывается новой веткой.

Просто строка текста тоже станет суждением — движок работает и на «сырых»
заметках, но формулы дают Критику возможность формальной проверки."""


def handle_check(arg: str) -> str:
    from rgraph.logic import parse_all, parse, LogicError
    from rgraph.logic import propositional as pp, predicates as pr

    if "::" not in arg:
        return "Нужен разделитель «::»: /check посылки :: заключение"
    prem_str, concl_str = arg.split("::", 1)
    try:
        premises = parse_all(prem_str.strip())
        conclusion = parse(concl_str.strip())
    except LogicError as e:
        return f"Не разобрал формулу: {e}"

    has_quant = any(type(f).__name__ in ("ForAll", "Exists")
                    for f in premises + [conclusion])
    if has_quant:
        domain = {"x": ["e1", "e2"], "y": ["e1", "e2"]}
        res = pr.entailment_q(premises, conclusion, domain)
    else:
        res = pp.entailment(premises, conclusion)

    lines = ["Посылки:"] + [f"  {p}" for p in premises] + [f"Заключение: {conclusion}", ""]
    if res.entailed is True:
        lines.append(f"ВЕРДИКТ: посылки |= заключение ({res.message})")
        if res.core:
            lines.append(f"Минимальное ядро: {len(res.core)} дизъюнкт(ов)")
    elif res.entailed is False:
        lines.append(f"ВЕРДИКТ: посылки НЕ влекут заключение ({res.message})")
        if res.counterexample:
            lines.append(f"Контрпример: { {k: int(v) for k, v in res.counterexample.items()} }")
    else:
        lines.append("ВЕРДИКТ: неизвестно (лимит вычислений)")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Разбор сообщений и документов (реальный путь)
# --------------------------------------------------------------------------

def handle_user_text(token: str, chat_id: int, text: str,
                     name: str = "", send_trace: bool = False) -> None:
    """Обычное сообщение -> сценарий -> реальный прогон движка.

    Внутренний лог итераций пользователю НЕ выдаётся: бот присылает
    LLM-объяснение + краткую сводку. Вводное сохраняется в память.
    """
    try:
        scenario = parse_text(text, name=name)
    except ParseError as e:
        send_text(token, chat_id,
                  f"Не смог разобрать сообщение в сценарий:\n{e}\n\n"
                  f"/help — формат сценария.")
        return
    if not worth_running(scenario):
        send_text(token, chat_id,
                  "Материала для рассуждения маловато (нужно ≥2 суждения "
                  "или вывод «=>», или вопрос + суждение).\n\n"
                  "Распознал:\n" + describe_scenario(scenario) +
                  "\n\nДополните сообщение и пришлите снова. /help — формат.")
        return
    run_and_reply(token, chat_id, scenario, input_text=text,
                  send_trace=send_trace)


def handle_user_document(token: str, chat_id: int, file_id: str,
                         file_name: str, caption: str = "") -> None:
    """Документ -> скачивание -> парсер по расширению -> реальный прогон."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file_name or "document").name
    local_path = UPLOAD_DIR / f"{chat_id}_{_dt.datetime.now():%Y%m%d_%H%M%S}_{safe_name}"
    try:
        data = download_document(token, file_id)
        local_path.write_bytes(data)
    except Exception as e:
        send_text(token, chat_id, f"Не смог скачать документ: {e}")
        return
    try:
        scenario = parse_file(str(local_path))
    except ParseError as e:
        send_text(token, chat_id,
                  f"Документ «{safe_name}» скачал ({len(data)} байт), "
                  f"но разобрать не смог:\n{e}")
        return
    except Exception as e:
        send_text(token, chat_id, f"Документ «{safe_name}» не разобрал: {e}")
        return
    if not worth_running(scenario):
        send_text(token, chat_id,
                  f"Документ «{safe_name}» распознан, но материала для "
                  f"прогона мало:\n" + describe_scenario(scenario))
        return
    # текст документа нужен как input_text для генератора (чтение URL)
    try:
        doc_text = data.decode("utf-8", errors="replace")
    except Exception:
        doc_text = ""
    run_and_reply(
        token, chat_id, scenario, input_text=doc_text,
        header=f"Документ «{safe_name}» ({len(data)} байт) разобран в сценарий:",
        send_trace=True, kind="document", file_name=safe_name)


def handle_explain(token: str, chat_id: int, arg: str) -> None:
    """Связный рассказ о последнем прогоне движка в этом чате (по трейсу)."""
    items = get_memory().for_chat(chat_id, n=8)
    trace_path = None
    for e in reversed(items):
        tp = e.get("trace_path")
        if tp and Path(tp).is_file():
            trace_path = tp
            break
    if not trace_path:
        send_text(token, chat_id,
                  "Для этого чата ещё нет прогона с трейсом. Пришлите текст "
                  "рассуждения (или /run) — затем повторите /explain.")
        return
    try:
        send_text(token, chat_id,
                  rag_explain.explain_trace(trace_path, question=arg))
    except (ValueError, UnicodeDecodeError, OSError) as e:
        # трейс мог оборваться при прошлом запуске/быть битым
        send_text(token, chat_id,
                  f"Трейс повреждён или не читается: {trace_path}\n"
                  f"{e}\n\nПрогоните рассуждение заново и повторите /explain.")


def dispatch(token: str, chat_id: int, text: str) -> None:
    parts = text.strip().split(maxsplit=1)
    cmd = parts[0].lower().split("@")[0]
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/start", "/help"):
        send_text(token, chat_id, HELP)
    elif cmd == "/scenarios":
        names = available_scenarios()
        send_text(token, chat_id, "Сценарии:\n" + "\n".join(f"  /run {n}" for n in names))
    elif cmd in ("/run", "/graph"):
        name = arg or "inflation"
        try:
            scenario = load_scenario(name)
        except FileNotFoundError:
            send_text(token, chat_id, f"Сценарий не найден: {name}. /scenarios — список")
            return
        result = run_scenario(scenario, trace_name=name,
                              input_text=scenario.get("name", name))
        explanation = explain_result(scenario, result,
                                     scenario.get("name", name), chat_id)
        save_input_to_memory(
            get_memory(), chat_id, kind="text",
            input_text=scenario.get("name", name),
            scenario=scenario, result=result, explanation=explanation)
        if cmd == "/run":
            # внутренний лог не выдаём — только объяснение LLM + сводку
            # (объяснение уже получено выше — без повторного LLM-вызова)
            send_text(token, chat_id,
                      compose_reply(scenario, result,
                                    scenario.get("name", name), chat_id,
                                    explanation=explanation))
        else:
            send_file(token, chat_id, Path(result["trace_path"]),
                      caption=f"JSON-трейс сценария {name}")
    elif cmd == "/memory":
        mem = get_memory()
        items = mem.for_chat(chat_id, n=8)
        if not items:
            send_text(token, chat_id, "Память вводных пуста.")
            return
        lines = [f"Последние {len(items)} вводных из памяти:"]
        for i, e in enumerate(items, 1):
            ts = (e.get("ts") or "")[:19].replace("T", " ")
            kind = e.get("kind") or "?"
            sn = e.get("scenario_name") or "—"
            status = e.get("status") or "?"
            fn = (f" [{e['file_name']}]" if e.get("file_name") else "")
            lines.append(f"{i}. {ts} {kind}{fn} — {sn}; статус {status}")
        send_text(token, chat_id, "\n".join(lines))
    elif cmd == "/ask":
        if not arg:
            send_text(token, chat_id,
                      "Пример: /ask что говорится о критике выводов? — "
                      "ответ по базе знаний проекта (RAG).")
            return
        send_text(token, chat_id, rag_explain.ask(arg, mode="docs"))
    elif cmd == "/how":
        send_text(token, chat_id, rag_explain.explain_engine(arg))
    elif cmd == "/explain":
        handle_explain(token, chat_id, arg)
    elif cmd == "/rag":
        send_text(token, chat_id, rag_explain.rag_stats_text())
    elif cmd == "/parse":
        if not arg:
            send_text(token, chat_id, "Пришлите текст после /parse — покажу разбор.")
            return
        try:
            scenario = parse_text(arg)
        except ParseError as e:
            send_text(token, chat_id, f"Разбор не удался:\n{e}")
            return
        send_text(token, chat_id,
                  "Что распознал парсер (прогон не выполнялся):\n"
                  + describe_scenario(scenario) +
                  "\n\nРеальный прогон: просто пришлите этот текст без команды.")
    elif cmd == "/check":
        if not arg:
            send_text(token, chat_id,
                      "Пример: /check A -> B; A :: B")
            return
        try:
            send_text(token, chat_id, handle_check(arg))
        except Exception as e:  # защита цикла от любых ошибок разбора
            send_text(token, chat_id, f"Ошибка проверки: {e}")
    else:
        send_text(token, chat_id,
                  "Не знаю такую команду. /help — справка. "
                  "Обычный текст без «/» разберу как сценарий рассуждения.")


# --------------------------------------------------------------------------
# Цикл long polling
# --------------------------------------------------------------------------

def process_update(token: str, upd: dict, is_edit: bool = False) -> None:
    msg = upd.get("message") or upd.get("edited_message") or {}
    chat_id = (msg.get("chat") or {}).get("id")
    if not chat_id:
        return
    text = msg.get("text") or ""
    doc = msg.get("document")
    caption = msg.get("caption") or ""

    if doc:
        handle_user_document(
            token, chat_id, doc.get("file_id", ""),
            doc.get("file_name", ""), caption)
        return
    if not text:
        return
    if text.startswith("/"):
        dispatch(token, chat_id, text)
        return
    if is_edit:
        return  # правки сообщений повторно не запускаем
    name = caption or ""
    handle_user_text(token, chat_id, text, name=name)


def main() -> int:
    token = get_token()
    me = call(token, "getMe")
    print(f"Бот @{me['username']} запущен (long polling). Ctrl+C — остановить.")
    offset = 0
    backoff = 1
    while True:
        try:
            updates = call(token, "getUpdates", offset=offset, timeout=25)
            backoff = 1
        except (requests.RequestException, RuntimeError) as e:
            print(f"Сеть/API недоступны ({e}); пауза {backoff}s", file=sys.stderr)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue
        for upd in updates:
            offset = upd["update_id"] + 1
            is_edit = "edited_message" in upd
            try:
                process_update(token, upd, is_edit=is_edit)
            except Exception as e:
                print(f"Ошибка обработки: {e}", file=sys.stderr)
                msg = upd.get("message") or upd.get("edited_message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                if chat_id:
                    try:
                        send_text(token, chat_id, f"Внутренняя ошибка: {e}")
                    except Exception:
                        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
