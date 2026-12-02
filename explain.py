# -*- coding: utf-8 -*-
"""Объяснения на человеческом языке: QA по базе знаний и разбор прогона.

Три режима («вывод на человеческом языке»):

  * ask(question, mode="docs")   — ответ на вопрос по документам проекта
                                   (бот /ask, CLI ask);
  * ask(question, mode="engine") — как устроен сам движок и протокол
                                   рассуждения (бот /how, CLI how);
  * explain_trace(path, question) — что произошло в конкретном прогоне
                                   движка, по JSON-трейсу (бот /explain,
                                   CLI explain).

Как это работает: вопрос сначала попадает в RAG (rgraph.rag.RagStore) —
находятся релевантные фрагменты базы знаний/документов/памяти; затем
LLM (agents.llm.OpenAICompatQA, env RG_QA_* / RG_EXPLAINER_* / RG_LLM_*)
пишет связный ответ строго по фрагментам. Если LLM не настроен, режим
документов возвращает отформатированные выдержки, а объяснение прогона —
полноценный связный рассказ, собранный детерминированно из трейса
(никакой выдумки: только факты из JSON). Логика движка не затрагивается.
"""

from __future__ import annotations

import json
from pathlib import Path

from .rag import RagStore, DEFAULT_RAG_PATH
from .agents.llm import qa_from_env


# ---------------------------------------------------------------------------
# Синглтон индекса
# ---------------------------------------------------------------------------

_rag: RagStore = None


def get_rag() -> RagStore:
    """Индекс базы знаний (синглтон, путь по умолчанию out/rag_index.json)."""
    global _rag
    if _rag is None:
        _rag = RagStore(DEFAULT_RAG_PATH)
    return _rag


def reset_rag() -> None:
    """Сбросить синглтон (для тестов с временной базой)."""
    global _rag
    _rag = None


def ensure_rag_indexed() -> RagStore:
    """Если индекс пуст — один раз наполнить его стандартными источниками."""
    rag = get_rag()
    if rag.stats()["chunks"] == 0:
        rag.ingest_defaults()
    return rag


def grounding_for(query: str, k: int = 3) -> str:
    """RAG-контекст для LLM-объяснителя (никогда не бросает исключений)."""
    try:
        if not (query or "").strip():
            return ""
        rag = ensure_rag_indexed()
        return rag.context_for(query, k=k)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# ask: документы (docs) / устройство движка (engine)
# ---------------------------------------------------------------------------


def ask(question: str, mode: str = "docs", k: int = 6,
        rag: RagStore = None) -> str:
    """Ответ на вопрос на человеческом языке: RAG-контекст + LLM.

    mode="engine" ищет только во встроенной базе знаний о движке (kind=engine),
    mode="docs" — по всем источникам (документы, README, память, база знаний).
    Без настроенного LLM возвращает выдержки из базы — функционально, но без
    связного пересказа.
    """
    question = (question or "").strip()
    if not question:
        return ("Задайте вопрос: /ask <вопрос> — по документам проекта, "
                "/how <тема> — как устроен движок.")
    store = rag if rag is not None else ensure_rag_indexed()
    kinds = ("engine",) if mode == "engine" else None
    hits = store.search(question, k=k, kinds=kinds)
    context = store.context_for(question, k=k, kinds=kinds)
    backend = qa_from_env()
    if backend is None:
        return _fallback_answer(question, hits, mode)
    payload = {
        "question": question,
        "mode": mode,
        "context": context,
        "sources": [f"{h['source']} — {h['title']}" if h["title"]
                    else h["source"] for h in hits],
    }
    try:
        answer = backend.answer(question, payload)
    except Exception as e:
        text = _fallback_answer(question, hits, mode)
        return f"{text}\n\n[LLM недоступен ({e}) — показаны выдержки из базы.]"
    if not answer:
        return _fallback_answer(question, hits, mode)
    return answer


def explain_engine(topic: str = "") -> str:
    """«Как работает движок/рассуждение» — режим engine."""
    topic = (topic or "").strip()
    question = topic or ("Как устроен движок reasoning-graph: агенты, "
                         "протокол итераций, откат и выбор финальной ветки?")
    return ask(question, mode="engine")


def _fallback_answer(question: str, hits: list, mode: str) -> str:
    if not hits:
        return ("По запросу «{q}» в базе знаний ничего не нашлось.\n"
                "Индексация базы: python -m rgraph rag ingest"
                .format(q=question))
    kind_note = ("встроенной базы знаний о движке"
                 if mode == "engine" else "базы знаний проекта")
    lines = [f"LLM не настроен (переменные RG_LLM_* / RG_QA_*), поэтому "
             f"отвечаю выдержками из {kind_note} по запросу «{question}»:", ""]
    for i, h in enumerate(hits, 1):
        snippet = h["text"][:500] + ("…" if len(h["text"]) > 500 else "")
        src = h["source"] + (f" — {h['title']}" if h["title"] else "")
        lines.append(f"[{i}] ({h['kind']}, score={h['score']}) {src}")
        lines.append(snippet)
        lines.append("")
    lines.append("Настройте RG_LLM_BASE_URL / RG_LLM_API_KEY / RG_LLM_MODEL — "
                 "и вместо выдержек будет связный ответ.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Человеческий рассказ по JSON-трейсу прогона
# ---------------------------------------------------------------------------

_STATUS_HUMAN = {
    "T": "доказано (T)",
    "F": "опровергнуто (F)",
    "U": "не определено (U)",
    "⊥": "противоречие (⊥)",
    "∅": "неразрешимо (∅)",
}

_CRITIQUE_HUMAN = {
    "non_sequitur": "вывод не следовал из посылок (Критик нашёл контрпример)",
    "contradiction": "обнаружено противоречие P и ¬P",
    "source_bias": "суждение опиралось на слабый/предвзятый источник — "
                   "потребовалось независимое подтверждение",
    "circular_support": "обнаружена циклическая самоподдержка суждений",
    "quantifier_underspecified": "в формулах оказались незаданные домены кванторов",
}


def _load_trace(path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Трейс не найден: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _narrative_from_trace(trace: dict) -> str:
    """Связный рассказ о прогоне ТОЛЬКО из фактов трейса (детерминированно)."""
    meta = trace.get("meta", {})
    decision = trace.get("decision", {})
    graph = trace.get("graph", {})
    events = trace.get("events", [])
    nodes = graph.get("nodes", {})
    d1 = nodes.get("D1", {})

    scenario = meta.get("scenario", "?")
    question = d1.get("text", "—")
    iterations = graph.get("iteration", 0)
    proposals = sum(1 for e in events
                    if e.get("actor") == "Generator" and e.get("action") == "propose")
    accepts = sum(1 for e in events
                  if e.get("actor") == "Engine" and e.get("action") == "accept")
    rollbacks = [e for e in events
                 if e.get("actor") == "Graph" and e.get("action") == "rollback"]

    crit_kinds = []
    for e in events:
        if e.get("actor") == "Critic" and e.get("action") == "critique":
            detail = e.get("detail", "")
            kind = detail[1:].split("]", 1)[0] if detail.startswith("[") else ""
            if kind and kind not in crit_kinds:
                crit_kinds.append(kind)

    branches = list((graph.get("branches") or {}).keys())
    constraints = graph.get("constraints", [])
    pending = [c for c in constraints if not c.get("satisfied")]
    released = [c for c in constraints if c.get("satisfied")]

    dr = decision.get("chosen_branch")
    synthesis = decision.get("synthesis", False)
    rationale = decision.get("rationale", "")
    scores = decision.get("scores", {})

    L = []
    L.append(f"Рассуждение по сценарию «{scenario}».")
    L.append("")
    L.append(f"Главный вопрос: «{question}». "
             f"Движок разобрал его за {iterations} итераций: Генератор предложил "
             f"{proposals} шаг(ов) рассуждения, Критик формально проверил каждый; "
             f"принято без замечаний {accepts}, откатов к чистому чекпоинту — "
             f"{len(rollbacks)}.")

    if crit_kinds:
        parts = [_CRITIQUE_HUMAN.get(k, k) for k in crit_kinds]
        L.append("")
        L.append("По ходу Критик нашёл: " + "; ".join(parts) +
                 ". Каждое замечание превратилось в ограничение на графе — "
                 "следующие ветки Генератор строил уже с его учётом "
                 "(«критика переживает откат»).")
    else:
        L.append("")
        L.append("Формальных замечаний Критик не нашёл — все предложенные шаги "
                 "принимались сразу и закреплялись чекпоинтами.")

    if len(branches) > 1:
        L.append("")
        L.append(f"В рассуждении участвовало {len(branches)} ветки: "
                 f"{', '.join(branches)} (новые ветки рождаются после откатов — "
                 f"с учётом замечаний Критика).")

    L.append("")
    fin = "синтез веток" if synthesis else "одну ветку"
    if dr:
        line = f"Финал: Арбитр выбрал {fin} — {dr}."
        if rationale:
            line += f" Обоснование: «{rationale}»"
        L.append(line)
        if scores:
            top = sorted(scores.items(),
                         key=lambda kv: -kv[1].get("total", 0.0))[:3]
            sc = ["{b} — итог {t}, опора на источники {r}, допущений {a}"
                  .format(b=b, t=round(s.get("total", 0.0), 2),
                          r=round(s.get("reliability", 0.0), 2),
                          a=s.get("assumptions", 0))
                  for b, s in top]
            L.append("Оценки лучших веток (формальные критерии Арбитра): "
                     + "; ".join(sc) + ".")

    status = d1.get("status", "U")
    conf = d1.get("confidence")
    L.append("")
    L.append(f"Главный вопрос получил статус «{_STATUS_HUMAN.get(status, status)}»"
             + (f" с уверенностью {conf}" if isinstance(conf, (int, float)) else "")
             + (". Проще говоря: "
                + {
                    "T": "рассуждение доведено до формального вывода, каждый шаг "
                         "доказан или прошёл проверку.",
                    "F": "рассуждение было опровергнуто проверками.",
                    "U": "однозначного вывода не получилось — материала "
                         "недостаточно.",
                    "⊥": "в рассуждении осталось неустранимое противоречие.",
                    "∅": "часть вопросов формально неразрешима (циклическая "
                         "самоподдержка).",
                }.get(status, "")))

    if pending or released:
        L.append(f"Ограничения-критики: активных {len(pending)}"
                 + (f" ({', '.join(c.get('id', '?') for c in pending)})"
                    if pending else "")
                 + f", снятых {len(released)}."
                 + (" Активные ограничения — это места, требующие дополнительных "
                    "подтверждений." if pending else ""))

    halted = meta.get("halted_reason")
    if halted:
        L.append(f"Причина остановки: {halted}.")
    return "\n".join(L)


def explain_trace(path, question: str = "") -> str:
    """Человеческое объяснение конкретного прогона по его JSON-трейсу.

    Без LLM — детерминированный рассказ по трейсу (всегда работает).
    С LLM и вопросом — ответ на вопрос по этому рассказу (режим reasoning).
    """
    trace = _load_trace(path)
    story = _narrative_from_trace(trace)
    q = (question or "").strip()
    if not q:
        return story
    backend = qa_from_env()
    if backend is None:
        extra = ""
        try:
            ctx = get_rag().context_for(q, k=2)
            if ctx:
                extra = "\n\nДополнительно из базы знаний проекта:\n" + ctx
        except Exception:
            pass
        return (story + "\n\nВопрос «" + q + "» остался без связного ответа: "
                "LLM не настроен (RG_LLM_* / RG_QA_*)." + extra)
    rag_ctx = ""
    try:
        rag_ctx = get_rag().context_for(q, k=2)
    except Exception:
        pass
    try:
        answer = backend.answer(q, {
            "question": q, "mode": "reasoning",
            "context": story + (f"\n\n{rag_ctx}" if rag_ctx else ""),
        })
        if answer:
            return f"{story}\n\n— — —\n\n{answer}"
        note = "\n\n[LLM вернул пустой ответ — показан только рассказ.]"
    except Exception as e:
        note = f"\n\n[LLM недоступен ({e}) — показан только рассказ.]"
    return story + note


def rag_stats_text() -> str:
    """Статистика индекса RAG в человекочитаемом виде."""
    try:
        st = ensure_rag_indexed().stats()
    except Exception as e:
        return f"База знаний недоступна: {e}"
    lines = [
        f"База знаний (RAG): {st['chunks']} чанков, backend={st['backend']}"
        + (f", embedder={st['embedder']}" if st["embedder"] else ""),
        "По типам: " + ", ".join(f"{k} — {v}" for k, v in sorted(st["kinds"].items()))
        if st["kinds"] else "Индекс пуст.",
        f"Источники ({len(st['sources'])}):",
    ]
    for s in st["sources"][:12]:
        lines.append(f"  • {s}")
    if len(st["sources"]) > 12:
        lines.append(f"  … и ещё {len(st['sources']) - 12}")
    lines.append("Пополнить: python -m rgraph rag ingest [файлы…]; "
                 "поиск: python -m rgraph rag search «запрос».")
    return "\n".join(lines)
