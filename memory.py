# -*- coding: utf-8 -*-
"""Память вводных пользователя (для доработки цикла ответа).

Каждое обращение пользователя (текст или документ) сохраняется в
`out/memory.json` как одна запись: что прислал пользователь, какой
сценарий из этого распознался, какой итог выдал движок и (опц.) что
ответил LLM-объяснитель. При следующих обращениях бот подгружает
последние N записей и передаёт их в объяснитель как контекст — это и
есть «сохранение вводных для дальнейшей доработки цикла ответа».

Логика движка (engine.py) от памяти не зависит: память пишет только бот,
читает только объяснитель. Файл один на всех пользователей (по умолчанию
`out/memory.json`); если нужно разделять по чатам, передайте разный
`path` (например, `out/memory_{chat_id}.json`).

Формат файла:

    {
      "schema": 1,
      "entries": [
        {
          "id": "mem_0001",
          "ts": "2026-10-20T12:34:56",
          "chat_id": 123,
          "kind": "text" | "document",
          "file_name": "note.txt"  (для документов),
          "input_text": "...исходный текст пользователя...",
          "input_text_sha": "abc..."  (дедупликация одинаковых вводов),
          "scenario_name": "Заметка студента",
          "decision_text": "...текст D1...",
          "status": "T",
          "confidence": 0.7,
          "chosen_branch": "B0",
          "halted_reason": "исчерпание предложений",
          "summary_excerpt": "ИТОГ РАССУЖДЕНИЯ ...",
          "explanation": "...связный ответ LLM-объяснителя...",
          "trace_path": "out/trace_xxx.json"
        }, ...
      ]
    }
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional


SCHEMA = 1
DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent.parent / "out" / "memory.json"
MAX_RECENT_FOR_LLM = 8        # сколько последних записей передавать в объяснитель
MAX_INPUT_TEXT_CHARS = 8000   # ограничение длины сохраняемого ввода


# ---------------------------------------------------------------------------
# Низкоуровневые операции
# ---------------------------------------------------------------------------


def _ensure_parent(path: Path) -> None:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)


def _load_raw(path: Path) -> dict:
    """Прочитать файл памяти; если нет — пустая структура."""
    if not path.is_file():
        return {"schema": SCHEMA, "entries": []}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"schema": SCHEMA, "entries": []}
    if not isinstance(data, dict) or "entries" not in data:
        return {"schema": SCHEMA, "entries": []}
    return data


def _save_raw(path: Path, data: dict) -> None:
    _ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _next_id(data: dict) -> str:
    n = len(data.get("entries", [])) + 1
    return f"mem_{n:04d}"


def _sha(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


def _truncate(text: str, limit: int = MAX_INPUT_TEXT_CHARS) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"… [обрезано {len(text) - limit} символов]"


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------


class MemoryStore:
    """JSON-файл памяти вводных: append-only, безопасная при конкурентной записи."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DEFAULT_MEMORY_PATH

    # -- чтение --------------------------------------------------------------

    def all_entries(self) -> list:
        return list(_load_raw(self.path).get("entries", []))

    def recent(self, n: int = MAX_RECENT_FOR_LLM) -> list:
        """Последние N записей (по времени добавления)."""
        return self.all_entries()[-n:]

    def for_chat(self, chat_id: int, n: int = MAX_RECENT_FOR_LLM) -> list:
        """Последние N записей конкретного чата."""
        items = [e for e in self.all_entries()
                 if e.get("chat_id") == chat_id]
        return items[-n:]

    # -- запись --------------------------------------------------------------

    def append(self, entry: dict) -> dict:
        """Добавить запись вводного. Возвращает дополненную запись (с id/ts)."""
        data = _load_raw(self.path)
        if not isinstance(data.get("entries"), list):
            data["entries"] = []
        # обязательные поля
        record = {
            "id": _next_id(data),
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "chat_id": entry.get("chat_id"),
            "kind": entry.get("kind") or "text",
            "file_name": entry.get("file_name"),
            "input_text": _truncate(entry.get("input_text", "")),
            "input_text_sha": _sha(entry.get("input_text", "")),
            "scenario_name": entry.get("scenario_name"),
            "decision_text": entry.get("decision_text"),
            "status": entry.get("status"),
            "confidence": entry.get("confidence"),
            "chosen_branch": entry.get("chosen_branch"),
            "halted_reason": entry.get("halted_reason"),
            "summary_excerpt": _truncate(entry.get("summary_excerpt", ""),
                                          limit=2000),
            "explanation": _truncate(entry.get("explanation", ""),
                                     limit=4000),
            "trace_path": entry.get("trace_path"),
        }
        data["entries"].append(record)
        _save_raw(self.path, data)
        return record

    def update_explanation(self, mem_id: str, explanation: str) -> bool:
        """Дописать LLM-объяснение к записи (после отдельного вызова LLM)."""
        data = _load_raw(self.path)
        for e in data.get("entries", []):
            if e.get("id") == mem_id:
                e["explanation"] = _truncate(explanation, limit=4000)
                _save_raw(self.path, data)
                return True
        return False

    # -- очистка (для тестов) ------------------------------------------------

    def clear(self) -> None:
        _save_raw(self.path, {"schema": SCHEMA, "entries": []})


# ---------------------------------------------------------------------------
# Сборка контекста для объяснителя
# ---------------------------------------------------------------------------


def _strip_summary_excerpt(text: str, max_chars: int = 600) -> str:
    """Чистим от шумовых служебных строк и кратко."""
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # убираем служебные строки (по виду строк финальной сводки движка)
    keep = []
    for ln in lines:
        if re.match(r"^[=\-]{5,}$", ln):
            continue
        if ln.startswith("ИТОГ РАССУЖДЕНИЯ"):
            continue
        keep.append(ln)
    out = " | ".join(keep)
    return out[:max_chars]


def build_explainer_payload(scenario: dict, result: dict,
                            input_text: str,
                            memory: Optional[MemoryStore] = None,
                            chat_id: Optional[int] = None,
                            explanation: Optional[str] = None,
                            rag_context: Optional[str] = None) -> dict:
    """Собрать контекст для LLM-объяснителя.

    Включает:
      * главный вопрос D1 и его финальный статус;
      * выбранный Арбитром ветвь и слитый список принятых суждений;
      * активные/снятые ограничения-критики;
      * причину остановки движка;
      * краткий excerpt сводки;
      * последние N вводных из памяти (для доработки цикла ответа);
      * (опц.) уже готовое объяснение — для ревизии;
      * (опц.) rag_context — фрагменты базы знаний проекта, найденные по
        входному тексту (rgraph.rag); объяснитель отвечает по документам,
        а не по памяти LLM.

    НЕ включает внутренний лог итераций (events) — пользователю он не выдаётся.
    """
    g = result.get("graph")
    d1 = g.nodes.get("D1") if g is not None else None
    dr = result.get("decision_result")

    accepted_claims = []
    if dr is not None and getattr(dr, "merged_claims", None):
        for cid in dr.merged_claims:
            n = g.nodes.get(cid) if g is not None else None
            if n is None:
                continue
            accepted_claims.append({
                "id": n.id, "text": n.text,
                "formula": str(n.formula) if n.formula else None,
                "status": n.status, "confidence": n.confidence,
            })

    pending_constraints = []
    if g is not None:
        for c in g.constraints:
            pending_constraints.append({
                "kind": c.get("kind"),
                "message": c.get("message"),
                "satisfied": c.get("satisfied"),
            })

    payload = {
        "scenario_name": scenario.get("name"),
        "decision": {
            "id": d1.id if d1 else "D1",
            "text": d1.text if d1 else "",
            "status": d1.status if d1 else "U",
            "confidence": d1.confidence if d1 else 0.0,
        },
        "chosen_branch": dr.chosen_branch if dr else None,
        "synthesis": bool(dr.synthesis) if dr else False,
        "accepted_claims": accepted_claims,
        "constraints": pending_constraints,
        "halted_reason": result.get("halted_reason"),
        "summary_excerpt": _strip_summary_excerpt(result.get("summary", "")),
        "input_text_excerpt": (input_text or "")[:2000],
    }

    if memory is not None:
        history = (memory.for_chat(chat_id, n=MAX_RECENT_FOR_LLM)
                   if chat_id is not None else memory.recent(MAX_RECENT_FOR_LLM))
        # исключаем саму текущую запись (по SHA) — она ещё не сохранена,
        # но исключение защищает от дублей при ретраях
        cur_sha = _sha(input_text or "")
        payload["recent_inputs"] = [
            {
                "ts": e.get("ts"),
                "scenario_name": e.get("scenario_name"),
                "decision_text": e.get("decision_text"),
                "status": e.get("status"),
                "summary_excerpt": e.get("summary_excerpt"),
            } for e in history
            if e.get("input_text_sha") != cur_sha
        ]

    if explanation:
        payload["prior_explanation"] = explanation

    if rag_context:
        payload["rag_context"] = rag_context

    return payload
