# -*- coding: utf-8 -*-
"""Отчётность движка: консольный лог, JSON-трейс, итоговая сводка.

Три формы отчёта (по требованию «всё»):
  - пошаговый лог итераций (stdout, печатается движком);
  - полный JSON-трейс: граф + история событий + реестр валидаций;
  - человекочитаемая сводка решения D с обоснованием.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

from .engine import format_event

__all__ = ["write_json_trace", "console_report", "format_event"]


def write_json_trace(result: dict, path: str) -> str:
    """Сохранить полный трейс рассуждения в JSON."""
    g = result["graph"]
    payload = {
        "meta": {
            "scenario": result.get("scenario"),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "halted_reason": result.get("halted_reason"),
            "engine": "reasoning-graph 1.0",
        },
        "summary": result.get("summary"),
        "decision": {
            "chosen_branch": result["decision_result"].chosen_branch,
            "synthesis": result["decision_result"].synthesis,
            "merged_claims": result["decision_result"].merged_claims,
            "scores": result["decision_result"].scores,
            "rationale": result["decision_result"].rationale,
        },
        "events": result.get("events", []),
        "graph": g.to_dict(),
    }
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)  # атомарно: усечённый трейс от прерванного прогона не попадёт в файл
    return path


def console_report(result: dict, show_graph: bool = False) -> None:
    """Печать итогового отчёта в консоль."""
    width = 72
    print()
    print("=" * width)
    print("ИТОГОВАЯ СВОДКА".center(width))
    print("=" * width)
    print(result["summary"])
    print("-" * width)
    dr = result.get("decision_result")
    if dr is not None:
        print("ОЦЕНКИ АРБИТРА (формальные критерии):")
        for bid, s in dr.scores.items():
            print(f"  {bid:<10} score={s['total']:<7} grounded={s['grounded']:<7} "
                  f"reliability={s['reliability']:<7} допущений={s['assumptions']}"
                  + ("  [⊥]" if s["contradiction"] else "")
                  + ("  [∅]" if s["undecidable"] else ""))
    print("=" * width)
    if show_graph:
        print("УЗЛЫ ГРАФА:")
        for nid, n in result["graph"].nodes.items():
            f = f" | {n.formula}" if n.formula is not None else ""
            print(f"  {nid:<8} {n.type:<13} [{n.status}] {n.text}{f}")
        print("РЁБРА ГРАФА:")
        for e in result["graph"].edges:
            print(f"  {e.src:<8} --{e.type}--> {e.dst}")
        print("=" * width)
