# -*- coding: utf-8 -*-
"""Загрузка и валидация сценариев рассуждения (JSON).

Сценарий описывает: главный вопрос D, источники с весами надёжности,
домены кванторов, последовательность предложений Генератора (шаги),
подсказку Арбитра для синтеза. Сценарий = «снимок гипотез, которые
в свободном режиме предложил бы LLM»: они всё равно проходят
полную формальную проверку Критиком.
"""

from __future__ import annotations

import json
import os
from typing import List

REQUIRED_KEYS = ("name", "decision")

SCENARIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "scenarios")


def available_scenarios() -> List[str]:
    if not os.path.isdir(SCENARIO_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(SCENARIO_DIR)
                  if f.endswith(".json"))


def load_scenario(path: str) -> dict:
    """Загрузить сценарий из JSON-файла и проверить минимальную структуру."""
    if not os.path.isfile(path):
        # возможно, указано имя без пути — ищем в каталоге сценариев
        candidate = os.path.join(SCENARIO_DIR, path if path.endswith(".json") else path + ".json")
        if os.path.isfile(candidate):
            path = candidate
        else:
            raise FileNotFoundError(f"Сценарий не найден: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    validate_scenario(data, path)
    return data


def validate_scenario(s: dict, path: str = "<memory>") -> None:
    if not isinstance(s, dict):
        raise ValueError(f"{path}: сценарий должен быть JSON-объектом")
    for key in REQUIRED_KEYS:
        if key not in s:
            raise ValueError(f"{path}: отсутствует обязательный ключ «{key}»")
    for i, step in enumerate(s.get("proposals", []), start=1):
        if not isinstance(step, dict):
            raise ValueError(f"{path}: шаг {i} proposals должен быть объектом")
        for inf in step.get("inferences", []):
            if "conclusion" not in inf:
                raise ValueError(f"{path}: шаг {i}: вывод без заключения")
            if not inf.get("premises"):
                raise ValueError(f"{path}: шаг {i}: вывод без посылок")
