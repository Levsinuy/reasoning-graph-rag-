# -*- coding: utf-8 -*-
"""Парсер сообщений и файлов в сценарий рассуждения (реальный, без имитаций).

Превращает свободный текст сообщения или файл (.txt/.md/.json/.docx) в
полноценный сценарий для Engine. Всё распознанное действительно попадает
в граф и проходит формальную проверку Критиком: формулы парсятся в AST,
источники получают надёжность, выводы проверяются на следование.

Формат DSL (построчный; регистр ключевых слов не важен):

    # комментарий до конца строки
    Вопрос: <текст>                — главный вопрос (узел D1)
    Название: <текст>              — имя сценария
    Ответ: <текст>                 — итоговый ответ Арбитра (decision_text)
    Синтез: <текст>                — текст синтеза Арбитра
    Домен: x=[e1,e2], y=[a,b]      — домены предметных переменных
    Источник: ЦБ РФ, надёжность 0.45, предвзятость high
    @Статслужба (0.8, low)         — компактная форма источника
    Ветка B1 из CP0: <комментарий> — новый шаг proposals с форком из CP0
    Шаг 2: <комментарий>           — новый шаг на текущей ветке
    Допущение A1: <формула или текст>

Суждения и выводы (сегменты через « | »):

    P1: forall x (WageGrowth(x) -> CostGrowth(x)) | Рост зарплат -> рост издержек | ЦБ РФ | 0.6
        ^формула                                  ^текст              ^источники    ^уверенность
    P2: Рост издержек вызывает инфляцию | Статслужба | 0.7
        ^текст (формулы нет)                ^источники ^уверенность
    I1: P1, P2 => P3 | транзитивность: цепочка причин          — вывод уже объявленного
    I2: P1, P2 => forall x (WageGrowth(x) -> Inflation(x))     — вывод нового суждения

Сегменты строки разделяет одиночная « | » (пробелы с обеих сторон).
Дизъюнкция внутри формул: «||», «∨» или «or» (одиночный «|» — разделитель).
Источники в суждении — через запятую: имена или идентификаторы; неизвестный
источник создаётся автоматически с нейтральными параметрами (0.75, none).
Домен для квантифицированных переменных без явного «Домен:» — [e1, e2].

Свободный текст без разметки (сообщение бота, абзац документа) проходит
слой нормализации _normalize_free_text: предложения делятся по границам,
«Следовательно/Значит/Поэтому» строят вывод из накопленных тезисов,
«B, потому что A» и «Поскольку A, B» дают посылку и вывод, «если A, то B»
и «A вызывает/снижает/приводит к B» формализуются импликацией (A) -> (B)
(одинаковые фразы — один атом), «Источник: …» внутри текста становится
источником DSL и привязывается к тезисам, первый «…?» — вопросом D1.
Благодаря этому Критик проверяет такие сообщения формально: корректная
транзитивная цепочка принимается, а логический скачок ловится как
non_sequitur с контрпримером.

Методологические ограничения (повторяют семантику движка):
  * посылки вывода — суждения текущего или предыдущих шагов ТЕКУЩЕЙ ветки
    (в новой ветке материал переобъявляется заново — это и есть ГУМ-цикл);
  * заключение-ссылка «=> P3» переиздаётся в текущий шаг автоматически;
    новое заключение можно задать формулой или текстом прямо после «=>»;
  * id суждения уникален внутри шага; повторное объявление в следующем
    шаге или в новой ветке — это паттерн «переиграть шаг» после критики
    (откат -> новая попытка), движок применяет его идемпотентно;
  * служебные строки начинаются с ключевого слова, всё прочее — суждение
    без формулы с авто-идентификатором, поэтому «сырое» сообщение тоже
    разбирается и реально запускает движок.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from .logic import parse as parse_formula, LogicError, Formula
from .logic.ast import _BinOp, _Quant, Not

__all__ = ["ParseError", "parse_text", "parse_file", "worth_running",
           "describe_scenario", "KNOWN_RULES"]

SEG_SPLIT = re.compile(r" \| ")

KNOWN_RULES = {"transitivity", "modus_ponens", "modus_tollens", "guess",
               "user", "syllogism", "conjunction", "disjunction_intro"}


class ParseError(ValueError):
    """Ошибка разбора пользовательского сценария (с указанием строки)."""


# --------------------------------------------------------------------------
# Служебные распознаватели
# --------------------------------------------------------------------------

# маркеры, по которым фрагмент похож на попытку записать формулу
_FORMULA_MARKERS = (
    "->", "<->", "∀", "∃", "¬", "&&", "||", "↔", "≡", "⊃", "∧", "∨", "⊕",
    " & ", " ^ ", " forall ", " exists ", " implies ", " iff ", " xor ",
)
_FORMULA_RE = re.compile(r"∀|∃|¬|↔|≡|⊃|∧|∨|⊕|&&|\|\||->|<->")
_ID_RE = re.compile(r"^[A-Za-zА-Яа-яЁё0-9_]+$")

_NO_COLON_KW = re.compile(r"^(ветка|branch|шаг|step|допущение|assumption)\s+(.+)$",
                          re.IGNORECASE)
_COLON_KW_RE = re.compile(r"^([A-Za-zА-Яа-яЁё]+)\s*[:：]\s*(.*)$", re.UNICODE)

_KEYWORDS = {
    "decision": ("вопрос", "decision", "d"),
    "answer": ("ответ", "итог", "answer"),
    "synthesis": ("синтез", "synthesis"),
    "name": ("название", "name", "title"),
    "domain": ("домен", "domain"),
    "source": ("источник", "source"),
    "assumption": ("допущение", "assumption"),
    "branch": ("ветка", "branch"),
    "step": ("шаг", "step"),
}

_BIAS_RU = {"высокая": "high", "высокий": "high", "средняя": "medium",
            "средний": "medium", "низкая": "low", "низкий": "low",
            "нет": "none", "отсутствует": "none"}


def _looks_like_formula(s: str) -> bool:
    low = f" {s.lower()} "
    if any(m.lower() in low for m in _FORMULA_MARKERS):
        return True
    return bool(_FORMULA_RE.search(s))


def _seg0_is_formula(s: str) -> bool:
    """Первый сегмент — формула? Кроме явных связок допускаем и одиночный
    атом без пробелов («ДолгДорожает»): bare-атомы свободного текста тоже
    формальны, и по ним работает проверка противоречий/повторов."""
    if _looks_like_formula(s):
        return True
    if " " not in s and _ID_RE.match(s):
        try:
            parse_formula(s)
            return True
        except LogicError:
            return False
    return False


def _split_segments(rest: str) -> List[str]:
    """Разделитель сегментов — одиночная « | » (пробелы с обеих сторон)."""
    return [p.strip() for p in SEG_SPLIT.split(rest.strip()) if p.strip()]


def _match_kw(line: str) -> Optional[Tuple[str, str]]:
    """Служебная строка -> (kind, остаток); иначе None."""
    if line.startswith("@"):
        return ("source", line[1:].strip())
    if line.startswith("?"):
        return ("decision", line[1:].strip())
    m = _NO_COLON_KW.match(line)
    if m:
        head = m.group(1).lower()
        kind = {"ветка": "branch", "branch": "branch", "шаг": "step",
                "step": "step", "допущение": "assumption",
                "assumption": "assumption"}[head]
        return (kind, m.group(2).strip())
    m = _COLON_KW_RE.match(line)
    if m:
        head = m.group(1).lower()
        rest = m.group(2).strip()
        for kind, words in _KEYWORDS.items():
            if head in words:
                return (kind, rest)
    return None


# --------------------------------------------------------------------------
# Источники и домены
# --------------------------------------------------------------------------

def _parse_source_def(text: str, state: "_ParseState", line_no: int) -> dict:
    """«ЦБ РФ, надёжность 0.45, предвзятость high» / «ЦБ РФ (0.45, high)»."""
    body = text.strip()
    if not body:
        raise ParseError(f"Строка {line_no}: у источника пустое имя")
    reliability, bias = 0.75, "none"
    paren = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", body)
    if paren and re.search(r"\d|[A-Za-zА-Яа-яЁё]", paren.group(2)) \
            and "," in paren.group(2):
        name_part, inner = paren.group(1), paren.group(2)
        # русская десятичная запятая: «@ЦБ (0,45, high)» -> 0.45 (как и в ветке
        # «надёжность 0,45» ниже — обе ветки понимают запятую одинаково)
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", inner)
        if nums:
            reliability = float(nums[0].replace(",", "."))
        for w in re.findall(r"[A-Za-zА-Яа-яЁё]+", inner):
            wl = w.lower()
            if wl in _BIAS_RU:
                bias = _BIAS_RU[wl]
            elif wl in ("high", "medium", "low", "none"):
                bias = wl
    else:
        parts = [p.strip() for p in re.split(r"[,;]", body) if p.strip()]
        name_part = parts[0] if parts else body
        for p in parts[1:]:
            kv = re.match(
                r"^(надёжность|надежность|reliability|предвзятость|bias)\s*[:=]?\s*(.+)$",
                p, re.IGNORECASE)
            if not kv:
                continue
            key, val = kv.group(1).lower(), kv.group(2).strip().lower()
            if key in ("надёжность", "надежность", "reliability"):
                try:
                    reliability = float(re.sub(",", ".", val.split()[0]))
                except ValueError:
                    raise ParseError(
                        f"Строка {line_no}: надёжность «{val}» не число")
            else:
                bias = _BIAS_RU.get(val, val if val in ("high", "medium", "low")
                                    else "none")
    name = name_part.strip().strip("@").strip()
    if not name:
        raise ParseError(f"Строка {line_no}: у источника пустое имя")
    return state.add_source(name=name, reliability=reliability, bias=bias)


def _parse_domain(text: str, line_no: int) -> Dict[str, List[str]]:
    """«x=[e1,e2], y=[a, b]» или «x=e1,e2» -> DomainMap."""
    domain: Dict[str, List[str]] = {}
    for part in re.split(r"[,;]?(?=\b[A-Za-zА-Яа-яЁё_]\s*[=:])", text):
        m = re.match(r"^([A-Za-zА-Яа-яЁё_]\w*)\s*[=:]\s*(.+)$", part.strip())
        if not m:
            if part.strip():
                raise ParseError(f"Строка {line_no}: не разобрал домен "
                                 f"«{part.strip()}» (формат: x=[e1,e2], y=[a,b])")
            continue
        var, vals = m.group(1), m.group(2)
        vals = vals.strip().strip("[](){},").strip()
        items = [v.strip().strip("[](){},").strip("'\"") for v in re.split(r"\+|[,;]", vals)
                 if v.strip("[](){}, ")]
        if not items:
            raise ParseError(f"Строка {line_no}: домен переменной «{var}» пуст")
        domain[var] = items
    return domain


def _quant_vars(f: Formula, acc: set) -> None:
    """Собрать имена связанных переменных (для автодоменов)."""
    if isinstance(f, _Quant):
        acc.add(f.var)
        _quant_vars(f.body, acc)
    elif isinstance(f, Not):
        _quant_vars(f.f, acc)
    elif isinstance(f, _BinOp):
        _quant_vars(f.l, acc)
        _quant_vars(f.r, acc)


# --------------------------------------------------------------------------
# Состояние разбора
# --------------------------------------------------------------------------

class _ParseState:
    def __init__(self, name: str):
        self.name = name
        self.decision: Optional[str] = None
        self.answer: Optional[str] = None
        self.synthesis: Optional[str] = None
        self.explicit_domain: Dict[str, List[str]] = {}
        self.sources: List[dict] = []
        self._source_by_id: Dict[str, dict] = {}
        self._source_by_name: Dict[str, dict] = {}
        self._source_n = 0
        self.proposals: List[dict] = []
        self.current: Optional[dict] = None
        self.current_branch = "B0"
        self.ids_by_branch: Dict[str, set] = {}
        self.step_claim_ids: Dict[int, set] = {}
        self.claims_by_branch: Dict[str, Dict[str, dict]] = {}
        self._auto_claim = 0
        self._auto_inf = 0
        self._auto_asm = 0
        self._auto_src = 0

    # -- источники ----------------------------------------------------------

    def add_source(self, name: str, reliability: float, bias: str) -> dict:
        key = name.strip().lower()
        found = self._source_by_name.get(key) or self._source_by_id.get(name.strip())
        if found is not None:
            found["reliability"] = max(0.0, min(1.0, reliability))
            found["bias"] = bias
            return found
        self._source_n += 1
        sid = self._source_slug(name)
        while sid in self._source_by_id:
            self._source_n += 1
            sid = f"S{self._source_n}"
        src = {"id": sid, "name": name.strip(),
               "reliability": max(0.0, min(1.0, reliability)), "bias": bias}
        self.sources.append(src)
        self._source_by_id[sid] = src
        self._source_by_name[key] = src
        return src

    def _source_slug(self, name: str) -> str:
        """«ЦБ РФ» -> «ЦБ_РФ»; прочее — авто-идентификатор S<n>."""
        raw = name.strip()
        if _ID_RE.match(raw):
            return raw
        if re.fullmatch(r"[\w\s]+", raw, re.UNICODE):
            return re.sub(r"\s+", "_", raw).strip("_")
        return f"S{self._source_n}"

    def resolve_source_token(self, token: str) -> dict:
        tok = token.strip().lstrip("@").strip()
        found = self._source_by_id.get(tok) or self._source_by_name.get(tok.lower())
        if found is not None:
            return found
        # неизвестный источник — нейтральный (непроверенный ≠ смещённый)
        return self.add_source(name=tok, reliability=0.75, bias="none")

    # -- шаги ---------------------------------------------------------------

    def ensure_step(self) -> dict:
        if self.current is None:
            self.current = self._make_step(self.current_branch, None, "")
            self.proposals.append(self.current)
        return self.current

    def new_step(self, branch: Optional[str], fork_at: Optional[str],
                 note: str) -> dict:
        if branch:
            self.current_branch = branch
        elif self.current is not None:
            self.current_branch = self.current["branch"]
        self.current = self._make_step(self.current_branch, fork_at, note)
        self.proposals.append(self.current)
        return self.current

    def _make_step(self, branch: str, fork_at: Optional[str], note: str) -> dict:
        step = {
            "step": len(self.proposals) + 1,
            "branch": branch,
            "note": note or f"шаг {len(self.proposals) + 1}",
            "claims": [], "inferences": [], "assumptions": [],
        }
        if fork_at:
            step["fork_at"] = fork_at
        return step

    # -- идентификаторы ------------------------------------------------------

    def branch_ids(self, branch: str) -> set:
        return self.ids_by_branch.setdefault(branch, set())

    def check_new_claim_id(self, cid: str, line_no: int) -> None:
        sid = self.current["step"] if self.current else 0
        if cid in self.step_claim_ids.get(sid, set()):
            raise ParseError(
                f"Строка {line_no}: идентификатор «{cid}» уже объявлен в шаге "
                f"{sid}. Объявить его заново можно в следующем шаге или новой "
                f"ветке (паттерн «переиграть шаг»)")

    def register_claim_id(self, cid: str, claim: Optional[dict] = None) -> None:
        self.branch_ids(self.current_branch).add(cid)
        sid = self.current["step"] if self.current else 0
        self.step_claim_ids.setdefault(sid, set()).add(cid)
        if claim is not None:
            self.claims_by_branch.setdefault(self.current_branch, {})[cid] = claim

    def next_auto(self, kind: str) -> str:
        if kind == "claim":
            while True:
                self._auto_claim += 1
                cid = f"C{self._auto_claim}"
                if cid not in self.branch_ids(self.current_branch):
                    return cid
        if kind == "inference":
            self._auto_inf += 1
            return f"I{self._auto_inf}"
        if kind == "assumption":
            self._auto_asm += 1
            return f"A{self._auto_asm}"
        self._auto_src += 1
        return f"S{self._auto_src}"


# --------------------------------------------------------------------------
# Суждения и выводы
# --------------------------------------------------------------------------

def _make_claim(cid: str, seg0: str, segments: List[str], state: _ParseState,
                line_no: int, declared: bool) -> dict:
    """Собрать dict суждения: сегменты = [формула/текст, текст, источники, уверенность]."""
    formula: Optional[Formula] = None
    if _seg0_is_formula(seg0):
        try:
            formula = parse_formula(seg0)
        except LogicError as e:
            raise ParseError(
                f"Строка {line_no}: не разобрал формулу «{seg0}»: {e}")

    if formula is not None:
        # сегменты: формула | текст | источники | уверенность
        text = segments[1] if len(segments) > 1 else seg0
        src_idx, conf_idx = 2, 3
    else:
        # сегменты: текст | источники | уверенность
        text = seg0
        src_idx, conf_idx = 1, 2
    sources: List[str] = []
    confidence: Optional[float] = None

    def _float01(seg: str) -> Optional[float]:
        """Число в [0, 1] (включая русскую запятую) или None."""
        t = seg.strip().replace(",", ".")
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", t):
            return None
        v = float(t)
        return v if 0.0 <= v <= 1.0 else None

    # компактная форма без источников: «P1: A -> B | 0.8» / «C1: текст | 0.9» —
    # сегмент на месте источников оказывается числом уверенности, а не
    # источником с именем «0.8» (такой «источник» ломал граф)
    src_seg = segments[src_idx].strip() if len(segments) > src_idx else ""
    conf = _float01(src_seg) if src_seg else None
    if conf is not None:
        confidence = conf
    else:
        if len(segments) > src_idx:
            for tok in re.split(r"[,;]", segments[src_idx]):
                tok = tok.strip()
                if tok:
                    sources.append(state.resolve_source_token(tok)["id"])
        if len(segments) > conf_idx:
            try:
                confidence = float(segments[conf_idx].replace(",", "."))
            except ValueError:
                raise ParseError(
                    f"Строка {line_no}: уверенность «{segments[conf_idx]}» не число")
            if not 0.0 <= confidence <= 1.0:
                raise ParseError(
                    f"Строка {line_no}: уверенность {confidence} вне [0, 1]")

    claim = {
        "id": cid,
        "text": (text or f"Суждение {cid}").strip(),
        "confidence": confidence if confidence is not None else 0.6,
    }
    if formula is not None:
        claim["formula"] = str(formula)
    if sources:
        claim["sources"] = sources
    if declared:
        state.check_new_claim_id(cid, line_no)
        state.register_claim_id(cid, claim)
    return claim


def _conclusion_from_token(tok: str, segments: List[str], state: _ParseState,
                           line_no: int) -> Tuple[str, Optional[dict]]:
    """Правая часть «=>»: ссылка на объявленное суждение либо новое суждение.

    Ссылка на суждение из предыдущего шага той же ветки переиздаёт его в
    текущий шаг (движок требует объявления в шаге вывода); ссылка на
    суждение текущего шага работает как есть.
    """
    tok = tok.strip()
    step_ids = {c["id"] for c in (state.current or {}).get("claims", [])}
    if _ID_RE.match(tok):
        if tok in step_ids:
            return tok, None
        branch_claims = state.claims_by_branch.get(state.current_branch, {})
        if tok in branch_claims:
            copy = dict(branch_claims[tok])
            state.current["claims"].append(copy)
            state.register_claim_id(tok, copy)
            return tok, copy
        all_ids: set = set().union(*state.ids_by_branch.values()) \
            if state.ids_by_branch else set()
        if tok in state.ids_by_branch.get(state.current_branch, set()):
            # объявлялся в ветке, но dict не сохранился — создаём заново
            pass
        elif tok in all_ids:
            raise ParseError(
                f"Строка {line_no}: заключение «{tok}» объявлено в другой ветке; "
                f"в текущей ветке переобъявите его или напишите формулу после =>")
    cid = state.next_auto("claim")
    claim = _make_claim(cid, tok, segments[1:] if len(segments) > 1 else [],
                        state, line_no, declared=True)
    state.current["claims"].append(claim)
    return cid, claim


def _parse_inference(head: str, segments: List[str], iid: str,
                     state: _ParseState, line_no: int) -> dict:
    head_seg = segments[0] if segments else head
    if "=>" not in head_seg:
        raise ParseError(f"Строка {line_no}: в выводе нужен разделитель «=>»")
    prem_str, concl_str = head_seg.split("=>", 1)
    premises = [p.strip() for p in prem_str.split(",") if p.strip()]
    if not premises:
        raise ParseError(f"Строка {line_no}: вывод без посылок")
    declared_ids = {c["id"] for c in (state.current or {}).get("claims", [])}
    branch_ids = state.ids_by_branch.get(state.current_branch, set())
    for p in premises:
        if p not in declared_ids and p not in branch_ids:
            raise ParseError(
                f"Строка {line_no}: посылка «{p}» не объявлена в текущей ветке "
                f"(объявите суждение строкой «{p}: ...» в этом или предыдущем шаге)")
    concl_id, new_claim = _conclusion_from_token(
        concl_str, segments, state, line_no)

    text = segments[1] if len(segments) > 1 else f"Вывод {iid}"
    rule = "user"
    if len(segments) > 2 and re.fullmatch(r"[A-Za-zА-Яа-яЁё_]+", segments[2]):
        w = segments[2].lower()
        if new_claim is None or w in KNOWN_RULES:
            rule = w
    return {
        "id": iid,
        "rule": rule,
        "text": text,
        "premises": premises,
        "conclusion": {"id": concl_id},
    }


# --------------------------------------------------------------------------
# Нормализация свободного текста (сообщения/документы без DSL-разметки)
# --------------------------------------------------------------------------
#
# Слой превращает «сырую» прозу в строки DSL ещё до основного разбора:
#   * предложения делятся по границам [.!?…] (сокращения т.к./т.д. защищены);
#   * «Следовательно / Значит / Поэтому …» -> вывод из накопленных тезисов;
#   * «B, потому что A» / «Поскольку A, B» -> посылка A, вывод B;
#   * «если A, то B» и «A вызывает/приводит к/снижает B» -> формальная
#     импликация (A) -> (B): фразы слагируются в атомы, одинаковые фразы
#     дают одинаковый атом, поэтому Критик реально проверяет следование
#     (резолюция/таблицы истинности) и ловит non sequitur с контрпримером;
#   * «Источник: …» внутри текста становится DSL-источником и привязывается
#     к последующим тезисам;
#   * первый вопрос «…?» становится главным вопросом D1.
# Явные DSL-строки (P1:, I1:, Источник:, Ветка:, Шаг:, @, ?, #, ```) не
# трогаются — смешанный документ (разметка + проза) разбирается целиком.

_STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "по", "для", "что", "это", "этот",
    "эта", "как", "при", "от", "до", "из", "за", "об", "о", "же", "ли",
    "бы", "ни", "а", "но", "или", "то", "есть", "был", "была", "было",
    "были", "будет", "будут", "его", "её", "их", "них", "тем", "более",
    "менее", "очень", "которые", "который", "которая", "весь", "всё",
    "всех", "если", "когда", "тогда", "также", "даже", "уже", "ещё",
}

_CONCL_MARKERS = (
    "таким образом", "следовательно", "стало быть", "соответственно",
    "значит", "поэтому", "отсюда", "итак", "выходит",
    "therefore", "consequently", "thus", "hence",
)
_PREM_MID_MARKERS = (
    "потому что", "так как", "ввиду того что", "поскольку", "ведь",
    "ибо", "because", "since",
)
_PREM_LEAD_MARKERS = (
    "ввиду того что", "потому что", "так как", "поскольку", "because",
    "since",
)
# «B, значит C» в середине предложения — само предложение утверждает
# условное суждение (B) -> (C), поэтому оформляется суждением, а не выводом
_CONCL_MID_MARKERS = (
    "значит", "следовательно", "поэтому", "отсюда", "выходит",
    "таким образом", "thus", "therefore", "hence",
)
_CAUSAL_RE = re.compile(
    r"^(?P<ant>.+?)\s+(?:приводит\s+к|приводят\s+к|влечёт\s+за\s+собой|"
    r"влечёт|влечет|вызывает|вызывают|порождает|порождают|обусловливает|"
    r"обуславливает|снижает|повышает|увеличивает|уменьшает|сокращает|"
    r"усиливает|ослабляет|стимулирует|тормозит|замедляет|ускоряет|"
    r"завышает|занижает|сдерживает|сдержат|препятствует|подавляет|"
    r"ограничивает|undermines|causes|leads\s+to)\s+(?P<cons>.+)$",
    re.IGNORECASE)
# «если A, B» / «если A, то B» — запятая обязательна, «то» опционально
_IF_COMMA_RE = re.compile(
    r"^(?:если|if)\s+(?P<ant>.+?)\s*[,,]\s*(?:то\s+|then\s+)?(?P<cons>.+)$",
    re.IGNORECASE)
# «если A то B» без запятой
_IF_TO_RE = re.compile(
    r"^(?:если|if)\s+(?P<ant>.+?)\s+то\s+(?P<cons>.+)$", re.IGNORECASE)
_INLINE_SRC_RE = re.compile(
    r"(?:Источник\s+данных|Источник|Source)\s*[:：]\s*"
    r"(?P<body>.+?)(?=\s*[.;;]\s|\s*$)", re.IGNORECASE)
_ABBREV_RE = re.compile(r"(т\.к\.|т\.д\.|т\.п\.|т\.е\.|т\.ч\.|и\s+др\.|и\s+пр\.|"
                        r"ул\.|стр\.|см\.|г\.)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

_ALL_KEYWORDS = {w for words in _KEYWORDS.values() for w in words}


def _split_sentences(prose: str) -> List[str]:
    """Разбить прозу на предложения, защищая сокращения от разрыва."""
    protected = _ABBREV_RE.sub(lambda m: m.group(1).replace(".", "\x00"), prose)
    parts = [p.replace("\x00", ".").strip() for p in _SENT_SPLIT_RE.split(protected)]
    return [p for p in parts if p]


def _strip_leading_marker(sentence: str,
                          markers: Tuple[str, ...]) -> Optional[Tuple[str, str]]:
    """«Следовательно, X» -> («X», «следовательно»); иначе None.

    Граница слова обязательна: «значимость» не начинается с «значит».
    """
    low = sentence.lower()
    for mk in markers:
        if not low.startswith(mk):
            continue
        nxt = low[len(mk):len(mk) + 1]
        if nxt and nxt.isalpha():
            continue
        rest = sentence[len(mk):].lstrip(" ,:;—–-")
        if rest:
            return rest, mk
    return None


def _find_mid_marker(sentence: str,
                     markers: Tuple[str, ...]) -> Optional[Tuple[str, str, str]]:
    """«B, потому что A» -> (B, A, «потому что»); иначе None."""
    low = sentence.lower()
    best: Optional[Tuple[int, str, int]] = None
    for mk in markers:
        start = 0
        while True:
            i = low.find(mk, start)
            if i < 0:
                break
            j = i + len(mk)
            before_ok = i == 0 or not low[i - 1].isalpha()
            after_ok = j >= len(low) or not low[j].isalpha()
            if before_ok and after_ok and i > 0:
                if best is None or i < best[0]:
                    best = (i, mk, j)
            start = j
    if best is None:
        return None
    i, mk, j = best
    concl = sentence[:i].strip(" ,;—–-")
    prem = sentence[j:].strip(" ,;.:—–-")
    if not concl or not prem:
        return None
    return concl, prem, mk


_ADJ_ENDINGS = (
    "ому", "ему", "ыми", "ими", "ого", "его",
    "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю",
    "ой", "ый", "ий", "ом", "ем", "ых", "их", "ым", "им",
)


def _stem_word(w: str) -> str:
    """Лёгкая нормализация окончаний: «инфляция»/«инфляцию» -> «инфляци».

    Нужна, чтобы одна сущность в разных падежах («рост издержек вызывает
    инфляцию» и «если инфляция ускоряется») получила ОДИН атом — иначе
    формальная проверка цепочек ложилась бы на морфологию. Срезаем один
    финальный гласный/й (для слов от 5 букв) и «ов/ев», а также падежные
    окончания прилагательных («ключевая/ключевую/ключевой» -> «ключев») —
    без них самая частая модель «прилагательное + существительное» не
    объединяется в один атом и сшивка цепочек теряется. Слову короче 5
    букв окончания не трогаем. Ключ согласования — стемы, читаемый атом —
    исходные слова первой встретившейся формы.
    """
    if len(w) >= 5 and w.endswith(("ов", "ев")):
        w = w[:-2]
    if len(w) >= 6:
        for suf in _ADJ_ENDINGS:
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[:-len(suf)]
                break
    if len(w) >= 5 and w[-1] in "аяоеёуыиюэй":
        w = w[:-1]
    return w


def _phrase_atom(phrase: str, registry: Dict[str, str]) -> Optional[str]:
    """Фраза -> атом формулы («рост зарплат» -> РостЗарплат).

    Одинаковые фразы (после нормализации и стемминга) дают один атом —
    это и делает формальную проверку следования осмысленной. «Не X»
    (в начале или внутри фразы) даёт ¬X того же атома. Если атом не
    строится — None (суждение останется текстовым).
    """
    p = phrase.strip().strip("«»\"'“”").strip(" ,.;:!?—–-").strip()
    neg = False
    m = re.match(r"^(?:неверно\s*,?\s*что|не\s+)(?P<body>.+)$", p, re.IGNORECASE)
    if m:
        neg, p = True, m.group("body").strip()
    raw = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", p.lower())
    if "не" in raw:
        neg = True
    words = [w for w in raw
             if len(w) >= 3 and w not in _STOPWORDS and w != "не"][:3]
    if not words:
        return None
    key = " ".join(_stem_word(w) for w in words)
    atom = registry.get(key)
    if atom is None:
        atom = "".join(w.capitalize() for w in words)
        registry[key] = atom
    try:
        parse_formula(("¬" if neg else "") + atom)
    except LogicError:
        return None
    return ("¬" + atom) if neg else atom


def _causal_side(txt: str, registry: Dict[str, str]) -> Optional[str]:
    """Под-фраза с причинным глаголом -> строка импликации «(X) -> (Y)».

    Используется для частей «если»: «если A, то B повышает C» даёт
    (A) -> ((B) -> (C)) — тогда цепочки «A => B повышает C» и
    «B повышает C, значит C» проверяются формально и стыкуются по атомам.
    """
    m = _CAUSAL_RE.match(txt.strip())
    if not m:
        return None
    x = _phrase_atom(m.group("ant"), registry)
    y = _phrase_atom(m.group("cons"), registry)
    if not x or not y or x == y:
        return None
    try:
        return str(parse_formula(f"({x}) -> ({y})")).replace("→", "->")
    except LogicError:
        return None


def _formalize_sentence(sentence: str,
                        registry: Dict[str, str]) -> Optional[str]:
    """«если A, то B» / «A вызывает B» -> строка формулы «(A) -> (B)».

    Стрелку возвращаем в ASCII-виде «->»: str(формулы) даёт «→», которую
    _looks_like_formula не считает признаком формулы при повторном разборе.
    """
    s = sentence.strip().strip("«»\"'“”").rstrip(" ,.").strip()
    for rex in (_IF_COMMA_RE, _IF_TO_RE, _CAUSAL_RE):
        m = rex.match(s)
        if not m:
            continue
        if rex is _CAUSAL_RE:
            a = _phrase_atom(m.group("ant"), registry)
            c = _phrase_atom(m.group("cons"), registry)
        else:
            a = (_causal_side(m.group("ant"), registry)
                 or _phrase_atom(m.group("ant"), registry))
            c = (_causal_side(m.group("cons"), registry)
                 or _phrase_atom(m.group("cons"), registry))
        if a and c and a != c:
            try:
                return str(parse_formula(f"({a}) -> ({c})")).replace("→", "->")
            except LogicError:
                return None
        return None
    return None


def _is_dsl_line(line: str) -> bool:
    """Строка уже в DSL (служебная/с идентификатором) — не трогать."""
    if line.startswith(("#", "@", "?", "```")):
        return True
    if _NO_COLON_KW.match(line):
        return True
    m = _COLON_KW_RE.match(line)
    if m and m.group(1).lower() in _ALL_KEYWORDS:
        return True
    if re.match(r"^[A-Za-zА-Яа-яЁё0-9_]+\s*[:：]", line):
        return True
    return False


def _normalize_free_text(text: str) -> str:
    """Предобработка: проза -> DSL. Возвращает текст для parse_text.

    Каждый абзац прозы (после пустой строки) становится отдельным шагом
    («Шаг: абзац N»): у абзаца — свой ΔG и чекпоинт, поэтому корректные
    цепочки принимаются движком, а ошибочные откатываются точечно, без
    потери остального материала сообщения.
    """
    lines_out: List[str] = []
    pending: List[str] = []           # тезисы, готовые стать посылками вывода
    para_pending: List[str] = []      # тезисы текущего абзаца (скоп для
                                      # «Следовательно» в СЛЕДУЮЩЕМ абзаце)
    registry: Dict[str, str] = {}     # нормализованная фраза -> атом
    counters = {"t": 0, "r": 0, "s": 0}
    current_source: Optional[str] = None
    question_done = False
    need_step = False                 # абзац с материалом -> новый шаг

    def push_claim(cid: str, formula: Optional[str], body: str) -> None:
        """Добавить строку суждения (с маркером шага и источником).

        В начале нового абзаца: маркер шага + смена скопа посылок —
        «Следовательно» в новом абзаце опирается только на тезисы
        предыдущего абзаца, без вводных абзацев до него.
        """
        nonlocal need_step, pending, para_pending
        if need_step:
            counters["s"] += 1
            lines_out.append(f"Шаг: абзац {counters['s'] + 1}")
            need_step = False
            pending = list(para_pending)
            para_pending = []
        body = body.replace("|", "/")
        seg = f"{cid}: {formula} | {body}" if formula else f"{cid}: {body}"
        if current_source:
            seg += f" | {current_source}"
        lines_out.append(seg)

    def claim_line(body: str) -> Optional[str]:
        """Тезис: формула если структурируется, иначе bare-атом фразы."""
        nonlocal counters
        body = body.strip().strip("«»\"'“”").strip()
        if not body:
            return None
        counters["t"] += 1
        cid = f"T{counters['t']}"
        formula = (_formalize_sentence(body, registry)
                   or _phrase_atom(body, registry))
        push_claim(cid, formula, body)
        pending.append(cid)
        para_pending.append(cid)
        return cid

    def infer(premises: List[str], cid: str, marker: str) -> None:
        counters["r"] += 1
        lines_out.append(
            f"R{counters['r']}: {', '.join(premises)} => {cid} | "
            f"из текста: «{marker}»")

    def prose_chunk(chunk: str) -> None:
        """Разобрать прозаический фрагмент строки на предложения."""
        nonlocal question_done, pending, para_pending
        for sentence in _split_sentences(chunk):
            sentence = sentence.strip().lstrip(" .…,;—–-").strip()
            if not sentence:
                continue
            if sentence.endswith("?") and not question_done:
                lines_out.append(f"Вопрос: {sentence.replace('|', '/')}")
                question_done = True
                continue
            # 1) маркер вывода: «Следовательно, X» — если абзац уже имел
            #    тезисы, посылки — только они; иначе тезисы предыдущего абзаца
            stripped = _strip_leading_marker(sentence, _CONCL_MARKERS)
            if stripped:
                rest, marker = stripped
                prems = list(para_pending) if para_pending else list(pending)
                cid = claim_line(rest)
                if cid:
                    if prems:
                        infer(prems, cid, marker)
                    pending = [cid]
                    para_pending = [cid]
                continue
            # 2) посылка в начале: «Поскольку A, B»
            lead = _strip_leading_marker(sentence, _PREM_LEAD_MARKERS)
            if lead:
                rest, marker = lead
                parts = re.split(r"[,,]\s*", rest, maxsplit=1)
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    pid = claim_line(parts[0].strip())
                    cid = claim_line(parts[1].strip())
                    if pid and cid:
                        infer([pid], cid, marker)
                        pending = [cid]
                        para_pending = [cid]
                    continue
            # 3) посылка в середине: «B, потому что A»
            mid = _find_mid_marker(sentence, _PREM_MID_MARKERS)
            if mid:
                concl_txt, prem_txt, marker = mid
                pid = claim_line(prem_txt)
                cid = claim_line(concl_txt)
                if pid and cid:
                    infer([pid], cid, marker)
                    pending = [cid]
                    para_pending = [cid]
                continue
            # 4) «B, значит C» — само предложение утверждает условие
            mid_c = _find_mid_marker(sentence, _CONCL_MID_MARKERS)
            if mid_c:
                before_txt, after_txt, marker = mid_c
                b = (_causal_side(before_txt, registry)
                     or _phrase_atom(before_txt, registry))
                c = (_causal_side(after_txt, registry)
                     or _phrase_atom(after_txt, registry))
                if b and c and b != c:
                    counters["t"] += 1
                    cid = f"T{counters['t']}"
                    try:
                        formula = str(parse_formula(
                            f"({b}) -> ({c})")).replace("→", "->")
                    except LogicError:
                        formula = None
                    push_claim(cid, formula, sentence)
                    pending.append(cid)
                    para_pending.append(cid)
                    continue
            # 5) обычный тезис (claim_line сам добавляет в pending)
            claim_line(sentence)

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            # пустая строка — граница абзаца: следующий материал пойдёт
            # в отдельный шаг; «Следовательно» в новом абзаце ссылается
            # только на тезисы предыдущего (без вводных абзацев)
            if para_pending:
                pending = list(para_pending)
                para_pending = []
            need_step = counters["t"] > 0
            continue
        if _is_dsl_line(line):
            # граница шага/ветки сбрасывает цепочку посылок; остальные
            # DSL-строки (Источник, Вопрос...) её не рвут
            m_kw = _COLON_KW_RE.match(line)
            head_kw = m_kw.group(1).lower() if m_kw else ""
            if _NO_COLON_KW.match(line) or head_kw in (
                    "ветка", "шаг", "branch", "step"):
                pending = []
                para_pending = []
                need_step = False
            lines_out.append(line)
            continue

        # встроенные «Источник: …» — позиционно: проза до источника,
        # затем DSL-источник (он привязывается к последующим тезисам)
        while True:
            m = _INLINE_SRC_RE.search(line)
            if not m:
                break
            before = line[:m.start()].strip(" .,;;")
            if before:
                prose_chunk(before)
            body = m.group("body").strip().rstrip(".;;, ")
            if body:
                lines_out.append(f"Источник: {body.replace('|', '/')}")
                current_source = body.split(",")[0].strip()
            line = line[m.end():].strip(" .,;;")

        if line:
            prose_chunk(line)

    return "\n".join(lines_out) + "\n"


# --------------------------------------------------------------------------
# Основной разбор текста
# --------------------------------------------------------------------------

def parse_text(text: str, name: str = "") -> dict:
    """Разобрать сообщение/документ в сценарий. ParseError — с номером строки."""
    if not text or not text.strip():
        raise ParseError("Пустой текст")

    text = _normalize_free_text(text)
    state = _ParseState(name or "Сценарий из сообщения")

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue

        kw = _match_kw(line)
        if kw is not None:
            kind, rest = kw
            if kind == "decision":
                if rest.strip():
                    state.decision = rest.strip()
            elif kind == "answer":
                state.answer = rest.strip() or state.answer
            elif kind == "synthesis":
                state.synthesis = rest.strip() or state.synthesis
            elif kind == "name":
                state.name = rest.strip() or state.name
            elif kind == "domain":
                state.explicit_domain.update(_parse_domain(rest, line_no))
            elif kind == "source":
                _parse_source_def(rest, state, line_no)
            elif kind == "assumption":
                _parse_assumption(rest, state, line_no)
            elif kind == "branch":
                m = re.match(
                    r"^([A-Za-zА-Яа-яЁё0-9_]+)"
                    r"(?:\s+(?:из|from)\s+([A-Za-zА-Яа-яЁё0-9_]+))?"
                    r"\s*[:：]?\s*(.*)$", rest, re.IGNORECASE)
                if not m:
                    raise ParseError(
                        f"Строка {line_no}: формат «Ветка B1 из CP0: комментарий»")
                state.new_step(m.group(1), m.group(2), m.group(3).strip())
            elif kind == "step":
                m = re.match(r"^(\d+)?\s*[:：]?\s*(.*)$", rest)
                num = m.group(1) if m else None
                note = (m.group(2).strip() if m else "") or f"шаг {num}"
                state.new_step(None, None, note)
            continue

        # --- явный идентификатор: суждение или вывод -----------------------
        m_id = re.match(r"^([A-Za-zА-Яа-яЁё0-9_]+)\s*[:：]\s*(.*)$", line,
                        re.UNICODE)
        if m_id:
            cid, rest = m_id.group(1), m_id.group(2)
            if "=>" in rest:
                state.ensure_step()
                if any(i["id"] == cid for i in state.current["inferences"]):
                    raise ParseError(
                        f"Строка {line_no}: вывод «{cid}» уже объявлен")
                state.current["inferences"].append(_parse_inference(
                    rest, _split_segments(rest), cid, state, line_no))
            else:
                segments = _split_segments(rest)
                seg0 = segments[0] if segments else ""
                if not seg0:
                    raise ParseError(
                        f"Строка {line_no}: у суждения «{cid}» нет содержания")
                state.ensure_step()
                state.current["claims"].append(_make_claim(
                    cid, seg0, segments, state, line_no, declared=True))
            continue

        # --- свободная строка — суждение без явного id ---------------------
        segments = _split_segments(line)
        seg0 = segments[0] if segments else line
        auto_id = state.next_auto("claim")
        state.ensure_step()
        state.current["claims"].append(_make_claim(
            auto_id, seg0, segments, state, line_no, declared=False))

    if not state.proposals or all(
            not p["claims"] and not p["inferences"] and not p["assumptions"]
            for p in state.proposals):
        raise ParseError(
            "Не нашёл ни одного суждения или вывода. Формат: "
            "«P1: формула | текст | источник» или просто строка текста.")

    # -- автодомены для квантифицированных переменных ------------------------
    domain = dict(state.explicit_domain)
    qvars: set = set()
    for p in state.proposals:
        for c in p["claims"]:
            if c.get("formula"):
                try:
                    _quant_vars(parse_formula(c["formula"]), qvars)
                except LogicError:
                    pass
    for v in sorted(qvars):
        domain.setdefault(v, ["e1", "e2"])

    scenario = {
        "name": state.name,
        "decision": {
            "text": state.decision or "Главный вопрос не задан",
            "status": "U",
        },
        "domain": domain,
        "sources": state.sources,
        "proposals": state.proposals,
    }
    hint: dict = {}
    if state.synthesis:
        hint["synthesis_text"] = state.synthesis
    if state.answer:
        hint["decision_text"] = state.answer
    if hint:
        scenario["arbiter_hint"] = hint
    return scenario


def _parse_assumption(rest: str, state: _ParseState, line_no: int) -> None:
    m = re.match(r"^(?:([A-Za-zА-Яа-яЁё0-9_]+)\s*[:：])?\s*(.*)$", rest)
    aid = m.group(1) if (m and m.group(1)) else state.next_auto("assumption")
    body = (m.group(2) if m else rest).strip()
    if aid in {a["id"] for a in state.ensure_step()["assumptions"]}:
        raise ParseError(f"Строка {line_no}: допущение «{aid}» уже объявлено")
    asm: dict = {"id": aid, "text": body or f"Допущение {aid}"}
    if _seg0_is_formula(body):
        try:
            asm["formula"] = str(parse_formula(body))
        except LogicError as e:
            raise ParseError(
                f"Строка {line_no}: не разобрал формулу допущения «{body}»: {e}")
    state.current["assumptions"].append(asm)


# --------------------------------------------------------------------------
# Файлы
# --------------------------------------------------------------------------

def _docx_text(path: str) -> str:
    try:
        import docx  # python-docx
    except ImportError:
        raise ParseError(
            "Для файлов .docx нужен пакет python-docx (pip install python-docx) "
            "— или пришлите .txt/.md")
    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def parse_file(path: str, name: str = "") -> dict:
    """Разобрать файл (.json/.txt/.md/.docx) в сценарий."""
    if not os.path.isfile(path):
        raise ParseError(f"Файл не найден: {path}")
    base = name or os.path.splitext(os.path.basename(path))[0]
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        from .scenarios import validate_scenario
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "proposals" not in data and "claims" in data:
            data = {"name": base, "decision": {"text": base, "status": "U"},
                    "proposals": [data]}
        validate_scenario(data, path)
        return data
    if ext == ".docx":
        text = _docx_text(path)
    else:  # .txt, .md, .markdown и всё прочее — как текст
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    return parse_text(text, name=base)


# --------------------------------------------------------------------------
# Вспомогательное для бота/CLI
# --------------------------------------------------------------------------

def worth_running(scenario: dict) -> bool:
    """Достаточно ли материала для реального прогона движка."""
    inf = sum(len(p.get("inferences", [])) for p in scenario.get("proposals", []))
    claims = sum(len(p.get("claims", [])) for p in scenario.get("proposals", []))
    has_decision = scenario.get("decision", {}).get("text") not in (
        None, "", "Главный вопрос не задан")
    return inf >= 1 or claims >= 2 or (claims >= 1 and has_decision)


def describe_scenario(scenario: dict) -> str:
    """Человекочитаемое описание того, что распознал парсер."""
    lines = [f"Сценарий: {scenario.get('name', '?')}"]
    d = scenario.get("decision", {})
    if d.get("text"):
        lines.append(f"Вопрос: {d['text']}")
    if scenario.get("domain"):
        lines.append("Домены: " + ", ".join(
            f"{k}=[{', '.join(v)}]" for k, v in scenario["domain"].items()))
    for s in scenario.get("sources", []):
        lines.append(f"Источник {s['id']}: {s.get('name', s['id'])} "
                     f"(надёжность {s.get('reliability')}, "
                     f"предвзятость {s.get('bias')})")
    for p in scenario.get("proposals", []):
        head = f"Шаг {p.get('step')} (ветка {p.get('branch')}"
        if p.get("fork_at"):
            head += f", форк из {p['fork_at']}"
        head += ")"
        if p.get("note"):
            head += f": {p['note']}"
        lines.append(head)
        for a in p.get("assumptions", []):
            lines.append(f"  Допущение {a['id']}: {a.get('formula') or a.get('text')}")
        for c in p.get("claims", []):
            src = f" [{', '.join(c['sources'])}]" if c.get("sources") else ""
            f = f" {{{c['formula']}}}" if c.get("formula") else ""
            lines.append(f"  {c['id']}{f}{src}: {c.get('text', '')}".rstrip())
        for i in p.get("inferences", []):
            lines.append(f"  {i['id']}: {', '.join(i['premises'])} => "
                         f"{i['conclusion'].get('id')} ({i.get('rule')})")
    return "\n".join(lines)
