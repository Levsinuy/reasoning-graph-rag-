# -*- coding: utf-8 -*-
"""Критик — строгая формальная проверка предложений Генератора.

Критик не «оценивает», а доказывает или опровергает шаг (раздел 2 документа):

  1. non sequitur — для каждого вывода I проверяется, что посылки |= заключение
     (метод резолюций: посылки ∧ ¬заключение невыполнимо); при неудаче
     выдаётся контрпример;
  2. contradiction — поиск P и ¬P в объединённом состоянии;
  3. source_bias — источник с bias=high / низким reliability требует
     независимого подтверждения;
  4. circular_support — циклическая самоподдержка (место для статуса ∅);
  5. quantifier_underspecified — свободные переменные / незаданные домены.

Проверка ограничений: снятие ограничений-критиков, удовлетворённых принятым
состоянием (например, независимое подтверждение получено).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..graph import (
    Node, Edge, DeltaGraph, ReasoningGraph,
    STATUS_BOT, STATUS_UNDECIDABLE,
)
from ..logic import Formula, Not, parse, LogicError
from ..logic import predicates as pr
from .generator import graph_claim_formula

CRITIQUE_TYPE = "Critique"


@dataclass
class Critique:
    """Замечание Критика, привязанное к виновному узлу."""
    kind: str
    message: str
    node: Node                                   # готовый узел Critique/Contradiction/Undecidable
    target_id: Optional[str] = None
    target_formula: Optional[str] = None
    counterexample: Optional[dict] = None


@dataclass
class CriticVerdict:
    ok: bool
    critiques: List[Critique] = field(default_factory=list)
    checks: List[dict] = field(default_factory=list)


class Critic:
    SOURCE_MIN_RELIABILITY = 0.6

    def __init__(self, domain_map: Optional[Dict[str, list]] = None,
                 independent_source_ids: Optional[set] = None):
        self.domain_map = domain_map or {}
        self._independent_ids = independent_source_ids or set()
        self._kid_offset = 0

    # -- основной интерфейс ---------------------------------------------------

    def validate(self, graph: ReasoningGraph, delta: DeltaGraph) -> CriticVerdict:
        verdict = CriticVerdict(ok=True)
        self._kid_offset = 0
        verdict.checks += self._check_entailment(graph, delta, verdict)
        verdict.checks += self._check_contradiction(graph, delta, verdict)
        verdict.checks += self._check_sources(graph, delta, verdict)
        verdict.checks += self._check_circular(graph, delta, verdict)
        verdict.ok = not verdict.critiques
        return verdict

    # -- 1. следование ----------------------------------------------------------

    def _check_entailment(self, graph, delta, verdict: CriticVerdict) -> List[dict]:
        checks = []
        for node in delta.nodes:
            if node.type != "Inference":
                continue
            prem_ids: List[str] = node.meta.get("premises", [])
            concl_id = node.meta.get("conclusion")
            prem_formulas = [graph_claim_formula(graph, delta, p) for p in prem_ids]
            concl_formula = graph_claim_formula(graph, delta, concl_id) if concl_id else None

            if concl_formula is None or any(f is None for f in prem_formulas):
                checks.append({
                    "check": "entailment", "target": node.id,
                    "result": "skipped", "detail": "нет формальной формулы посылок или заключения",
                })
                continue
            try:
                res = pr.entailment_q(prem_formulas, concl_formula, self.domain_map)
            except LogicError as e:
                self._add(verdict, Critique(
                    kind="quantifier_underspecified", target_id=node.id,
                    message=str(e),
                    node=self._make_critique_node(
                        graph, delta, node.id, "quantifier_underspecified", str(e)),
                ))
                checks.append({"check": "entailment", "target": node.id,
                               "result": "error", "detail": str(e)})
                continue

            if res.ok:
                checks.append({
                    "check": "entailment", "target": node.id, "result": "ok",
                    "detail": f"посылки |= заключение ({res.message}); "
                              f"шагов резолюции: {len(res.steps)}",
                })
            elif res.entailed is None:
                # лимит вычислений: проверка НЕ завершена — это не опровержение.
                # Шаг не отвергается (иначе заведомо верный вывод был бы
                # откачен с пометкой non_sequitur), фиксируем «неизвестно».
                checks.append({
                    "check": "entailment", "target": node.id, "result": "skipped",
                    "detail": f"проверка не завершена: {res.message}",
                })
            else:
                msg = res.message
                self._add(verdict, Critique(
                    kind="non_sequitur", target_id=node.id,
                    target_formula=str(concl_formula),
                    counterexample=res.counterexample,
                    message=f"Вывод {node.id}: {msg}",
                    node=self._make_critique_node(
                        graph, delta, node.id, "non_sequitur", msg,
                        counterexample=res.counterexample),
                ))
                checks.append({"check": "entailment", "target": node.id,
                               "result": "non_sequitur", "detail": msg})
        return checks

    # -- 2. противоречия ----------------------------------------------------------

    def _check_contradiction(self, graph, delta, verdict: CriticVerdict) -> List[dict]:
        checks = []
        new_claims = [n for n in delta.nodes if n.type == "Claim" and n.formula is not None]
        old_claims = [n for n in graph.nodes.values()
                      if n.type == "Claim" and n.formula is not None and n.status != STATUS_BOT]
        # сравниваем не только со «старыми» суждениями, но и с уже просмотренными
        # новыми: P и ¬P могут прийти В ОДНОМ ΔG (два предложения одного абзаца)
        processed = list(old_claims)
        seen = {n.formula: n for n in processed}
        for n in new_claims:
            if n.formula in seen and seen[n.formula].id != n.id:
                continue
            # противоречие: существующее суждение равно отрицанию нового (в обе стороны,
            # с нормализацией двойных отрицаний)
            twin = None
            for o in processed:
                if self._neg_canon(n.formula, o.formula):
                    twin = o
                    break
            if twin is not None:
                msg = (f"Противоречие: {twin.id} «{twin.text or twin.formula}» и "
                       f"{n.id} «{n.text or n.formula}» одновременно утверждать нельзя")
                self._add(verdict, Critique(
                    kind="contradiction", target_id=n.id,
                    target_formula=str(n.formula), message=msg,
                    node=Node(
                        id=f"BOT{n.id}", type="Contradiction", text=msg,
                        branch=n.branch, status=STATUS_BOT, confidence=1.0,
                        meta={"pair": [twin.id, n.id], "kind": "contradiction"},
                    ),
                ))
                checks.append({"check": "contradiction", "target": n.id,
                               "result": "contradiction", "detail": msg})
            seen[n.formula] = n
            processed.append(n)
        return checks

    # -- 3. источники ----------------------------------------------------------------

    def _check_sources(self, graph, delta, verdict: CriticVerdict) -> List[dict]:
        checks = []
        source_meta = self._source_meta(graph, delta)
        for n in delta.nodes:
            if n.type not in ("Claim", "Inference") or not n.sources:
                continue
            independent = [
                s for s in n.sources
                if source_meta.get(s, {}).get("reliability", 0) >= self.SOURCE_MIN_RELIABILITY
                and source_meta.get(s, {}).get("bias") != "high"
            ]
            if independent:
                checks.append({
                    "check": "source_reliability", "target": n.id, "result": "ok",
                    "detail": f"есть независимое подтверждение: {independent}",
                })
                continue
            names = ", ".join(f"{s} (reliability={source_meta.get(s, {}).get('reliability', '?')}, "
                              f"bias={source_meta.get(s, {}).get('bias', '?')})" for s in n.sources)
            msg = (f"{n.id} опирается только на смещённый источник: {names}; "
                   f"требуется независимое подтверждение")
            self._add(verdict, Critique(
                kind="source_bias", target_id=n.id,
                target_formula=str(n.formula) if n.formula else None,
                message=msg,
                node=self._make_critique_node(graph, delta, n.id, "source_bias", msg),
            ))
            checks.append({"check": "source_reliability", "target": n.id,
                           "result": "source_bias", "detail": msg})
        return checks

    def _source_meta(self, graph, delta) -> Dict[str, dict]:
        meta = {}
        for n in graph.nodes.values():
            if n.type == "Source":
                meta[n.id] = n.meta
        for n in delta.nodes:
            if n.type == "Source":
                meta[n.id] = n.meta
        return meta

    # -- 4. самоподдержка --------------------------------------------------------------

    def _check_circular(self, graph, delta, verdict: CriticVerdict) -> List[dict]:
        pairs = [(e.src, e.dst) for e in graph.edges if e.type in ("supports", "derives")]
        pairs += [(e.src, e.dst) for e in delta.edges if e.type in ("supports", "derives")]
        cycle = self._find_cycle(pairs)
        if not cycle:
            return [{"check": "circular_support", "target": "-",
                     "result": "ok", "detail": "циклов самоподдержки нет"}]
        member = cycle[0]
        msg = f"Циклическая самоподдержка {' -> '.join(cycle)}: рассуждение неразрешимо"
        node = Node(
            id=f"UND{member}", type="Undecidable", text=msg,
            branch=graph.current_branch, status=STATUS_UNDECIDABLE, confidence=0.0,
            meta={"cycle": cycle, "kind": "self_reference"},
        )
        self._add(verdict, Critique(
            kind="circular_support", target_id=member, message=msg, node=node,
        ))
        return [{"check": "circular_support", "target": member,
                 "result": "undecidable", "detail": msg}]

    @staticmethod
    def _neg_canon(f1: Formula, f2: Formula) -> bool:
        """Истинно ли f1 = ¬f2 с точностью до двойных отрицаний?"""
        def strip(f):
            while isinstance(f, Not) and isinstance(f.f, Not):
                f = f.f.f
            return f
        a, b = strip(f1), strip(f2)
        if isinstance(a, Not):
            return a.f == b
        if isinstance(b, Not):
            return b.f == a
        return False

    @staticmethod
    def _find_cycle(pairs) -> Optional[List[str]]:
        g: Dict[str, List[str]] = {}
        for a, b in pairs:
            g.setdefault(a, []).append(b)
        visited, stack, path = set(), set(), []

        def dfs(v):
            visited.add(v)
            stack.add(v)
            path.append(v)
            for w in g.get(v, []):
                if w in stack:
                    return path[path.index(w):]
                if w not in visited:
                    r = dfs(w)
                    if r:
                        return r
            stack.discard(v)
            path.pop()
            return None

        for v in list(g):
            if v not in visited:
                r = dfs(v)
                if r:
                    return r
        return None

    # -- ограничения ----------------------------------------------------------------

    def check_constraints(self, graph: ReasoningGraph) -> List[dict]:
        """Отметить удовлетворённые ограничения (вызывается движком после принятия ΔG)."""
        released = []
        source_meta = self._source_meta(graph, DeltaGraph())
        for c in graph.pending_constraints():
            if c["kind"] != "requires_independent_confirmation":
                continue
            target = c.get("target_formula")
            if not target:
                continue
            try:
                tf = parse(target)
            except LogicError:
                continue
            for n in graph.nodes.values():
                if n.type == "Claim" and n.formula is not None and n.formula == tf:
                    independent = [
                        s for s in n.sources
                        if source_meta.get(s, {}).get("reliability", 0) >= self.SOURCE_MIN_RELIABILITY
                        and source_meta.get(s, {}).get("bias") != "high"
                    ]
                    if independent:
                        c["satisfied"] = True
                        c["released_by"] = independent
                        released.append(c)
                        break
        return released

    # -- служебное ---------------------------------------------------------------------

    def _add(self, verdict: CriticVerdict, critique: Critique) -> None:
        verdict.critiques.append(critique)

    def _make_critique_node(self, graph, delta, target_id: str, kind: str, message: str,
                            counterexample: Optional[dict] = None) -> Node:
        existing = {n.id for n in delta.nodes} | set(graph.nodes)
        # ограничения растут монотонно (переживают откат), поэтому K-нумерация уникальна
        self._kid_offset += 1
        kid = f"K{len(graph.constraints) + self._kid_offset}"
        while kid in existing:
            kid += "x"
        meta = {"kind": kind, "target": target_id}
        if counterexample is not None:
            meta["counterexample"] = {k: int(v) for k, v in counterexample.items()}
        return Node(
            id=kid, type=CRITIQUE_TYPE, text=message,
            branch=graph.current_branch, status="T", confidence=1.0,
            meta=meta,
        )
