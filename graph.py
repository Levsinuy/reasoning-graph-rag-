# -*- coding: utf-8 -*-
"""Ядро: версионируемый граф рассуждений (persistent versioned graph).

Узлы и рёбра — ровно по спецификации документа; поверх добавлены:
  - ветки (branching) и чекпоинты (снапшоты состояния ветки);
  - откат к чекпоинту с сохранением узлов Critique как ограничений
    («критика переживает откат» — ключевая идея архитектуры);
  - реестр валидаций Критика и реестр ограничений;
  - сериализация в JSON.

Отличие от «честного» persistent-графа со структурным разделением:
используются полные снимки состояния (deep copy) — при малых размерах
графа это проще, надёжнее и достаточно быстро.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .logic import Formula, parse, LogicError

__all__ = [
    "NODE_TYPES", "EDGE_TYPES", "STATUS_T", "STATUS_F", "STATUS_U", "STATUS_BOT",
    "STATUS_UNDECIDABLE", "STATUSES",
    "Node", "Edge", "BranchInfo", "DeltaGraph", "ReasoningGraph",
]

# --------------------------------------------------------------------------
# Спецификация типов (раздел 1 документа)
# --------------------------------------------------------------------------

NODE_TYPES: Dict[str, str] = {
    "Concept": "C",          # понятие, термин, теория
    "Claim": "P",            # суждение, утверждение
    "Source": "S",           # автор, организация, документ
    "Decision": "D",         # главный вопрос / кандидат-решение
    "Assumption": "U",       # допущение, гипотеза
    "Inference": "I",        # правило вывода, применённое к посылкам
    "Checkpoint": "CP",      # снимок состояния ветки
    "Critique": "K",         # замечание Критика
    "Contradiction": "BOT",  # противоречие ⊥
    "Undecidable": "UND",    # неразрешимое самоссылочное место ∅
}

EDGE_TYPES = {
    "supports",       # supports(P1, P2) — P1 поддерживает P2
    "attacks",        # attacks(P1, P2) — P1 атакует P2
    "undercuts",      # undercuts(P1, I) — P1 подрывает вывод I
    "infers",         # infers(I, P) — из I следует P
    "contradicts",    # contradicts(P1, P2) — логическое противоречие
    "equivalent",     # equivalent(P1, P2)
    "derives",        # derives(P1, P2) — формальный вывод
    "has_source",     # has_source(P, S)
    "assumes",        # assumes(P, U)
    "criticized_by",  # criticized_by(P, K)
    "checkpoint_of",  # checkpoint_of(CP, Branch)
    "rollback_to",    # rollback_to(Branch, CP)
}

STATUS_T = "T"                  # подтверждено
STATUS_F = "F"                  # опровергнуто
STATUS_U = "U"                  # неизвестно
STATUS_BOT = "⊥"                # противоречие
STATUS_UNDECIDABLE = "∅"        # неразрешимо
STATUSES = {STATUS_T, STATUS_F, STATUS_U, STATUS_BOT, STATUS_UNDECIDABLE}


# --------------------------------------------------------------------------
# Узлы и рёбра
# --------------------------------------------------------------------------

@dataclass
class Node:
    """Узел графа рассуждений. Атрибуты — по спецификации документа."""
    id: str
    type: str                                   # ключ из NODE_TYPES
    text: str = ""                              # естественноязычная формулировка
    formula: Optional[Formula] = None           # формальная формула (если есть)
    status: str = STATUS_U
    confidence: float = 0.5
    sources: List[str] = field(default_factory=list)      # id источников
    provenance: List[str] = field(default_factory=list)   # например ["doc1:p3", "expert:N"]
    branch: str = "B0"
    critique: List[str] = field(default_factory=list)     # id узлов Critique
    assumptions: List[str] = field(default_factory=list)  # id узлов Assumption
    iteration: int = 0
    meta: dict = field(default_factory=dict)    # bias/reliability у Source, kind у Critique и т.д.

    def to_dict(self) -> dict:
        return {
            "id": self.id, "type": self.type, "text": self.text,
            "formula": str(self.formula) if self.formula is not None else None,
            "status": self.status, "confidence": self.confidence,
            "sources": list(self.sources), "provenance": list(self.provenance),
            "branch": self.branch, "critique": list(self.critique),
            "assumptions": list(self.assumptions), "iteration": self.iteration,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        formula = None
        if d.get("formula"):
            try:
                formula = parse(d["formula"])
            except LogicError:
                formula = None
        return cls(
            id=d["id"], type=d["type"], text=d.get("text", ""),
            formula=formula, status=d.get("status", STATUS_U),
            confidence=d.get("confidence", 0.5),
            sources=list(d.get("sources", [])),
            provenance=list(d.get("provenance", [])),
            branch=d.get("branch", "B0"),
            critique=list(d.get("critique", [])),
            assumptions=list(d.get("assumptions", [])),
            iteration=d.get("iteration", 0),
            meta=dict(d.get("meta", {})),
        )


@dataclass
class Edge:
    src: str
    dst: str
    type: str                                   # элемент EDGE_TYPES
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"src": self.src, "dst": self.dst, "type": self.type, "meta": dict(self.meta)}

    @classmethod
    def from_dict(cls, d: dict) -> "Edge":
        return cls(src=d["src"], dst=d["dst"], type=d["type"], meta=dict(d.get("meta", {})))


@dataclass
class DeltaGraph:
    """Предлагаемое расширение графа ΔG (шаг Генератора)."""
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    new_branch: Optional[str] = None            # ветка, созданная этим шагом
    fork_at_checkpoint: Optional[str] = None    # точка ветвления
    note: str = ""

    def empty(self) -> bool:
        return not self.nodes and not self.edges and self.new_branch is None


@dataclass
class BranchInfo:
    id: str
    parent: Optional[str] = None
    fork_at_checkpoint: Optional[str] = None
    checkpoints: List[str] = field(default_factory=list)
    states: Dict[str, dict] = field(default_factory=dict)   # cp_id -> снимок
    current_state: Optional[dict] = None


# --------------------------------------------------------------------------
# Граф
# --------------------------------------------------------------------------

class ReasoningGraph:
    """Версионный граф: рабочее состояние + снимки веток + ограничения-критики."""

    def __init__(self, root_branch: str = "B0"):
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Edge] = []
        self._counters: Dict[str, int] = {}
        self.current_branch = root_branch
        self.branches: Dict[str, BranchInfo] = {
            root_branch: BranchInfo(id=root_branch)
        }
        self.constraints: List[dict] = []       # переживают откат
        self.validations: Dict[str, dict] = {}  # id узла -> запись проверки Критика
        self.cp_counter = 0
        self.iteration = 0
        # Не-структурный атрибут: исходный текст пользователя, переданный ботом.
        # Используется ТОЛЬКО ветвью генератора (для подгрузки URL из входа).
        # Логика движка от этого поля не зависит; по умолчанию пуст.
        self.meta_input_text: str = ""

    # -- идентификаторы ----------------------------------------------------

    def next_id(self, prefix: str) -> str:
        n = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = n
        return f"{prefix}{n}"

    # -- модификация --------------------------------------------------------

    def add_node(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise ValueError(f"Узел {node.id} уже существует")
        self.nodes[node.id] = node
        return node

    def add_edge(self, src: str, dst: str, etype: str, meta: Optional[dict] = None) -> Edge:
        if etype not in EDGE_TYPES:
            raise ValueError(f"Неизвестный тип ребра: {etype}")
        e = Edge(src=src, dst=dst, type=etype, meta=meta or {})
        self.edges.append(e)
        return e

    def apply_delta(self, delta: DeltaGraph) -> None:
        """Применить принятое расширение ΔG к текущему состоянию.

        Идемпотентно по id узлов и тройкам рёбер: повторное объявление узла
        после отката шага (паттерн «переиграть шаг») не создаёт дублей.
        Повторно объявленный узел ОБНОВЛЯЕТ содержимое существующего
        (текст/формула/уверенность/метаданные, объединение источников),
        иначе узел и добавляемые на него рёбра расходятся (источник есть
        в рёбре has_source, но не в узле — Арбитр его не видит).
        """
        for n in delta.nodes:
            if n.id not in self.nodes:
                self.nodes[n.id] = n
                continue
            cur = self.nodes[n.id]
            if n.text:
                cur.text = n.text
            if n.formula is not None:
                cur.formula = n.formula
            if n.status != STATUS_U and cur.status == STATUS_U:
                cur.status = n.status
            # не заданная явно в ΔG уверенность (нейтральная 0.5) не затирает
            # уже установленную
            if n.confidence != 0.5 or cur.confidence == 0.5:
                if n.confidence != cur.confidence:
                    cur.confidence = n.confidence
            for s in n.sources:
                if s not in cur.sources:
                    cur.sources.append(s)
            for p in n.provenance:
                if p not in cur.provenance:
                    cur.provenance.append(p)
            for a in n.assumptions:
                if a not in cur.assumptions:
                    cur.assumptions.append(a)
            cur.meta.update(n.meta)
        existing = {(e.src, e.dst, e.type) for e in self.edges}
        for e in delta.edges:
            key = (e.src, e.dst, e.type)
            if key not in existing:
                self.edges.append(e)
                existing.add(key)

    def links_of(self, node_id: str, etype: str, outgoing: bool = True) -> List[str]:
        out = []
        for e in self.edges:
            if outgoing and e.type == etype and e.src == node_id:
                out.append(e.dst)
            elif not outgoing and e.type == etype and e.dst == node_id:
                out.append(e.src)
        return out

    # -- снимки, чекпоинты, ветки, откат ------------------------------------

    def _snapshot(self) -> dict:
        return {
            "nodes": copy.deepcopy(self.nodes),
            "edges": copy.deepcopy(self.edges),
            "counters": dict(self._counters),
        }

    def _restore(self, snap: dict) -> None:
        self.nodes = copy.deepcopy(snap["nodes"])
        self.edges = copy.deepcopy(snap["edges"])
        self._counters = dict(snap["counters"])

    def checkpoint(self, branch: Optional[str] = None, cp_id: Optional[str] = None) -> str:
        """Создать чекпоинт (снимок состояния ветки). Возвращает id вида CP4.

        Явное имя cp_id используется для начального чекпоинта CP0.
        """
        branch = branch or self.current_branch
        if cp_id is None:
            self.cp_counter += 1
            cp_id = f"CP{self.cp_counter}"
        else:
            try:
                self.cp_counter = max(self.cp_counter, int(cp_id[2:]))
            except ValueError:
                pass
        snap = self._snapshot()
        b = self.branches[branch]
        b.checkpoints.append(cp_id)
        b.states[cp_id] = snap
        b.current_state = copy.deepcopy(snap)
        # узел Checkpoint в графе (тип CP по спецификации)
        cp_node = Node(
            id=f"{cp_id}N", type="Checkpoint",
            text=f"Чекпоинт {cp_id} ветки {branch}",
            branch=branch, iteration=self.iteration,
            meta={"cp_id": cp_id, "branch": branch},
        )
        if cp_node.id not in self.nodes:
            self.nodes[cp_node.id] = cp_node
            self.edges.append(Edge(src=cp_node.id, dst=branch, type="checkpoint_of"))
        return cp_id

    def rollback(self, cp_id: str, branch: Optional[str] = None) -> List[str]:
        """Откат к чекпоинту. Узлы Critique сохраняются как ограничения.

        Возвращает список id восстановленных узлов Critique. Откат возможен
        только для ТЕКУЩЕЙ ветки: восстановление изменяет рабочее состояние,
        поэтому откат к снимку другой ветки через branch= запрещён —
        сначала switch(branch) (иначе рабочий состав узлов текущей ветки
        был бы молча затёрт чужим снимком).
        """
        branch = branch or self.current_branch
        if branch != self.current_branch:
            raise ValueError(
                f"Откат возможен только для текущей ветки {self.current_branch}: "
                f"чекпоинт {cp_id} принадлежит ветке {branch} — сначала switch('{branch}')")
        b = self.branches[branch]
        if cp_id not in b.states:
            raise ValueError(f"Чекпоинт {cp_id} не найден в ветке {branch}")
        self._restore(b.states[cp_id])
        restored = []
        for c in self.constraints:
            node_dict = c.get("critique_node")
            if node_dict:
                k = Node.from_dict(node_dict)
                if k.id not in self.nodes:
                    k.branch = branch
                    self.nodes[k.id] = k
                    restored.append(k.id)
                    target = c.get("target_id")
                    if target and target in self.nodes:
                        self.edges.append(Edge(src=target, dst=k.id, type="criticized_by"))
                    if target and target in self.nodes:
                        self.nodes[target].critique.append(k.id)
        # регистрируем ребро отката в журнальном узле
        rb = Node(
            id=self.next_id("RB"), type="Checkpoint",
            text=f"Откат ветки {branch} к {cp_id}",
            branch=branch, iteration=self.iteration,
            meta={"rollback": True, "cp_id": cp_id, "branch": branch},
        )
        self.nodes[rb.id] = rb
        self.edges.append(Edge(src=branch, dst=rb.id, type="rollback_to", meta={"cp": cp_id}))
        return restored

    def find_checkpoint_owner(self, cp_id: str) -> Optional[str]:
        """Найти ветку, в которой был создан чекпоинт cp_id."""
        for bid, b in self.branches.items():
            if cp_id in b.states:
                return bid
        return None

    def fork(self, new_branch: str, parent: Optional[str] = None,
             at_checkpoint: Optional[str] = None) -> str:
        """Создать ветку из родительской (в точке чекпоинта или из текущего состояния).

        Чекпоинт может принадлежать любой ветке — он ищется по всему графу
        (например, B2 ветвится из CP0, созданного в B0).
        """
        parent = parent or self.current_branch
        if new_branch in self.branches:
            raise ValueError(f"Ветка {new_branch} уже существует")
        if parent not in self.branches:
            raise ValueError(f"Родительская ветка {parent} не существует")
        if at_checkpoint:
            src = self.branches[parent].states.get(at_checkpoint)
            if src is None:
                owner = self.find_checkpoint_owner(at_checkpoint)
                if owner is None:
                    raise ValueError(f"Чекпоинт {at_checkpoint} не найден ни в одной ветке")
                parent = owner
                src = self.branches[owner].states[at_checkpoint]
            state = copy.deepcopy(src)
        else:
            if parent == self.current_branch:
                # родитель активен: фиксируем его текущее состояние
                self.branches[parent].current_state = self._snapshot()
            elif self.branches[parent].current_state is None:
                raise ValueError(
                    f"Ветка {parent} не имеет сохранённого состояния для ветвления")
            # родитель неактивен: его сохранённое состояние уже актуально —
            # перезаписывать его снимком ЧУЖОЙ (текущей) ветки нельзя
            state = copy.deepcopy(self.branches[parent].current_state)
        self.branches[new_branch] = BranchInfo(
            id=new_branch, parent=parent, fork_at_checkpoint=at_checkpoint,
        )
        self.branches[new_branch].current_state = state
        return new_branch

    def switch(self, branch: str) -> None:
        """Переключиться на ветку (текущее состояние сохраняется в старой ветке)."""
        if branch not in self.branches:
            raise ValueError(f"Ветка {branch} не существует")
        self.branches[self.current_branch].current_state = self._snapshot()
        self.current_branch = branch
        state = self.branches[branch].current_state
        if state is None:
            state = {"nodes": {}, "edges": [], "counters": {}}
        self._restore(state)

    def state_of(self, branch: str) -> dict:
        """Актуальный снимок ветки (текущий или последний сохранённый)."""
        if branch == self.current_branch:
            return self._snapshot()
        state = self.branches[branch].current_state
        return state if state is not None else {"nodes": {}, "edges": [], "counters": {}}

    # -- ограничения (критики переживают откат) ------------------------------

    def add_constraint(self, kind: str, message: str, target_id: Optional[str] = None,
                       target_formula: Optional[str] = None,
                       critique_node: Optional[Node] = None,
                       source_id: str = "") -> dict:
        c = {
            "id": critique_node.id if critique_node else self.next_id("K"),
            "kind": kind,
            "message": message,
            "target_id": target_id,
            "target_formula": target_formula,
            "critique_node": critique_node.to_dict() if critique_node else None,
            "source_id": source_id,
            "satisfied": False,
        }
        self.constraints.append(c)
        return c

    def pending_constraints(self) -> List[dict]:
        return [c for c in self.constraints if not c["satisfied"]]

    # -- вспомогательные запросы ---------------------------------------------

    def claims(self, branch: Optional[str] = None) -> Dict[str, Node]:
        """Суждения (Claim) в указанной ветке (по умолчанию — в текущем состоянии)."""
        if branch is None or branch == self.current_branch:
            return {nid: n for nid, n in self.nodes.items() if n.type == "Claim"}
        state = self.state_of(branch)
        return {nid: n for nid, n in state["nodes"].items() if n.type == "Claim"}

    def find_claim_by_formula(self, formula: Formula, branch: Optional[str] = None) -> Optional[Node]:
        for n in self.claims(branch).values():
            if n.formula is not None and n.formula == formula:
                return n
        return None

    def cycle_in_supports(self) -> Optional[List[str]]:
        """Цикл в рёбрах supports/derives (самоподдержка -> статус ∅)."""
        graph: Dict[str, List[str]] = {}
        for e in self.edges:
            if e.type in ("supports", "derives"):
                graph.setdefault(e.src, []).append(e.dst)
        visited, stack, path = set(), set(), []

        def dfs(v: str) -> Optional[List[str]]:
            visited.add(v)
            stack.add(v)
            path.append(v)
            for w in graph.get(v, []):
                if w in stack:
                    return path[path.index(w):]
                if w not in visited:
                    found = dfs(w)
                    if found:
                        return found
            stack.discard(v)
            path.pop()
            return None

        for v in list(graph):
            if v not in visited:
                found = dfs(v)
                if found:
                    return found
        return None

    # -- сериализация ---------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "current_branch": self.current_branch,
            "branches": {
                bid: {
                    "parent": b.parent,
                    "fork_at_checkpoint": b.fork_at_checkpoint,
                    "checkpoints": list(b.checkpoints),
                } for bid, b in self.branches.items()
            },
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
            "constraints": [dict(c) for c in self.constraints],
            "validations": dict(self.validations),
            "iteration": self.iteration,
        }
