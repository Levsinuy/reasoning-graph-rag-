# -*- coding: utf-8 -*-
"""Движок: протокол итераций с откатом (раздел 3 документа).

Инициализация:
    G = граф(термины, суждения, источники, D);  CP0 = чекпоинт(G);  branch = B0

Цикл:
    1. Генератор предлагает ΔG (сценарий / LLM / эвристики);
    2. Критик проверяет ΔG формально;
    3. при ошибке: откат к последнему чистому чекпоинту, узел Critique
       сохраняется как ограничение («критика переживает откат»),
       Генератор строит новую ветку с учётом K;
    4. при успехе: ветка принимается, создаётся новый чекпоинт,
       снятые ограничения фиксируются;
    5. при расхождении > N итераций или по исчерпании предложений:
       Арбитр выбирает финальную ветку / строит синтез и фиксирует ответ.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional

from .graph import (
    ReasoningGraph, Node, Edge, DeltaGraph,
    STATUS_BOT, STATUS_UNDECIDABLE, STATUS_T,
)
from .agents import Generator, Critic, Arbiter, backend_from_env
from .agents.critic import Critique


class Engine:
    def __init__(self, scenario: dict, max_iter: int = 16, divergence_limit: int = 3,
                 llm=None, verbose: bool = True, input_text: str = ""):
        self.scenario = scenario
        self.max_iter = max_iter
        self.divergence_limit = divergence_limit
        self.verbose = verbose
        self.events: List[dict] = []

        self.domain_map: dict = scenario.get("domain", {})
        self.graph = ReasoningGraph(root_branch=scenario.get("root_branch", "B0"))
        # Опционально: исходный текст пользователя доступен ветви генератора
        # для подгрузки URL (выход в интернет). Логика движка не зависит от
        # этого поля — Критик и Арбитр к нему не обращаются.
        self.graph.meta_input_text = input_text or scenario.get("input_text", "")
        self.generator = Generator(script=scenario.get("proposals", []),
                                   llm=llm if llm is not None else backend_from_env())
        self.critic = Critic(domain_map=self.domain_map)
        self.arbiter = Arbiter(hint=scenario.get("arbiter_hint", {}))

        self._last_clean_cp: Dict[str, str] = {}
        self._divergence = 0
        self.decision_result = None

    # -- журнал -----------------------------------------------------------------

    def log(self, actor: str, action: str, detail: str = "", **extra) -> None:
        ev = {"iter": self.graph.iteration, "actor": actor, "action": action,
              "detail": detail, **extra}
        self.events.append(ev)
        if self.verbose:
            print(format_event(ev))

    # -- инициализация --------------------------------------------------------------

    def _setup(self) -> None:
        g = self.graph
        d = self.scenario.get("decision", {})
        g.add_node(Node(
            id="D1", type="Decision",
            text=d.get("text", "Главный вопрос не задан"),
            branch=g.current_branch, confidence=d.get("confidence", 0.5),
            meta={"status_hint": d.get("status", "U")},
        ))
        for s in self.scenario.get("sources", []):
            g.add_node(Node(
                id=s["id"], type="Source", text=s.get("name", s["id"]),
                branch=g.current_branch,
                meta={"reliability": s.get("reliability", 0.5),
                      "bias": s.get("bias", "none")},
            ))
        for c in self.scenario.get("initial_claims", []):
            from .logic import parse, LogicError
            formula = None
            if c.get("formula"):
                try:
                    formula = parse(c["formula"])
                except LogicError:
                    pass
            g.add_node(Node(
                id=c["id"], type="Claim", text=c.get("text", ""), formula=formula,
                sources=list(c.get("sources", [])), branch=g.current_branch,
                confidence=c.get("confidence", 0.5),
            ))
            for s in c.get("sources", []):
                g.add_edge(c["id"], s, "has_source")
        cp0 = g.checkpoint(cp_id="CP0")
        self._last_clean_cp[g.current_branch] = cp0
        self.log("Engine", "init",
                 f"граф инициализирован, главный вопрос D1, чекпоинт {cp0}")

    # -- материал различий: узлы критики ------------------------------------------------

    def _materialize_critiques(self, critiques: List[Critique], branch: str) -> None:
        g = self.graph
        for c in critiques:
            node = c.node
            if node.id in g.nodes:  # уже есть — не дублируем
                node = Node(
                    id=node.id + "x", type=node.type, text=node.text,
                    branch=branch, status=node.status, confidence=1.0,
                    meta=dict(node.meta),
                )
            node.branch = branch
            g.nodes[node.id] = node
            if c.target_id and c.target_id in g.nodes:
                g.edges.append(Edge(src=c.target_id, dst=node.id, type="criticized_by"))
                g.nodes[c.target_id].critique.append(node.id)
            # критика переживает откат: фиксируем как ограничение
            constraint_kind = {
                "source_bias": "requires_independent_confirmation",
                "non_sequitur": "forbid_conclusion_without_proof",
                "contradiction": "contradiction_guard",
                "circular_support": "circular_guard",
                "quantifier_underspecified": "formalization_required",
            }.get(c.kind, c.kind)
            g.add_constraint(
                kind=constraint_kind, message=c.message,
                target_id=c.target_id, target_formula=c.target_formula,
                critique_node=node, source_id=branch,
            )
            # точечные статусы виновным узлам (до отката — для журнала)
            if c.kind == "contradiction":
                for nid in node.meta.get("pair", []):
                    if nid in g.nodes:
                        g.nodes[nid].status = STATUS_BOT
            elif c.kind == "circular_support" and c.target_id in g.nodes:
                g.nodes[c.target_id].status = STATUS_UNDECIDABLE

    # -- ветвление --------------------------------------------------------------------

    def _handle_branch_op(self, delta: DeltaGraph) -> bool:
        """Обработать ветвление из предложения. False — шаг пропущен целиком
        (несоздаваемая ветка), следующий шаг сценария берётся на новой итерации."""
        g = self.graph
        nb = delta.new_branch
        if not (nb and nb != g.current_branch):
            return True
        at = delta.fork_at_checkpoint
        if nb in g.branches:
            # ветка уже существует — продолжаем её, а не создаём заново
            # (например, возврат с боковой ветки на основную)
            g.switch(nb)
            self.log("Graph", "branch", f"переход на существующую ветку {nb}")
            return True
        try:
            g.fork(nb, parent=g.current_branch, at_checkpoint=at)
        except ValueError as e:
            # несоздаваемая ветка (несуществующий чекпоинт) — шаг целиком
            # пропускается, чтобы не применить его узлы к чужой ветке
            self.log("Engine", "branch_error",
                     f"шаг пропущен, ветвление невозможно: {e}")
            return False
        g.switch(nb)
        # чистый чекпоинт новой ветки: без него откат первого же
        # отклонённого шага не имеет точки возврата
        cp = g.checkpoint()
        self._last_clean_cp[nb] = cp
        self.log("Graph", "branch",
                 f"создана ветка {nb} из {g.branches[nb].parent}"
                 f"{f' в точке {at}' if at else ''}")
        return True

    def _rollback(self) -> None:
        g = self.graph
        cp = self._last_clean_cp.get(g.current_branch)
        if cp:
            restored = g.rollback(cp)
            self.log("Graph", "rollback",
                     f"откат ветки {g.current_branch} к {cp}; "
                     f"критики-ограничения сохранены: "
                     f"{[c['id'] for c in g.constraints if not c['satisfied']]}")

    # -- основной цикл -------------------------------------------------------------------

    def run(self) -> dict:
        self._setup()
        g = self.graph
        halted_reason = "исчерпание предложений"

        for it in range(1, self.max_iter + 1):
            g.iteration = it
            delta = self.generator.propose(g, it)

            if delta.new_branch:
                if not self._handle_branch_op(delta):
                    # несоздаваемая ветка: шаг пропущен, берём следующий
                    continue

            if delta.empty():
                self.log("Generator", "halt", delta.note or "предложений больше нет")
                break

            self.log("Generator", "propose", delta.note)

            verdict = self.critic.validate(g, delta)
            g.validations[f"iter{it}"] = {"branch": g.current_branch, "checks": verdict.checks}
            for chk in verdict.checks:
                self.log("Critic", "check",
                         f"{chk['check']} / {chk['target']}: {chk['result']} — {chk['detail']}")

            if verdict.ok:
                g.apply_delta(delta)
                released = self.critic.check_constraints(g)
                for c in released:
                    self.log("Critic", "constraint_released",
                             f"ограничение {c['id']} снято: {c['message']} "
                             f"(подтверждение: {c.get('released_by')})")
                cp = g.checkpoint()
                self._last_clean_cp[g.current_branch] = cp
                self._divergence = 0
                self.log("Engine", "accept",
                         f"ΔG принят; чекпоинт {cp}; узлов: {len(g.nodes)}")
            else:
                self._divergence += 1
                self._materialize_critiques(verdict.critiques, g.current_branch)
                for c in verdict.critiques:
                    self.log("Critic", "critique",
                             f"[{c.kind}] {c.message}")
                self._rollback()
                if self._divergence > self.divergence_limit:
                    halted_reason = (
                        f"расхождение Генератора и Критика превысило "
                        f"N={self.divergence_limit} — включается Арбитр"
                    )
                    self.log("Engine", "divergence", halted_reason)
                    break
        else:
            halted_reason = f"достигнут лимит итераций max_iter={self.max_iter}"

        # финал: Арбитр фиксирует ответ
        self.decision_result = self.arbiter.decide(g)
        self._apply_decision(self.decision_result)
        self.log("Arbiter", "decide", self.decision_result.rationale)

        summary = self._build_summary()
        return {
            "events": self.events,
            "graph": g,
            "decision_result": self.decision_result,
            "summary": summary,
            "halted_reason": halted_reason,
            "scenario": self.scenario.get("name", "?"),
        }

    # -- финализация ----------------------------------------------------------------------

    def _apply_decision(self, dr) -> None:
        g = self.graph
        parts = dr.chosen_branch.split("+")
        base = parts[0]
        if base != g.current_branch and base in g.branches:
            g.switch(base)
        # синтез: сливаем состояния непротиворечивых веток в итоговую
        if dr.synthesis:
            for other in parts[1:]:
                if other in g.branches:
                    n = self._merge_branch_states(other)
                    self.log("Arbiter", "merge",
                             f"в итоговую ветку перенесено {n} узлов из ветки {other}")
        if dr.synthesis and dr.synthesis_node is not None:
            if dr.synthesis_node.id not in g.nodes:
                g.add_node(dr.synthesis_node)
                for e in dr.synthesis_edges:
                    if e.src in g.nodes:
                        g.edges.append(e)
            self.log("Arbiter", "synthesis",
                     f"синтез веток: узел {dr.synthesis_node.id} объединяет "
                     f"{len(dr.merged_claims)} суждений")
        decision_text = (dr.decision_update or {}).get("decision_text")
        if decision_text:
            d1 = g.nodes.get("D1")
            if d1 is not None:
                d1.text = decision_text
                d1.status = STATUS_T
                d1.confidence = (dr.decision_update or {}).get("confidence", 0.7)
                d1.meta["chosen_branch"] = dr.chosen_branch
        cp = g.checkpoint()
        self._last_clean_cp[g.current_branch] = cp

    def _merge_branch_states(self, other_branch: str) -> int:
        """Перенести узлы/рёбра ветки other_branch в текущее состояние (синтез).

        Снимки веток хранят объекты Node/Edge (deepcopy), поэтому переносим их
        напрямую, соблюдая идемпотентность по id.
        """
        g = self.graph
        other = g.state_of(other_branch)
        merged = 0
        for nid, node in other["nodes"].items():
            if nid in g.nodes:
                continue
            if node.type in ("Claim", "Source", "Inference", "Assumption",
                             "Critique", "Contradiction", "Undecidable"):
                g.nodes[nid] = copy.deepcopy(node)
                merged += 1
        existing = {(e.src, e.dst, e.type) for e in g.edges}
        for edge in other["edges"]:
            if (edge.src in g.nodes and edge.dst in g.nodes
                    and (edge.src, edge.dst, edge.type) not in existing):
                g.edges.append(copy.deepcopy(edge))
                existing.add((edge.src, edge.dst, edge.type))
        return merged

    def _build_summary(self) -> str:
        g = self.graph
        dr = self.decision_result
        d1 = g.nodes.get("D1")
        lines: List[str] = []
        lines.append("ИТОГ РАССУЖДЕНИЯ")
        lines.append(f"Сценарий: {self.scenario.get('name', '?')}")
        if d1 is not None:
            lines.append(f"Решение {d1.id}: {d1.text}")
            lines.append(f"Статус: {d1.status}; уверенность: {d1.confidence}")
        if dr is not None:
            lines.append(f"Выбранная ветка: {dr.chosen_branch}"
                         + (" (синтез двух веток)" if dr.synthesis else ""))
            lines.append(f"Принятые суждения: {', '.join(dr.merged_claims) or '—'}")
        pend = [c["id"] for c in g.constraints if not c["satisfied"]]
        done = [c["id"] for c in g.constraints if c["satisfied"]]
        lines.append(f"Критики-ограничения: активны {pend or '—'}; сняты {done or '—'}")
        total_critiques = sum(1 for n in g.nodes.values() if n.type == "Critique")
        contr = sum(1 for n in g.nodes.values() if n.type == "Contradiction")
        undec = sum(1 for n in g.nodes.values() if n.type == "Undecidable")
        lines.append(f"Статистика: критик {total_critiques}, противоречий {contr}, "
                     f"неразрешимых мест {undec}, итераций {g.iteration}")
        return "\n".join(lines)


def format_event(ev: dict) -> str:
    """Однострочный формат события для консольного лога."""
    it = ev.get("iter", 0)
    actor = ev.get("actor", "?").upper()
    action = ev.get("action", "?")
    detail = ev.get("detail", "")
    prefix = f"[i{it:02d}] {actor:<9} {action:<20}"
    return f"{prefix} {detail}" if detail else prefix
