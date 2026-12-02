# -*- coding: utf-8 -*-
"""Генератор (Решатель).

Строит расширения графа ΔG. Гибридный режим:
  1. сценарий — детерминированная последовательность предложений
     (воспроизводимость демо; эквивалент «LLM предложил заранее»);
  2. эвристики — достройка цепочек причин по транзитивности
     (правило транзитивности импликации из учебника);
  3. LLM-бэкенд — опциональное свободное порождение гипотез.

Каждое предложение оформляется формальной формулой; валидирует его Критик.
Генератор обязан уважать ограничения-критики, оставшиеся в графе.
"""

from __future__ import annotations

from typing import List, Optional

from ..graph import Node, Edge, DeltaGraph, ReasoningGraph, NODE_TYPES
from ..logic import parse, LogicError, Formula
from .llm import LLMBackend, NullBackend


class Generator:
    def __init__(self, script: Optional[List[dict]] = None,
                 llm: Optional[LLMBackend] = None):
        self.script: List[dict] = list(script or [])
        self._cursor = 0
        self.llm = llm if llm is not None else NullBackend()

    # -- основной интерфейс --------------------------------------------------

    def propose(self, graph: ReasoningGraph, iteration: int) -> DeltaGraph:
        """Следующее предложение ΔG: сценарий -> LLM -> эвристики."""
        delta = self._propose_script(graph, iteration)
        if delta is None:
            delta = self._propose_llm(graph, iteration)
        if delta is None or delta.empty():
            delta = self._propose_heuristics(graph, iteration)
        return delta if delta is not None else DeltaGraph(note="предложений нет")

    def pending(self) -> bool:
        """Остались ли неиспользованные шаги сценария."""
        return self._cursor < len(self.script)

    # -- сценарий -------------------------------------------------------------

    def _propose_script(self, graph: ReasoningGraph, iteration: int) -> Optional[DeltaGraph]:
        skipped: List[str] = []
        while self._cursor < len(self.script):
            step = self.script[self._cursor]
            self._cursor += 1

            # фильтрация по ограничениям: шаги, запрещённые критиками, пропускаются,
            # но не останавливают перебор — движок должен увидеть последующие шаги
            if step.get("skip_if_constraint") and any(
                not c["satisfied"] and c.get("target_formula") == step["skip_if_constraint"]
                for c in graph.constraints
            ):
                skipped.append(f"шаг {step.get('step')}")
                continue

            delta = DeltaGraph(
                new_branch=step.get("branch"),
                fork_at_checkpoint=step.get("fork_at"),
                note=step.get("note", f"шаг сценария {step.get('step')}"),
            )
            self._materialize(graph, step, delta, iteration)
            if skipped:
                delta.note = f"[пропущены по ограничениям Критика: {', '.join(skipped)}] " + delta.note
            return delta
        return None

    def _materialize(self, graph: ReasoningGraph, step: dict,
                     delta: DeltaGraph, iteration: int) -> None:
        branch = step.get("branch", graph.current_branch)
        id_map: dict = {}

        for src in step.get("sources", []):
            if src.get("id") in graph.nodes or src.get("id") in {n.id for n in delta.nodes}:
                continue
            delta.nodes.append(Node(
                id=src["id"], type="Source", text=src.get("name", src["id"]),
                branch=branch, iteration=iteration,
                meta={
                    "reliability": src.get("reliability", 0.5),
                    "bias": src.get("bias", "none"),
                },
            ))

        for c in step.get("claims", []):
            cid = c.get("id") or graph.next_id(NODE_TYPES["Claim"])
            id_map[c["id"] if "id" in c else cid] = cid
            formula = None
            if c.get("formula"):
                try:
                    formula = parse(c["formula"])
                except LogicError as e:
                    raise LogicError(f"Узел {cid}: не разобрана формула: {e}")
            delta.nodes.append(Node(
                id=cid, type=c.get("type", "Claim"), text=c.get("text", ""),
                formula=formula,
                status=c.get("status", "U"),
                confidence=c.get("confidence", 0.5),
                sources=list(c.get("sources", [])),
                provenance=list(c.get("provenance", [])),
                branch=branch, iteration=iteration,
                assumptions=list(c.get("assumptions", [])),
            ))
            for s in c.get("sources", []):
                delta.edges.append(Edge(src=cid, dst=s, type="has_source"))
            for u in c.get("assumptions", []):
                delta.edges.append(Edge(src=cid, dst=u, type="assumes"))

        for u in step.get("assumptions", []):
            uid = u.get("id") or graph.next_id(NODE_TYPES["Assumption"])
            delta.nodes.append(Node(
                id=uid, type="Assumption", text=u.get("text", ""),
                formula=parse(u["formula"]) if u.get("formula") else None,
                branch=branch, iteration=iteration,
                confidence=u.get("confidence", 0.5),
            ))

        for inf in step.get("inferences", []):
            prem_ids = list(inf.get("premises", []))
            concl = inf["conclusion"]
            cid = concl.get("id") or graph.next_id(NODE_TYPES["Claim"])
            # узел заключения может быть уже объявлен в claims этого шага
            concl_node = next(
                (n for n in delta.nodes if n.id == cid and n.type == "Claim"), None)
            if concl_node is None:
                if not concl.get("formula"):
                    raise LogicError(
                        f"Вывод {inf.get('id')}: у заключения {cid} нет формулы")
                concl_node = Node(
                    id=cid, type="Claim", text=concl.get("text", ""),
                    formula=parse(concl["formula"]),
                    sources=list(concl.get("sources", [])),
                    branch=branch, iteration=iteration,
                    confidence=concl.get("confidence", 0.5),
                    provenance=[f"inference:{inf.get('id', 'I?')}"],
                )
                delta.nodes.append(concl_node)
                for s in concl.get("sources", []):
                    delta.edges.append(Edge(src=cid, dst=s, type="has_source"))
            else:
                if concl.get("sources"):
                    for s in concl["sources"]:
                        if s not in concl_node.sources:
                            concl_node.sources.append(s)
                            delta.edges.append(Edge(src=cid, dst=s, type="has_source"))
            iid = inf.get("id") or graph.next_id(NODE_TYPES["Inference"])
            rule = inf.get("rule", "modus_ponens")
            delta.nodes.append(Node(
                id=iid, type="Inference",
                text=inf.get("text", f"Вывод по правилу {rule}"),
                branch=branch, iteration=iteration,
                meta={
                    "rule": rule,
                    "premises": prem_ids,
                    "premises_formulas": [str(graph_claim_formula(graph, delta, p)) for p in prem_ids],
                    "conclusion": cid,
                },
            ))
            delta.edges.append(Edge(src=iid, dst=cid, type="infers"))
            for p in prem_ids:
                delta.edges.append(Edge(src=p, dst=iid, type="supports"))
                delta.edges.append(Edge(src=p, dst=cid, type="derives"))

        for sp in step.get("supports", []):
            delta.edges.append(Edge(src=sp["src"], dst=sp["dst"], type="supports"))

        for at in step.get("attacks", []):
            delta.edges.append(Edge(src=at["src"], dst=at["dst"], type="attacks"))

    # -- LLM --------------------------------------------------------------------

    def _propose_llm(self, graph: ReasoningGraph, iteration: int) -> Optional[DeltaGraph]:
        if isinstance(self.llm, NullBackend):
            return None
        # Ветвь генератора имеет выход в интернет: подгружаем URL, которые
        # были в исходном тексте пользователя и сохранены в graph.meta_input_text.
        web_snippets = []
        raw_input = getattr(graph, "meta_input_text", "") or ""
        if raw_input:
            try:
                from .llm import fetch_urls_for_generator
                web_snippets = fetch_urls_for_generator(raw_input)
            except Exception:
                web_snippets = []
        context = {
            "branch": graph.current_branch,
            "claims": [
                {"id": n.id, "formula": str(n.formula) if n.formula else None, "text": n.text}
                for n in graph.claims().values()
            ],
            "constraints": [c["message"] for c in graph.pending_constraints()],
        }
        if web_snippets:
            context["web_snippets"] = web_snippets
        try:
            proposal = self.llm.propose(context)
        except Exception as e:  # LLM недоступен — тихо переходим к эвристикам
            return DeltaGraph(note=f"LLM-бэкенд недоступен: {e}")
        if not isinstance(proposal, dict):
            return None
        delta = DeltaGraph(note="предложение LLM")
        try:
            self._materialize(graph, proposal, delta, iteration)
        except (LogicError, KeyError) as e:
            return DeltaGraph(note=f"предложение LLM не формализуемо: {e}")
        return delta

    # -- эвристики ----------------------------------------------------------------

    def _propose_heuristics(self, graph: ReasoningGraph, iteration: int) -> Optional[DeltaGraph]:
        """H1: транзитивность — достройка цепочек A→B, B→C => A→C."""
        claims = graph.claims()
        existing = {
            str(n.formula) for n in claims.values() if n.formula is not None
        }
        implications = []
        for n in claims.values():
            if n.formula is not None and type(n.formula).__name__ == "Implies":
                implications.append((n.id, n.formula))
        for id1, f1 in implications:
            for id2, f2 in implications:
                if id1 == id2:
                    continue
                if f1.r == f2.l:
                    concl = type(f1)(f1.l, f2.r)
                    if str(concl) in existing:
                        continue
                    if graph.find_claim_by_formula(concl):
                        continue
                    iid = graph.next_id(NODE_TYPES["Inference"])
                    pid = graph.next_id(NODE_TYPES["Claim"])
                    delta = DeltaGraph(note=f"эвристика H1 (транзитивность): {f1.l} → {f2.r}")
                    delta.nodes.append(Node(
                        id=pid, type="Claim", text=f"Транзитивный вывод: {concl}",
                        formula=concl, branch=graph.current_branch, iteration=iteration,
                        provenance=[f"inference:{iid}"], confidence=0.55,
                    ))
                    delta.nodes.append(Node(
                        id=iid, type="Inference",
                        text="Правило транзитивности импликации",
                        branch=graph.current_branch, iteration=iteration,
                        meta={"rule": "transitivity", "premises": [id1, id2], "conclusion": pid},
                    ))
                    delta.edges.append(Edge(src=iid, dst=pid, type="infers"))
                    delta.edges.append(Edge(src=id1, dst=iid, type="supports"))
                    delta.edges.append(Edge(src=id2, dst=iid, type="supports"))
                    return delta
        return None


def graph_claim_formula(graph: ReasoningGraph, delta: DeltaGraph, node_id: str) -> Optional[Formula]:
    """Формула узла: ищем сначала в ΔG, затем в графе."""
    for n in delta.nodes:
        if n.id == node_id:
            return n.formula
    node = graph.nodes.get(node_id)
    return node.formula if node else None
