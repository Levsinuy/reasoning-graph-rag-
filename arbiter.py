# -*- coding: utf-8 -*-
"""Арбитр — включается при расхождении Генератора и Критика или при
нескольких непротиворечивых ветках (раздел 2 документа).

Формальные критерии выбора:
  1. grounded extension (аргументационная семантика) — доля принятых суждений
     с учётом рёбер attacks;
  2. минимальность допущений (бритва Оккама);
  3. опора на источники с максимальной надёжностью;
  4. устойчивость: доля суждений с независимым подтверждением;
  5. штраф за неразрешимые места (∅): -0.15 к итоговой оценке ветки
     (противоречие ⊥ штрафуется на -0.30).

Если две лучшие ветки непротиворечивы и совместимы — Арбитр строит синтез
(объединение), как в примере «инфляция многофакторна».
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..graph import Node, Edge, ReasoningGraph, STATUS_BOT, STATUS_UNDECIDABLE
from ..logic import Formula, Not


@dataclass
class BranchScore:
    branch: str
    total: float = 0.0
    grounded: float = 0.0
    reliability: float = 0.0
    confidence: float = 0.0
    robustness: float = 0.0
    assumptions: int = 0
    accepted: List[str] = field(default_factory=list)
    has_contradiction: bool = False
    has_undecidable: bool = False


@dataclass
class DecisionResult:
    chosen_branch: str
    synthesis: bool
    merged_claims: List[str]
    scores: Dict[str, dict]
    rationale: str
    synthesis_node: Optional[Node] = None
    synthesis_edges: List[Edge] = field(default_factory=list)
    decision_update: Optional[dict] = None


WEIGHTS = {
    "grounded": 0.30,
    "reliability": 0.25,
    "confidence": 0.20,
    "robustness": 0.15,
    "occams": 0.10,
}

# отдельные штрафы к итоговой оценке ветки (критерий 5)
PENALTY_CONTRADICTION = 0.30   # ветка содержит противоречие ⊥
PENALTY_UNDECIDABLE = 0.15     # ветка содержит неразрешимое место ∅


class Arbiter:
    def __init__(self, source_min_reliability: float = 0.6,
                 hint: Optional[dict] = None):
        self.min_rel = source_min_reliability
        self.hint = hint or {}

    # -- основной интерфейс -----------------------------------------------------

    def decide(self, graph: ReasoningGraph) -> DecisionResult:
        scored = self._score_branches(graph)
        consistent = [s for s in scored if not s.has_contradiction]
        pool = consistent or scored

        pool.sort(key=lambda s: s.total, reverse=True)

        rationale_parts = [
            f"{s.branch}: score={s.total:.3f} (grounded={s.grounded:.2f}, "
            f"reliability={s.reliability:.2f}, confidence={s.confidence:.2f}, "
            f"robustness={s.robustness:.2f}, допущений={s.assumptions})"
            + (" [содержит противоречие ⊥]" if s.has_contradiction else "")
            + (" [содержит неразрешимое место ∅]" if s.has_undecidable else "")
            for s in scored
        ]

        synthesis = False
        merged: List[str] = list(pool[0].accepted)
        synthesis_node: Optional[Node] = None
        synthesis_edges: List[Edge] = []
        chosen = pool[0].branch

        # Попытка синтеза двух лучших совместимых веток
        # (consistent уже отсортирован по total — это тот же список, что и pool)
        if len(consistent) >= 2:
            top1, top2 = consistent[0], consistent[1]
            if self._compatible(graph, top1, top2):
                synthesis = True
                merged = list(dict.fromkeys(top1.accepted + top2.accepted))
                chosen = f"{top1.branch}+{top2.branch}"
                text = self.hint.get(
                    "synthesis_text",
                    "Синтез веток: исход многофакторен",
                )
                synthesis_node = Node(
                    id="P_SYN", type="Claim", text=text,
                    branch=top1.branch, status="T",
                    confidence=min(top1.confidence, top2.confidence) + 0.05,
                    meta={"synthesis_of": [top1.branch, top2.branch]},
                )
                for cid in merged:
                    synthesis_edges.append(Edge(src=cid, dst="P_SYN", type="supports"))

        rationale = (
            "Арбитр выбрал ветку " + chosen +
            ("; построен синтез двух непротиворечивых веток" if synthesis else "") +
            ". Критерии (формальные): " + "; ".join(rationale_parts)
        )

        decision_update = {
            "decision_text": self.hint.get("decision_text"),
            "confidence": round(
                (pool[0].confidence + pool[0].reliability) / 2 if not synthesis
                else min(pool[0].confidence, pool[0].reliability) + 0.05, 3),
        } if self.hint.get("decision_text") else None

        return DecisionResult(
            chosen_branch=chosen,
            synthesis=synthesis,
            merged_claims=merged,
            scores={s.branch: {
                "total": round(s.total, 3), "grounded": round(s.grounded, 3),
                "reliability": round(s.reliability, 3), "confidence": round(s.confidence, 3),
                "robustness": round(s.robustness, 3), "assumptions": s.assumptions,
                "accepted": s.accepted,
                "contradiction": s.has_contradiction, "undecidable": s.has_undecidable,
            } for s in scored},
            rationale=rationale,
            synthesis_node=synthesis_node,
            synthesis_edges=synthesis_edges,
            decision_update=decision_update,
        )

    # -- оценка веток ----------------------------------------------------------------

    def _score_branches(self, graph: ReasoningGraph) -> List[BranchScore]:
        scores = []
        for bid, info in graph.branches.items():
            state = graph.state_of(bid)
            nodes: Dict[str, Node] = state["nodes"]
            edges: List[Edge] = state["edges"]
            claims = {nid: n for nid, n in nodes.items() if n.type == "Claim"}
            sources = {nid: n for nid, n in nodes.items() if n.type == "Source"}

            s = BranchScore(branch=bid)
            # противоречие ветки — по актуальным статусам суждений (⊥),
            # а не по историческим узлам Contradiction, пережившим откат
            s.has_contradiction = any(n.status == STATUS_BOT for n in claims.values())
            # неразрешимое место — аналогично по актуальному статусу ∅ у суждений:
            # узлы Undecidable, пережившие откат, — это история критики
            # («критика переживает откат»), а не действительное место ветки
            s.has_undecidable = any(n.status == STATUS_UNDECIDABLE for n in claims.values())

            attackers: Dict[str, List[str]] = {}
            for e in edges:
                if e.type == "attacks" and e.dst in claims:
                    attackers.setdefault(e.dst, []).append(e.src)

            # grounded extension: итеративная разметка IN/OUT
            label: Dict[str, Optional[bool]] = {cid: None for cid in claims}
            changed = True
            while changed:
                changed = False
                for cid in claims:
                    atk = attackers.get(cid, [])
                    if any(label.get(a) is True for a in atk):
                        if label[cid] is not False:
                            label[cid] = False
                            changed = True
                    elif all(label.get(a) is False for a in atk):
                        if label[cid] is not True:
                            label[cid] = True
                            changed = True
            accepted = [cid for cid in claims if label[cid] is True]
            if not accepted:  # пустой grounded — считаем все ненападённые принятыми
                accepted = [cid for cid in claims if not attackers.get(cid)]
            s.accepted = sorted(accepted)
            s.grounded = (len(accepted) / len(claims)) if claims else 0.0

            rel_values, conf_values, robust_count = [], [], 0
            for cid, n in claims.items():
                rels = [sources[sid].meta.get("reliability", 0.4)
                        for sid in n.sources if sid in sources]
                rel = max(rels) if rels else 0.4
                rel_values.append(rel)
                conf_values.append(n.confidence)
                indep = any(
                    sources[sid].meta.get("reliability", 0) >= self.min_rel
                    and sources[sid].meta.get("bias") != "high"
                    for sid in n.sources if sid in sources
                )
                if indep:
                    robust_count += 1
            s.reliability = sum(rel_values) / len(rel_values) if rel_values else 0.4
            s.confidence = sum(conf_values) / len(conf_values) if conf_values else 0.0
            s.robustness = robust_count / len(claims) if claims else 0.0
            s.assumptions = sum(1 for n in nodes.values() if n.type == "Assumption")

            occams = 1.0 / (1.0 + s.assumptions)
            s.total = (
                WEIGHTS["grounded"] * s.grounded
                + WEIGHTS["reliability"] * s.reliability
                + WEIGHTS["confidence"] * s.confidence
                + WEIGHTS["robustness"] * s.robustness
                + WEIGHTS["occams"] * occams
            )
            if s.has_contradiction:
                s.total -= PENALTY_CONTRADICTION
            if s.has_undecidable:
                s.total -= PENALTY_UNDECIDABLE
            scores.append(s)
        return scores

    # -- совместимость веток ------------------------------------------------------------

    def _compatible(self, graph: ReasoningGraph, s1: BranchScore, s2: BranchScore) -> bool:
        """Ветки совместимы, если ни одно суждение одной не противоречит суждению другой."""
        f1 = self._branch_formulas(graph, s1)
        f2 = self._branch_formulas(graph, s2)
        for a in f1:
            for b in f2:
                if a == Not(b) or b == Not(a):
                    return False
        return True

    def _branch_formulas(self, graph: ReasoningGraph, score: BranchScore) -> List[Formula]:
        state = graph.state_of(score.branch.split("+")[0])
        out = []
        for cid in score.accepted:
            n = state["nodes"].get(cid)
            if n is not None and n.formula is not None:
                out.append(n.formula)
        return out
