# -*- coding: utf-8 -*-
"""CLI reasoning-graph.

Команды:
    python -m rgraph run   --scenario scenarios/inflation.json [--trace out.json]
    python -m rgraph run   --scenario заметка.txt   # текст -> парсер -> движок
    python -m rgraph parse file.txt|--json          # показать разбор файла/текста
    python -m rgraph demo  [inflation|contradiction]
    python -m rgraph check "A -> B; A" "B"          -- проверка следования
    python -m rgraph check "∀x (P(x)->Q(x)); ∀x (Q(x)->R(x))" "∀x (P(x)->R(x))"
    python -m rgraph selftest                        — встроенные проверки
    python -m rgraph scenarios                       — список сценариев

База знаний (RAG) и объяснения на человеческом языке:
    python -m rgraph rag ingest [файлы...] [--reset] [--no-memory]
    python -m rgraph rag search "как работает откат" [-k 5]
    python -m rgraph rag stats
    python -m rgraph ask "что означает статус ∅?" [--mode engine|docs] [-k 6]
    python -m rgraph how "зачем нужен Арбитр"        # = ask --mode engine
    python -m rgraph explain out/trace_inflation.json [--question "..."]
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .scenarios import load_scenario, available_scenarios, SCENARIO_DIR
from .engine import Engine
from .reporting import console_report, write_json_trace
from .parser import parse_file, describe_scenario


def _load_any(path: str) -> dict:
    """Сценарий из JSON или из текстового файла (.txt/.md/.docx) через парсер."""
    if path.lower().endswith((".txt", ".md", ".markdown", ".docx")):
        return parse_file(path)
    return load_scenario(path)


def cmd_run(args) -> int:
    try:
        scenario = _load_any(args.scenario)
    except (OSError, ValueError) as e:
        # FileNotFoundError/JSONDecodeError/ParseError — ошибка пользователя,
        # а не падение: короткое сообщение вместо трейсбека
        print(f"Не удалось загрузить сценарий: {args.scenario}\n  {e}")
        return 1
    engine = Engine(scenario, max_iter=args.max_iter, verbose=not args.quiet)
    result = engine.run()
    if args.trace:
        path = write_json_trace(result, args.trace)
        print(f"\nJSON-трейс сохранён: {path}")
    console_report(result, show_graph=args.graph)
    return 0


def cmd_demo(args) -> int:
    name = args.name or "inflation"
    try:
        scenario = load_scenario(name)
    except (OSError, ValueError) as e:
        print(f"Не удалось загрузить сценарий: {name}\n  {e}")
        return 1
    engine = Engine(scenario, verbose=True)
    result = engine.run()
    trace = f"out/trace_{name}.json"
    path = write_json_trace(result, trace)
    console_report(result, show_graph=args.graph)
    print(f"JSON-трейс сохранён: {path}")
    return 0


def cmd_check(args) -> int:
    from .logic import parse_all, parse, propositional, predicates
    from .logic.predicates import DomainMap

    premises = parse_all(args.premises)
    conclusion = parse(args.conclusion)
    domain_map: DomainMap = {}
    if args.domain:
        for part in args.domain.split(","):
            if ":" in part:
                var, vals = part.split(":", 1)
                domain_map[var.strip()] = [v.strip() for v in vals.split("+") if v.strip()]
            else:
                domain_map.setdefault("x", []).append(part.strip())

    has_quantifiers = any(
        type(f).__name__ in ("ForAll", "Exists") for f in premises + [conclusion]
    )
    if has_quantifiers:
        res = predicates.entailment_q(premises, conclusion, domain_map)
    else:
        res = propositional.entailment(premises, conclusion)

    print("Посылки:")
    for p in premises:
        print(f"  {p}")
    print(f"Заключение: {conclusion}")
    if res.entailed is True:
        print(f"ВЕРДИКТ: посылки |= заключение  ({res.message})")
        if res.core:
            print(f"Минимальное невыполнимое ядро ({len(res.core)} дизъюнкт(ов)):")
            for c in res.core:
                print(f"  {sorted(c)}")
        return 0
    if res.entailed is False:
        print(f"ВЕРДИКТ: посылки НЕ влекут заключение  ({res.message})")
        if res.counterexample:
            print("Контрпример:", {k: int(v) for k, v in res.counterexample.items()})
        return 1
    print("ВЕРДИКТ: неизвестно (лимит вычислений)")
    return 2


def cmd_parse(args) -> int:
    """Показать, что парсер распознал в файле/тексте (без прогона)."""
    from .parser import parse_text

    raw = args.source
    if raw == "-":
        raw = sys.stdin.read()
        scenario = parse_text(raw, name="stdin")
    elif raw.lower().endswith((".txt", ".md", ".markdown", ".docx", ".json")):
        scenario = parse_file(raw)
    else:
        scenario = parse_text(raw)
    if args.json:
        print(json.dumps(scenario, ensure_ascii=False, indent=2))
    else:
        print(describe_scenario(scenario))
    return 0


def cmd_selftest(args) -> int:
    from .logic import parse, propositional as pp, predicates as pr

    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    print("Алгебра высказываний:")
    check("modus ponens — тавтология", pp.tautology(parse("((A->B) & A) -> B")))
    check("modus tollens — тавтология", pp.tautology(parse("((A->B) & ¬B) -> ¬A")))
    check("контрапозиция — тавтология", pp.tautology(parse("(A->B) <-> (¬B->¬A)")))
    check("де Морган — тавтология", pp.tautology(parse("¬(A & B) <-> (¬A | ¬B)")))
    check("A|B |= B — ложно, есть контрпример",
          pp.entailment([parse("A | B")], parse("B")).entailed is False)
    check("транзитивность импликации", pp.entailment(
        [parse("W->C"), parse("C->I")], parse("W->I")).ok)

    print("Логика предикатов:")
    check("силлогизм с ∀", pr.check_syllogism("WageGrowth", "CostGrowth",
                                              "Inflation", ["e1", "e2"]).ok)
    check("∀P ⊬ ∃Q", pr.entailment_q(
        [parse("∀x P(x)")], parse("∃x Q(x)"), {"x": ["e1"]}).entailed is False)

    print("Граф и агенты:")
    from .graph import ReasoningGraph, Node, DeltaGraph
    from .agents.critic import Critic

    g = ReasoningGraph()
    g.add_node(Node(id="P1", type="Claim", text="x"))
    cp = g.checkpoint()
    g.add_node(Node(id="P2", type="Claim", text="y"))
    g.rollback(cp)
    check("откат стирает узлы после чекпоинта", "P2" not in g.nodes)

    d = DeltaGraph()
    d.nodes.append(Node(id="P1", type="Claim", text="утверждение",
                        sources=["S1"]))
    d.nodes.append(Node(id="S1", type="Source", meta={"reliability": 0.3, "bias": "high"}))
    v = Critic().validate(ReasoningGraph(), d)
    check("Критик ловит source_bias",
          not v.ok and any(c.kind == "source_bias" for c in v.critiques))

    print()
    print("SELFTEST:", "OK" if ok else "ЕСТЬ ОШИБКИ")
    return 0 if ok else 1


def cmd_scenarios(args) -> int:
    print("Доступные сценарии:")
    for name in available_scenarios():
        print(f"  {name}")
    print(f"Каталог сценариев: {SCENARIO_DIR}")
    return 0


# ---------------------------------------------------------------------------
# RAG и объяснения на человеческом языке
# ---------------------------------------------------------------------------


def cmd_rag(args) -> int:
    from .rag import RagStore

    store = RagStore()
    if args.action == "stats":
        st = store.stats()
        print(f"Чанков: {st['chunks']}; backend: {st['backend']}"
              + (f"; embedder: {st['embedder']}" if st["embedder"] else
                 "; эмбеддинги не настроены (TF-IDF фолбэк)"))
        print("По типам:", ", ".join(f"{k}={v}"
                                     for k, v in sorted(st["kinds"].items()))
              or "—")
        print("Источники:")
        for s in st["sources"]:
            print(f"  - {s}")
        print(f"Файл индекса: {st['path']}")
        return 0
    if args.action == "search":
        if not args.query:
            print("Укажите запрос: rgraph rag search «запрос»")
            return 1
        hits = store.search(args.query, k=args.k)
        if not hits:
            print("Ничего не найдено. Индексация: rgraph rag ingest")
            return 1
        for i, h in enumerate(hits, 1):
            print(f"[{i}] score={h['score']} kind={h['kind']} "
                  f"source={h['source']}")
            print("   " + h["text"][:280].replace("\n", " "))
        return 0
    # ingest
    if args.reset:
        store.clear()
        print("Индекс очищен.")
    extra = list(args.files or [])
    if args.query:
        # позиционные аргументы: query стоит ПЕРЕД files, поэтому
        # «rag ingest a.txt b.txt» даёт query="a.txt" — это первый файл
        # индексации, а не запрос; иначе он молча не попадает в индекс
        extra.insert(0, args.query)
    report = store.ingest_defaults(extra_paths=extra,
                                   include_memory=not args.no_memory)
    total = sum(report.values())
    print(f"Проиндексировано новых чанков: {total}")
    for src, n in sorted(report.items()):
        print(f"  {n:>4}  {src}")
    return 0


def cmd_ask(args) -> int:
    from . import explain as ex

    print(ex.ask(args.question, mode=args.mode, k=args.k))
    return 0


def cmd_how(args) -> int:
    from . import explain as ex

    print(ex.explain_engine(args.topic))
    return 0


def cmd_explain(args) -> int:
    from . import explain as ex

    try:
        print(ex.explain_trace(args.trace, question=args.question or ""))
    except FileNotFoundError as e:
        print(e)
        return 1
    except (ValueError, UnicodeDecodeError, OSError) as e:
        # битый/усечённый трейс (JSONDecodeError ⊂ ValueError): запись могла
        # оборваться — короткое сообщение вместо трейсбека
        print(f"Трейс повреждён или не читается: {args.trace}\n  {e}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rgraph",
        description="Версионный граф рассуждений: Генератор / Критик / Арбитр",
    )
    p.add_argument("--version", action="version", version=f"rgraph {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="запустить сценарий рассуждения")
    run.add_argument("--scenario", required=True,
                     help="путь/имя сценария JSON или текстовый файл .txt/.md/.docx")
    run.add_argument("--trace", help="куда сохранить JSON-трейс")
    run.add_argument("--max-iter", type=int, default=16)
    run.add_argument("--graph", action="store_true", help="показать узлы/рёбра в отчёте")
    run.add_argument("--quiet", action="store_true", help="без пошагового лога")
    run.set_defaults(func=cmd_run)

    demo = sub.add_parser("demo", help="встроенное демо (инфляция)")
    demo.add_argument("name", nargs="?", default="inflation",
                      help="имя сценария: inflation | contradiction")
    demo.add_argument("--graph", action="store_true")
    demo.set_defaults(func=cmd_demo)

    chk = sub.add_parser("check", help="проверить следование посылок из заключения")
    chk.add_argument("premises", help="посылки через ';' (пример: \"A->B; A\")")
    chk.add_argument("conclusion", help="заключение")
    chk.add_argument("--domain", help="домены: \"x:e1+e2, y:a+b\"")
    chk.set_defaults(func=cmd_check)

    parse_p = sub.add_parser(
        "parse", help="показать разбор файла/текста в сценарий (без прогона)")
    parse_p.add_argument("source",
                         help="путь к файлу (.txt/.md/.docx/.json), текст или '-' (stdin)")
    parse_p.add_argument("--json", action="store_true",
                         help="вывести полный JSON сценария")
    parse_p.set_defaults(func=cmd_parse)

    st = sub.add_parser("selftest", help="встроенные проверки логики и агентов")
    st.set_defaults(func=cmd_selftest)

    sc = sub.add_parser("scenarios", help="список доступных сценариев")
    sc.set_defaults(func=cmd_scenarios)

    rag = sub.add_parser("rag", help="база знаний проекта: индексация и поиск")
    rag.add_argument("action", choices=["ingest", "search", "stats"],
                     help="ingest — проиндексировать, search — найти, stats — состояние")
    rag.add_argument("query", nargs="?", default="",
                     help="поисковый запрос (для search)")
    rag.add_argument("files", nargs="*", default=[],
                     help="файлы для индексации (для ingest, сверх стандартных)")
    rag.add_argument("-k", type=int, default=5, help="сколько чанков показать")
    rag.add_argument("--reset", action="store_true",
                     help="очистить индекс перед индексацией")
    rag.add_argument("--no-memory", action="store_true",
                     help="не индексировать память вводных")
    rag.set_defaults(func=cmd_rag)

    ask = sub.add_parser(
        "ask", help="ответ на вопрос по базе знаний (RAG) на человеческом языке")
    ask.add_argument("question", help="вопрос в кавычках")
    ask.add_argument("--mode", choices=["docs", "engine"], default="docs",
                     help="docs — по документам; engine — как устроен движок")
    ask.add_argument("-k", type=int, default=6, help="сколько фрагментов искать")
    ask.set_defaults(func=cmd_ask)

    how = sub.add_parser(
        "how", help="как устроен движок/рассуждение (= ask --mode engine)")
    how.add_argument("topic", nargs="?", default="",
                     help="тема: «откат», «Арбитр», «статус ∅»…")
    how.set_defaults(func=cmd_how)

    expl = sub.add_parser(
        "explain", help="человеческое объяснение прогона по JSON-трейсу")
    expl.add_argument("trace", help="путь к трейсу (out/trace_*.json)")
    expl.add_argument("--question", default="",
                      help="задать к прогону уточняющий вопрос (нужен LLM)")
    expl.set_defaults(func=cmd_explain)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
