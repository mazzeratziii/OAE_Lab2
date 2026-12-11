import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from .config import EMBED_MODEL, EMBED_REV, PROJECT_ROOT, ProjectPaths, write_json
from .questions import QUESTIONS


def build_parser():
    parser = argparse.ArgumentParser(description="Лабораторная № 2 · RAG по PostgreSQL 17")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data",
                        help="каталог корпуса, индексов и результатов (по умолчанию data/ рядом с main.py)")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="скачать HTML и собрать Markdown-корпус")
    prepare.add_argument("--refresh", action="store_true", help="повторно скачать сохранённые страницы")
    commands.add_parser("index", help="построить и сравнить разбиения, сохранить векторные индексы и BM25")

    search = commands.add_parser("search", help="проверить поиск по корпусу без LLM")
    search.add_argument("query")
    search.add_argument("--tool", choices=("vector", "bm25", "grep"), default="vector")
    search.add_argument("--path", default=".", help="ограничить grep каталогом")
    search.add_argument("--regex", action="store_true", help="использовать регулярное выражение для grep")

    ask = commands.add_parser("ask", help="ответить на вопрос с указанием источников")
    question = ask.add_mutually_exclusive_group(required=True)
    question.add_argument("question", nargs="?", help="текст вопроса")
    question.add_argument("--qid", choices=[item["qid"] for item in QUESTIONS],
                          help="ID одного из 12 контрольных вопросов")
    ask.add_argument("--mode", choices=("baseline", "agent", "both"), default="both")
    ask.add_argument("--trace", action="store_true", help="показать журнал действий")
    ask.add_argument("--json", action="store_true", help="вывести полный результат в JSON")

    experiment = commands.add_parser("experiment", help="прогнать 12 вопросов в двух режимах")
    experiment.add_argument("--fresh", action="store_true", help="начать новый прогон")
    commands.add_parser("review", help="проверить ответы и цитаты с помощью LLM")
    commands.add_parser("report", help="сгенерировать Markdown-отчёт и CSV")
    return parser


def save_environment(paths):
    packages = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = [line.partition("==")[0] for line in packages if line and not line.startswith("#")]
    write_json(paths.root / "environment.json", {
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in names},
        "embedding_model": EMBED_MODEL, "embedding_revision": EMBED_REV,
    })


def show_result(result, trace=False):
    print(f"\n[{result['mode']}] {result['status']} · {result['seconds']:.3f} с")
    print(result["answer"])
    for source in result["sources"]:
        print(f"  {source['id']}  {source['path']}:{source['start']}-{source['end']}")
        for url in source["urls"]:
            print(f"    {url}")
    if result["validation"] not in {"ok", "empty_context"}:
        print(f"Валидация: {result['validation']} · {result['error']}")
    if trace:
        print(json.dumps({
            "trace": result["trace"], "stop_reason": result["stop_reason"],
            "stop_detail": result.get("stop_detail"), "retrieved_ids": result["retrieved_ids"],
            "context_ids": result["context_ids"],
        }, ensure_ascii=False, indent=2))


def execute(args, paths):
    if args.command == "prepare":
        from .corpus import prepare_corpus

        sources = prepare_corpus(paths, args.refresh)
        print(f"\nСохранено {len(sources)} страниц в {paths.corpus}")
        return 0

    if args.command == "index":
        from .retrieval import build_indices

        if not (paths.index / "sections.json").exists():
            raise ValueError("Сначала соберите корпус командой prepare.")
        comparison = build_indices(paths)
        save_environment(paths)
        print(comparison["reason"])
        print(paths.index / "split_comparison.json")
        return 0

    if args.command == "report":
        from .report import write_report

        print(write_report(paths))
        return 0

    if args.command == "review":
        from .llm_config import load_llm_settings
        from .rag import make_llm
        from .review import auto_review

        settings = load_llm_settings()
        auto_review(paths, make_llm(settings), settings)
        print(paths.results / "automatic_review.json")
        return 0

    from .retrieval import Retrieval

    if not (paths.index / "split_comparison.json").exists():
        raise ValueError("Сначала выполните prepare и index.")
    retrieval = Retrieval(paths)

    if args.command == "search":
        from .tools import CorpusTools

        if args.tool == "grep":
            tool, params = "grep_corpus", {"pattern": args.query, "path": args.path, "use_regex": args.regex}
        else:
            tool = "search_docs" if args.tool == "vector" else "search_fulltext"
            params = {"query": args.query}
        outcome = CorpusTools(retrieval).perform_tool(tool, params)
        print(json.dumps(outcome, ensure_ascii=False, indent=2))
        return int(outcome["result"] == "error")

    from .llm_config import load_llm_settings
    from .rag import RagAssistant, make_llm

    settings = load_llm_settings()
    assistant = RagAssistant(retrieval, make_llm(settings), settings)
    if args.command == "experiment":
        from .experiment import experiment

        experiment(assistant, fresh=args.fresh)
        print(paths.results / "runs.json")
        return 0

    text = args.question if args.question is not None else next(
        item["question"] for item in QUESTIONS if item["qid"] == args.qid
    )
    if not text.strip():
        raise ValueError("Введите непустой вопрос.")
    results = []
    if args.mode in {"baseline", "both"}:
        results.append(assistant.run_baseline(text))
    if args.mode in {"agent", "both"}:
        results.append(assistant.run_agent(text))
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for result in results:
            show_result(result, args.trace)
    return int(any(
        result["validation"] not in {"ok", "empty_context"}
        or result["stop_reason"] in {"planner_error", "planner_validation_error"}
        for result in results
    ))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return execute(args, ProjectPaths(args.data_dir))
    except ModuleNotFoundError as exc:
        print(f"Не найден модуль {exc.name}. Установите зависимости из requirements.txt.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nРабота прервана. Сохранённые прогоны доступны в results/.", file=sys.stderr)
        return 130
    return 1
