import csv
import hashlib
import json
import textwrap

from .config import (
    CONTEXT_TOKENS, EMBED_REV, GREP_LIMIT, LIST_LIMIT, MAX_TOOLS, READ_LIMIT,
    REGEX_SECONDS, TOP_K, read_json, write_json,
)
from .questions import QUESTIONS


QUESTION_BY_ID = {question["qid"]: question for question in QUESTIONS}
REVIEW_COLUMNS = ("signature", "qid", "mode", "grade", "all_claims_supported", "notes")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def run_id(row):
    relevant = {key: row[key] for key in ("qid", "mode", "status", "answer", "source_ids")}
    return fingerprint(relevant)


def successful(row):
    return (
        row["validation"] in {"ok", "empty_context"}
        and row["stop_reason"] not in {"planner_error", "planner_validation_error"}
    )


def used_tools(results):
    return {entry["tool"] for row in results for entry in row["trace"]
            if entry["result"] == "ok"}


def navigation_route(row):
    listed = set()
    for entry in row["trace"]:
        if entry["result"] != "ok":
            continue
        if entry["tool"] == "list_dir":
            listed.update(item["path"] for item in entry["items"] if item["type"] == "file")
        if entry["tool"] == "read_file" and entry["items"][0]["path"] in listed:
            return True
    return False


def strategy_count(row):
    return len({
        "navigation" if entry["tool"] in {"list_dir", "read_file"} else entry["tool"]
        for entry in row["trace"] if entry["result"] == "ok"
    })


def run_demos(rag, agent_runs):
    demos = []

    def add(qid, question, guidance):
        demos.append({"qid": qid, **rag.run_agent(question, guidance)})

    if not any(navigation_route(row) for row in agent_runs):
        add("DEMO-NAV", "Что означает EXPLAIN ANALYZE и исполняется ли запрос?",
            "Сначала вызови list_dir для docs/query-plans. Затем открой найденный файл через read_file. "
            "Если нужный раздел дальше, уточни строки через grep_corpus и прочитай их.")
    for tool, question, guidance in [
        ("search_docs", "Как вернуть данные из индекса без чтения строк?", "Начни с search_docs."),
        ("search_fulltext", "Что в плане означают BitmapAnd и Bitmap Index Scan?",
         "Вызови search_fulltext со словами BitmapAnd Bitmap Index Scan."),
        ("grep_corpus", "Что значит Incremental Sort?",
         "Используй grep_corpus для совпадения Incremental Sort в docs/query-plans."),
    ]:
        if tool not in used_tools(agent_runs + demos):
            add(f"DEMO-{tool}", question, guidance)
    if not any(strategy_count(row) >= 2 for row in agent_runs + demos):
        add("DEMO-SWITCH", "Как видно в плане, что сортируется только оставшаяся часть ключей?",
            "Найди название узла векторным поиском. Затем найди его точное имя через grep_corpus.")
    if not any(strategy_count(row) <= 1 or row["status"] != "answered" for row in agent_runs + demos):
        add("DEMO-LIMITS", "Какую задержку показал запрос на моём сервере вчера?",
            "Остановись, если для ответа нужны замеры, которых нет в документации.")
    return demos


def experiment(rag, fresh=False):
    from .rag import answer_prompt, planner_prompt

    retrieval = rag.retrieval
    paths = retrieval.paths
    signature = fingerprint({
        "index": retrieval.comparison, "questions": QUESTIONS,
        "llm": rag.llm_parameters, "encoder": EMBED_REV, "settings": [
            TOP_K, CONTEXT_TOKENS, MAX_TOOLS, GREP_LIMIT, READ_LIMIT, LIST_LIMIT, REGEX_SECONDS,
        ],
        "answer_prompt": str(answer_prompt), "planner_prompt": str(planner_prompt),
    })
    path = paths.results / "runs.json"
    saved = read_json(path) if path.exists() and not fresh else {}
    if saved.get("signature") != signature:
        saved = {}
    prior = {(row["qid"], row["mode"]): row for row in saved.get("runs", [])}
    runs = [row for row in prior.values() if successful(row)]

    def checkpoint():
        write_json(path, {
            "signature": signature, "index_signature": retrieval.comparison["corpus_signature"],
            "llm": rag.llm_parameters, "runs": runs,
        })

    if len(runs) < 2 * len(QUESTIONS):
        retrieval.encoder.encode("query: warm-up", normalize_embeddings=True)
    had_updates = False
    fatal_errors = {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "RateLimitError"}
    for i, question in enumerate(QUESTIONS, 1):
        modes = ("baseline", "agent") if i % 2 else ("agent", "baseline")
        for mode in modes:
            previous = prior.get((question["qid"], mode))
            if previous is not None and successful(previous):
                continue
            runner = rag.run_baseline if mode == "baseline" else rag.run_agent
            result = runner(question["question"])
            if result.get("error") in fatal_errors or result.get("stop_detail") in fatal_errors:
                raise ValueError(f"OpenAI: {result.get('error') or result['stop_detail']}. "
                                 "После устранения ошибки повторите experiment.")
            row = {**result, "qid": question["qid"], "kind": question["kind"]}
            runs.append(row)
            had_updates = True
            checkpoint()
            print(row["qid"], mode, row["status"], row["validation"], f"{row['seconds']:.2f} с", flush=True)

    runs.sort(key=lambda row: (row["qid"], row["mode"]))
    checkpoint()
    demo_path = paths.results / "demos.json"
    old_demos = read_json(demo_path) if demo_path.exists() and not fresh else {}
    if old_demos.get("signature") != signature or had_updates:
        agent_runs = [row for row in runs if row["mode"] == "agent"]
        write_json(demo_path, {"signature": signature, "demos": run_demos(rag, agent_runs)})
    prepare_review_files(paths, runs, retrieval.by_id)
    return runs


def load_experiment(paths):
    split = read_json(paths.index / "split_comparison.json")
    saved = read_json(paths.results / "runs.json")
    runs = saved["runs"]
    if saved["index_signature"] != split["corpus_signature"] or len(runs) != 2 * len(QUESTIONS):
        raise ValueError("Для текущего индекса нужен завершённый эксперимент. Запустите experiment.")
    return split, saved


def manual_reviews(paths):
    path = paths.results / "manual_review.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["signature"]: row for row in csv.DictReader(stream)}


def prepare_review_files(paths, runs, by_id, automatic=None):
    automatic = automatic or {}
    previous = manual_reviews(paths)
    with (paths.results / "manual_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for row in runs:
            key = run_id(row)
            writer.writerow(previous.get(key, {"signature": key, "qid": row["qid"], "mode": row["mode"]}))

    blocks = []
    for row in runs:
        question = QUESTION_BY_ID[row["qid"]]
        expected = "\n".join(f"- {fact}" for fact in question["expected_facts"]) or question["missing"]
        refs = "\n".join(f"- <{url}>" for url in question["expected_sources"])
        blocks.append(
            f"## {row['qid']} · {row['mode']}\n\n{row['question']}\n\n"
            f"Ожидание\n\n{expected}\n\n{refs}\n\nОтвет\n\n{row['answer']}\n\n"
        )
        review = automatic.get(run_id(row))
        if review:
            blocks.append(f"Автооценка **{review['grade']}** · {review['notes']}\n\n")
        for source in row["sources"]:
            chunk = by_id[source["id"]]
            links = " · ".join(f"<{url}>" for url in source["urls"])
            blocks.append(f"**{source['id']}** · {source['path']}:{source['start']}–{source['end']}"
                          f" · {links}\n\n" + textwrap.indent(chunk["text"], "    ") + "\n\n")
    (paths.results / "review_packets.md").write_text("".join(blocks), encoding="utf-8")
