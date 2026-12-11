import csv
import json
import statistics
from collections import Counter

from .config import (
    CHUNK_TOKENS, CONTEXT_TOKENS, EMBED_MODEL, EMBED_REV, FIXED_TOKENS, GREP_LIMIT, LIST_LIMIT,
    MAX_TOOLS, READ_LIMIT, REGEX_SECONDS, TOP_K, read_json, write_json,
)
from .experiment import (
    QUESTION_BY_ID, load_experiment, manual_reviews, navigation_route, run_id, strategy_count, used_tools,
)
from .tools import TOOL_SCHEMAS


def md_table(rows):
    def line(values):
        cells = [("—" if value is None else str(value)).replace("|", r"\|").replace("\n", " ")
                 for value in values]
        return "| " + " | ".join(cells) + " |"

    fields = list(rows[0])
    return "\n".join([line(fields), line(["---"] * len(fields)),
                      *(line(row[field] for field in fields) for row in rows)])


def resolve_reviews(paths, saved):
    auto_path = paths.results / "automatic_review.json"
    auto = read_json(auto_path) if auto_path.exists() else {}
    automatic = auto["reviews"] if auto.get("signature") == saved["signature"] else {}
    manual = manual_reviews(paths)
    ratings = []
    for row in saved["runs"]:
        key = run_id(row)
        override = manual.get(key, {})
        grade = (override.get("grade") or "").strip()
        support = (override.get("all_claims_supported") or "").strip().lower()
        if grade or support:
            question = QUESTION_BY_ID[row["qid"]]
            allowed = {"wrong", "correct_abstain"} if question["missing"] else {"full", "partial", "wrong"}
            if grade not in allowed or support not in {"true", "false"}:
                raise ValueError(f"{row['qid']} {row['mode']}: заполните оба поля ручной оценки.")
            rating = {"grade": grade, "all_claims_supported": support == "true",
                      "notes": override.get("notes", ""), "review_method": "ручная"}
        else:
            rating = {**automatic.get(key, {
                "grade": "unreviewed", "all_claims_supported": None, "notes": "",
            }), "review_method": "без оценки"}
            if rating["grade"] != "unreviewed":
                rating["review_method"] = "авто"
        ratings.append({"qid": row["qid"], "mode": row["mode"], **rating})
    return ratings


def trace_case(title, row):
    trace = []
    for action in row["trace"]:
        record = {key: action[key] for key in ("step", "tool", "args", "reason", "result", "ids")}
        record["positions"] = [
            {key: item[key] for key in ("path", "start", "end") if key in item}
            for item in action["items"][:4]
        ]
        if "error" in action:
            record["error"] = action["error"]
        trace.append(record)
    trace.append({"stop": row["stop_reason"], "reason": row.get("stop_detail", "")})
    excluded = [cid for cid in row["retrieved_ids"] if cid not in row["context_ids"]]
    cited = "\n".join(
        f"- [{source['id']} · строки {source['start']}–{source['end']}]({url})"
        for source in row["sources"] for url in source["urls"]
    )
    return (
        f"### {title} · {row['qid']}\n\n{row['question']}\n\n{row['answer']}\n\n{cited}\n\n"
        f"Статус **{row['status']}**, валидация **{row['validation']}**. "
        f"ID вне контекста: {', '.join(excluded) or '—'}.\n\n"
        + "~~~json\n" + json.dumps(trace, ensure_ascii=False, indent=2) + "\n~~~\n\n"
    )


def summarize(runs, ratings):
    result = []
    for mode in ("baseline", "agent"):
        matching = [row for row in runs if row["mode"] == mode]
        reviewed = [row for row in ratings if row["mode"] == mode]
        grades = Counter(row["grade"] for row in reviewed)
        tools = Counter()
        for row in matching:
            tools.update(row["tool_counts"])
        result.append({
            "Режим": mode, "Полных": grades["full"], "Частичных": grades["partial"],
            "Неверных": grades["wrong"], "Корректных отказов / 3": grades["correct_abstain"],
            "Без оценки": grades["unreviewed"],
            "Все факты подтверждены": sum(row["all_claims_supported"] is True for row in reviewed),
            "Медиана, с": round(statistics.median(row["seconds"] for row in matching), 3),
            "Вызовы LLM": sum(row["llm_calls"] for row in matching),
            **{tool: tools[tool] for tool in TOOL_SCHEMAS},
        })
    return result


def write_report(paths):
    split, saved = load_experiment(paths)
    runs = saved["runs"]
    ratings = resolve_reviews(paths, saved)
    write_json(paths.results / "final_review.json", ratings)
    table = []
    for row, rating in zip(runs, ratings, strict=True):
        details = {key: row[key] for key in ("qid", "mode", "status", "seconds", "llm_calls", "validation")}
        table.append({**details, **rating, "type": row["kind"],
                      "retrieved_ids": " ".join(row["retrieved_ids"]), "context_ids": " ".join(row["context_ids"]),
                      "source_ids": " ".join(row["source_ids"])})
    with (paths.results / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    demo_path = paths.results / "demos.json"
    demo_data = read_json(demo_path) if demo_path.exists() else {}
    demos = demo_data.get("demos", []) if demo_data.get("signature") == saved["signature"] else []
    agents = [row for row in runs if row["mode"] == "agent"]
    traces = agents + demos
    available = used_tools(traces)
    switched = next((row for row in traces if strategy_count(row) >= 2), None)
    simple = next((row for row in agents if row is not switched and row["qid"] == "Q10"
                   and row["status"] != "answered"), None)
    simple = simple or next((row for row in traces if row is not switched
                             and (strategy_count(row) == 1 or row["status"] != "answered")), None)
    nav = next((row for row in traces if navigation_route(row)), None)
    counts = split["chunk_counts"]
    llm = saved.get("llm")
    generation = (
        f"Модель генерации {llm['model']}, температура {llm['temperature']}, "
        f"тайм-аут {llm['timeout_seconds']} с, повторов до {llm['max_retries']}. "
        if llm else "Настройки генерации отсутствуют в сохранённом прогоне. "
    )
    methods = Counter(row["review_method"] for row in ratings)
    probes = [{
        "Проба": row["probe"], "Разбиение": row["mode"],
        "Покрыто / всего": f"{row['covered']} / {row['required']}",
        "Ранги опорных фраз": ", ".join(str(rank) if rank else "—" for rank in row["ranks"]),
    } for row in split["probes"]]
    fields = ("qid", "mode", "status", "grade", "all_claims_supported", "review_method",
              "seconds", "llm_calls", "validation")
    report = [
        "# Лабораторная работа № 2. Базовый и агентский RAG\n\n",
        "## Настройки\n\n",
        f"PostgreSQL 17, 13 официальных страниц. Энкодер {EMBED_MODEL}, ревизия {EMBED_REV}. "
        f"{generation}Векторный поиск и BM25 возвращают до {TOP_K} "
        f"фрагментов. Бюджет контекста {CONTEXT_TOKENS} токенов o200k_base. Лимит агента "
        f"{MAX_TOOLS} решений и вызовов инструментов плюс один финальный вызов LLM. "
        f"Grep возвращает до {GREP_LIMIT} совпадений, тайм-аут {REGEX_SECONDS} с. "
        f"Чтение возвращает до {READ_LIMIT} строк, листинг — до {LIST_LIMIT} элементов.\n\n",
        "[Список URL](sources.txt) · [Манифест](sources.json) · [Среда](environment.json) · "
        "[Контрольные вопросы](control_questions.json)\n\n",
        "## Сравнение разбиений\n\n",
        f"Фиксированное разбиение — до {FIXED_TOKENS} токенов, структурное — до {CHUNK_TOKENS}. "
        f"Число фрагментов: fixed — {counts['fixed']}, structured — {counts['structured']}.\n\n",
        md_table(probes) + "\n\n", split["reason"] + "\n\n",
        "[Выдача обоих индексов](indexes/split_comparison.json)\n\n",
        "## Сравнение режимов\n\n",
        f"Ручных оценок {methods['ручная']}, автоматических {methods['авто']}, "
        f"без оценки {methods['без оценки']}. Замеры включают поиск и генерацию. "
        "Подготовка индексов, прогрев энкодера, демонстрации и оценка проходят отдельно.\n\n",
        md_table(summarize(runs, ratings)) + "\n\n",
        md_table([{field: row[field] for field in fields} for row in table]) + "\n\n",
        "[Ответы и трассы](results/runs.json) · [Сверка цитат](results/review_packets.md) · "
        "[CSV](results/comparison.csv) · [Демонстрации](results/demos.json)\n\n",
        "## Трассы агента\n\n",
        f"Инструменты с успешной выдачей: {', '.join(sorted(available)) or '—'}.\n\n",
    ]
    for title, case in (
        ("Смена способа поиска", switched),
        ("Один способ поиска или остановка без полного ответа", simple),
        ("Переход list_dir → read_file", nav),
    ):
        if case is nav and (case is switched or case is simple) and title == "Переход list_dir → read_file" and nav:
            report.append(f"### {title}\n\nМаршрут виден в трассе {nav['qid']} выше.\n\n")
        else:
            report.append(trace_case(title, case) if case else f"### {title}\n\nВ трассах такого случая нет.\n\n")
    path = paths.root / "report.md"
    path.write_text("".join(report), encoding="utf-8")
    return path
