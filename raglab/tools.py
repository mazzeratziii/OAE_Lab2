from pathlib import Path
from time import perf_counter
from typing import Annotated

import regex as re
from pydantic import Field

from .config import GREP_LIMIT, LIST_LIMIT, READ_LIMIT, REGEX_SECONDS
from .schemas import StrictModel


Query = Annotated[str, Field(min_length=1, max_length=400)]


PathArg = Annotated[str, Field(max_length=220)]


LineNo = Annotated[int, Field(ge=1)]


Pattern = Annotated[str, Field(min_length=1, max_length=160)]


class QueryArgs(StrictModel):
    query: Query


class ListArgs(StrictModel):
    path: PathArg = "."


class GrepArgs(StrictModel):
    path: PathArg = "."
    pattern: Pattern
    use_regex: bool = False


class ReadArgs(StrictModel):
    path: PathArg
    start: LineNo = 1
    end: LineNo | None = None


def evidence_payload(hits):
    return {"ids": [row["id"] for row in hits], "items": [
        {"id": row["id"], "path": row["path"], "start": row["start"], "end": row["end"],
         "snippet": row["text"][:460], "score": row["score"], "urls": row["urls"]} for row in hits
    ]}


TOOL_SCHEMAS = {
    "search_docs": QueryArgs, "search_fulltext": QueryArgs, "grep_corpus": GrepArgs,
    "list_dir": ListArgs, "read_file": ReadArgs,
}


class CorpusTools:
    def __init__(self, retrieval):
        self.retrieval = retrieval

    def inside_corpus(self, path, directory):
        base = self.retrieval.paths.corpus.resolve()
        target = (base / path).resolve()
        if Path(path).is_absolute() or not target.is_relative_to(base):
            raise ValueError("Путь должен оставаться внутри корпуса.")
        if directory and not target.is_dir():
            raise ValueError("Каталог не найден.")
        if not directory and (not target.is_file() or target.relative_to(base).as_posix() not in self.retrieval.lines):
            raise ValueError("Markdown-файл не найден.")
        return target


    def grep_corpus(self, pattern, path=".", use_regex=False):
        if not pattern.strip():
            raise ValueError("Пустой шаблон.")
        folder = self.inside_corpus(path, directory=True).relative_to(self.retrieval.paths.corpus.resolve())
        compiled = re.compile(pattern if use_regex else re.escape(pattern), re.IGNORECASE)
        started = perf_counter()
        items = []
        for relpath, lines in sorted(self.retrieval.lines.items()):
            if not Path(relpath).is_relative_to(folder):
                continue
            for line_num, line in enumerate(lines, 1):
                remaining = REGEX_SECONDS - (perf_counter() - started)
                if remaining <= 0:
                    raise TimeoutError("Превышено время поиска по шаблону.")
                match = compiled.search(line, timeout=remaining)
                if match:
                    items.append({
                        "path": relpath, "start": line_num, "end": line_num, "text": line,
                        "ids": self.retrieval.overlapping_ids(relpath, line_num, line_num),
                    })
                    if len(items) >= GREP_LIMIT:
                        return items
        return items


    def list_dir(self, path="."):
        directory = self.inside_corpus(path, directory=True)
        return [
            {"path": entry.relative_to(self.retrieval.paths.corpus.resolve()).as_posix(),
             "type": "directory" if entry.is_dir() else "file"}
            for entry in sorted(directory.iterdir(), key=lambda entry: (entry.is_file(), entry.name))
        ][:LIST_LIMIT]


    def read_file(self, path, start=1, end=None):
        target = self.inside_corpus(path, directory=False)
        relpath = target.relative_to(self.retrieval.paths.corpus.resolve()).as_posix()
        lines = self.retrieval.lines[relpath]
        if start > len(lines) or (end is not None and end < start):
            raise ValueError("Недопустимый диапазон строк.")
        stop = min(end if end is not None else len(lines), len(lines), start + READ_LIMIT - 1)
        return {
            "path": relpath, "start": start, "end": stop, "line_count": len(lines),
            "text": "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, stop + 1)),
            "ids": self.retrieval.overlapping_ids(relpath, start, stop),
        }


    def perform_tool(self, tool, args):
        trace = {"tool": tool, "args": args, "ids": [], "items": []}
        try:
            params = TOOL_SCHEMAS[tool].model_validate(args).model_dump()
            if tool in {"search_docs", "search_fulltext"}:
                if not params["query"].strip():
                    raise ValueError("Пустой поисковый запрос.")
                search = self.retrieval.search_docs if tool == "search_docs" else self.retrieval.search_fulltext
                trace.update(evidence_payload(search(**params)))
            elif tool == "grep_corpus":
                trace["items"] = self.grep_corpus(**params)
                trace["ids"] = list(dict.fromkeys(cid for match in trace["items"] for cid in match["ids"]))
            elif tool == "list_dir":
                trace["items"] = self.list_dir(**params)
            elif tool == "read_file":
                item = self.read_file(**params)
                trace["items"], trace["ids"] = [item], item["ids"]
            trace["result"] = "ok" if trace["items"] else "empty"
        except (ValueError, KeyError, OSError, RuntimeError, re.error, TimeoutError) as exc:
            trace["result"] = "error"
            trace["error"] = str(exc).splitlines()[0][:300] or type(exc).__name__
        return trace
