import hashlib
import json
from collections import defaultdict

import numpy as np
import regex as re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .config import (
    CHUNK_TOKENS, EMBED_MODEL, EMBED_REV, FIXED_TOKENS, PAGES, TOP_K,
    ProjectPaths, read_json, write_json,
)

FENCE = "~" * 4


def structural_units(lines, start, end):
    """Абзацы, заголовки и целые блоки SQL/плана."""
    i = start
    while i <= end:
        j = i
        line = lines[i - 1]
        if line.strip() == FENCE:
            j += 1
            while j <= end and lines[j - 1].strip() != FENCE:
                j += 1
            j = min(j, end)
        elif line.strip() and not line.startswith("#"):
            while (j < end and lines[j].strip() and not lines[j].startswith("#")
                   and lines[j].strip() != FENCE):
                j += 1
        yield i, j
        i = j + 1


def pack_ranges(embed_tokens, lines, units, budget):
    def size(start, end):
        return embed_tokens("\n".join(lines[start - 1:end]))

    start = end = None
    for first, last in units:
        pieces = [(first, last)] if size(first, last) <= budget else [
            (i, i) for i in range(first, last + 1)
        ]
        for left, right in pieces:
            if size(left, right) > budget:
                raise ValueError(f"Строка {left} длиннее лимита {budget} токенов.")
            if start is not None and size(start, right) > budget:
                if any(line.strip() for line in lines[start - 1:end]):
                    yield start, end
                start = None
            if start is None:
                start = left
            end = right
    if start is not None and any(line.strip() for line in lines[start - 1:end]):
        yield start, end


def make_encoder(paths: ProjectPaths):
    encoder = SentenceTransformer(
        EMBED_MODEL, revision=EMBED_REV, trust_remote_code=False,
        cache_folder=str(paths.root / "model_cache"),
    )
    encoder.max_seq_length = 512
    return encoder


def load_texts(paths: ProjectPaths, sections):
    return {
        path: (paths.corpus / path).read_text(encoding="utf-8").splitlines()
        for path in sections
    }


class IndexBuilder:
    def __init__(self, paths: ProjectPaths):
        self.paths = paths
        self.sections = read_json(paths.index / "sections.json")
        self.lines = load_texts(paths, self.sections)
        self.encoder = make_encoder(paths)

    def embed_tokens(self, text):
        return len(self.encoder.tokenizer.encode(text, add_special_tokens=False, verbose=False))


    def choose_ranges(self, path, mode):
        lines = self.lines[path]
        if mode == "fixed":
            return list(pack_ranges(self.embed_tokens, lines, ((i, i) for i in range(1, len(lines) + 1)), FIXED_TOKENS))
        return [
            (start, end)
            for section in self.sections[path]
            for start, end in pack_ranges(
                self.embed_tokens, lines, structural_units(lines, section["start"], section["end"]), CHUNK_TOKENS
            )
        ]


    def build_chunks(self, mode):
        rows = []
        for path, lines in self.lines.items():
            for start, end in self.choose_ranges(path, mode):
                sections = [section for section in self.sections[path]
                            if section["start"] <= end and section["end"] >= start]
                body = "\n".join(lines[start - 1:end])
                key = f"{mode}|{path}|{start}|{end}|{body}"
                rows.append({
                    "id": f"{mode[0]}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}",
                    "path": path, "start": start, "end": end, "text": body,
                    "source_type": "documentation",
                    "title": " / ".join(dict.fromkeys(section["title"] for section in sections)),
                    "urls": list(dict.fromkeys(section["url"] for section in sections)),
                })
        assert len(rows) == len({row["id"] for row in rows})
        return rows


    def build_vector_index(self, mode):
        rows = self.build_chunks(mode)
        passages = [f"passage: {row['title']}\n{row['text']}" for row in rows]
        assert all(self.embed_tokens(passage) + 2 <= self.encoder.max_seq_length for passage in passages)
        matrix = self.encoder.encode(passages, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        write_json(self.paths.index / f"{mode}.json", rows)
        np.save(self.paths.index / f"{mode}.npy", np.asarray(matrix, dtype=np.float32))


def load_vector_index(paths: ProjectPaths, mode):
    rows = read_json(paths.index / f"{mode}.json")
    matrix = np.load(paths.index / f"{mode}.npy", allow_pickle=False)
    if matrix.ndim != 2 or len(rows) != len(matrix):
        raise ValueError(f"Векторный индекс {mode} повреждён. Повторите команду index.")
    return rows, matrix


def vector_search(encoder, query, vector_index):
    rows, matrix = vector_index
    vector = encoder.encode("query: " + query, normalize_embeddings=True)
    scores = matrix @ vector
    indices = np.argsort(-scores, kind="stable")[:TOP_K]
    return [dict(rows[i], score=round(float(scores[i]), 5)) for i in indices]


PROBES = [
    ("Как запросить другой метод построения индекса вместо стандартного?",
     [("indexes-types", "followed by the index type name")]),
    ("Что позволяет проверить видимость данных, не обращаясь ко всей строке в куче?",
     [("indexes-index-only-scans", "visibility map bit")]),
    ("Как проверить, что сортировку выполнил сам индекс и сработало раннее ограничение числа строк?",
     [("indexes-ordering", "without scanning the remainder"),
      ("using-explain", "no extra sorting step")]),
]


def normalized(text):
    return re.sub(r"\s+", " ", text.replace(chr(96), "")).casefold()


def words(text):
    return re.findall(r"[\p{L}\p{N}_]+", text.casefold())


def compare_splits(encoder, lines, indices):
    probe_records = []


    for number, (question, targets) in enumerate(PROBES, 1):
        for slug, phrase in targets:
            assert normalized(phrase) in normalized("\n".join(lines[PAGES[slug]])), (slug, phrase)
        for mode, index in indices.items():
            hits = vector_search(encoder, question, index)
            ranks = [
                next((rank for rank, hit in enumerate(hits, 1)
                      if hit["path"] == PAGES[slug] and normalized(phrase) in normalized(hit["text"])), None)
                for slug, phrase in targets
            ]
            probe_records.append({
                "probe": number, "question": question, "mode": mode,
                "targets": targets, "ranks": ranks, "covered": sum(rank is not None for rank in ranks),
                "required": len(targets),
                "hits": [{"id": hit["id"], "score": hit["score"], "path": hit["path"],
                          "start": hit["start"], "end": hit["end"], "urls": hit["urls"]} for hit in hits],
            })


    def probe_key(mode):
        rows = [row for row in probe_records if row["mode"] == mode]
        ranks = [rank for row in rows for rank in row["ranks"] if rank is not None]
        return len(ranks), sum(1 / rank for rank in ranks), mode == "structured"

    selected = max(indices, key=probe_key)
    reason = (
        f"Выбрано разбиение {selected}. Критерии по порядку: число найденных опорных фраз "
        f"в top-{TOP_K}, сумма обратных рангов, сохранение границ разделов при ничьей. "
        f"fixed: {probe_key('fixed')[:2]}; structured: {probe_key('structured')[:2]}."
    )
    return {
        "k": TOP_K, "selected": selected, "reason": reason, "probes": probe_records,
        "chunk_counts": {mode: len(index[0]) for mode, index in indices.items()},
    }


def corpus_signature(paths: ProjectPaths, sections):
    hashes = {
        path: hashlib.sha256((paths.corpus / path).read_bytes()).hexdigest()
        for path in sections
    }
    return hashlib.sha256(json.dumps([sections, hashes], sort_keys=True).encode()).hexdigest()


def build_indices(paths: ProjectPaths):
    builder = IndexBuilder(paths)
    indices = {}
    for mode in ("fixed", "structured"):
        builder.build_vector_index(mode)
        indices[mode] = load_vector_index(paths, mode)
    comparison = compare_splits(builder.encoder, builder.lines, indices)
    urls_by_path = {path: {section["url"] for section in sections} for path, sections in builder.sections.items()}
    for rows, _ in indices.values():
        for row in rows:
            local = "\n".join(builder.lines[row["path"]][row["start"] - 1:row["end"]])
            if local != row["text"] or not row["urls"] or not set(row["urls"]) <= urls_by_path[row["path"]]:
                raise ValueError(f"Некорректные метаданные фрагмента {row['id']}.")

    selected = comparison["selected"]
    chunks = indices[selected][0]
    bm25 = BM25Okapi([words(row["title"] + " " + row["text"]) for row in chunks])
    write_json(paths.index / "bm25.json", {
        "mode": selected, "ids": [row["id"] for row in chunks], "state": vars(bm25),
    })
    comparison["corpus_signature"] = corpus_signature(paths, builder.sections)
    write_json(paths.index / "split_comparison.json", comparison)
    return comparison


class Retrieval:
    def __init__(self, paths: ProjectPaths):
        self.paths = paths
        self.comparison = read_json(paths.index / "split_comparison.json")
        sections = read_json(paths.index / "sections.json")
        if self.comparison["corpus_signature"] != corpus_signature(paths, sections):
            raise ValueError("Корпус изменился после индексации. Повторите команду index.")
        self.lines = load_texts(paths, sections)
        self.selected = self.comparison["selected"]
        self.index = load_vector_index(paths, self.selected)
        self.by_id = {row["id"]: row for row in self.index[0]}
        self.by_path = defaultdict(list)
        for row in self.index[0]:
            self.by_path[row["path"]].append(row)
        stored = read_json(paths.index / "bm25.json")
        if stored["mode"] != self.selected or stored["ids"] != list(self.by_id):
            raise ValueError("Индексы разошлись. Повторите команду index.")
        self.bm25 = BM25Okapi.__new__(BM25Okapi)
        vars(self.bm25).update(stored["state"])
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = make_encoder(self.paths)
        return self._encoder

    def overlapping_ids(self, path, start, end):
        return [row["id"] for row in self.by_path[path]
                if row["start"] <= end and row["end"] >= start]

    def search_docs(self, query):
        return vector_search(self.encoder, query, self.index)

    def search_fulltext(self, query):
        tokens = words(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        picks = np.argsort(-scores, kind="stable")[:TOP_K]
        return [
            dict(self.index[0][i], score=round(float(scores[i]), 5))
            for i in picks if scores[i] > 0
        ]
