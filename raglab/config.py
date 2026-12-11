import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ProjectPaths:
    def __init__(self, base: Path):
        self.root = base.expanduser().resolve()
        self.corpus = self.root / "corpus"
        self.raw = self.root / "raw_html"
        self.index = self.root / "indexes"
        self.results = self.root / "results"

    def create(self):
        for directory in (self.corpus, self.raw, self.index, self.results):
            directory.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


PG = "https://www.postgresql.org/docs/17/"


PAGES = {}


for slug, filename in [
    ("indexes-intro", "introduction"), ("indexes-types", "index-types"),
    ("indexes-multicolumn", "multicolumn-indexes"), ("indexes-ordering", "indexes-and-order-by"),
    ("indexes-bitmap-scans", "combining-indexes"), ("indexes-unique", "unique-indexes"),
    ("indexes-expressional", "expression-indexes"), ("indexes-partial", "partial-indexes"),
    ("indexes-index-only-scans", "index-only-scans"),
    ("indexes-opclass", "operator-classes-and-families"), ("indexes-collations", "collations"),
    ("indexes-examine", "examining-index-usage"),
]:
    PAGES[slug] = f"docs/indexes/{filename}.md"


PAGES["using-explain"] = "docs/query-plans/using-explain.md"


EMBED_MODEL = "intfloat/multilingual-e5-small"


EMBED_REV = "fd1525a9fd15316a2d503bf26ab031a61d056e98"


TOP_K = 5


CONTEXT_TOKENS = 2400


CHUNK_TOKENS = 330


FIXED_TOKENS = 240


MAX_TOOLS = 6


GREP_LIMIT = 12


READ_LIMIT = 70


LIST_LIMIT = 20


REGEX_SECONDS = 0.15
