import hashlib
import re
import textwrap
from datetime import datetime, timezone
from urllib.parse import quote, urljoin

import requests
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import PAGES, PG, ProjectPaths, read_json, write_json
from .questions import QUESTIONS


def download_corpus(paths: ProjectPaths, refresh=False):
    manifest_path = paths.root / "sources.json"
    old = read_json(manifest_path) if manifest_path.exists() else []
    previous = {record["slug"]: record for record in old}
    records = []
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504),
        )))
        for slug, relpath in PAGES.items():
            url = f"{PG}{slug}.html"
            raw_path = paths.raw / f"{slug}.html"
            if refresh or not raw_path.exists() or slug not in previous:
                response = session.get(url, timeout=(10, 45))
                response.raise_for_status()
                raw_path.write_bytes(response.content)
                fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            else:
                fetched_at = previous[slug]["downloaded_at_utc"]
            records.append({
                "slug": slug, "source_type": "documentation", "url": url,
                "downloaded_at_utc": fetched_at, "path": relpath,
                "raw_html": raw_path.relative_to(paths.root).as_posix(),
                "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            })
    write_json(manifest_path, records)
    (paths.root / "sources.txt").write_text(
        "\n".join(record["url"] for record in records) + "\n", encoding="utf-8"
    )
    return records


FENCE = "~" * 4


class PgMarkdown(MarkdownConverter):
    def convert_pre(self, el, text, parent_tags):
        return f"\n\n{FENCE}\n{el.get_text().strip(chr(10))}\n{FENCE}\n\n"


def heading_anchor(heading, root):
    candidates = [heading, heading.find(attrs={"id": True})]
    for parent in heading.parents:
        if parent is root:
            break
        if set(parent.get("class", [])) & {"sect1", "sect2", "sect3", "sect4", "section"}:
            candidates.append(parent)
            break
    for node in candidates:
        if node is not None and node.get("id"):
            return node["id"]
    link = heading.select_one('a[href^="#"]')
    return link["href"][1:] if link else ""


def readable_lines(markdown):
    lines = []
    in_pre = False
    for line in markdown.strip().splitlines():
        if line.strip() == FENCE:
            in_pre = not in_pre
        if not in_pre and len(line) > 160 and line[0] not in " #|>":
            lines.extend(textwrap.wrap(
                line, width=135, break_long_words=False, break_on_hyphens=False,
                subsequent_indent="  " if re.match(r"^(?:[*+-]|\d+\.) ", line) else "",
            ))
        else:
            lines.append(line)
    return lines


def convert_page(paths: ProjectPaths, record):
    soup = BeautifulSoup((paths.root / record["raw_html"]).read_bytes(), "html.parser")
    root = soup.select_one("#docContent .sect1, #docContent .section") or soup.select_one("div.sect1") or soup.select_one("#docContent")
    if root is None:
        raise ValueError(f"Документ не распознан: {record['url']}")
    headings = root.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
    if not headings:
        raise ValueError(f"Заголовки отсутствуют: {record['url']}")
    anchor_records = []
    for i, heading in enumerate(headings):
        anchor = heading_anchor(heading, root)
        for link in heading.select("a"):
            if link.get_text(strip=True) in {"", "#", "¶", "§"}:
                link.decompose()
        title = heading.get_text(" ", strip=True)
        marker = soup.new_tag("p")
        marker.string = f"PGSECTIONTOKEN{i}END"
        heading.insert_before(marker)
        anchor_records.append((title, f"{record['url']}#{quote(anchor)}" if anchor else record["url"]))
    for link in root.select("a[href]"):
        link["href"] = urljoin(record["url"], link["href"])
    rendered = PgMarkdown(heading_style="ATX", autolinks=False).convert(str(root))
    pieces = re.split(r"PGSECTIONTOKEN(\d+)END", rendered)
    lines = readable_lines(pieces[0])
    sections = []
    for index, content in zip(pieces[1::2], pieces[2::2], strict=True):
        if lines:
            lines.append("")
        title, url = anchor_records[int(index)]
        start = 1 if not sections else len(lines) + 1
        lines.extend(readable_lines(content))
        sections.append({"start": start, "end": len(lines), "title": title, "url": url})
    assert len(sections) == len(headings), record["url"]
    target = paths.corpus / record["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sections


def prepare_corpus(paths: ProjectPaths, refresh: bool = False):
    paths.create()
    sources = download_corpus(paths, refresh)
    sections = {source["path"]: convert_page(paths, source) for source in sources}
    checks = [
        ("indexes-expressional", "CREATE INDEX test1_lower_col1_idx", ""),
        ("using-explain", "Seq Scan on tenk1", "cost="),
    ]
    for slug, needle, second_needle in checks:
        html = BeautifulSoup((paths.raw / f"{slug}.html").read_bytes(), "html.parser")
        original = next(pre.get_text().strip("\n") for pre in html.select("pre")
                        if needle in pre.get_text() and second_needle in pre.get_text())
        md = (paths.corpus / PAGES[slug]).read_text(encoding="utf-8")
        if f"{FENCE}\n{original}\n{FENCE}" not in md:
            raise ValueError(f"Нарушена сохранность блока: {slug}")
        print(f"\n{PAGES[slug]} — блок совпадает с HTML:\n{original}")

    write_json(paths.index / "sections.json", sections)
    write_json(paths.root / "control_questions.json", QUESTIONS)
    return sources
