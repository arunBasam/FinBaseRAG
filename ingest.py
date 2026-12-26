"""Turn the FinBase PDFs into clean, section-aware chunks (chunks.jsonl)."""
import json
import re
from collections import Counter
from pathlib import Path

import pdfplumber

SECTION = re.compile(r"^Section (\d+(?:\.\d+)?|[A-Z]+-EXT-\d+): (.+)")
FAQ = re.compile(r"^(Q\d{3}): (.+)")
MAX_CHARS = 1200  # roughly 300 tokens, safely inside a 512-token embedding model


def page_lines(page):
    """Text lines and table rows of one page, in reading order, as (top, kind, text)."""
    for ch in page.chars:  # the rupee sign is drawn with a symbol font
        if "Dingbats" in ch["fontname"] and ch["text"] in ("n", "■"):
            ch["text"] = "₹"
    tables = page.find_tables()
    items = []
    for line in page.extract_text_lines():
        mid = (line["top"] + line["bottom"]) / 2
        if not any(t.bbox[1] <= mid <= t.bbox[3] for t in tables):
            items.append((line["top"], "text", line["text"].strip()))
    for table in tables:
        header, *rows = [[" ".join((c or "").split()) for c in r] for r in table.extract()]
        # Repeat column names in every row so a row still makes sense on its own.
        text = "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, row)) for row in rows)
        items.append((table.bbox[1], "table", text))
    return sorted(items, key=lambda item: item[0])


def parse(path):
    """Group lines into blocks: one per (sub)section, table or FAQ entry."""
    blocks, block = [], None
    with pdfplumber.open(path) as pdf:
        doc = None
        section, title = "0", "Front matter"
        for number, page in enumerate(pdf.pages, 1):
            lines = page_lines(page)
            doc = doc or lines[0][2]
            for _, kind, text in lines:
                text = text.replace("(cid:127)", "-")
                heading = SECTION.match(text) if kind == "text" else None
                faq = FAQ.match(text) if kind == "text" else None
                if heading:
                    section, title = heading.groups()
                if heading or faq or kind == "table" or block is None or block["type"] == "table":
                    block_type = "faq" if faq else "table" if kind == "table" else "policy"
                    if re.search(r"(Standards|Protocol) \d+$", title):
                        block_type = "filler"  # templated sections: kept, but tagged
                    block = {"doc": doc, "file": path.name, "section": section,
                             "title": title, "page": number, "type": block_type, "lines": []}
                    blocks.append(block)
                if not heading:
                    block["lines"].extend(text.split("\n"))
                if kind == "table":
                    blocks.extend({**block, "lines": rows} for rows in row_groups(text))
    return blocks


def row_groups(table_text):
    """Rows sharing a name, e.g. the 'Late Payment Fee' slabs, also get a focused chunk."""
    rows, groups = table_text.split("\n"), {}
    for row in rows:
        groups.setdefault(row.split(";")[0].split(" (")[0], []).append(row)
    return [g for g in groups.values() if 1 < len(g) < len(rows)]


def clean_faq(lines):
    """Join wrapped lines into question + answer and drop repeated boilerplate."""
    text = " ".join(" ".join(lines).split())
    text = text.split("[Reference")[0]  # everything after the reference tag is boilerplate
    text = re.sub(r"^Q\d{3}:\s*", "", text)
    return re.sub(r"(?<=\?)\s*\([^()]*\d+\)", "", text).strip()


def split(lines):
    """Split long blocks on line boundaries."""
    part, size = [], 0
    for line in lines:
        if part and size + len(line) > MAX_CHARS:
            yield "\n".join(part)
            part, size = [], 0
        part.append(line)
        size += len(line) + 1
    if part:
        yield "\n".join(part)


def build_chunks(data_dir="data"):
    chunks, seen, stats = [], set(), Counter()
    for path in sorted(Path(data_dir).glob("*.pdf")):
        for block in parse(path):
            lines = block.pop("lines")
            if block["type"] == "faq":
                lines = [clean_faq(lines)]
                key = (block["file"], lines[0].lower())
                if key in seen:
                    stats["duplicate_faq_removed"] += 1
                    continue
                seen.add(key)
            for body in split(lines):
                if not body.strip():
                    continue
                header = f"{block['doc']} | Section {block['section']}: {block['title']}"
                chunks.append({**block, "id": len(chunks), "text": f"{header}\n{body}"})
                stats[block["type"]] += 1
    return chunks, stats


if __name__ == "__main__":
    chunks, stats = build_chunks()
    with open("chunks.jsonl", "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(len(chunks), "chunks", dict(stats))