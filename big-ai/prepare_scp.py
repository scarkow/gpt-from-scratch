"""Build the English SCP training corpus from the SCP Data API public dump."""

import json
import random
import re
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from bs4 import BeautifulSoup
from bpe import Tokenizer


DATA = Path(__file__).resolve().parent / "data"
SOURCE = "https://scp-data.tedivm.com/data/scp/"
EXTRA_ITEMS = 200
EXTRA_TALES = 6


def fetch(file):
    with urlopen(SOURCE + file, timeout=90) as response:
        return json.load(response)


def score(row):
    return row.get("rating") or 0, row["link"]


def clean(row):
    title = row.get("scp") or row["title"]
    soup = BeautifulSoup(row["raw_content"], "html.parser")
    page = soup.select_one("#page-content") or soup
    citation = page.select_one(".licensebox blockquote")
    credit = " ".join(citation.stripped_strings) if citation else (
        f"{title} — {row.get('creator') or 'SCP Wiki contributors'} — {row['url']}"
    )
    selectors = (
        "script, style, iframe, img, button, .licensebox, .creditRate, "
        ".page-rate-widget-box, .collapsible-block-folded, .collapsible-block-unfolded-link, "
        ".footnoteref, .footnotes-footer, .page-tags, .scp-image-caption, .code"
    )
    for element in page.select(selectors):
        element.decompose()
    for element in page.find_all(["br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "hr"]):
        element.insert_after("\n")
    lines = [" ".join(line.split()) for line in page.get_text().splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(
        r"(?:rating:\s*[+-]?\d+|page revision:.*|show more|hide|[«»]+)", line, re.I
    )]
    if not lines:
        return None
    if lines[0].casefold() == title.casefold():
        lines.pop(0)
    return title, title + "\n" + "\n".join(lines), f"{credit} [{row['url']}]"


def main():
    outputs = [DATA / "pretrain_scp.bin", DATA / "scp" / "CREDITS.txt"]
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)

    items = fetch("items/index.json").values()
    numbered = [row for row in items if re.fullmatch(r"SCP-\d{3,5}", row["scp"])]
    first_series = [row for row in numbered if 1 <= row["scp_number"] <= 999]
    later = [row for row in numbered if row["scp_number"] >= 1000]
    wanted_items = first_series + sorted(later, key=score, reverse=True)[:EXTRA_ITEMS]
    # The SCP-001 landing page links to separate proposals. Include its five highest-rated proposals.
    proposals = [row for row in items if row["series"] == "scp-001" and row["link"] != "scp-001"]
    wanted_items += sorted(proposals, key=score, reverse=True)[:5]
    tales = fetch("tales/index.json").values()
    wanted_tales = sorted(tales, key=score, reverse=True)[:EXTRA_TALES]
    wanted = {f"{kind}/{row['content_file']}": set()
              for kind, entries in (("items", wanted_items), ("tales", wanted_tales))
              for row in entries if row.get("content_file")}
    for kind, entries in (("items", wanted_items), ("tales", wanted_tales)):
        for row in entries:
            if row.get("content_file"):
                wanted[f"{kind}/{row['content_file']}"].add(row["link"])
    print(f"Downloading {len(wanted)} public dump files", flush=True)

    articles = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for file, dump in zip(wanted, pool.map(fetch, wanted)):
            pending = wanted[file].copy()
            for row in dump.values():
                if row["link"] in pending:
                    pending.remove(row["link"])
                    article = clean(row)
                    if article:
                        articles.append(article)
            if pending:
                raise ValueError(f"{file} did not include: {', '.join(sorted(pending))}")
            print(f"Cleaned {file} ({len(articles):,} articles so far)", flush=True)

    if not 500 <= len(articles) <= 1500:
        raise ValueError(f"Unexpected corpus size: {len(articles)} articles")
    # Avoid holding out a contiguous run of SCP numbers when splitting the token file.
    articles.sort(key=lambda article: article[2])
    random.Random(2026).shuffle(articles)
    tok = Tokenizer.load(DATA / "tokenizer.json")
    end = tok.special_ids["<|end|>"]
    tokens = array("h")
    for title, body, _ in articles:
        for special in tok.special_ids:
            body = body.replace(special, "")
        tokens.extend(tok.encode(body))
        tokens.append(end)

    outputs[1].parent.mkdir(exist_ok=True)
    with outputs[1].open("x", encoding="utf-8") as file:
        file.write(
            "SCP Wiki contributors (https://scp-wiki.wikidot.com/), CC BY-SA 3.0 "
            "(https://creativecommons.org/licenses/by-sa/3.0/).\n"
            "Source dump: https://scp-data.tedivm.com/ . Rendered article text was "
            "extracted and cleaned of wiki controls, media and footers.\n"
            "Credits use each page's citation when present and the dump's page creator otherwise.\n\n"
        )
        file.write("\n".join(sorted(credit for _, _, credit in articles)) + "\n")
    with outputs[0].open("xb") as file:
        tokens.tofile(file)
    print(f"{len(articles):,} articles | {sum(len(body) for _, body, _ in articles):,} characters "
          f"| {len(tokens):,} pieces")
    for example in ("SCP-173", "SCP-096"):
        body = next(body for title, body, _ in articles if title == example)
        print(f"\n{body[:380]}…")


if __name__ == "__main__":
    main()
