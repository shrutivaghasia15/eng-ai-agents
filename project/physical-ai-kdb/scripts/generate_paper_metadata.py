import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PAPERS_DIR = Path("kdb/papers")
OUTPUT = Path("kdbagent/paper_metadata.py")
NS = {"atom": "http://www.w3.org/2005/Atom"}


def main():
    ids = sorted(p.stem for p in PAPERS_DIR.glob("*.pdf"))

    url = "https://export.arxiv.org/api/query?" + urlencode(
        {
            "id_list": ",".join(ids),
            "max_results": len(ids),
        }
    )

    request = Request(
        url,
        headers={"User-Agent": "PhysicalAI-KDB-Student/1.0"},
    )

    with urlopen(request, timeout=60) as response:
        root = ET.fromstring(response.read())

    papers = {}

    for entry in root.findall("atom:entry", NS):
        entry_id = entry.findtext("atom:id", default="", namespaces=NS)
        match = re.search(r"/(\d{4}\.\d{4,5})(v\d+)$", entry_id)

        if not match:
            continue

        arxiv_id, version = match.groups()
        title = " ".join(
            entry.findtext("atom:title", default="", namespaces=NS).split()
        )

        papers[arxiv_id] = {
            "title": title,
            "version": version,
        }

    if set(papers) != set(ids):
        missing = sorted(set(ids) - set(papers))
        raise ValueError(f"Missing metadata for: {missing}")

    lines = [
        '"""Metadata for the research papers in the project library."""',
        "",
        "PAPERS = {",
    ]

    for arxiv_id in sorted(papers):
        metadata = papers[arxiv_id]
        lines.extend(
            [
                f"    {json.dumps(arxiv_id)}: {{",
                f"        'title': {json.dumps(metadata['title'], ensure_ascii=False)},",
                f"        'version': {json.dumps(metadata['version'])},",
                "    },",
            ]
        )

    lines.extend(["}", ""])

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")

    print(f"Generated metadata for {len(papers)} papers.")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
