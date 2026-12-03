import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PAPERS_DIR = Path("kdb/papers")
NS = {"atom": "http://www.w3.org/2005/Atom"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    ids = [pdf.stem for pdf in pdfs]

    url = "https://export.arxiv.org/api/query?" + urlencode(
        {
            "id_list": ",".join(ids),
            "max_results": len(ids),
        }
    )

    print("Fetching arXiv metadata...", flush=True)

    request = Request(url, headers={"User-Agent": "PhysicalAI-KDB-Student/1.0"})

    with urlopen(request, timeout=60) as response:
        root = ET.fromstring(response.read())

    versions = {}

    for entry in root.findall("atom:entry", NS):
        entry_id = entry.findtext("atom:id", default="", namespaces=NS)
        match = re.search(r"/(\d{4}\.\d{4,5})(v\d+)$", entry_id)

        if match:
            versions[match.group(1)] = match.group(2)

    print(f"Found versions for {len(versions)} papers.\n", flush=True)

    for pdf in pdfs:
        version = versions.get(pdf.stem)

        if not version:
            print(f"{pdf.stem}: VERSION NOT FOUND", flush=True)
            continue

        pdf_url = f"https://arxiv.org/pdf/{pdf.stem}{version}"

        try:
            with urlopen(
                Request(
                    pdf_url,
                    headers={"User-Agent": "PhysicalAI-KDB-Student/1.0"},
                ),
                timeout=120,
            ) as response:
                official_pdf = response.read()

            local_hash = sha256(pdf.read_bytes())
            official_hash = sha256(official_pdf)

            status = "MATCH" if local_hash == official_hash else "DIFFERENT"

            print(f"{pdf.stem} {version}: {status}", flush=True)

        except Exception as error:
            print(f"{pdf.stem} {version}: ERROR - {error}", flush=True)


if __name__ == "__main__":
    main()
