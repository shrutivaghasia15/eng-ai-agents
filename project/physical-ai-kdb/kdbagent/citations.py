"""Resolve kDB evidence into readable paper citations."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools

from .ask import Answer


def _paper_index(root: Path) -> dict[str, Path]:
    """Map original PDF hashes to local paper paths."""
    papers = root / "papers"
    result = {}

    for path in sorted(papers.glob("*.pdf")):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        result[sha] = path

    return result


def show_citations(ctx: Context, answer: Answer) -> None:
    """Print citations and open the first cited page in Preview."""
    tools = KdbTools(ctx.root, ctx=ctx)
    papers = _paper_index(ctx.root)
    opened_pdf = False

    for number, claim in enumerate(answer.claims, start=1):
        print(f"\nClaim {number}: {claim.text}")
        print(f"Row: {claim.object}")

        row = tools.get_object(claim.object)

        if row is None:
            print("  Source row not found.")
            continue

        entries = row.get("evidence") or []

        for index in claim.evidence:
            if not 0 <= index < len(entries):
                print(f"  Evidence [{index}] not found.")
                continue

            entry = entries[index]
            sha = entry.get("sha256")
            source = papers.get(sha)

            print(f"\n  Evidence [{index}]")
            print(f"  Page: {entry.get('page')}")
            if entry.get("quote") is not None:
                print(f"  Quote: {entry['quote']}")
            if entry.get("value") is not None:
                print(f"  Value: {entry['value']}")
            print(f"  Bounding box: {entry.get('bbox')}")

            if source:
                annotated = ctx.root / "annotated" / source.name
                print(f"  Original PDF: {source}")

                if annotated.is_file():
                    print(f"  Annotated PDF: {annotated}")

                    # Open only the first valid cited page.
                    if not opened_pdf:
                        page = entry.get("page")

                        if isinstance(page, int) and page >= 1:
                            try:
                                open_cited_page(annotated, page)
                                opened_pdf = True
                            except (
                                OSError,
                                subprocess.CalledProcessError,
                            ) as exc:
                                print(f"  Could not open PDF: {exc}")
                else:
                    print("  Annotated PDF: Not found")
            else:
                print(f"  Source SHA-256: {sha}")
                print("  Local source PDF not found.")


def open_cited_page(pdf: Path, page: int) -> None:
    """Open an annotated PDF at a cited page in macOS Preview."""
    if sys.platform != "darwin":
        print("Automatic PDF navigation is supported on macOS only.")
        return

    if not pdf.is_file():
        print(f"Annotated PDF not found: {pdf}")
        return

    if page < 1:
        print(f"Invalid PDF page: {page}")
        return

    script = """
on run argv
    set pageNumber to item 1 of argv

    tell application "Preview"
        activate
    end tell

    delay 1

    tell application "System Events"
        tell process "Preview"
            set frontmost to true
            click menu item "Go to Page…" of menu 1 of menu bar item "Go" of menu bar 1
            delay 0.5
            keystroke pageNumber
            key code 36
        end tell
    end tell
end run
"""

    subprocess.run(
        ["open", "-a", "Preview", str(pdf.resolve())],
        check=True,
    )

    subprocess.run(
        ["osascript", "-e", script, str(page)],
        check=True,
    )
