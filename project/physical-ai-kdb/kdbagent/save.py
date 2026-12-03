"""Save grounded answers as Analysis rows in the kDB."""

from __future__ import annotations

import hashlib

from kdb_tools.actions import Context
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools

from .ask import Answer

ANALYSIS_CLASS = "https://kdb.aegean.ai/vla/classes/analysis"


def save_analysis(
    ctx: Context,
    question: str,
    answer: Answer,
) -> str:
    """Save an answer and its supporting evidence as an Analysis row."""

    if not answer.answerable or not answer.claims:
        raise ValueError("Cannot save an unanswered question as a grounded Analysis.")

    tools = KdbTools(ctx.root, ctx=ctx)

    drew_on = []
    evidence = []
    seen_evidence = set()

    for claim in answer.claims:
        row = tools.get_object(claim.object)

        if row is None:
            raise ValueError(f"Referenced row does not exist: {claim.object}")

        if claim.object not in drew_on:
            drew_on.append(claim.object)

        entries = row.get("evidence") or []

        for index in claim.evidence:
            if not isinstance(index, int) or not 0 <= index < len(entries):
                raise ValueError(f"Invalid evidence index {index} for {claim.object}")

            entry = entries[index]


            required = ("sha256", "page", "bbox")
            if not all(entry.get(f) is not None for f in required):
                raise ValueError(f"Incomplete evidence at index {index}")
            if not any(entry.get(f) is not None for f in ("quote", "value")):
                raise ValueError(f"Incomplete evidence at index {index}")

            key = (
                entry["sha256"],
                entry["page"],
                entry.get("quote"),
                entry.get("value"),
                tuple(entry["bbox"]),
            )
            if key not in seen_evidence:
                seen_evidence.add(key)
                evidence.append({
                    f: entry[f]
                    for f in ("sha256", "page", "quote", "value", "bbox")
                    if entry.get(f) is not None
                })

    if not evidence:
        raise ValueError("No supporting evidence was found.")

    answer_text = "\n".join(claim.text for claim in answer.claims)

    # Stable IRI for the same question and answer.
    digest = hashlib.sha256(
        (question + "\n" + answer_text).encode("utf-8")
    ).hexdigest()[:16]

    analysis_iri = f"{ctx.iri_base}analyses/{digest}"

    params = {
        "class_iri": ANALYSIS_CLASS,
        "rows": [
            {
                "iri": analysis_iri,
                "title": question[:120],
                "question": question,
                "answer": answer_text,
                "drew_on": drew_on,
                "evidence": evidence,
            }
        ],
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    return analysis_iri
