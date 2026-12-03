"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import (
    Chunk,
    Quote,
    pdf_chunks,
    toolset,
)
from kdb_tools.annotate import highlight
from kdb_tools.bundle import load as load_bundle
from kdb_tools.locate import find_quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, NativeOutput, RunContext
from pydantic_ai.exceptions import AgentRunError

from kdbagent.paper_metadata import PAPERS


class Fact(Quote):
    entity: str = Field(
        description="the model, dataset or benchmark the sentence is about, named as the paper names it"
    )
    kind: Literal["model", "dataset", "benchmark"]
    sentence: str = Field(
        description="one sentence in your own words that the quote supports"
    )
    related_model: str | None = Field(
        default=None,
        description="Model trained on the dataset, only when explicitly supported by the quote",
    )
    training_role: Literal["pretraining", "fine-tuning"] | None = Field(
        default=None,
        description=(
            "Use 'pretraining' only if the quotation explicitly says "
            "pretraining or pretrained on the dataset. "
            "Use 'fine-tuning' only if it explicitly says fine-tuning "
            "or fine-tuned on the dataset. "
            "If the quotation only says trained on, use None. "
            "Never guess the training stage."
        ),
    )

    result_model: str | None = None
    result_benchmark: str | None = None
    result_suite: str | None = None
    result_task: str | None = None
    result_embodiment: str | None = None

    result_perturbation: str | None = Field(
        default=None,
        description=(
            "The evaluation perturbation, such as camera viewpoint, "
            "robot initial state, lighting, background texture, "
            "sensor noise, object layout, or language instruction. "
            "Use None for original unperturbed evaluations. "
            "Do not confuse perturbations with benchmark suites."
        ),
    )

    result_value: float | None = None
    result_metric: str | None = None
    result_trials: int | None = None


class ChunkFacts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


INSTRUCTIONS = (
    "You read pages of research papers about vision-language-action "
    "robot models. Extract facts about models, datasets, and benchmarks. "
    "Every fact must include an exact quotation copied word for word "
    "from the specified PDF page. Do not invent facts or quotations. "
    "Write the sentence as a short factual summary in your own words. "
    "Do not simply copy the quotation into the sentence. "
    "Classify each entity correctly as a model, dataset, or benchmark. "
    "When a fact reports a specific numerical evaluation "
    "result for a model on a benchmark or task suite, "
    "classify it as kind='benchmark'. "
    "General descriptions of a model without numerical "
    "evaluation results should remain kind='model'. "
    "Do not classify a training dataset as a benchmark just because "
    "it is mentioned in an evaluation. "
    "Use consistent entity names throughout the paper. "
    "For model and benchmark facts, always set related_model and "
    "training_role to None. "
    "For dataset facts, set related_model only when the quotation "
    "explicitly identifies a model trained on that dataset. "
    "Set training_role to pretraining only when the quotation "
    "explicitly says pretraining or pretrained on the dataset. "
    "Set training_role to fine-tuning only when the quotation "
    "explicitly says fine-tuning or fine-tuned on the dataset. "
    "Do not assume trained from scratch means pretraining. "
    "If the quotation only says trained on, use None. "
    "Never guess the training stage. "
    "Do not confuse evaluation benchmarks with training datasets. "
    "If the evidence is unclear, omit the relationship. "
    "For numerical benchmark results, use kind='benchmark' "
    "and populate the result fields only when the paper "
    "provides supporting evidence. "
    "Set result_model to the evaluated model's name. "
    "Set result_benchmark to the benchmark name. "
    "Set result_suite only when the paper identifies a genuine "
    "benchmark task suite, such as LIBERO-Long or LIBERO-Spatial. "
    "Do not use result_suite for perturbation conditions. "
    "Set result_perturbation to the perturbation applied during "
    "evaluation, such as camera viewpoint, robot initial state, "
    "language instruction, light conditions, background texture, "
    "sensor noise, or object layout. "
    "For original or unperturbed evaluations, set "
    "result_perturbation to None. "
    "Never invent a perturbation or benchmark suite. "
    "Set result_value to the reported numerical value "
    "and result_metric to its measurement name and units. "
    "Do not confuse a reported performance value with "
    "its standard error, ranking, or another model's result. "
    "Populate result_model, result_benchmark, result_suite, "
    "result_value, and result_metric when supported by the evidence. "
    "Set result_trials only when the trial count is explicitly "
    "reported or can be calculated from stated counts. "
    "If trials are reported per seed, calculate the total "
    "only when the number of seeds is also provided. "
    "Set result_task and result_embodiment only when supported "
    "by the paper's evaluation description. "
    "Do not reuse robot configurations from unrelated experiments. "
    "Do not guess missing values or evaluation conditions. "
    "If some numerical result fields are unsupported, "
    "leave those fields as None rather than guessing. "
    "Preserve supported numerical evidence for review. "
    "Only create a numerical benchmark fact when the "
    "evaluated model, benchmark or suite, metric, and "
    "reported value can be identified reliably. "
    "For table results, verify the model row, column heading, "
    "and numerical cell before creating a result fact. "
    "Use an exact quotation containing the reported numerical "
    "result from the correct PDF page. "
    "Do not use a table caption alone as evidence for "
    "a model's specific numerical performance. "
    "For ordinary benchmark mentions without numerical results, "
    "leave all result fields as None. "
    "Prioritize important numerical benchmark results "
    "when a paper reports model performance in tables. "
    "Do not replace a numerical benchmark result with "
    "a general model description when the result is supported. "
    "Do not extract every result from a large table. "
    "Do not extract facts from the References or Bibliography section. "
    "Do not treat citation titles or author lists as evidence "
    "of research findings. "
    "Extract facts only from the paper's main text, tables, figures, "
    "and substantive appendix sections. "
    "If a page contains only references, return an empty facts list. "
)


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(
        default_factory=Checked
    )  # okf-validate and okf-ground on those rows only


def validate_fact_evidence(chunk: Chunk, facts: list[Fact]) -> list[str]:
    """Validate PDF quotations and basic numerical-result consistency."""
    problems = []

    with pdfplumber.open(chunk.document) as pdf:
        for fact in facts:
            if fact.page not in chunk.pages:
                problems.append(f"Page {fact.page} is outside chunk {chunk.pages}")
                continue

            if not 1 <= fact.page <= len(pdf.pages):
                problems.append(f"Page {fact.page} does not exist")
                continue

            page = pdf.pages[fact.page - 1]

            strict_match = bool(find_quote(page, fact.quote))

            numerical_result = (
                fact.kind == "benchmark" and fact.result_value is not None
            )

            table_match = (
                numerical_result
                and not strict_match
                and bool(find_quote(page, fact.quote, allow_gaps=True))
            )

            if not strict_match and not table_match:
                problems.append(
                    f"Page {fact.page}: quotation not found: {fact.quote!r}"
                )
                continue

            if numerical_result:
                # Verify the quoted text names the evaluated model.
                if (
                    not fact.result_model
                    or fact.result_model.casefold() not in fact.quote.casefold()
                ):
                    problems.append(
                        f"Page {fact.page}: result model "
                        f"{fact.result_model!r} is not in the quotation"
                    )

                # Match complete numbers, not substrings.
                numbers = re.findall(
                    r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])",
                    fact.quote,
                )

                if not any(abs(float(n) - fact.result_value) < 1e-6 for n in numbers):
                    problems.append(
                        f"Page {fact.page}: result value "
                        f"{fact.result_value} is not in the quotation"
                    )

    return problems


def make_agent(
    model,
    root: Path | None = None,
    settings: dict | None = None,
) -> Agent[Chunk, ChunkFacts]:
    """Create an extraction agent with validated PDF evidence.

    The agent can use kDB tools to look up quotations and
    validate evidence before returning extracted facts.
    """

    if "claude-sonnet-5.5" in getattr(model, "model_name", ""):
        agent = Agent(
            model,
            deps_type=Chunk,
            output_type=NativeOutput(ChunkFacts),
            instructions=INSTRUCTIONS,
            retries=5,
            toolsets=[toolset(root)] if root is not None else [],
            model_settings=settings or None,
        )
    else:
        agent = Agent(
            model,
            deps_type=Chunk,
            output_type=ChunkFacts,
            instructions=INSTRUCTIONS,
            retries=5,
            toolsets=[toolset(root)] if root is not None else [],
            model_settings=settings or None,
        )

    @agent.output_validator
    def evidence_is_in_the_document(
        ctx: RunContext[Chunk],
        out: ChunkFacts,
    ) -> ChunkFacts:
        problems = validate_fact_evidence(ctx.deps, out.facts)

        if problems:
            raise ModelRetry(
                "This evidence is not in the document where you said it is. "
                "Fix or drop it and return everything again:\n" + "\n".join(problems)
            )

        return out

    return agent


def extract(
    agent: Agent[Chunk, ChunkFacts],
    pdf: Path,
    pages: list[int],
    prompt: str,
) -> ChunkFacts:
    return agent.run_sync(prompt, deps=Chunk(pdf, pages)).output


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()

    RegisterMedia().submit(
        ctx,
        {
            "path": str(pdf),
            "origin": origin or f"https://arxiv.org/abs/{pdf.stem}",
        },
    )

    return Paper(pdf, sha256_of(pdf.read_bytes()))


def save_extraction_checkpoint(
    checkpoint_dir: Path,
    paper: Paper,
    pages: list[int],
    facts: list[Fact],
) -> None:
    """Save extracted facts for one page or chunk."""

    import json
    import os
    import tempfile

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    page_key = "-".join(str(page) for page in pages)
    destination = checkpoint_dir / f"{paper.arxiv_id}-pages-{page_key}.json"

    payload = {
        "paper_sha256": paper.sha256,
        "pages": pages,
        "facts": [fact.model_dump(mode="json") for fact in facts],
    }

    # Write to a temporary file, then replace the destination.
    # This avoids leaving a partially written checkpoint.
    fd, temporary = tempfile.mkstemp(
        dir=checkpoint_dir,
        prefix=".checkpoint-",
        suffix=".tmp",
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        os.replace(temporary, destination)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_extraction_checkpoint(
    checkpoint_dir: Path,
    paper: Paper,
    pages: list[int],
) -> list[Fact] | None:
    """Load saved facts only when the PDF, pages, and evidence are valid."""

    import json

    page_key = "-".join(str(page) for page in pages)

    checkpoint = checkpoint_dir / f"{paper.arxiv_id}-pages-{page_key}.json"

    if not checkpoint.is_file():
        return None

    try:
        with checkpoint.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        # Verify that the checkpoint belongs to this PDF.
        if payload.get("paper_sha256") != paper.sha256:
            return None

        # Verify that the checkpoint covers the requested pages.
        if payload.get("pages") != pages:
            return None

        # Restore saved facts using the current Fact schema.
        facts = [Fact.model_validate(item) for item in payload["facts"]]

        # Ensure all facts reference pages in this chunk.
        if any(fact.page not in pages for fact in facts):
            return None

        # Revalidate all saved facts using the current
        # quotation and numerical consistency checks.
        chunk = Chunk(paper.pdf, pages)

        problems = validate_fact_evidence(chunk, facts)

        if problems:
            print(
                f"Ignoring invalid checkpoint for pages {pages}: "
                + "; ".join(problems),
                flush=True,
            )
            return None

        return facts

    except (OSError, ValueError, KeyError, TypeError):
        return None


def ingest(
    ctx: Context,
    pdf: Path,
    agent: Agent[Chunk, ChunkFacts],
    context: int,
    pages_per_chunk: int = 1,
    origin: str | None = None,
) -> Ingested:
    paper = register(ctx, pdf, origin)
    facts: list[Fact] = []

    for chunk, prompt in pdf_chunks(paper.pdf, pages_per_chunk):
        print(f"Extracting pages {chunk.pages}...", flush=True)

        prompt += (
            "\nExtract at most 3 important facts from these pages. "
            "Prioritize numerical benchmark results when the "
            "paper reports model performance in a table. "
            "For each important numerical result, identify the "
            "evaluated model, benchmark, metric, value, "
            "and trial count when supported by the page text. "
            "Identify the benchmark suite only when a genuine "
            "task suite is explicitly reported. "
            "Identify the perturbation condition separately "
            "using result_perturbation. "
            "Use None for result_perturbation when the evaluation "
            "uses original, unperturbed inputs. "
            "Do not classify perturbations as benchmark suites. "
            "Read the table row and column headings carefully. "
            "Do not confuse the success rate with its standard "
            "error or ranking. "
            "Use kind='benchmark' for numerical results and "
            "populate the result_* fields. "
            "Use an exact quotation containing the reported "
            "numerical result. "
            "Leave unsupported task and embodiment fields as None. "
            "Do not substitute general benchmark descriptions "
            "when a meaningful numerical result is available. "
            "When no numerical results are present, extract "
            "important models, datasets, benchmarks, and "
            "explicitly supported training relationships. "
            "Do not extract every result from large tables. "
            "Return a valid ChunkFacts response."
        )

        guard.check(prompt, context)

        checkpoint_dir = Path("checkpoints") / paper.arxiv_id

        saved_facts = load_extraction_checkpoint(
            checkpoint_dir,
            paper,
            chunk.pages,
        )

        if saved_facts is not None:
            print(
                f"Using checkpoint for pages {chunk.pages}: {len(saved_facts)} facts",
                flush=True,
            )
            facts.extend(saved_facts)
            continue

        try:
            result = extract(agent, paper.pdf, chunk.pages, prompt)
        except AgentRunError as error:
            print(
                f"Normal extraction failed for pages {chunk.pages}: {error}",
                flush=True,
            )
            print("Retrying with a simpler extraction prompt...", flush=True)

            fallback_prompt = (
                prompt.split("\nExtract at most 3 important facts")[0]
                + "\nExtract at most 3 important facts from this page. "
                "Use exact quotations from the PDF. "
                "Only report facts supported by those quotations. "
                "If numerical table evidence cannot be quoted exactly, "
                "extract other important supported facts instead. "
                "Return a valid ChunkFacts response."
            )

            guard.check(fallback_prompt, context)
            result = extract(agent, paper.pdf, chunk.pages, fallback_prompt)

        save_extraction_checkpoint(
            checkpoint_dir,
            paper,
            chunk.pages,
            result.facts,
        )

        facts.extend(result.facts)

        print(
            f"Completed pages {chunk.pages}: {len(result.facts)} facts",
            flush=True,
        )

    rows = write_rows(ctx, paper, facts)

    return Ingested(paper, facts, rows, check(ctx, rows))


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


def locate_fact_evidence(paper: Paper, fact: Fact) -> dict | None:
    """Locate PDF evidence, using numerical cells for benchmark results."""

    with pdfplumber.open(paper.pdf) as pdf:
        if not 1 <= fact.page <= len(pdf.pages):
            return None

        page = pdf.pages[fact.page - 1]

        # Ordinary facts retain exact quotation evidence.
        if fact.kind != "benchmark" or fact.result_value is None:
            boxes = find_quote(page, fact.quote)
            if not boxes:
                return None

            return {
                "sha256": paper.sha256,
                "page": fact.page,
                "quote": fact.quote,
                "bbox": boxes[0],
            }

        # Verify the full table row before locating the value.
        row_boxes = find_quote(page, fact.quote)

        if not row_boxes:
            row_boxes = find_quote(
                page,
                fact.quote,
                allow_gaps=True,
            )

        if not row_boxes:
            return None

        # Locate the exact numerical value.
        value = str(fact.result_value)
        value_boxes = find_quote(page, value)

        if not value_boxes:
            return None

        # Select a value inside the verified table row.
        for row in row_boxes:
            for box in value_boxes:
                if (
                    row[0] <= box[0]
                    and row[1] <= box[1]
                    and box[2] <= row[2]
                    and box[3] <= row[3]
                ):
                    return {
                        "sha256": paper.sha256,
                        "page": fact.page,
                        "value": value,
                        "bbox": box,
                    }

        return None


def highlight_fact_evidence(
    paper: Paper,
    fact: Fact,
    evidence: dict,
) -> Path:
    """Highlight the exact PDF region referenced by the evidence."""

    annotated = paper.pdf.parent.parent / "annotated" / paper.pdf.name
    page_no = evidence["page"]
    bbox = evidence["bbox"]

    if "quote" in evidence:
        text = evidence["quote"]
    elif "value" in evidence:
        text = str(evidence["value"])
        with pdfplumber.open(paper.pdf) as pdf:
            page = pdf.pages[page_no - 1]
            matches = find_quote(page, text)

        if not any(
            all(abs(a - b) < 0.01 for a, b in zip(match, bbox)) for match in matches
        ):
            raise ValueError(f"Numerical evidence bbox does not match {text}")
    else:
        raise ValueError(f"Unsupported evidence format for {fact.entity}")

    mark = (
        page_no,
        text,
        f"{fact.kind}: {fact.entity}",
        bbox,
    )
    result = highlight(paper.pdf, annotated, [mark])
    if not result or not result[0]:
        raise ValueError(f"Could not highlight evidence for {fact.entity}")

    return annotated


def register_annotated_pdf(
    ctx: Context,
    paper: Paper,
    annotated: Path,
) -> None:
    """Register an annotated PDF linked to its original paper."""

    RegisterMedia().submit(
        ctx,
        {
            "path": str(annotated.resolve()),
            "origin": f"https://arxiv.org/abs/{paper.arxiv_id}",
            "annotates": paper.sha256,
        },
    )


def model_slug(name: str) -> str:
    """Convert a model or dataset name into a stable identifier."""

    slug = name.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = slug.strip("-")

    aliases = {
        "openx-embodiment": "open-x-embodiment",
        "openx": "open-x-embodiment",
        "open-x-dataset": "open-x-embodiment",
        "bridgedatav2": "bridgedata-v2",
        "bridge-data-v2": "bridgedata-v2",
        "openvla-fine-tuned": "openvla",
        "libero-demonstration-data": "libero",
    }

    return aliases.get(slug, slug)


def build_model_row(ctx: Context, fact: Fact, evidence: dict) -> dict:
    """Build a model row using verified PDF evidence."""

    return {
        "iri": f"{ctx.iri_base}models/{model_slug(fact.entity)}",
        "title": fact.entity,
        "description": fact.sentence,
        "evidence": [evidence],
    }


def build_dataset_row(ctx: Context, fact: Fact, evidence: dict) -> dict:
    """Build a dataset row using verified PDF evidence."""

    dataset_name = model_slug(fact.entity)

    collection_methods = {
        "droid": [
            "https://kdb.aegean.ai/datasets/collection/human-collected",
        ],
        "open-x-embodiment": [
            "https://kdb.aegean.ai/vla-datasets/collection/cross-embodiment-pooling",
            "https://kdb.aegean.ai/datasets/collection/pooled",
        ],
        "bridgedata-v2": [
            "https://kdb.aegean.ai/vla-datasets/collection/teleoperation",
            "https://kdb.aegean.ai/vla-datasets/collection/scripted-policy",
        ],
        "libero": [
            "https://kdb.aegean.ai/vla-datasets/collection/teleoperation",
            "https://kdb.aegean.ai/datasets/collection/human-collected",
        ],
    }

    if dataset_name not in collection_methods:
        raise ValueError(f"No verified collection method for dataset: {fact.entity}")

    row = {
        "iri": f"{ctx.iri_base}datasets/{dataset_name}",
        "title": fact.entity,
        "description": fact.sentence,
        "collection": collection_methods[dataset_name],
        "evidence": [evidence],
    }

    return row


def build_result_row(
    ctx: Context,
    fact: Fact,
    evidence: dict,
) -> dict:
    """Build a benchmark result row with grounded evidence."""
    required = {
        "model": fact.result_model,
        "benchmark": fact.result_benchmark,
        "suite": fact.result_suite,
        "task": fact.result_task,
        "embodiment": fact.result_embodiment,
        "value": fact.result_value,
        "metric": fact.result_metric,
    }

    missing = [name for name, value in required.items() if value is None or value == ""]

    if missing:
        raise ValueError(f"Missing result fields: {', '.join(missing)}")

    model_name = model_slug(fact.result_model)
    benchmark_name = model_slug(fact.result_benchmark)
    metric_name = model_slug(fact.result_metric)

    suite_name = model_slug(fact.result_suite) if fact.result_suite else None

    task_name = model_slug(fact.result_task) if fact.result_task else None

    embodiment_name = (
        model_slug(fact.result_embodiment) if fact.result_embodiment else None
    )

    perturbation_aliases = {
        "camera": "camera-viewpoint",
        "camera-perturbation": "camera-viewpoint",
        "camera-viewpoint": "camera-viewpoint",
        "robot": "robot-initial-state",
        "robot-initial-state": "robot-initial-state",
        "language": "language-instruction",
        "language-instruction": "language-instruction",
        "light": "light-conditions",
        "lighting": "light-conditions",
        "light-conditions": "light-conditions",
        "background": "background-texture",
        "background-texture": "background-texture",
        "noise": "sensor-noise",
        "sensor-noise": "sensor-noise",
        "layout": "object-layout",
        "object-layout": "object-layout",
    }

    perturbation_name = None

    if fact.result_perturbation:
        perturbation_key = model_slug(fact.result_perturbation)

        perturbation_name = perturbation_aliases.get(perturbation_key)

        if perturbation_name is None:
            raise ValueError(f"Unknown perturbation: {fact.result_perturbation}")

    condition_name = perturbation_name or "original"

    result_id = (
        f"{model_name}-{benchmark_name}-"
        f"{suite_name or 'all'}-{condition_name}-"
        f"{metric_name}-{fact.result_value}"
    )

    condition_title = fact.result_perturbation if perturbation_name else "Original"

    row = {
        "iri": f"{ctx.iri_base}results/{result_id}",
        "title": (
            f"{fact.result_model} on {fact.result_benchmark} "
            f"({condition_title}): {fact.result_value}"
        ),
        "model": f"{ctx.iri_base}models/{model_name}",
        "benchmark": (f"https://kdb.aegean.ai/robotics/benchmarks/{benchmark_name}"),
        "value": fact.result_value,
        "metric": fact.result_metric,
        "trials_reported": fact.result_trials is not None,
        "evidence": [evidence],
    }

    if suite_name is not None:
        row["suite"] = f"https://kdb.aegean.ai/robotics/benchmarks/{suite_name}"

    if perturbation_name is not None:
        row["perturbation"] = (
            f"https://kdb.aegean.ai/robotics/perturbations/{perturbation_name}"
        )

    if task_name is not None:
        row["task"] = f"https://kdb.aegean.ai/robotics/tasks/{task_name}"

    if embodiment_name is not None:
        row["embodiment"] = (
            f"https://kdb.aegean.ai/robotics/embodiments/{embodiment_name}"
        )

    if fact.result_trials is not None:
        row["trials"] = fact.result_trials

    return row


def build_trained_on_row(ctx: Context, fact: Fact, evidence: dict) -> dict | None:
    """Build a training relationship supported by PDF evidence."""

    if fact.kind != "dataset" or not fact.related_model or not fact.training_role:
        return None

    model_iri = f"{ctx.iri_base}models/{model_slug(fact.related_model)}"
    dataset_iri = f"{ctx.iri_base}datasets/{model_slug(fact.entity)}"

    row = {
        "iri": (
            f"{ctx.iri_base}trained-on/"
            f"{model_slug(fact.related_model)}-"
            f"{model_slug(fact.entity)}"
        ),
        "model": model_iri,
        "dataset": dataset_iri,
        "evidence": [evidence],
    }

    if fact.training_role:
        row["role"] = f"https://kdb.aegean.ai/datasets/roles/{fact.training_role}"

    return row


def training_references_exist(ctx: Context, row: dict) -> bool:
    """Check that the referenced model and dataset exist."""

    model = ctx.lake.con.execute(
        "SELECT 1 FROM models WHERE iri = ?",
        [row["model"]],
    ).fetchone()

    dataset = ctx.lake.con.execute(
        "SELECT 1 FROM datasets WHERE iri = ?",
        [row["dataset"]],
    ).fetchone()

    return model is not None and dataset is not None


def result_model_exists(ctx: Context, row: dict) -> bool:
    """Check that a result references an existing model."""

    model = ctx.lake.con.execute(
        "SELECT 1 FROM models WHERE iri = ?",
        [row["model"]],
    ).fetchone()

    return model is not None


def preserve_existing_evidence(
    ctx: Context,
    table: str,
    rows: list[dict],
) -> None:
    """Preserve historical evidence except for numerical Result rows."""

    import json

    # Result evidence must match the current verified numerical cell.
    # Do not merge outdated table-row quotations into Results.
    if table == "results":
        return

    # Preserve existing evidence for models, datasets,
    # and training relationships.
    for row in rows:
        existing = ctx.lake.con.execute(
            f"SELECT evidence FROM {table} WHERE iri = ?",
            [row["iri"]],
        ).fetchone()

        if existing is None or existing[0] is None:
            continue

        old_evidence = existing[0]

        if isinstance(old_evidence, str):
            old_evidence = json.loads(old_evidence)

        merged = list(old_evidence)

        for evidence in row.get("evidence", []):
            if evidence not in merged:
                merged.append(evidence)

        row["evidence"] = merged


# Model classifications excluded after semantic review.
EXCLUDED_MODEL_SLUGS = frozenset(
    {
        "er",
        "ewc",
        "packnet",
        "seql",
        "resnet-rnn-policy-architecture",
        "resnet-t-policy-architecture",
    }
)


def write_rows(
    ctx: Context,
    paper: Paper,
    facts: list[Fact],
) -> list[str]:
    metadata = PAPERS.get(paper.arxiv_id)

    if metadata is None:
        raise ValueError(f"Missing metadata for paper {paper.arxiv_id}")

    paper_iri = f"{ctx.iri_base}papers/{paper.arxiv_id}"

    params = {
        "class_iri": "https://kdb.aegean.ai/vla/classes/paper",
        "rows": [
            {
                "iri": paper_iri,
                "title": metadata["title"],
                "arxiv_id": paper.arxiv_id,
                "version": metadata["version"],
                "media": paper.sha256,
            }
        ],
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    models_by_iri = {}
    datasets_by_iri = {}
    training_by_iri = {}
    results_by_iri = {}

    for fact in facts:
        # Process numerical benchmark results separately.
        if fact.kind == "benchmark":
            if fact.result_value is None:
                continue

            evidence = locate_fact_evidence(paper, fact)

            if evidence is None:
                print(f"Skipping result for {fact.entity}: evidence not found")
                continue

            try:
                row = build_result_row(ctx, fact, evidence)
            except ValueError as error:
                print(f"Skipping result for {fact.entity}: {error}")
                continue

            highlight_fact_evidence(paper, fact, evidence)

            result_iri = row["iri"]

            if result_iri not in results_by_iri:
                results_by_iri[result_iri] = row
            else:
                existing = results_by_iri[result_iri]

                if evidence not in existing["evidence"]:
                    existing["evidence"].append(evidence)

            continue

        # Process model and dataset facts.
        if fact.kind not in ("model", "dataset"):
            continue

        # Skip learning algorithms and duplicate architecture records.
        if (
            fact.kind == "model"
            and model_slug(fact.entity) in EXCLUDED_MODEL_SLUGS
        ):
            print(
                f"Skipping {fact.entity}: not an independent model",
                flush=True,
            )
            continue

        # Skip robot setups incorrectly classified as datasets.
        if fact.kind == "dataset" and model_slug(fact.entity) in {
            "franka-tabletop",
            "franka-droid",
        }:
            print(
                f"Skipping {fact.entity}: robot setup, not dataset",
                flush=True,
            )
            continue

        evidence = locate_fact_evidence(paper, fact)

        if evidence is None:
            print(f"Skipping {fact.entity}: evidence not found")
            continue

        # Build the model or dataset row.
        if fact.kind == "model":
            row = build_model_row(ctx, fact, evidence)
            rows_by_iri = models_by_iri
        else:
            try:
                row = build_dataset_row(ctx, fact, evidence)
            except ValueError as error:
                print(
                    f"Skipping dataset {fact.entity}: {error}",
                    flush=True,
                )
                continue

            rows_by_iri = datasets_by_iri

        # Highlight only accepted facts.
        highlight_fact_evidence(paper, fact, evidence)

        entity_iri = row["iri"]

        if entity_iri not in rows_by_iri:
            rows_by_iri[entity_iri] = row
        else:
            existing = rows_by_iri[entity_iri]

            if evidence not in existing["evidence"]:
                existing["evidence"].append(evidence)

        # Collect training relationships.
        if fact.kind == "dataset" and fact.related_model:
            training_row = build_trained_on_row(ctx, fact, evidence)

            if training_row is not None:
                training_iri = training_row["iri"]

                if training_iri not in training_by_iri:
                    training_by_iri[training_iri] = training_row
                else:
                    existing = training_by_iri[training_iri]

                    if evidence not in existing["evidence"]:
                        existing["evidence"].append(evidence)

    # Prepare collected rows.
    model_rows = list(models_by_iri.values())
    dataset_rows = list(datasets_by_iri.values())
    training_rows = list(training_by_iri.values())
    result_rows = list(results_by_iri.values())

    # Check ontology references before submitting benchmark results.
    known_terms = set()

    if result_rows:
        bundle = load_bundle(ctx.root)
        known_terms = {
            page.frontmatter["iri"]
            for page in bundle.concepts
            if page.frontmatter
            and page.frontmatter.get("type") == "Term"
            and page.frontmatter.get("iri")
        }

    valid_ontology_results = []

    for row in result_rows:
        missing_terms = [
            (field, row[field])
            for field in (
                "benchmark",
                "suite",
                "task",
                "embodiment",
                "perturbation",
            )
            if row.get(field) and row[field] not in known_terms
        ]

        if missing_terms:
            print(
                f"Skipping result {row['iri']}: "
                "undefined ontology references: "
                + ", ".join(f"{field}={iri}" for field, iri in missing_terms),
                flush=True,
            )
            continue

        valid_ontology_results.append(row)

    result_rows = valid_ontology_results

    print(f"Prepared {len(training_rows)} training relationships")
    print(f"Prepared {len(model_rows)} verified Model rows")
    print(f"Prepared {len(dataset_rows)} verified Dataset rows")
    print(f"Prepared {len(result_rows)} benchmark Result rows")

    written_rows = [f"papers/{paper_iri}"]

    # Register annotated PDF for accepted evidence.
    if model_rows or dataset_rows or result_rows:
        annotated = paper.pdf.parent.parent / "annotated" / paper.pdf.name
        register_annotated_pdf(ctx, paper, annotated)

    # Write models.
    if model_rows:
        preserve_existing_evidence(ctx, "models", model_rows)

        model_params = {
            "class_iri": "https://kdb.aegean.ai/vla/classes/model",
            "rows": model_rows,
        }

        model_action = UpsertObjects()
        model_plan = model_action.dry_run(ctx, model_params)
        model_action.submit(ctx, model_params, model_plan)

        for row in model_rows:
            written_rows.append(f"models/{row['iri']}")

    # Save datasets.
    if dataset_rows:
        preserve_existing_evidence(ctx, "datasets", dataset_rows)

        # Existing datasets retain their established metadata.
        # Only append new evidence.
        for row in dataset_rows:
            exists = ctx.lake.con.execute(
                "SELECT 1 FROM datasets WHERE iri = ?",
                [row["iri"]],
            ).fetchone()

            if exists is not None:
                row.pop("title", None)
                row.pop("description", None)
                row.pop("collection", None)

        dataset_params = {
            "class_iri": "https://kdb.aegean.ai/vla/classes/dataset",
            "rows": dataset_rows,
        }

        dataset_action = UpsertObjects()
        dataset_plan = dataset_action.dry_run(ctx, dataset_params)
        dataset_action.submit(ctx, dataset_params, dataset_plan)

        for row in dataset_rows:
            written_rows.append(f"datasets/{row['iri']}")

    # Save training relationships only when references exist.
    valid_training_rows = [
        row for row in training_rows if training_references_exist(ctx, row)
    ]

    if valid_training_rows:
        preserve_existing_evidence(ctx, "trained_on", valid_training_rows)

        training_params = {
            "class_iri": "https://kdb.aegean.ai/vla/classes/trained-on",
            "rows": valid_training_rows,
        }

        training_action = UpsertObjects()
        training_plan = training_action.dry_run(ctx, training_params)
        training_action.submit(ctx, training_params, training_plan)

        for row in valid_training_rows:
            written_rows.append(f"trained_on/{row['iri']}")

    # Save benchmark results only when the model exists.
    valid_result_rows = [row for row in result_rows if result_model_exists(ctx, row)]

    if valid_result_rows:
        preserve_existing_evidence(ctx, "results", valid_result_rows)

        result_params = {
            "class_iri": "https://kdb.aegean.ai/vla/classes/result",
            "rows": valid_result_rows,
        }

        result_action = UpsertObjects()
        result_plan = result_action.dry_run(ctx, result_params)
        result_action.submit(ctx, result_params, result_plan)

        for row in valid_result_rows:
            written_rows.append(f"results/{row['iri']}")

    return written_rows
