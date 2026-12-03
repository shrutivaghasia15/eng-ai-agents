pytest_plugins = ["tests.test_starter"]

from kdbagent.ingest import (
    Fact,
    Paper,
    build_model_row,
    build_result_row,
    build_trained_on_row,
    model_slug,
    register,
    training_references_exist,
    write_rows,
)
from types import SimpleNamespace


class TestContext:
    iri_base = "https://data.aegean.ai/vla/test-team/"


def test_duplicate_model_facts():
    fact1 = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA is a vision-language-action model.",
        quote="First supporting quote.",
        page=1,
    )

    fact2 = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on robot demonstrations.",
        quote="Second supporting quote.",
        page=2,
    )

    evidence1 = {
        "sha256": "test-sha",
        "page": 1,
        "quote": fact1.quote,
        "bbox": [10, 20, 100, 40],
    }

    evidence2 = {
        "sha256": "test-sha",
        "page": 2,
        "quote": fact2.quote,
        "bbox": [10, 50, 100, 70],
    }

    rows_by_iri = {}

    for fact, evidence in [
        (fact1, evidence1),
        (fact2, evidence2),
    ]:
        row = build_model_row(TestContext(), fact, evidence)
        model_iri = row["iri"]

        if model_iri not in rows_by_iri:
            rows_by_iri[model_iri] = row
        else:
            existing = rows_by_iri[model_iri]
            if evidence not in existing["evidence"]:
                existing["evidence"].append(evidence)

    assert len(rows_by_iri) == 1

    model = next(iter(rows_by_iri.values()))
    assert model["title"] == "OpenVLA"
    assert len(model["evidence"]) == 2


def test_write_rows_with_duplicate_model_facts(ctx, paper):
    registered_paper = register(ctx, paper)

    fact1 = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on 970k robot episodes.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    fact2 = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was evaluated on LIBERO-Long.",
        quote="OpenVLA reaches 53.7 percent success on LIBERO-Long.",
        page=1,
    )

    rows = write_rows(ctx, registered_paper, [fact1, fact2])

    model_rows = [row for row in rows if row.startswith("models/")]

    assert len(model_rows) == 1
    assert model_rows[0].endswith("/models/openvla")

    from kdb_tools.tools import KdbTools

    checked = KdbTools(ctx.root, ctx=ctx).check_pages(rows)

    print("Validation and grounding result:", checked)
    assert not checked.errors

    evidence_count = ctx.lake.con.execute(
        """
        SELECT json_array_length(evidence)
        FROM models
        WHERE iri = ?
        """,
        [f"{ctx.iri_base}models/openvla"],
    ).fetchone()

    assert evidence_count is not None
    assert evidence_count[0] == 2


def test_write_rows_without_facts(ctx, paper):
    registered_paper = register(ctx, paper)

    rows = write_rows(ctx, registered_paper, [])

    assert len(rows) == 1
    assert rows[0].endswith("/papers/2406.09246")


def test_write_rows_with_dataset(ctx, paper):
    registered_paper = register(ctx, paper)

    fact = Fact(
        entity="Open X-Embodiment",
        kind="dataset",
        sentence="Open X-Embodiment contains robot training data.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    rows = write_rows(ctx, registered_paper, [fact])

    dataset_rows = [
        row for row in rows if row.startswith("datasets/")
    ]

    assert len(dataset_rows) == 1
    assert dataset_rows[0].endswith(
        "/datasets/open-x-embodiment"
    )

    evidence_count = ctx.lake.con.execute(
        """
        SELECT json_array_length(evidence)
        FROM datasets
        WHERE iri = ?
        """,
        [f"{ctx.iri_base}datasets/open-x-embodiment"],
    ).fetchone()

    assert evidence_count is not None
    assert evidence_count[0] == 1


def test_write_rows_with_duplicate_dataset_facts(ctx, paper):
    registered_paper = register(ctx, paper)

    fact1 = Fact(
        entity="Open X-Embodiment",
        kind="dataset",
        sentence="Open X-Embodiment contains robot training data.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    fact2 = Fact(
        entity="Open X-Embodiment",
        kind="dataset",
        sentence="Open X-Embodiment is used for robot learning.",
        quote="OpenVLA reaches 53.7 percent success on LIBERO-Long.",
        page=1,
    )

    rows = write_rows(ctx, registered_paper, [fact1, fact2])

    dataset_rows = [
        row for row in rows if row.startswith("datasets/")
    ]

    assert len(dataset_rows) == 1

    evidence_count = ctx.lake.con.execute(
        """
        SELECT json_array_length(evidence)
        FROM datasets
        WHERE iri = ?
        """,
        [f"{ctx.iri_base}datasets/open-x-embodiment"],
    ).fetchone()

    assert evidence_count is not None
    assert evidence_count[0] == 2


def test_build_trained_on_row():
    fact = Fact(
        entity="Open X-Embodiment",
        kind="dataset",
        sentence="OpenVLA was pretrained on Open X-Embodiment.",
        quote="Test quotation",
        page=1,
        related_model="OpenVLA",
        training_role="pretraining",
    )

    evidence = {
        "sha256": "test-sha",
        "page": 1,
        "quote": "Test quotation",
        "bbox": [10, 20, 100, 40],
    }

    row = build_trained_on_row(TestContext(), fact, evidence)

    assert row is not None
    assert row["model"].endswith("/models/openvla")
    assert row["dataset"].endswith("/datasets/open-x-embodiment")
    assert row["role"] == (
        "https://kdb.aegean.ai/datasets/roles/pretraining"
    )
    assert len(row["evidence"]) == 1


def test_training_references_missing(ctx):
    row = {
        "model": f"{ctx.iri_base}models/nonexistent-model",
        "dataset": f"{ctx.iri_base}datasets/nonexistent-dataset",
    }

    assert training_references_exist(ctx, row) is False


def test_training_references_exist(ctx, paper):
    registered_paper = register(ctx, paper)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on robot episodes.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    dataset_fact = Fact(
        entity="Open X-Embodiment",
        kind="dataset",
        sentence="A dataset used for robot learning.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    write_rows(ctx, registered_paper, [model_fact, dataset_fact])

    row = {
        "model": f"{ctx.iri_base}models/openvla",
        "dataset": f"{ctx.iri_base}datasets/open-x-embodiment",
    }

    assert training_references_exist(ctx, row) is True


def test_write_rows_with_training_relationship(ctx, paper):
    registered_paper = register(ctx, paper)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA is trained on robot episodes.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    dataset_fact = Fact(
        entity="Open X-Embodiment",
        kind="dataset",
        sentence="OpenVLA uses robot training data.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
        related_model="OpenVLA",
        training_role="pretraining",
    )

    rows = write_rows(
        ctx,
        registered_paper,
        [model_fact, dataset_fact],
    )

    training_rows = [
        row for row in rows
        if row.startswith("trained_on/")
    ]

    assert len(training_rows) == 1

    saved = ctx.lake.con.execute(
        """
        SELECT model, dataset, role
        FROM trained_on
        WHERE iri = ?
        """,
        [
            f"{ctx.iri_base}trained-on/"
            "openvla-open-x-embodiment"
        ],
    ).fetchone()

    assert saved is not None
    assert saved[0] == f"{ctx.iri_base}models/openvla"
    assert saved[1] == (
        f"{ctx.iri_base}datasets/open-x-embodiment"
    )
    assert saved[2] == (
        "https://kdb.aegean.ai/datasets/roles/pretraining"
    )


def test_dataset_alias_normalization():
    names = [
        "OpenX-Embodiment",
        "Open X-Embodiment",
        "Open X Embodiment",
    ]

    for name in names:
        assert model_slug(name) == "open-x-embodiment"


def test_build_result_row():
    fact = Fact(
        entity="OpenVLA",
        kind="benchmark",
        sentence="Fine-tuned OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote="53.7",
        page=37,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_task="long-horizon-manipulation",
        result_embodiment="franka-panda",
        result_value=53.7,
        result_metric="success rate (%)",
        result_trials=1500,
    )

    evidence = {
        "sha256": "test-sha",
        "page": 37,
        "quote": "53.7",
        "bbox": [379.15, 170.59, 389.15, 176.31],
    }

    row = build_result_row(TestContext(), fact, evidence)

    assert row["model"] == (
        "https://data.aegean.ai/vla/test-team/models/openvla"
    )
    assert row["benchmark"] == (
        "https://kdb.aegean.ai/robotics/benchmarks/libero"
    )
    assert row["suite"] == (
        "https://kdb.aegean.ai/robotics/benchmarks/libero-long"
    )
    assert row["task"] == (
        "https://kdb.aegean.ai/robotics/tasks/long-horizon-manipulation"
    )
    assert row["embodiment"] == (
        "https://kdb.aegean.ai/robotics/embodiments/franka-panda"
    )
    assert row["value"] == 53.7
    assert row["metric"] == "success rate (%)"
    assert row["trials"] == 1500
    assert row["trials_reported"] is True
    assert row["evidence"] == [evidence]


def test_build_result_row_missing_conditions():
    import pytest

    fact = Fact(
        entity="OpenVLA",
        kind="benchmark",
        sentence="OpenVLA reports a benchmark result.",
        quote="53.7",
        page=37,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_value=53.7,
        result_metric="success rate (%)",
    )

    evidence = {
        "sha256": "test-sha",
        "page": 37,
        "quote": "53.7",
        "bbox": [379.15, 170.59, 389.15, 176.31],
    }

    with pytest.raises(
        ValueError,
        match="Missing result fields: task, embodiment",
    ):
        build_result_row(TestContext(), fact, evidence)


def test_result_model_exists(ctx, paper):
    from kdbagent.ingest import result_model_exists

    model_iri = f"{ctx.iri_base}models/openvla"

    existing_result = {"model": model_iri}
    missing_result = {
        "model": f"{ctx.iri_base}models/unknown-model"
    }

    assert result_model_exists(ctx, missing_result) is False

    registered_paper = register(ctx, paper)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on robot episodes.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    write_rows(ctx, registered_paper, [model_fact])

    assert result_model_exists(ctx, existing_result) is True


def test_write_rows_collects_result_without_saving(ctx):
    from pathlib import Path

    real_pdf = (
        Path(__file__).resolve().parents[1]
        / "kdb"
        / "papers"
        / "2406.09246.pdf"
    )

    assert real_pdf.exists(), "OpenVLA PDF not found"

    registered_paper = register(ctx, real_pdf)

    fact = Fact(
        entity="OpenVLA",
        kind="benchmark",
        sentence="OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote="53.7",
        page=37,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_task="long-horizon-manipulation",
        result_embodiment="franka-panda",
        result_value=53.7,
        result_metric="success rate (%)",
        result_trials=1500,
    )

    rows = write_rows(ctx, registered_paper, [fact])

    result_rows = [
        row for row in rows
        if row.startswith("results/")
    ]

    assert result_rows == []

    saved_count = ctx.lake.con.execute(
        "SELECT COUNT(*) FROM results"
    ).fetchone()[0]

    assert saved_count == 0


def test_save_result_to_temporary_lake(ctx, paper):
    from kdb_tools.actions.objects import UpsertObjects
    from kdb_tools.tools import KdbTools
    from kdbagent.ingest import (
        locate_fact_evidence,
        result_model_exists,
    )

    import shutil
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "kdb"
        / "ontology"
        / "robotics"
    )

    destination = (
        ctx.root
        / "ontology"
        / "robotics"
    )

    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
    )

    registered_paper = register(ctx, paper)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on robot episodes.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    write_rows(ctx, registered_paper, [model_fact])

    result_fact = Fact(
        entity="OpenVLA",
        kind="benchmark",
        sentence="OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote="OpenVLA reaches 53.7 percent success on LIBERO-Long.",
        page=1,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_task="long-horizon-manipulation",
        result_embodiment="franka-panda",
        result_value=53.7,
        result_metric="success rate (%)",
        result_trials=1500,
    )


    evidence = locate_fact_evidence(
        registered_paper, result_fact
    )
    assert evidence is not None

    from kdbagent.ingest import (
        highlight_fact_evidence,
        register_annotated_pdf,
    )

    annotated = highlight_fact_evidence(
        registered_paper,
        result_fact,
        evidence,
    )

    register_annotated_pdf(
        ctx,
        registered_paper,
        annotated,
    )

    row = build_result_row(ctx, result_fact, evidence)

    assert result_model_exists(ctx, row)

    params = {
        "class_iri": "https://kdb.aegean.ai/vla/classes/result",
        "rows": [row],
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    saved = ctx.lake.con.execute(
        "SELECT value, metric, trials FROM results WHERE iri = ?",
        [row["iri"]],
    ).fetchone()

    assert saved == (53.7, "success rate (%)", 1500)

    checked = KdbTools(ctx.root, ctx=ctx).check_pages(
        [f"results/{row['iri']}"]
    )

    print("Result validation:", checked)
    assert not checked.errors


def test_write_rows_saves_result_with_existing_model(ctx, paper):
    from pathlib import Path
    import shutil
    from kdb_tools.tools import KdbTools

    source = (
        Path(__file__).resolve().parents[1]
        / "kdb"
        / "ontology"
        / "robotics"
    )
    destination = ctx.root / "ontology" / "robotics"

    shutil.copytree(source, destination, dirs_exist_ok=True)

    registered_paper = register(ctx, paper)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on robot episodes.",
        quote="OpenVLA is trained on 970k robot episodes.",
        page=1,
    )

    result_fact = Fact(
        entity="OpenVLA",
        kind="benchmark",
        sentence="OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote="OpenVLA reaches 53.7 percent success on LIBERO-Long.",
        page=1,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_task="long-horizon-manipulation",
        result_embodiment="franka-panda",
        result_value=53.7,
        result_metric="success rate (%)",
        result_trials=1500,
    )

    rows = write_rows(
        ctx,
        registered_paper,
        [model_fact, result_fact],
    )

    result_rows = [
        row for row in rows
        if row.startswith("results/")
    ]

    assert len(result_rows) == 1

    saved = ctx.lake.con.execute(
        """
        SELECT value, metric, trials
        FROM results
        WHERE model = ?
        """,
        [f"{ctx.iri_base}models/openvla"],
    ).fetchone()

    assert saved == (53.7, "success rate (%)", 1500)

    checked = KdbTools(ctx.root, ctx=ctx).check_pages(rows)

    print("Integration validation:", checked)
    assert not checked.errors
    assert not checked.warnings


def test_real_openvla_result_in_temporary_lake(ctx):
    from pathlib import Path
    import shutil
    from kdb_tools.tools import KdbTools

    project_root = Path(__file__).resolve().parents[1]

    real_pdf = (
        project_root
        / "kdb"
        / "papers"
        / "2406.09246.pdf"
    )

    assert real_pdf.exists()

    source = project_root / "kdb" / "ontology" / "robotics"
    destination = ctx.root / "ontology" / "robotics"

    shutil.copytree(source, destination, dirs_exist_ok=True)

    registered_paper = register(ctx, real_pdf)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA is a vision-language-action model.",
        quote="OpenVLA",
        page=1,
    )

    result_fact = Fact(
        entity="OpenVLA",
        kind="benchmark",
        sentence="Fine-tuned OpenVLA achieves 53.7% success on LIBERO-Long.",
        quote="53.7±1.3%",
        page=37,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_task="long-horizon-manipulation",
        result_embodiment="franka-panda",
        result_value=53.7,
        result_metric="success rate (%)",
        result_trials=1500,
    )

    rows = write_rows(
        ctx,
        registered_paper,
        [model_fact, result_fact],
    )

    result_rows = [
        row for row in rows
        if row.startswith("results/")
    ]

    assert len(result_rows) == 1

    saved = ctx.lake.con.execute(
        """
        SELECT value, metric, trials
        FROM results
        WHERE model = ?
        """,
        [f"{ctx.iri_base}models/openvla"],
    ).fetchone()

    assert saved == (53.7, "success rate (%)", 1500)

    checked = KdbTools(ctx.root, ctx=ctx).check_pages(rows)

    print("Real-paper validation:", checked)

    assert not checked.errors
    assert not checked.warnings


def test_result_without_task_or_embodiment(ctx):
    from pathlib import Path
    from kdb_tools.tools import KdbTools

    project_root = Path(__file__).resolve().parents[1]
    real_pdf = project_root / "kdb" / "papers" / "2406.09246.pdf"

    registered_paper = register(ctx, real_pdf)

    model_fact = Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA is a vision-language-action model.",
        quote="OpenVLA",
        page=1,
    )

    result_fact = Fact(
        entity="LIBERO",
        kind="benchmark",
        sentence="Fine-tuned OpenVLA achieved 53.7% success on LIBERO-Long.",
        quote="53.7±1.3%",
        page=37,
        result_model="OpenVLA",
        result_benchmark="libero",
        result_suite="libero-long",
        result_task=None,
        result_embodiment=None,
        result_value=53.7,
        result_metric="success rate (%)",
        result_trials=1500,
    )

    rows = write_rows(
        ctx,
        registered_paper,
        [model_fact, result_fact],
    )

    # Incomplete benchmark results should not be saved.
    result_rows = [
        row for row in rows
        if row.startswith("results/")
    ]

    assert len(result_rows) == 0

    # Confirm no result was inserted into DuckLake.
    saved_count = ctx.lake.con.execute(
        "SELECT COUNT(*) FROM results"
    ).fetchone()[0]

    assert saved_count == 0

    # The valid OpenVLA model should still be saved.
    model_count = ctx.lake.con.execute(
        """
        SELECT COUNT(*)
        FROM models
        WHERE iri = ?
        """,
        [f"{ctx.iri_base}models/openvla"],
    ).fetchone()[0]

    assert model_count == 1

    # Validate the remaining saved records.
    checked = KdbTools(ctx.root, ctx=ctx).check_pages(rows)

    print("Incomplete result validation:", checked)

    assert not checked.errors
    assert not checked.warnings


def test_checkpoint_survives_extraction_failure(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from kdb_tools.media import sha256_of
    from kdbagent import ingest

    pdf = Path("kdb/papers/2306.03310.pdf").resolve()

    paper = ingest.Paper(
        pdf=pdf,
        sha256=sha256_of(pdf.read_bytes()),
    )

    fact = ingest.Fact(
        quote="LIBERO",
        page=1,
        entity="LIBERO",
        kind="benchmark",
        sentence="LIBERO is a robot learning benchmark.",
    )

    def fake_chunks(pdf_path, pages_per_chunk):
        for page in [1, 2]:
            yield SimpleNamespace(pages=[page]), "Test prompt"

    def fake_extract(agent, pdf_path, pages, prompt):
        if pages == [2]:
            raise RuntimeError("Simulated interruption")

        return ingest.ChunkFacts(facts=[fact])

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        ingest,
        "register",
        lambda *args, **kwargs: paper,
    )

    monkeypatch.setattr(
        ingest,
        "pdf_chunks",
        fake_chunks,
    )

    monkeypatch.setattr(
        ingest,
        "extract",
        fake_extract,
    )

    monkeypatch.setattr(
        ingest.guard,
        "check",
        lambda *args, **kwargs: None,
    )

    import pytest

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        ingest.ingest(
            ctx=None,
            pdf=pdf,
            agent=None,
            context=32768,
        )

    checkpoint_dir = (
        tmp_path / "checkpoints" / paper.arxiv_id
    )

    recovered = ingest.load_extraction_checkpoint(
        checkpoint_dir,
        paper,
        [1],
    )

    assert recovered is not None
    assert len(recovered) == 1
    assert recovered[0].entity == "LIBERO"

    assert not (
        checkpoint_dir
        / f"{paper.arxiv_id}-pages-2.json"
    ).exists()


def test_ingest_resumes_from_checkpoint(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import pytest
    from kdb_tools.media import sha256_of
    from kdbagent import ingest

    pdf = Path("kdb/papers/2306.03310.pdf").resolve()

    paper = ingest.Paper(
        pdf=pdf,
        sha256=sha256_of(pdf.read_bytes()),
    )

    fact = ingest.Fact(
        quote="LIBERO",
        page=1,
        entity="LIBERO",
        kind="benchmark",
        sentence="LIBERO is a robot learning benchmark.",
    )

    def fake_chunks(pdf_path, pages_per_chunk):
        for page in [1, 2]:
            yield SimpleNamespace(pages=[page]), "Test prompt"

    calls = []
    attempt = [1]

    def fake_extract(agent, pdf_path, pages, prompt):
        calls.append((attempt[0], pages[0]))

        if attempt[0] == 1 and pages == [2]:
            raise RuntimeError("Simulated interruption")

        if pages == [1]:
            return ingest.ChunkFacts(facts=[fact])

        return ingest.ChunkFacts(facts=[])

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        ingest, "register", lambda *args, **kwargs: paper
    )
    monkeypatch.setattr(ingest, "pdf_chunks", fake_chunks)
    monkeypatch.setattr(ingest, "extract", fake_extract)
    monkeypatch.setattr(
        ingest.guard, "check", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ingest, "write_rows", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        ingest,
        "check",
        lambda *args, **kwargs: SimpleNamespace(),
    )

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        ingest.ingest(None, pdf, None, 32768)

    attempt[0] = 2
    result = ingest.ingest(None, pdf, None, 32768)

    assert calls == [(1, 1), (1, 2), (2, 2)]
    assert len(result.facts) == 1
    assert result.facts[0].entity == "LIBERO"


def test_dataset_requires_verified_collection_method():
    from types import SimpleNamespace
    import pytest
    from kdbagent.ingest import Fact, build_dataset_row

    ctx = SimpleNamespace(
        iri_base="https://data.aegean.ai/vla/shruti-sv3454/"
    )

    evidence = {
        "page": 1,
        "quote": "Test evidence",
        "sha256": "test-sha256",
    }

    libero_fact = Fact(
        quote="human-teleoperated demonstration data",
        page=1,
        entity="LIBERO",
        kind="dataset",
        sentence="LIBERO provides human-teleoperated demonstrations.",
    )

    row = build_dataset_row(ctx, libero_fact, evidence)

    assert row["title"] == "LIBERO"
    assert len(row["collection"]) == 2
    assert row["evidence"] == [evidence]

    unsupported_fact = Fact(
        quote="Ego4D",
        page=4,
        entity="Ego4D",
        kind="dataset",
        sentence="Ego4D is an activity dataset.",
    )

    with pytest.raises(
        ValueError,
        match="No verified collection method",
    ):
        build_dataset_row(ctx, unsupported_fact, evidence)


def test_write_rows_skips_unsupported_dataset(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from kdbagent import ingest

    class FakeAction:
        submitted = []

        def dry_run(self, ctx, params):
            return params

        def submit(self, ctx, params, plan):
            self.submitted.append(params)
            return "test-action"

    FakeAction.submitted = []

    paper = SimpleNamespace(
        arxiv_id="2306.03310",
        pdf=Path("kdb/papers/2306.03310.pdf"),
        sha256="test-sha",
    )

    ctx = SimpleNamespace(
        iri_base="https://data.aegean.ai/vla/shruti-sv3454/"
    )

    fact = ingest.Fact(
        quote="Ego4D",
        page=4,
        entity="Ego4D",
        kind="dataset",
        sentence="Ego4D is an activity dataset.",
    )

    monkeypatch.setattr(ingest, "UpsertObjects", FakeAction)
    monkeypatch.setattr(
        ingest,
        "locate_fact_evidence",
        lambda paper, fact: {
            "page": 4,
            "quote": "Ego4D",
            "sha256": "test-sha",
        },
    )
    monkeypatch.setattr(
        ingest,
        "highlight_fact_evidence",
        lambda *args: None,
    )

    written = ingest.write_rows(ctx, paper, [fact])

    assert len(FakeAction.submitted) == 1
    assert all(
        params["class_iri"]
        != "https://kdb.aegean.ai/vla/classes/dataset"
        for params in FakeAction.submitted
    )
    assert len(written) == 1


def test_write_rows_skips_excluded_models(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from kdbagent import ingest

    class FakeAction:
        submitted = []

        def dry_run(self, ctx, params):
            return params

        def submit(self, ctx, params, plan):
            self.submitted.append(params)
            return "test-action"

    FakeAction.submitted = []

    paper = SimpleNamespace(
        arxiv_id="2306.03310",
        pdf=Path("kdb/papers/2306.03310.pdf"),
        sha256="test-sha",
    )

    ctx = SimpleNamespace(
        iri_base="https://data.aegean.ai/vla/shruti-sv3454/"
    )

    excluded = [
        "ER",
        "EWC",
        "PACKNET",
        "SEQL",
        "RESNET-RNN policy architecture",
        "RESNET-T policy architecture",
    ]

    facts = [
        ingest.Fact(
            quote=name,
            page=1,
            entity=name,
            kind="model",
            sentence=f"{name} is discussed in the paper.",
        )
        for name in excluded
    ]

    monkeypatch.setattr(ingest, "UpsertObjects", FakeAction)

    written = ingest.write_rows(ctx, paper, facts)

    assert len(FakeAction.submitted) == 1
    assert FakeAction.submitted[0]["class_iri"] == (
        "https://kdb.aegean.ai/vla/classes/paper"
    )
    assert len(written) == 1
