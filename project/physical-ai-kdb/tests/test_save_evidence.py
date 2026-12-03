from types import SimpleNamespace
from unittest.mock import patch

from kdbagent.save import save_analysis


def test_save_analysis_preserves_numerical_evidence():
    result_iri = "https://example.org/results/ript-vla"
    evidence = {
        "sha256": "a" * 64,
        "page": 32,
        "value": "85.8",
        "bbox": [467.54, 504.71, 484.97, 514.67],
    }

    answer = SimpleNamespace(
        answerable=True,
        claims=[
            SimpleNamespace(
                text="RIPT-VLA reports 85.8% success.",
                object=result_iri,
                evidence=[0],
            )
        ],
    )

    ctx = SimpleNamespace(
        root=None,
        iri_base="https://example.org/",
    )

    with (
        patch("kdbagent.save.KdbTools") as tools_class,
        patch("kdbagent.save.UpsertObjects") as action_class,
    ):
        tools_class.return_value.get_object.return_value = {
            "iri": result_iri,
            "evidence": [evidence],
        }

        action = action_class.return_value
        action.dry_run.return_value = "test-plan"

        iri = save_analysis(ctx, "What is RIPT-VLA's success rate?", answer)

        params = action.dry_run.call_args.args[1]
        saved = params["rows"][0]

        assert iri.startswith("https://example.org/analyses/")
        assert saved["evidence"] == [evidence]
        assert saved["drew_on"] == [result_iri]

        action.submit.assert_called_once_with(ctx, params, "test-plan")
