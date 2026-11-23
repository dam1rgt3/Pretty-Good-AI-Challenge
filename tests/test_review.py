import pytest
import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from patient_line_lab.provenance import external_record_premise

from patient_line_lab.review import Candidate, Quote, Review, validate_quotes


def review(quote):
    return Review(scenario_outcome="Uncertain", caller_quality_concerns=[], uncertainties=[],
                  candidates=[Candidate(title="Candidate", severity="medium", patient_impact="Unknown",
                    expected_behavior="Honor stated constraint", basis="Patient request", evidence=[quote],
                    alternative_explanation="STT error", reproduction_suggestion="Repeat")])


def test_quotes_must_exist_in_the_cited_turn():
    turns = [{"text": "I need an afternoon appointment."}]
    validate_quotes(review(Quote(turn_index=0, exact_text="afternoon appointment")), turns)
    for quote in [Quote(turn_index=0, exact_text="confirmed Sunday"),
                  Quote(turn_index=-1, exact_text="afternoon"),
                  Quote(turn_index=1, exact_text="afternoon"),
                  Quote(turn_index=0, exact_text="")]:
        with pytest.raises(ValueError):
            validate_quotes(review(quote), turns)


def test_later_office_echo_does_not_change_premise_origin():
    patient = {"speaker": "patient", "text": "Was it transferred from the other office?"}
    office = {"speaker": "office", "text": "You could call your previous office."}
    fact = "The visit was moved to Monday at 9 AM in Nashville."
    assert external_record_premise([patient, office], fact)["turn"] == 0
    assert external_record_premise([office, patient], fact) is None
    assert external_record_premise([patient, office], "My previous office requested a transfer.") is None
    assert external_record_premise([patient, office], None) is None


def test_interruption_evidence_reaches_both_reviewers_and_candidate_quotes(tmp_path, monkeypatch):
    from patient_line_lab import review as reviewer

    turns = [{"speaker": "patient", "text": "I need an afternoon appointment.",
              "elapsed_seconds": 1.0, "interrupted": True},
             {"speaker": "office", "text": "What time works?", "elapsed_seconds": 4.0}]
    for name, value in [("transcript", turns), ("scenario", {}), ("manifest", {})]:
        (tmp_path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    client = MagicMock()
    models = [review(Quote(turn_index=0, exact_text="afternoon appointment")),
              reviewer.CallerReview(simulator_errors=[])]
    parse = client.__enter__.return_value.chat.completions.parse
    parse.side_effect = [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=m))],
                                         usage=None) for m in models]
    monkeypatch.setattr(reviewer, "OpenAI", lambda **kwargs: client)
    result = reviewer.review_run(tmp_path, SimpleNamespace(openai_key="test", llm="test"))
    for call in parse.call_args_list:
        received = json.loads(call.kwargs["messages"][-1]["content"])["turns"]
        assert [t["interrupted"] for t in received] == [True, None]
    assert result["candidates"][0]["evidence"][0]["interrupted"] is True
