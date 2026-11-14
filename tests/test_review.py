import pytest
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
