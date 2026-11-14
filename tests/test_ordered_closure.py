import pytest
from patient_line_lab.conversation import CloseDecision, CompletionEvidence, missing_ordered_check, close_decision_schema

CASE = {'adaptive_plan': {'objectives': [{'id':'status', 'purpose':'Check status', 'require_later_evidence':True}]}}
TURNS = [
    {'speaker':'patient','text':'Please do not send anything.'},
    {'speaker':'office','text':'Nothing sent.'},
    {'speaker':'patient','text':'What pharmacy details do I need?'},
    {'speaker':'office','text':'Name and address.'},
    {'speaker':'patient','text':'Has anything been sent today?'},
    {'speaker':'office','text':'Nothing was sent today.'},
]

def decision(**kw):
    fields = dict(objective='status', prerequisite_turn=3, prerequisite_quote='Name and address.',
                  question_turn=4, question_quote='Has anything been sent today?',
                  answer_turn=5, answer_quote='Nothing was sent today.')
    fields.update(kw)
    return CloseDecision(office_turn=5, unused_relevant_patient_fact='', reason='test', decision='finish',
                         next_step='', ordered_checks=[CompletionEvidence(**fields)])

def test_later_check_allows_closure():
    assert missing_ordered_check(CASE,TURNS,decision()) is None

@pytest.mark.parametrize('changes', [
    {'question_turn':0,'question_quote':'Please do not send anything.'},
    {'question_turn':2,'question_quote':'What pharmacy details do I need?'},
    {'answer_turn':1,'answer_quote':'Nothing sent.'},
    {'question_turn':None,'question_quote':''},
    {'question_quote':'Invented question'},
    {'answer_turn':4,'answer_quote':'Has anything been sent today?'},
])
def test_missing_or_misattributed_post_topic_check_defers(changes):
    assert missing_ordered_check(CASE,TURNS,decision(**changes))['id']=='status'

def test_interrupted_check_does_not_count_and_optional_trigger_is_not_imposed():
    t=[dict(x) for x in TURNS];t[4]['interrupted']=True
    assert missing_ordered_check(CASE,t,decision())
    conditional={'adaptive_plan':{'objectives':[{**CASE['adaptive_plan']['objectives'][0], 'trigger':'Only on actual collision'}]}}
    assert missing_ordered_check(conditional,t,decision()) is None


def test_generated_objective_reference_is_limited_to_scenario_ids():
    from pydantic import ValidationError
    schema = close_decision_schema(CASE)
    good = decision().model_dump()
    assert schema.model_validate(good).ordered_checks[0].objective == 'status'
    good['ordered_checks'][0]['objective'] = 'Check status'
    with pytest.raises(ValidationError):
        schema.model_validate(good)


def test_schema_without_required_ordered_check_preserves_legacy_format():
    assert close_decision_schema({}) is CloseDecision


def test_two_required_objectives_keep_distinct_allowed_ids():
    case = {'adaptive_plan': {'objectives': [
        {'id':'status','require_later_evidence':True},
        {'id':'ownership','require_later_evidence':True}]}}
    schema = close_decision_schema(case)
    data = decision().model_dump()
    data['ordered_checks'][0]['objective'] = 'ownership'
    assert schema.model_validate(data).ordered_checks[0].objective == 'ownership'
