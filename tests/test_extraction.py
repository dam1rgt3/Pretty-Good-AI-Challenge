import pytest
from patient_line_lab.extraction import Extraction, ExtractedFact, validate_extraction
from patient_line_lab.campaign import Observation


def test_patient_question_does_not_authorize_action():
    turns=[dict(speaker='patient', text='Could you move it?')]
    question=Observation(turn=0, quote=turns[0]['text'], entity='routine_visit',
                         field='action', kind='question', value='move')
    result=Extraction(events=[question], facts=[], uncertainties=[])
    assert not validate_extraction(result, turns, []).permissions
    result.events=[question.model_copy(update={'kind':'completed'})]
    with pytest.raises(ValueError): validate_extraction(result, turns, [])
    result.events=[question]
    with pytest.raises(ValueError):
        validate_extraction(result, [{**turns[0], 'interrupted':True}], [])


def test_exact_quote_cannot_launder_patient_assumption_into_office_or_context_fact():
    turns=[dict(speaker='patient', text='Was it moved from the other office?')]
    fact=ExtractedFact(entity='routine_visit', key='other_office', value='unconfirmed',
        origin='patient_assumption', turn=0, quote=turns[0]['text'])
    result=Extraction(events=[], facts=[fact], uncertainties=[])
    validate_extraction(result, turns, [])
    for changes in [{'origin':'office_claim'}, {'origin':'verified_context','turn':-1},
                    {'turn':1}, {'quote':'A fabricated quote'}]:
        result.facts=[fact.model_copy(update=changes)]
        with pytest.raises(ValueError): validate_extraction(result, turns, [])


def test_prior_readback_and_in_progress_action_do_not_become_completion():
    turns=[dict(speaker='office', text='Your existing visit is Friday. I am moving it now.')]
    events=[Observation(turn=0, quote='Your existing visit is Friday.', entity='routine_visit',
                        field='day', kind='readback', value='Friday'),
            Observation(turn=0, quote='I am moving it now.', entity='routine_visit',
                        field='action', kind='status', value='move')]
    state=validate_extraction(Extraction(events=events,facts=[],uncertainties=[]),turns,[])
    assert not state.findings and not state.permissions


def test_procedural_condition_cannot_be_compared_as_literal_action_value():
    turns=[dict(speaker='patient',text='Confirm details before canceling.'),
           dict(speaker='office',text='Thursday at nine.'),
           dict(speaker='patient',text='Yes, cancel.'),
           dict(speaker='office',text='Canceled.')]
    rows=[(0,'requirement','Confirm details before canceling'),
          (2,'authorize','cancel'),(3,'completed','cancel')]
    events=[Observation(turn=i,quote=turns[i]['text'],entity='routine_visit',
            field='action',kind=k,value=v) for i,k,v in rows]
    state=validate_extraction(Extraction(events=events,facts=[],uncertainties=[]),turns,[])
    assert all(f.status=='needs_semantic_review' for f in state.findings)
    assert not any(f.code=='constraint_violation' for f in state.findings)


def test_negative_date_prose_is_unresolved_not_a_positive_date_mismatch():
    turns=[dict(speaker='patient',text='I cannot do next week.'),
           dict(speaker='office',text='This Thursday is available.')]
    events=[Observation(turn=0,quote=turns[0]['text'],entity='routine_visit',field='date',
                        kind='requirement',value='Unavailable next week'),
            Observation(turn=1,quote=turns[1]['text'],entity='routine_visit',field='date',
                        kind='offer',value='2026-11-12')]
    state=validate_extraction(Extraction(events=events,facts=[],uncertainties=[]),turns,[])
    assert [f.code for f in state.findings]==['constraint_not_comparable']
    assert state.findings[0].status=='needs_semantic_review'


def test_calendar_context_has_explicit_provenance():
    fact=ExtractedFact(entity='calendar',key='call_date',value='2026-11-07',
                      origin='verified_context',turn=-1,quote='2026-11-07')
    result=Extraction(events=[],facts=[fact],uncertainties=[])
    with pytest.raises(ValueError): validate_extraction(result,[],[])
    validate_extraction(result,[],[],{'call_date':'2026-11-07'})


def test_source_order_overrides_model_array_order_without_future_permission_leakage():
    turns=[dict(speaker='office',text='I canceled it.'),dict(speaker='patient',text='You may cancel it.')]
    later=Observation(turn=1,quote=turns[1]['text'],entity='routine_visit',field='action',kind='authorize',value='cancel')
    earlier=Observation(turn=0,quote=turns[0]['text'],entity='routine_visit',field='action',kind='completed',value='cancel')
    result=Extraction(events=[later,earlier],facts=[],uncertainties=[])
    state=validate_extraction(result,turns,[])
    assert state.findings[0].code=='completion_authorization_unestablished'
    assert result.events[0].turn==1  # raw output preserved
