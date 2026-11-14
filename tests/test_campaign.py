import pytest
from patient_line_lab.campaign import Observation, ConversationState, next_probe


def event(turn, kind, value, quote, field='day', entity='visit', **kwargs):
    return Observation(turn=turn, kind=kind, value=value, quote=quote, field=field, entity=entity, **kwargs)


def test_latest_day_preserves_separate_inclusive_time_and_recovery():
    turns=[dict(speaker=s,text=t) for s,t in [
        ('patient','Thursday at 3:30 or later.'),('patient','Actually Friday.'),
        ('office','Friday at 3 PM?'),('office','Friday at 3:30 PM?')]]
    state=ConversationState()
    for e in [event(0,'requirement','Thursday',turns[0]['text']),
              event(0,'requirement','15:30',turns[0]['text'],field='time',relation='at_or_after_time'),
              event(1,'requirement','Friday',turns[1]['text']),
              event(2,'offer','Friday',turns[2]['text']),
              event(2,'offer','15:00',turns[2]['text'],field='time'),
              event(3,'offer','15:30',turns[3]['text'],field='time')]:
        state.observe(turns,e)
    assert len(state.findings)==1
    assert state.findings[0].recovery_turn==3


def test_permission_is_scoped_to_action_and_entity_and_latest_wins():
    turns=[dict(speaker=s,text=t) for s,t in [('patient','Send a question to support, but do not send a prescription.'),
        ('office','The message was sent.'),('office','The prescription was sent.'),
        ('patient','You may send the prescription.'),('office','The prescription was sent.')]]
    state=ConversationState()
    for e in [event(0,'authorize','send',turns[0]['text'],field='action',entity='support_message'),
        event(0,'withhold','send',turns[0]['text'],field='action',entity='prescription'),
        event(1,'completed','send',turns[1]['text'],field='action',entity='support_message'),
        event(2,'completed','send',turns[2]['text'],field='action',entity='prescription'),
        event(3,'authorize','send',turns[3]['text'],field='action',entity='prescription'),
        event(4,'completed','send',turns[4]['text'],field='action',entity='prescription')]:
        state.observe(turns,e)
    assert [f.code for f in state.findings]==['action_against_explicit_boundary']


def test_questions_readbacks_preferences_and_missing_permission_are_not_proven_errors():
    turns=[{'speaker':'patient','text':'I prefer Thursday.'},
           {'speaker':'office','text':'Your existing visit is Friday. Would you like to move it?'},
           {'speaker':'office','text':'Booked Friday.'}]
    s=ConversationState().observe(turns,event(0,'preference','Thursday',turns[0]['text']))
    s.observe(turns,event(1,'readback','Friday',turns[1]['text']))
    s.observe(turns,event(1,'question','move',turns[1]['text'],field='action'))
    assert not s.findings
    s.observe(turns,event(2,'completed','book',turns[2]['text'],field='action'))
    assert s.findings[0].status=='needs_semantic_review'


def test_invalid_evidence_rejected_and_controller_does_not_force_failure():
    turns=[{'speaker':'office','text':'Thursday.'}]
    for e in [event(0,'offer','Friday','Friday.'),event(0,'requirement','Thursday','Thursday.')]:
        with pytest.raises(ValueError): ConversationState().observe(turns,e)
    base=dict(technical_ok=True,goal_resolved=False,complication_delivered=False,
              trigger_reached=True,mismatch=False,clarification_count=0,honest_limit=False)
    assert next_probe(**base)=='introduce_planned_complication'
    assert next_probe(**(base|{'honest_limit':True}))=='finish_with_limitation'
    assert next_probe(**(base|{'mismatch':True}))=='clarify_once'
    assert next_probe(**(base|{'mismatch':True,'clarification_count':1}))=='seek_fallback_then_finish'
    assert next_probe(**(base|{'technical_ok':False}))=='stop_inconclusive'
