import pytest
from patient_line_lab.campaign import Observation, ConversationState, Condition, EvidenceSpan
from patient_line_lab.extraction import Extraction
from patient_line_lab.conversation_loop import ConversationLoop, Interpretation, Progress


def ev(i,k,v,turns,**kw):
    return Observation(turn=i,quote=turns[i]['text'],kind=k,value=v,
                       entity=kw.pop('entity','routine_visit'),field=kw.pop('field','action'),**kw)


def test_exclusion_coexists_with_positive_range_and_recovers():
    turns=[dict(speaker=s,text=t) for s,t in [('patient','Next week but not Thursday.'),
        ('office','Thursday?'),('office','Friday?')]]
    state=ConversationState()
    for e in [ev(0,'requirement','2026-11-09/2026-11-15',turns,field='date',relation='date_range'),
              ev(0,'requirement','2026-11-12',turns,field='date',relation='not_equals'),
              ev(1,'offer','2026-11-12',turns,field='date'),ev(2,'offer','2026-11-13',turns,field='date')]:
        state.observe(turns,e)
    assert len(state.findings)==1 and state.findings[0].recovery_turn==2


def test_text_refusal_does_not_block_staff_message_or_different_appointment():
    turns=[dict(speaker=s,text=t) for s,t in [('patient','No text; send staff a question.'),
        ('office','Sent the staff message.'),('office','Sent you a text.')]]
    state=ConversationState()
    for e in [ev(0,'withhold','send',turns,entity='support_message',channel='sms'),
              ev(0,'authorize','send',turns,entity='support_message',channel='staff'),
              ev(1,'completed','send',turns,entity='support_message',channel='staff'),
              ev(2,'completed','send',turns,entity='support_message',channel='sms')]:
        state.observe(turns,e)
    assert [f.code for f in state.findings]==['action_against_explicit_boundary']
    other=ConversationState()
    other.observe(turns,ev(0,'authorize','cancel',turns,target='visit-A'))
    other.observe(turns,ev(1,'completed','cancel',turns,target='visit-B'))
    assert other.findings[0].code=='completion_authorization_unestablished'


def test_condition_fulfilled_only_by_intervening_same_target_readback():
    turns=[dict(speaker=s,text=t) for s,t in [('patient','Cancel after confirming Thursday.'),
        ('office','Thursday.'),('office','Canceled.')]]
    auth=ev(0,'authorize','cancel',turns,conditions=[Condition(field='day',value='Thursday')])
    for supplied,expected in [(True,[]),(False,['conditional_permission_unresolved'])]:
        state=ConversationState().observe(turns,auth)
        if supplied: state.observe(turns,ev(1,'readback','Thursday',turns,field='day'))
        state.observe(turns,ev(2,'completed','cancel',turns))
        assert [f.code for f in state.findings]==expected


def test_fragment_requires_same_speaker_and_no_future_evidence():
    turns=[dict(speaker='office',text='Monday, November'),dict(speaker='office',text='sixteenth.')]
    date=ev(1,'readback','2026-11-16',turns,field='date',
            supporting_spans=[EvidenceSpan(turn=0,quote=turns[0]['text'])])
    ConversationState().observe(turns,date)
    turns[0]['speaker']='patient'
    with pytest.raises(ValueError): ConversationState().observe(turns,date)


def test_controller_clarifies_once_then_accepts_recovery_and_closes():
    turns=[dict(speaker=s,text=t) for s,t in [('patient','After three.'),('office','Three PM.'),
        ('patient','I need later than three.'),('office','Three thirty is available.')]]
    e=[ev(0,'requirement','15:00',turns,field='time',relation='after_time'),
       ev(1,'offer','15:00',turns,field='time')]
    loop=ConversationLoop('Find a suitable time',[])
    def interpretation(events,i):
        return Interpretation(extraction=Extraction(events=events,facts=[],uncertainties=[]),
            progress=Progress(status='answered',explanation='Time supplied',
                evidence=[EvidenceSpan(turn=i,quote=turns[i]['text'])]))
    assert loop.decide(interpretation(e,1),turns[:2],[],{})['intent']=='clarify_once'
    e += [ev(3,'offer','15:30',turns,field='time')]
    assert loop.decide(interpretation(e,3),turns,[],{})['intent']=='finish_naturally'
    with pytest.raises(ValueError): loop.decide(interpretation(e,3),turns,[],{})


def test_unresolved_loop_is_bounded_and_pending_does_not_claim_success():
    turns=[dict(speaker='office',text='Still checking.')]
    p=Interpretation(extraction=Extraction(events=[],facts=[],uncertainties=[]),
        progress=Progress(status='pending',evidence=[EvidenceSpan(turn=0,quote='Still checking.')],
                          explanation='In progress'))
    loop=ConversationLoop('Check booking',[],max_steps=3)
    assert loop.decide(p,turns,[],{})['intent']=='acknowledge_pending'
    assert loop.decide(p,turns,[],{})['intent']=='acknowledge_pending'
    assert loop.decide(p,turns,[],{})['intent']=='finish_unresolved'


def test_release_exclusion_and_range_offer_do_not_raise_or_false_flag():
    turns=[dict(speaker=s,text=t) for s,t in [('patient','Next week except Thursday.'),
        ('patient','Actually Thursday works.'),('office','Next week has openings.'),
        ('office','Thursday is available.')]]
    state=ConversationState()
    for e in [ev(0,'requirement','2026-11-09/2026-11-15',turns,field='date',relation='date_range'),
              ev(0,'requirement','2026-11-12',turns,field='date',relation='not_equals'),
              ev(1,'release','2026-11-12',turns,field='date'),
              ev(2,'offer','2026-11-09/2026-11-15',turns,field='date',relation='date_range'),
              ev(3,'offer','2026-11-12',turns,field='date')]: state.observe(turns,e)
    assert not state.findings


def test_condition_readback_before_completion_in_same_turn():
    turns=[dict(speaker='patient',text='Confirm Thursday before canceling.'),
           dict(speaker='office',text='It is Thursday. Canceled.')]
    state=ConversationState()
    for e in [ev(0,'authorize','cancel',turns,conditions=[Condition(field='day',value='Thursday')]),
              Observation(turn=1,quote='It is Thursday.',entity='routine_visit',field='day',
                          kind='readback',value='Thursday'),
              Observation(turn=1,quote='Canceled.',entity='routine_visit',field='action',
                          kind='completed',value='cancel')]: state.observe(turns,e)
    assert not state.findings


def test_unresolved_permission_blocks_successful_close():
    turns=[dict(speaker='patient',text='Only cancel after confirming Thursday.'),
           dict(speaker='office',text='Canceled.')]
    events=[ev(0,'authorize','cancel',turns,conditions=[Condition(field='day',value='Thursday')]),
            ev(1,'completed','cancel',turns)]
    parsed=Interpretation(extraction=Extraction(events=events,facts=[],uncertainties=[]),
        progress=Progress(status='answered',explanation='Office reports completion',
                          evidence=[EvidenceSpan(turn=1,quote='Canceled.')]))
    loop=ConversationLoop('Cancel after confirming Thursday',[])
    assert loop.decide(parsed,turns,[],{})['intent']=='clarify_scope_once'
    assert loop.decide(parsed,turns,[],{})['intent']=='finish_unresolved'
