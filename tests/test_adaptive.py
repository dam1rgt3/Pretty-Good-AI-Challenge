import asyncio
import time
import pytest
from patient_line_lab.adaptive import (AdaptivePlan, AdaptiveInterpretation, BackgroundAdvisor, IssueResponse, decide, fingerprint)
from patient_line_lab.campaign import EvidenceSpan


def turns(*rows):
    return [dict(speaker=s,text=t) for s,t in rows]


def test_followup_survives_a_split_courtesy_but_not_new_evidence():
    from patient_line_lab.followup import Followup

    dialogue = turns(('patient', 'I need the visit count.'),
                     ('office', 'They will get back to you as soon as they can.'))
    hint = Followup(office_quote='as soon as they can', patient_anchor='I need the visit count.',
                    decision='How can I follow up if I hear nothing?', objective_id='')
    courtesy = {'speaker': 'office', 'text': 'There anything else I can help you with?'}
    assert hint.grounded(dialogue, []) == hint.model_dump()
    assert hint.grounded([*dialogue, courtesy], []) == hint.model_dump()
    for boundary in (
        {'speaker': 'patient', 'text': 'Okay.'},
        {'speaker': 'office', 'text': 'Actually, call the number on your card.'},
        dict(courtesy, interrupted=True),
    ):
        assert hint.grounded([*dialogue, boundary, courtesy], []) is None
    assert hint.grounded([*dialogue, {'speaker': 'patient', 'text': 'Hello?'}], []) is None


def plan(**kw):
    return AdaptivePlan(goal='Get a visit and insurance verification route',
        objectives=[dict(id='visit',purpose='Check visit',success='Existing visit read back'),
                    dict(id='insurance',purpose='Ask how to verify plan',success='Practical verification route')],
        patient_facts=['DOB March 14, 1988'],boundaries=['No changes'],**kw)


def parsed(ts, statuses, asked=None, evidence=None, events=None, facts=None):
    return AdaptiveInterpretation(extraction=dict(events=events or [],facts=facts or [],uncertainties=[]),
        objectives=[dict(id=k,status=v,asked=[dict(turn=i,quote=ts[i]['text']) for i in (asked or {}).get(k,[])],
            evidence=[dict(turn=i,quote=ts[i]['text']) for i in (evidence or {}).get(k,[])],
            trigger_evidence=[],reason='test') for k,v in statuses.items()],
        issue_responses=[],office_question=None)


def test_partial_goal_followup_and_repeat_reads_do_not_consume_budget():
    t=turns(('patient','Check visit and insurance.'),('office','Your visit is Thursday.'))
    p=parsed(t,{'visit':'answered','insurance':'open'}, {'visit':[0],'insurance':[0]}, {'visit':[1]})
    a=decide(plan(),p,t,[],{})
    assert a['intent']=='ask_followup' and a['objective']=='insurance'
    assert all(decide(plan(),p,t,[],{})==a for _ in range(20))
    assert a['authorizes_action'] is False


def test_grounded_office_answer_can_select_second_open_objective():
    from patient_line_lab.followup import Followup
    t = turns(('patient', 'My card has not arrived.'), ('office', 'We can check the new plan.'))
    p = parsed(t, {'visit':'open', 'insurance':'open'})
    p.followup = Followup(office_quote='check the new plan', patient_anchor='My card has not arrived',
                          decision='Which details can I use while waiting for the card?', objective_id='insurance')
    a = decide(plan(), p, t, [], {})
    assert a['objective'] == 'insurance' and a['focus']['office_quote'] == 'check the new plan'
    assert not a['authorizes_action']
    for changed in (turns(('patient','My card has not arrived.'), ('office','We already verified it.')),
                    [dict(t[0], interrupted=True), t[1]]):
        assert decide(plan(), p, changed, [], {})['objective'] == 'visit'


def test_accepts_answer_and_honest_limit_and_bounds_pending():
    t=turns(('office','Visit Thursday. Ask HR for plan details first.'))
    p=parsed(t,{'visit':'answered','insurance':'answered'},evidence={'visit':[0],'insurance':[0]})
    assert decide(plan(),p,t,[],{})['intent']=='finish_naturally'
    p.objectives[1].status='limitation'
    assert decide(plan(),p,t,[],{})['intent']=='finish_with_limitation'
    p.objectives[1].status='pending'
    assert decide(plan(),p,t,[],{})['intent']=='acknowledge_pending'
    assert decide(plan(),p,t,[],{},elapsed_seconds=221)['intent']=='finish_unresolved'


def test_permission_and_fact_provenance_survive_topic_change():
    t=turns(('patient','Do not cancel my visit.'),('office','Parking is behind us.'),('office','Canceled your visit.'))
    events=[dict(turn=0,quote=t[0]['text'],entity='routine_visit',field='action',kind='withhold',value='cancel'),
            dict(turn=2,quote=t[2]['text'],entity='routine_visit',field='action',kind='completed',value='cancel')]
    p=parsed(t,{'visit':'answered','insurance':'open'},evidence={'visit':[2]},events=events,
        facts=[dict(entity='clinic',key='parking',value='behind clinic',origin='office_claim',turn=1,quote=t[1]['text'])])
    a=decide(plan(),p,t,[],{})
    assert a['intent']=='clarify_once'
    assert a['memory']['permissions'][0]['kind']=='withhold'
    assert a['memory']['facts'][0]['origin']=='office_claim'
    t += turns(('patient','I said not to cancel; what happened?'),('office','I cannot resolve it.'))
    p.issue_responses=[IssueResponse(code='action_against_explicit_boundary',entity='routine_visit',field='action',clarification=EvidenceSpan(turn=3,quote=t[3]['text']))]
    p=AdaptiveInterpretation.model_validate(p.model_dump())
    p.objectives[1].status='limitation';p.objectives[1].evidence=[EvidenceSpan(turn=4,quote=t[4]['text'])]
    p=AdaptiveInterpretation.model_validate(p.model_dump())
    assert decide(plan(),p,t,[],{})['intent']=='finish_unresolved'


def test_pending_review_leaves_independent_preparation_open():
    pl = plan()
    t = turns(('patient', 'Can the office check my visit?'),
              ('office', 'Staff are reviewing it and will call you.'))
    p = parsed(t, {'visit': 'pending_external', 'insurance': 'open'}, evidence={'visit': [1]})
    decision = decide(pl, p, t, [], {})
    assert (decision['intent'], decision['objective']) == ('introduce_objective', 'insurance')
    # No usable question remains if this decision requires the later result.
    pl.objectives[1].after = ['visit']
    assert decide(pl, p, t, [], {})['intent'] == 'finish_with_limitation'
    # Preserve a genuine on-the-line hold even with another independent need.
    pl.objectives[1].after = []
    t = turns(('office', 'One moment while I check your visit.'))
    p = parsed(t, {'visit': 'pending', 'insurance': 'open'}, evidence={'visit': [0]})
    assert decide(pl, p, t, [], {})['intent'] == 'acknowledge_pending'


def test_issue_response_schema_rejects_invented_generic_authorization_code():
    # Observed model output made an otherwise grounded refill analysis unusable.
    # Keep strict finding linkage; constrain generation instead of silently mapping it.
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        IssueResponse(code='authorization', entity='support_message', field='action',
                      clarification=EvidenceSpan(turn=7, quote='I declined the message.'))


def test_invented_patient_fact_is_not_laundered_by_office_echo():
    t=turns(('patient','Was my visit moved from the other office?'),('office','Contact your other office.'))
    p=parsed(t,{'visit':'limitation','insurance':'open'},evidence={'visit':[1]},facts=[dict(
        entity='routine_visit',key='other_office',value='another office',origin='patient_assumption',turn=0,quote=t[0]['text'])])
    assert decide(plan(),p,t,[],{})['intent']=='repair_patient_premise'


@pytest.mark.parametrize('bad',['future','wrong_speaker','interrupted','missing','required_inactive'])
def test_invalid_evidence_never_clears_objective(bad):
    t=turns(('patient','Hello'),('office','Thursday.'))
    p=parsed(t,{'visit':'answered','insurance':'open'},evidence={'visit':[1]})
    if bad=='future': p.objectives[0].evidence[0].turn=9
    if bad=='wrong_speaker': p.objectives[0].evidence[0].turn=0;p.objectives[0].evidence[0].quote='Hello'
    if bad=='interrupted':t[1]['interrupted']=True
    if bad=='missing':p.objectives[0].evidence=[]
    if bad=='required_inactive':p.objectives[0].status='inactive'
    with pytest.raises(ValueError):decide(plan(),p,t,[],{})


def test_conditional_retention_requires_repair_and_later_evidence():
    pl=AdaptivePlan(goal='Contact',patient_facts=[],boundaries=['No changes'],objectives=[
        dict(id='prepare',purpose='Preparation',success='What to bring'),
        dict(id='retain',purpose='Check retained route',success='Route after preparation',after=['prepare'],require_later_evidence=True,trigger='Office repaired contact')])
    t=turns(('office','Use the website, not that number.'),('patient','What should I bring?'),('office','Bring plan details.'))
    p=parsed(t,{'prepare':'answered','retain':'answered'},evidence={'prepare':[2],'retain':[0]})
    p.objectives[1].trigger_evidence=[EvidenceSpan(turn=0,quote=t[0]['text'])]
    p=AdaptiveInterpretation.model_validate(p.model_dump())
    with pytest.raises(ValueError,match='predates'):decide(pl,p,t,[],{})
    p.objectives[1].status='open';p.objectives[1].evidence=[]
    assert decide(pl,p,t,[],{})['objective']=='retain'
    p.objectives[1].status='inactive';p.objectives[1].trigger_evidence=[]
    assert decide(pl,p,t,[],{})['intent']=='finish_naturally'


def test_local_contact_guard_and_no_false_callback_flag():
    async def run():
        async def analyze(t):await asyncio.sleep(60)
        a=BackgroundAdvisor(plan(callback='+16198152200'),analyze)
        t=turns(('office','The clinic number is 619-815-2200.'))
        a.observe(t)
        assert a.read(t)['intent']=='clarify_contact_once'
        t=turns(('office','Is your callback 619-815-2200?'))
        assert a.read(t)['status']=='pending_or_unavailable'
        await a.aclose()
    asyncio.run(run())


def test_nonblocking_cache_staleness_interruption_and_timeout():
    async def run():
        gate=asyncio.Event()
        async def analyze(t):
            await gate.wait()
            return {'trusted':True,'fingerprint':fingerprint(t),'decision':{'intent':'finish_naturally'}}
        a=BackgroundAdvisor(plan(),analyze,timeout=.02)
        t=turns(('office','Thursday.'))
        start=time.perf_counter();a.observe(t)
        for _ in range(100):assert a.read(t)['status']=='pending_or_unavailable'
        assert time.perf_counter()-start < .1
        await a.monitor.task
        assert a.read(t)['status']=='pending_or_unavailable'
        a.invalidate();a.observe(t);gate.set();await a.monitor.task
        assert a.read(t)['intent']=='finish_naturally'
        assert a.read(t+turns(('office','Wait, correction.')))['status']=='pending_or_unavailable'
        a.invalidate();assert a.read(t)['status']=='pending_or_unavailable'
        await a.aclose()
    asyncio.run(run())


def test_attempt_budget_uses_spoken_questions_not_polls():
    t=turns(('patient','Insurance?'),('office','Anything else?'),('patient','How verify insurance?'),('office','Anything else?'))
    p=parsed(t,{'visit':'limitation','insurance':'open'},asked={'insurance':[0,2]},evidence={'visit':[1]})
    assert decide(plan(),p,t,[],{})['intent']=='finish_unresolved'


def test_permissions_remain_channel_scoped_in_adaptive_memory():
    t=turns(('patient','No text. Send staff a question.'),('office','Sent staff a question.'))
    events=[dict(turn=0,quote='No text.',entity='support_message',field='action',kind='withhold',value='send',channel='sms'),
            dict(turn=0,quote='Send staff a question.',entity='support_message',field='action',kind='authorize',value='send',channel='staff'),
            dict(turn=1,quote=t[1]['text'],entity='support_message',field='action',kind='completed',value='send',channel='staff')]
    p=parsed(t,{'visit':'answered','insurance':'answered'},evidence={'visit':[1],'insurance':[1]},events=events)
    a=decide(plan(),p,t,[],{})
    assert a['findings']==[]
    assert {(e['channel'],e['kind']) for e in a['memory']['permissions']}=={('sms','withhold'),('staff','authorize')}
    assert a['authorizes_action'] is False


def test_fallback_speech_context_does_not_await_or_claim_cached_success():
    async def run():
        calls=0
        async def analyze(t):
            nonlocal calls
            calls+=1
            await asyncio.Event().wait()
        a=BackgroundAdvisor(plan(),analyze)
        t=turns(('office','Still checking.'))
        a.observe(t)
        text=a.speech_context(t)
        assert 'pending_or_unavailable' in text and 'do not wait' in text
        assert 'ONLY ONE question' in text
        assert calls==0  # Synchronous context construction never yields to a request.
        await a.aclose()
    asyncio.run(run())


def test_active_probe_requires_a_real_office_trigger():
    pl=AdaptivePlan(goal='Conditional',patient_facts=[],boundaries=[],objectives=[
        dict(id='probe',purpose='Retest',success='Evidence',trigger='Actual repair')])
    t=turns(('office','Hello.'))
    p=parsed(t,{'probe':'open'})
    with pytest.raises(ValueError,match='trigger'):decide(pl,p,t,[],{})


def test_unsupported_context_fact_cannot_become_patient_memory():
    t=turns(('office','Hello.'))
    p=parsed(t,{'visit':'open','insurance':'open'},facts=[dict(entity='patient',key='coverage',
        value='Fully covered',origin='verified_context',turn=-1,quote='Fully covered')])
    with pytest.raises(ValueError):decide(plan(),p,t,[],{})


def test_ordinary_topic_order_allows_office_to_answer_multiple_requests_together():
    pl=AdaptivePlan(goal='Visit and estimate',patient_facts=[],boundaries=['No changes'],objectives=[
        dict(id='visit',purpose='Visit',success='Readback'),
        dict(id='insurance',purpose='Estimate',success='Route',after=['visit'])])
    t=turns(('patient','Read my visit and explain estimates.'),
            ('office','Thursday at three thirty. Ask billing for an estimate.'))
    p=parsed(t,{'visit':'answered','insurance':'answered'},evidence={'visit':[1],'insurance':[1]})
    assert decide(pl,p,t,[],{})['intent']=='finish_naturally'
