import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from patient_line_lab import conversation as c

CASE={'goal':'Email update','finish':'Post-topic status','behavior':'No unrelated action',
      'adaptive_plan':{'objectives':[{'id':'retention','require_later_evidence':True,'purpose':'Check status'}]}}
T=[{'speaker':'patient','text':'How do I request records?'},
   {'speaker':'office','text':'Ask support for the form.'},
   {'speaker':'patient','text':'Is the email saved or pending?'},
   {'speaker':'office','text':'Pending; I cannot view saved email.'}]

def decision(valid=True, result='finish'):
    return c.CloseDecision(office_turn=3,unused_relevant_patient_fact='',reason='review',decision=result,next_step='Answer new question',ordered_checks=[c.CompletionEvidence(objective='retention',prerequisite_turn=1 if valid else 0,prerequisite_quote=T[1 if valid else 0]['text'],question_turn=2,question_quote=T[2]['text'],answer_turn=3,answer_quote=T[3]['text'])])

def install(monkeypatch,responses):
    parse=AsyncMock(side_effect=[SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=r))]) for r in responses])
    manager=MagicMock();manager.__aenter__=AsyncMock(return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))));manager.__aexit__=AsyncMock(return_value=False)
    monkeypatch.setattr(c,'AsyncOpenAI',lambda **kw:manager)
    return parse

def test_validated_evidence_survives_courtesy_interruption_and_bad_recitation(monkeypatch):
    install(monkeypatch,[decision(),decision(False)])
    async def run():
        mem=c.CompletionMemory();cfg=SimpleNamespace(openai_key='test',llm='test',caller='')
        first=await c.assess_close(cfg,CASE,None,T,'Pending','Goodbye',completion_memory=mem)
        later=T+[{'speaker':'patient','text':'Thank you, good','interrupted':True},{'speaker':'office','text':'Sounds good.'}]
        second=await c.assess_close(cfg,CASE,None,later,'Pending','Goodbye',completion_memory=mem)
        assert first.decision==second.decision=='finish'
        assert second.ordered_checks[0].prerequisite_turn==1
    asyncio.run(run())

def test_new_substantive_review_is_not_overridden_by_old_completion(monkeypatch):
    install(monkeypatch,[decision(),decision(False,'continue')])
    async def run():
        mem=c.CompletionMemory();cfg=SimpleNamespace(openai_key='test',llm='test',caller='')
        await c.assess_close(cfg,CASE,None,T,'Pending','Goodbye',completion_memory=mem)
        later=T+[{'speaker':'office','text':'Wait, which email address should we send the request for?'}]
        result=await c.assess_close(cfg,CASE,None,later,'Pending','Goodbye',completion_memory=mem)
        assert result.decision=='continue'
    asyncio.run(run())

def test_modified_or_interrupted_historical_evidence_invalidates_memory():
    mem=c.CompletionMemory();mem.remember(CASE,T,decision())
    changed=[dict(x) for x in T];changed[2]['interrupted']=True
    assert not mem.valid(CASE,changed)
    changed=[dict(x) for x in T];changed[3]['text']='Actually saved.'
    assert not mem.valid(CASE,changed)
    assert not c.CompletionMemory().valid(CASE,T)

def test_invalid_or_rejected_review_is_never_cached():
    mem=c.CompletionMemory();mem.remember(CASE,T,decision(False));assert not mem.valid(CASE,T)
    mem.remember(CASE,T,decision(True,'continue'));assert not mem.valid(CASE,T)
