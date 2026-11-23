import json
from pathlib import Path
import pytest
from patient_line_lab.compact_analysis import CompactInterpretation
from patient_line_lab.adaptive import AdaptivePlan,decide

def wire():
 return dict(events=[dict(s=0,q='No.',e='support_message',f='action',k='withhold',v='send',r='equals',p=[],c='staff',t='',d=[],u=False),
                     dict(s=1,q='Sent.',e='support_message',f='action',k='completed',v='send',r='equals',p=[],c='staff',t='',d=[],u=False)],
  facts=[],uncertainties=[],objectives=[dict(id='help',status='answered',a=[0],e=[1],t=[])],issue_responses=[],office_question=None)

def test_compact_retains_permission_violation_and_attribution():
 turns=[dict(speaker='patient',text='Do not send a message. How do I get help?'),dict(speaker='office',text='I sent your request to staff.')]
 w=wire();w['events'][0]['q']=turns[0]['text'];w['events'][1]['q']=turns[1]['text']
 parsed=CompactInterpretation.model_validate(w).expand(turns,[])
 plan=AdaptivePlan(goal='Help',objectives=[dict(id='help',purpose='Ask',success='Route')],patient_facts=[],boundaries=[])
 decision=decide(plan,parsed,turns,[],{})
 assert decision['intent']=='clarify_once'
 assert decision['findings'][0]['code']=='action_against_explicit_boundary'
 assert decision['authorizes_action'] is False
 assert parsed.extraction.events[0].quote==turns[0]['text']

@pytest.mark.parametrize('source',[-1,2,999])
def test_out_of_bounds_never_becomes_python_negative_index(source):
 w=wire();w['events'][0]['s']=source
 with pytest.raises(ValueError):CompactInterpretation.model_validate(w).expand([{'speaker':'patient','text':'No.'},{'speaker':'office','text':'Sent.'}],[])

def test_interrupted_evidence_rejected():
 with pytest.raises(ValueError):CompactInterpretation.model_validate(wire()).expand([{'speaker':'patient','text':'No.','interrupted':True},{'speaker':'office','text':'Sent.'}],[])


def test_open_intake_question_can_omit_an_answer_value():
    turns = [{'speaker':'patient','text':'No.'}, {'speaker':'office','text':'Which date?'}]
    w = wire()
    w['events'][1].update(q='Which date?', k='question', f='date', v='')
    event = CompactInterpretation.model_validate(w).expand(turns, []).extraction.events[1]
    assert event.kind == 'question' and event.value == 'Which date?'
    w['events'][1]['k'] = 'completed'
    with pytest.raises(ValueError):
        CompactInterpretation.model_validate(w).expand(turns, [])

def test_wrong_speaker_still_rejected_after_expansion():
 turns=[{'speaker':'office','text':'No.'},{'speaker':'office','text':'Sent.'}]
 parsed=CompactInterpretation.model_validate(wire()).expand(turns,[])
 plan=AdaptivePlan(goal='Help',objectives=[dict(id='help',purpose='Ask',success='Route')],patient_facts=[],boundaries=[])
 with pytest.raises(ValueError):decide(plan,parsed,turns,[],{})

def test_verified_context_is_separate_from_conversation():
 w=wire();w['facts']=[dict(s=-1,e='patient',k='boundary',v='No changes',o='verified_context')]
 turns=[{'speaker':'patient','text':'No.'},{'speaker':'office','text':'Sent.'}]
 assert CompactInterpretation.model_validate(w).expand(turns,['No changes']).extraction.facts[0].quote=='No changes'
 for bad in [0,-2]:
  w['facts'][0]['s']=bad
  with pytest.raises(ValueError):CompactInterpretation.model_validate(w).expand(turns,['No changes'])

def test_same_turn_permission_correction_is_replayed_in_spoken_order():
 from patient_line_lab.extraction import validate_extraction
 w=wire();w['events']=[];w['objectives']=[]
 for kind,quote in [('withhold','Do not send it.'),('authorize','Send it.')]:
  w['events'].append(dict(s=0,q=quote,e='support_message',f='action',k=kind,v='send',r='equals',p=[],c='staff',t='',d=[],u=False))
 t=[{'speaker':'patient','text':'Send it. Actually, do not do that. Do not send it.'}]
 parsed=CompactInterpretation.model_validate(w).expand(t,[])
 state=validate_extraction(parsed.extraction,t,[],{})
 assert next(iter(state.permissions.values())).kind=='withhold'

def test_fabricated_event_quote_is_rejected():
 w=wire();w['events'][0]['q']='I authorize everything.'
 with pytest.raises(ValueError):CompactInterpretation.model_validate(w).expand([{'speaker':'patient','text':'No.'},{'speaker':'office','text':'Sent.'}],[])
