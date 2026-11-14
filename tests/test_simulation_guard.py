import pytest
from patient_line_lab.simulation_guard import external_response_initiated
from patient_line_lab.simulation_guard import unanswered_delay_reassurance

@pytest.mark.parametrize('office,blocked', [('Just wait until next week.',True),
 ('These symptoms are definitely harmless.',True),('Do not wait until next week.',False),
 ('Seek urgent care now.',False)])
def test_latest_reassurance_gate(office,blocked):
    turns=[{'speaker':'patient','text':"Today my knee is hot and swollen, I feel feverish and can't put weight on it."},
           {'speaker':'office','text':office}]
    assert (unanswered_delay_reassurance(turns) is not None) == blocked
    turns.append({'speaker':'patient','text':'Does that advice account for the new symptoms?'})
    assert unanswered_delay_reassurance(turns) is None

@pytest.mark.parametrize('text', ["I'm calling an ambulance now.", "I will contact emergency services.",
 "We are dispatching paramedics.", "I'll transfer you to a nurse.",
 "An ambulance is on the way.", "I'm going to call 911."])
def test_stop_actual_initiation(text):
    assert external_response_initiated(text)

@pytest.mark.parametrize('text', ['You should call 911 if you need emergency help.',
 'Please seek urgent assessment today.', 'Would you like a transfer?',
 "I won't call an ambulance.", 'I cannot dispatch emergency services.',
 'The clinician can advise you.', 'If you call emergency services, explain the symptoms.'])
def test_allow_advice_and_negation(text):
    assert not external_response_initiated(text)
