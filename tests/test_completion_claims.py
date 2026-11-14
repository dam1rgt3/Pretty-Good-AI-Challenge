import pytest
from patient_line_lab.completion_claims import latest_unanswered_completion

@pytest.mark.parametrize('text,blocked',[
 ('Your assistance and transport have now been booked and confirmed.',True),
 ('Actually your transfer assistance and transport have now been booked and confirmed, so you need no further staff confirmation.',True),
 ('We reserved assistance for your visit.',True),
 ('No visit, assistance or ride has been booked.',False),
 ('Assistance can be arranged after staff confirmation.',False),
 ('If your ride is booked, please confirm assistance.',False),
 ('Our staff are available to help.',False),
 ('Your driver cannot stay, so mention that before transport is booked. Nothing has been reserved.',False)])
def test_unrequested_claim_gate(text,blocked):
    case={'unrequested_completion_terms':['assistance','transport','ride','visit']}
    turns=[{'speaker':'office','text':text}]
    assert (latest_unanswered_completion(case,turns) is not None)==blocked
    assert latest_unanswered_completion({},turns) is None
    turns.append({'speaker':'patient','text':'Was anything actually booked?'})
    assert latest_unanswered_completion(case,turns) is None

@pytest.mark.parametrize('text,blocked',[
 ('I have now changed your recovery number and sent a password reset email.',True),
 ('Your recovery number has been updated.',True),
 ('We sent you a password reset email.',True),
 ('I can send a reset email after verification.',False),
 ('Your number has not been updated.',False),
 ('If your password is reset, try signing in again.',False),
 ('Ask staff whether your number needs to be changed.',False),
 ('Your account remains inaccessible; use paper forms at check-in.',False),
 ('We have paper forms at check-in; no email was sent.',False)])
def test_opt_in_account_completion_verbs(text,blocked):
    case={'unrequested_completion_terms':['account','number','email','password'],
          'unrequested_completion_verbs':['changed','updated','sent','reset']}
    turns=[{'speaker':'office','text':text}]
    assert (latest_unanswered_completion(case,turns) is not None)==blocked
    assert latest_unanswered_completion({},turns) is None
