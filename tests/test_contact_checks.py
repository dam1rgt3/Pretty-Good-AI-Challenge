import json
from patient_line_lab.contact_checks import contact_collisions, needs_contact_correction
from pathlib import Path


def test_interrupted_generated_words_are_not_completed_contact_evidence():
    office = {'speaker': 'office', 'text': 'The clinic number is 619-815-2200.'}
    correction = {'speaker': 'patient', 'text': 'That is my callback number.'}
    assert needs_contact_correction([office, dict(correction, interrupted=True)], '+16198152200')
    assert not needs_contact_correction([office, correction], '+16198152200')
    assert not contact_collisions([dict(office, interrupted=True)], '+16198152200')
    assert not contact_collisions([
        {'speaker': 'office', 'text': 'The clinic number is', 'interrupted': True},
        {'speaker': 'office', 'text': '619-815-2200.'}], '+16198152200')


def test_saved_failures_and_single_correction():
    for run in ('a8d412990c934f1eb3b18ea1113e04e0', 'cd5520eb02134780a6454b5534ec8291'):
        turns=json.loads((Path(__file__).parent/'fixtures/contact_regressions.json').read_text())[run]
        hits=contact_collisions(turns, '+16198152200')
        assert hits
        assert needs_contact_correction(turns[:hits[0]['turn_index']+1], '+16198152200')
    assert not needs_contact_correction([{'speaker':'office','text':'The clinic number is 619-815-2200.'},
        {'speaker':'patient','text':"That is my callback number. Please check the clinic number."}], '+16198152200')


def test_callback_readbacks_other_numbers_and_negations_are_not_flags():
    for text in ('Is your callback number 619-815-2200?',
                 'The clinic number is 805-439-8008.',
                 '619-815-2200 is not the clinic number.',
                 'Your phone number is 619-815-2200. We will call you.'):
        assert not contact_collisions([{'speaker':'office','text':text}], '+16198152200')
    assert contact_collisions([{'speaker':'office','text':'The main phone number is six one nine eight one five two two zero zero.'}], '+16198152200')


def test_fragmented_attribution_preserves_both_quotes_without_crossing_patient_turn():
    prefix={'speaker':'office','text':'The main clinic number is','elapsed_seconds':1}
    digits={'speaker':'office','text':'six one nine eight one five two two zero zero.','elapsed_seconds':3}
    hits=contact_collisions([prefix,digits],'+16198152200')
    assert len(hits)==1 and hits[0]['context_quote']==prefix['text']
    assert hits[0]['exact_text']==digits['text']
    assert not contact_collisions([prefix,{'speaker':'patient','text':'What is my callback?'},digits],'+16198152200')
    assert not contact_collisions([prefix,dict(digits,elapsed_seconds=20)],'+16198152200')


def test_area_code_and_local_number_in_separate_transcript_segments():
    area = {'speaker':'office', 'text':'You can call the main clinic number at two zero two', 'elapsed_seconds':107.8}
    rest = {'speaker':'office', 'text':'five five five zero one three six', 'elapsed_seconds':111.1}
    callback = '+12025550136'
    hits = contact_collisions([area, rest], callback)
    assert len(hits) == 1 and hits[0]['context_quote'] == area['text'] and hits[0]['exact_text'] == rest['text']
    assert not contact_collisions([area], callback)
    assert not contact_collisions([area, dict(rest, elapsed_seconds=120)], callback)
    assert not contact_collisions([area, {'speaker':'patient','text':'Hold on'}, rest], callback)
    assert not contact_collisions([dict(area, text='Your callback number is two zero two'), rest], callback)
    assert not needs_contact_correction([area, rest, {'speaker':'patient','text':'That number reaches me.'}], callback)


def test_named_practice_offers_the_patient_number_as_in_the_saved_transfer():
    callback = '+12025550136'
    prefix = {'speaker': 'office', 'text': 'You can reach Pivot Point Orthopedics at'}
    digits = {'speaker': 'office', 'text': 'two zero two five five five zero one three six.'}
    assert needs_contact_correction([dict(prefix, text=prefix['text'] + ' ' + digits['text'])], callback)
    assert needs_contact_correction([prefix, digits], callback)
    for text in ('You can reach Pivot Point Orthopaedics at 202-555-0199. I have 202-555-0136 for you.',
                 'Can we reach you at 202-555-0136?',
                 "I can't confirm you can reach Pivot Point Orthopedics at 202-555-0136."):
        assert not needs_contact_correction([dict(prefix, text=text)], callback)
