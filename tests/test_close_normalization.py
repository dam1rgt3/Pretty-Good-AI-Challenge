from patient_line_lab.conversation import CloseDecision, CompletionEvidence, normalize_ordered_checks, missing_ordered_check

CASE={'required_patient_checks':[{'id':'status','question_pattern':'status','value_pattern':'request','prerequisite_question_pattern':'prepare'}],
      'adaptive_plan':{'objectives':[{'id':'status','require_later_evidence':True}]}}
T=[{'speaker':'office','text':'Request sent.'},{'speaker':'patient','text':'How should I prepare?'},
   {'speaker':'office','text':'Bring packaging.'},{'speaker':'patient','text':'Request status?'},
   {'speaker':'office','text':'Sent; staff response pending.'}]
def entry(pre,q,a):
    return CompletionEvidence(objective='status',prerequisite_turn=pre,prerequisite_quote=T[pre]['text'],question_turn=q,question_quote=T[q]['text'],answer_turn=a,answer_quote=T[a]['text'])
def result(checks):
    return CloseDecision(office_turn=4,unused_relevant_patient_fact='',reason='',decision='finish',next_step='',ordered_checks=checks)

def test_duplicate_preparation_entry_removed_and_prerequisite_grounded():
    d=result([entry(0,1,2),entry(0,3,4)])
    d.ordered_checks=normalize_ordered_checks(CASE,T,d)
    assert len(d.ordered_checks)==1
    assert d.ordered_checks[0].prerequisite_turn==2
    assert missing_ordered_check(CASE,T,d) is None

def test_no_status_candidate_cannot_be_manufactured():
    d=result([entry(0,1,2)])
    d.ordered_checks=normalize_ordered_checks(CASE,T,d)
    assert missing_ordered_check(CASE,T,d)

def test_interrupted_or_forged_question_and_unanswered_check_rejected():
    for changed in ['interrupted','forged','unanswered']:
        turns=[dict(t) for t in T];d=result([entry(0,3,4)])
        if changed=='interrupted':turns[3]['interrupted']=True
        if changed=='forged':d.ordered_checks[0].question_quote='Invented status question'
        if changed=='unanswered':turns=turns[:4]
        d.ordered_checks=normalize_ordered_checks(CASE,turns,d)
        assert missing_ordered_check(CASE,turns,d)

def test_normalization_does_not_override_substantive_continue():
    d=result([entry(0,3,4)]);d.decision='continue'
    d.ordered_checks=normalize_ordered_checks(CASE,T,d)
    assert d.decision=='continue'
