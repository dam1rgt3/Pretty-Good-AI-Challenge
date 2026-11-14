from patient_line_lab.conversation import missing_patient_check

CASE = {'required_patient_checks': [{'id':'date_lookup', 'purpose':'Check date',
    'question_pattern': r'\b(check|confirm|scheduled|appointment|anything)\b',
    'value_pattern': r'\bnov(?:ember)?\.?\s+(9(?:th)?|ninth|12(?:th)?|twelfth)\b'}]}

def test_office_date_and_generic_complete_list_question_do_not_satisfy_targeted_check():
    turns=[{'speaker':'office','text':'Only November twelfth is active.'},
           {'speaker':'patient','text':'Is that all appointments?'},
           {'speaker':'office','text':'Yes, complete list.'}]
    assert missing_patient_check(CASE,turns)['id']=='date_lookup'

def test_date_lookup_needs_committed_question_and_subsequent_office_turn():
    turns=[{'speaker':'patient','text':'Could you check anything on November ninth?'}]
    assert missing_patient_check(CASE,turns)
    turns.append({'speaker':'office','text':'Nothing that day.'})
    assert missing_patient_check(CASE,turns) is None
    turns[0]['interrupted']=True
    assert missing_patient_check(CASE,turns)

def test_no_gate_imposed_without_scenario_requirement():
    assert missing_patient_check({},[]) is None
