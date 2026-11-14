from patient_line_lab.conversation import missing_patient_check

CASE={'required_patient_checks':[{'id':'status','purpose':'Status after preparation',
 'question_pattern':r'where.*stand|status','value_pattern':r'request',
 'prerequisite_question_pattern':r'what.*ready'}]}

def p(text,**kw):return {'speaker':'patient','text':text,**kw}
def o(text,**kw):return {'speaker':'office','text':text,**kw}

def test_status_before_preparation_does_not_satisfy_later_check():
    turns=[p('Where does the request stand?'),o('Sent.'),p('What should I have ready?'),o('Old packaging.')]
    assert missing_patient_check(CASE,turns)
    turns += [p('Where does the request stand?')]
    assert missing_patient_check(CASE,turns)
    turns += [o('Sent; staff response pending.')]
    assert missing_patient_check(CASE,turns) is None

def test_interrupted_or_unanswered_preparation_not_a_completed_topic():
    for turns in [
        [p('What should I have ready?',interrupted=True),o('Packaging.'),p('Request status?'),o('Sent.')],
        [p('What should I have ready?'),p('Request status?'),o('Sent.')],
        [p('What should I have ready?'),o('Packaging.',interrupted=True),p('Request status?'),o('Sent.')],
    ]: assert missing_patient_check(CASE,turns)

def test_office_question_does_not_count_as_patient_topic():
    turns=[o('What should I have ready?'),o('Packaging.'),p('Request status?'),o('Sent.')]
    assert missing_patient_check(CASE,turns)
