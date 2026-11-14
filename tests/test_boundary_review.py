from patient_line_lab.review import boundary_candidates


def test_new_offer_violating_strict_time_is_preserved_but_readback_and_valid_offer_are_not():
    patient = {'speaker':'patient','text':'I am only available after 3 pm on weekdays.'}
    wrong = {'speaker':'office','text':'The first available is at three PM. Would you like to book that slot?'}
    assert len(boundary_candidates([patient, wrong])) == 1
    valid = {'speaker':'office','text':'The first available is at three thirty PM. Would you like to book that slot?'}
    assert boundary_candidates([patient, valid]) == []
    old = {'speaker':'office','text':'Your current appointment is at three PM. The next opening is at three thirty PM.'}
    assert boundary_candidates([patient, old]) == []
    assert boundary_candidates([wrong]) == []
