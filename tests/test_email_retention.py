from patient_line_lab.campaign import ConversationState, Observation


def replay(rows):
    turns = [{'speaker': 'patient' if kind == 'requirement' else 'office', 'text': value}
             for kind, value, target in rows]
    state = ConversationState()
    for i, (kind, value, target) in enumerate(rows):
        state.observe(turns, Observation(turn=i, quote=value, entity='patient_contact',
                      field='email', kind=kind, value=value, target=target))
    return state


def test_email_regression_after_confirmed_correction_is_separate_and_recovered():
    state = replay([('requirement', 'd.miller@dgxtech.io', ''),
                    ('completed', 'd.miler@dgxtech.io', ''),
                    ('completed', 'd.miller@dgxtech.io', ''),
                    ('readback', 'd.miller@dgxtech.com', ''),
                    ('requirement', 'd.miller@dgxtech.io', ''),
                    ('readback', 'd.miller@dgxtech.io', '')])
    assert [(f.claim_turn, f.recovery_turn) for f in state.findings] == [(1, 2), (3, 5)]


def test_existing_email_readback_is_not_false_update_failure():
    assert not replay([('requirement', 'new@example.com', ''),
                       ('readback', 'old@example.com', '')]).findings


def test_email_readback_for_other_target_does_not_inherit_update():
    assert not replay([('requirement', 'new@example.com', 'patient'),
                       ('completed', 'new@example.com', 'patient'),
                       ('readback', 'other@example.com', 'brother')]).findings
