import pytest
from patient_line_lab.campaign import Observation, ConversationState
from patient_line_lab.campaign import compatible


@pytest.mark.parametrize('day,expected', [('2026-11-17', True), ('2026-11-19', True), ('2026-11-18', False)])
def test_disjoint_dates(day, expected):
    rule = Observation(turn=0, quote='17 or 19', entity='visit', field='date',
        kind='requirement', relation='date_set', value='2026-11-17,2026-11-19')
    claim = Observation(turn=1, quote=day, entity='visit', field='date', kind='offer', value=day)
    assert compatible(rule, claim) is expected


@pytest.mark.parametrize('offered,violates', [('09:00', True), ('10:00', False),
    ('11:30', False), ('12:00', True), ('12:30', True)])
def test_window_survives_day_preference_change(offered, violates):
    turns = [dict(speaker='patient', text='At or after 10 AM but before noon.'),
        dict(speaker='patient', text='Tuesday also works.'),
        dict(speaker='office', text=f'An option at {offered}.')]
    state = ConversationState()
    state.observe(turns, Observation(turn=0, quote=turns[0]['text'], entity='visit',
        field='time', kind='requirement', relation='time_window', value='10:00/12:00'))
    state.observe(turns, Observation(turn=1, quote=turns[1]['text'], entity='visit',
        field='date', kind='preference', value='2026-11-17'))
    state.observe(turns, Observation(turn=2, quote=turns[2]['text'], entity='visit',
        field='time', kind='offer', value=offered))
    assert bool(state.findings) is violates


@pytest.mark.parametrize('value', ['12:00/10:00', '10:00/10:00', 'morning/noon'])
def test_bad_window_rejected(value):
    with pytest.raises(ValueError):
        Observation(turn=0, quote='window', entity='visit', field='time',
            kind='requirement', relation='time_window', value=value)
