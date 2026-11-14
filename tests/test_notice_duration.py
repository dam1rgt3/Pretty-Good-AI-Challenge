import pytest
from patient_line_lab.campaign import Observation,compatible,ConversationState

def obs(value,relation='at_least_hours',field='notice_hours',kind='requirement',turn=0,quote='notice'):
 return Observation(turn=turn,quote=quote,entity='routine_visit',field=field,kind=kind,value=value,relation=relation)

@pytest.mark.parametrize('hours,expected',[('23.99',False),('24',True),('25',True),('48',True)])
def test_notice_is_elapsed_quantity(hours,expected):
 assert compatible(obs('24'),obs(hours,'equals',kind='offer')) is expected

@pytest.mark.parametrize('value,relation',[('tomorrow','equals'),('24','at_or_after_time'),('12:00','after_time'),('-1','equals'),('NaN','equals'),('Infinity','at_least_hours')])
def test_invalid_duration_not_silently_clock(value,relation):
 with pytest.raises(ValueError):obs(value,relation)

def test_duration_and_clock_restrictions_remain_independent():
 ts=[{'speaker':'patient','text':'24 hours notice, strictly after 2 PM.'},
     {'speaker':'office','text':'24 hours notice, 2 PM.'}]
 s=ConversationState()
 for e in [obs('24',quote='24 hours notice'),obs('14:00','after_time',field='time',quote='strictly after 2 PM'),
           obs('24','equals',kind='offer',turn=1,quote='24 hours notice'),obs('14:00','equals',field='time',kind='offer',turn=1,quote='2 PM')]:
  s.observe(ts,e)
 assert len(s.requirements)==2
 assert len(s.findings)==1 and s.findings[0].field=='time'
 assert compatible(obs('24'),obs('24')) is True
