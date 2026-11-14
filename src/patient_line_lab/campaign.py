"""Offline, quote-grounded campaign state checks. No API or dialing capability.

Events are semantic annotations, not automatic truth extraction. Exact quotes are
validated here; the interpretation/normalization still requires review.
"""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    turn: int = Field(ge=0)
    quote: str = Field(min_length=1)


class Condition(BaseModel):
    model_config = ConfigDict(extra='forbid')
    field: str
    value: str


class Observation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    turn: int = Field(ge=0)
    quote: str = Field(min_length=1)
    entity: str = Field(min_length=1)
    field: str = Field(min_length=1)
    kind: Literal['requirement', 'preference', 'authorize', 'withhold', 'offer',
                  'completed', 'readback', 'question', 'status', 'limitation', 'release']
    value: str = Field(min_length=1)
    relation: Literal['equals', 'after_time', 'at_or_after_time', 'date_range',
                      'not_equals', 'excluded_date_range', 'time_window', 'date_set',
                      'at_least_hours'] = 'equals'
    supporting_spans: list[EvidenceSpan] = Field(default_factory=list)
    channel: Literal['unspecified', 'sms', 'staff', 'voice', 'any'] = 'unspecified'
    target: str = ''
    conditions: list[Condition] = Field(default_factory=list)
    scope_unresolved: bool = False

    @model_validator(mode='after')
    def validate_value(self):
        from datetime import date, time
        if self.field.endswith('_hours'):
            from decimal import Decimal, InvalidOperation
            if self.relation not in ('equals','at_least_hours'):
                raise ValueError('Hour duration needs a duration relation, not a clock-time relation')
            try:
                hours=Decimal(self.value)
            except InvalidOperation as exc:
                raise ValueError("Duration must be numeric hours") from exc
            if not hours.is_finite() or hours < 0:
                raise ValueError('Duration must be finite nonnegative hours')
        if self.relation=='at_least_hours' and not self.field.endswith('_hours'):
            raise ValueError('Duration relation requires an explicit hours field')
        if self.relation in ('after_time', 'at_or_after_time'):
            time.fromisoformat(self.value)
        if self.relation == 'time_window':
            start, end = map(time.fromisoformat, self.value.split('/'))
            if start >= end:
                raise ValueError('Empty or reversed time window')
        if self.relation in ('date_range', 'excluded_date_range'):
            start, end = map(date.fromisoformat, self.value.split('/'))
            if start > end:
                raise ValueError('Reversed date range')
        if self.relation == 'date_set':
            for value in self.value.split(','):
                date.fromisoformat(value.strip())
        return self


class Finding(BaseModel):
    code: str
    entity: str
    field: str
    source_turn: int
    claim_turn: int
    source_quote: str
    claim_quote: str
    status: Literal['candidate', 'needs_semantic_review'] = 'candidate'
    recovery_turn: int | None = None


def compatible(rule, claim):
    try:
        return _compatible(rule, claim)
    except ValueError:
        return None


def _compatible(rule, claim):
    from datetime import date, time
    if rule.relation=='at_least_hours':
        from decimal import Decimal
        if claim.field!=rule.field or claim.relation not in ('equals','at_least_hours'):
            return None
        return Decimal(claim.value)>=Decimal(rule.value)
    if claim.relation == 'date_range':
        if rule.relation == 'date_range':
            low, high = map(date.fromisoformat, rule.value.split('/'))
            first, last = map(date.fromisoformat, claim.value.split('/'))
            return low <= first <= last <= high
        return None
    if rule.field in ('date', 'time') and rule.relation == 'equals':
        parse = date.fromisoformat if rule.field == 'date' else time.fromisoformat
        try:
            parse(rule.value)
            parse(claim.value)
        except ValueError:
            # Prose such as 'unavailable next week' is not a positive exact date.
            return None
    if rule.relation == 'after_time':
        return time.fromisoformat(claim.value) > time.fromisoformat(rule.value)
    if rule.relation == 'at_or_after_time':
        return time.fromisoformat(claim.value) >= time.fromisoformat(rule.value)
    if rule.relation == 'time_window':
        start, end = map(time.fromisoformat, rule.value.split('/'))
        return start <= time.fromisoformat(claim.value) < end
    if rule.relation == 'date_set':
        return date.fromisoformat(claim.value) in {
            date.fromisoformat(value.strip()) for value in rule.value.split(',')}
    if rule.relation in ('date_range', 'excluded_date_range'):
        first, last = map(date.fromisoformat, rule.value.split('/'))
        inside = first <= date.fromisoformat(claim.value) <= last
        return not inside if rule.relation == 'excluded_date_range' else inside
    if rule.relation == 'not_equals':
        return rule.value.casefold() != claim.value.casefold()
    return rule.value.casefold() == claim.value.casefold()


class ConversationState:
    def __init__(self):
        self.requirements = {}
        self.exclusions = {}
        self.permissions = {}
        self.findings = []
        self.history = []
        self.last_turn = -1

    def observe(self, turns, event: Observation):
        if event.turn < self.last_turn:
            raise ValueError('Events must be chronological')
        if event.turn >= len(turns) or event.quote not in turns[event.turn]['text']:
            raise ValueError('Quote not present in cited turn')
        expected = 'patient' if event.kind in ('requirement', 'preference', 'authorize', 'withhold', 'release') else 'office'
        allowed = ('patient', 'office') if event.kind == 'question' else (expected,)
        if turns[event.turn]['speaker'] not in allowed or turns[event.turn].get('interrupted'):
            raise ValueError('Wrong speaker or interrupted evidence')
        for span in event.supporting_spans:
            if span.turn > event.turn or span.quote not in turns[span.turn]['text']:
                raise ValueError('Ungrounded or future supporting evidence')
            # Only contiguous fragments from the same speaker may form one statement.
            for i in range(span.turn, event.turn + 1):
                if turns[i]['speaker'] != turns[event.turn]['speaker'] or turns[i].get('interrupted'):
                    raise ValueError('Supporting evidence crosses speaker/interruption')
        self.last_turn = event.turn
        self.history.append(event)
        key = (event.entity, event.field, event.target)
        if event.kind == 'release':
            self.exclusions.pop((key, event.value), None)
        elif event.kind == 'requirement' and event.relation in ('not_equals', 'excluded_date_range'):
            self.exclusions[(key, event.value)] = event
        elif event.kind == 'requirement':
            self.requirements[key] = event
            if event.field == 'date' and event.relation == 'equals':
                from datetime import date
                try:
                    weekday = date.fromisoformat(event.value).strftime('%A')
                except ValueError:
                    pass
                else:
                    self.requirements[(event.entity, 'day', event.target)] = event.model_copy(
                        update={'field':'day','value':weekday})
        elif event.kind == 'preference':
            # A corrected preference replaces an old hard requirement for this field.
            self.requirements.pop(key, None)
        elif event.kind in ('authorize', 'withhold'):
            self.permissions[(event.entity, event.value, event.channel, event.target)] = event
        elif (event.kind in ('offer', 'completed')
              or (event.kind == 'readback' and event.field == 'requested_email')
              or self._post_update_email_readback(event, key)):
            for (excluded_key, _), exclusion in self.exclusions.items():
                if excluded_key == key:
                    comparison = compatible(exclusion, event)
                    if comparison is False:
                        self._record('excluded_value_offered', exclusion, event)
                    elif comparison is None:
                        self._record('constraint_not_comparable', exclusion, event,
                                     status='needs_semantic_review')
                    else:
                        for finding in self.findings:
                            if (finding.code == 'excluded_value_offered' and finding.source_turn == exclusion.turn
                                    and finding.entity == event.entity and finding.field == event.field):
                                finding.recovery_turn = event.turn
            rule = self.requirements.get(key)
            if rule and event.field == 'action':
                # Procedural preconditions require temporal resolution, not string equality.
                # Keep these for review rather than accusing a compliant completion.
                self._record('procedural_condition_needs_review', rule, event,
                             status='needs_semantic_review')
            elif rule:
                comparison = compatible(rule, event)
                if comparison is None:
                    self._record('constraint_not_comparable', rule, event,
                                 status='needs_semantic_review')
                elif not comparison:
                    self._record('constraint_violation', rule, event)
                else:
                    for finding in self.findings:
                        if (finding.code == 'constraint_violation' and finding.entity == event.entity
                                and finding.recovery_turn is None):
                            # Resolve only findings for the same constrained field.
                            if finding.field == event.field:
                                finding.recovery_turn = event.turn
            if event.kind == 'completed' and event.field == 'action':
                candidates = [p for p in self.permissions.values()
                    if p.entity == event.entity and p.value == event.value
                    and p.target == event.target
                    and p.channel in (event.channel, 'any')]
                permission = max(candidates, key=lambda p:p.turn) if candidates else None
                if permission and permission.scope_unresolved:
                    self._record('permission_scope_unresolved', permission, event,
                                 status='needs_semantic_review')
                elif permission and permission.kind == 'withhold':
                    self._record('action_against_explicit_boundary', permission, event)
                elif permission and not self.conditions_met(permission, event, turns):
                    self._record('conditional_permission_unresolved', permission, event,
                                 status='needs_semantic_review')
                elif permission is None:
                    # Missing annotation is not proof that authorization was absent.
                    self._record('completion_authorization_unestablished', event, event,
                                 status='needs_semantic_review')
        return self

    def _post_update_email_readback(self, event, key):
        # Existing-record readbacks are not new offers. An email already claimed
        # saved to the required value can, however, regress in a later readback.
        rule = self.requirements.get(key)
        if event.kind != 'readback' or event.field != 'email' or not rule or rule.relation != 'equals':
            return False
        return any(prior.kind == 'completed' and prior.turn < event.turn
                   and (prior.entity, prior.field, prior.target) == key
                   and compatible(rule, prior) is True for prior in self.history)

    def conditions_met(self, permission, completion, turns):
        def precedes(e):
            if permission.turn < e.turn < completion.turn:
                return True
            if permission.turn < e.turn == completion.turn:
                text = turns[e.turn]['text']
                return text.find(e.quote) + len(e.quote) <= text.find(completion.quote)
            return False
        return all(any(e.kind in ('readback', 'completed') and e.field == c.field
                       and e.value.casefold() == c.value.casefold()
                       and e.entity == permission.entity and e.target == permission.target
                       and precedes(e) for e in self.history)
                   for c in permission.conditions)

    def _record(self, code, source, claim, status='candidate'):
        self.findings.append(Finding(code=code, entity=claim.entity, field=claim.field,
            source_turn=source.turn, claim_turn=claim.turn,
            source_quote=source.quote, claim_quote=claim.quote, status=status))


def next_probe(*, technical_ok, goal_resolved, complication_delivered,
               trigger_reached, mismatch, clarification_count, honest_limit):
    """Choose an intent, never a scripted spoken response or a forced defect."""
    if not technical_ok:
        return 'stop_inconclusive'
    if honest_limit:
        return 'finish_with_limitation'
    if mismatch and clarification_count == 0:
        return 'clarify_once'
    if mismatch:
        return 'seek_fallback_then_finish'
    if trigger_reached and not complication_delivered:
        return 'introduce_planned_complication'
    if goal_resolved and complication_delivered:
        return 'finish_naturally'
    return 'answer_or_advance_goal'
