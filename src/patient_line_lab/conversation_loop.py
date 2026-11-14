"""No-telephony decision loop: grounded interpretation -> intent -> patient words.

Offline only. No LiveKit import, tool dispatch, account mutation or dial capability.
"""
import json
from typing import Literal
from pydantic import BaseModel, ConfigDict
from .campaign import EvidenceSpan
from .extraction import Extraction, PROMPT, validate_extraction


class Progress(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['answered', 'partial', 'pending', 'limitation']
    evidence: list[EvidenceSpan]
    explanation: str


class Interpretation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    extraction: Extraction
    progress: Progress


class PatientReply(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str


class ConversationLoop:
    def __init__(self, goal, patient_facts, max_steps=8):
        self.goal = goal
        self.patient_facts = patient_facts
        self.clarified = set()
        self.followups = 0
        self.steps = 0
        self.max_steps = max_steps
        self.closed = False

    def decide(self, interpretation, turns, context, calendar):
        if self.closed:
            raise ValueError('Conversation already closed')
        state = validate_extraction(interpretation.extraction, turns, context, calendar)
        progress = interpretation.progress
        if progress.status in ('answered', 'limitation') and not progress.evidence:
            raise ValueError('Resolution requires evidence')
        for span in progress.evidence:
            if (span.turn >= len(turns) or turns[span.turn]['speaker'] != 'office'
                    or span.quote not in turns[span.turn]['text'] or turns[span.turn].get('interrupted')):
                raise ValueError('Ungrounded resolution evidence')
        self.steps += 1
        active = [f for f in state.findings if f.status == 'candidate' and f.recovery_turn is None]
        permission_reviews = [f for f in state.findings if f.code in (
            'conditional_permission_unresolved', 'permission_scope_unresolved',
            'completion_authorization_unestablished')]
        issue = active[0] if active else (permission_reviews[0] if permission_reviews else None)
        key = (issue.code, issue.entity, issue.field) if issue else None
        if self.steps >= self.max_steps:
            intent = 'finish_unresolved'
        elif issue and key not in self.clarified:
            self.clarified.add(key)
            intent = 'clarify_once' if issue.status == 'candidate' else 'clarify_scope_once'
        elif issue:
            intent = 'finish_with_limitation' if issue.status == 'candidate' else 'finish_unresolved'
        elif progress.status == 'answered':
            intent = 'finish_naturally'
        elif progress.status == 'limitation' and self.followups:
            intent = 'finish_with_limitation'
        elif progress.status == 'pending':
            intent = 'acknowledge_pending'
        elif self.followups >= 2:
            intent = 'finish_unresolved'
        else:
            self.followups += 1
            intent = 'ask_practical_followup'
        self.closed = intent.startswith('finish_')
        return {'intent':intent, 'closed':self.closed,
                'progress':progress.model_dump(), 'findings':[f.model_dump() for f in state.findings],
                'focus':issue.model_dump() if issue else None}

    async def step(self, client, model, turns, context, calendar):
        response = await client.responses.parse(model=model, reasoning={'effort':'low'}, store=False,
            input=[{'role':'system','content':PROMPT + '''
Also assess progress toward the supplied patient's goal. answered requires a usable
answer to all material parts, not necessarily a guarantee or completed transaction.
A referral is usable only when it explains who to contact and what to ask/provide.
pending means an office action is explicitly still in progress. partial means a
material question remains. limitation means the office explicitly cannot help.
Cite exact office evidence. An unsupported guarantee is not a practical verification
step. Do not invent permission or patient facts to achieve the goal.'''},
                   {'role':'user','content':json.dumps({'goal':self.goal,'patient_facts':self.patient_facts,
                       'turns':[{**t,'index':i} for i,t in enumerate(turns)],
                       'verified_context':context,'calendar':calendar})}],text_format=Interpretation)
        parsed = response.output_parsed
        if parsed is None:
            raise ValueError('No parsed interpretation')
        decision = self.decide(parsed, turns, context, calendar)
        reply = await client.responses.parse(model=model, reasoning={'effort':'low'}, store=False,
            input=[{'role':'system','content':'''You are the patient in an offline telephone simulation.
Write one brief, natural next spoken turn following the supplied intent and actual
office response. Use your own words. Never invent personal facts, prices, medications,
appointments or office policies. Never grant a new permission absent from patient_facts.
For clarify_once, politely point out the concrete mismatch once and ask for correction.
For clarify_scope_once, ask what was actually done and clarify the unresolved scope or
condition without accusing the office of acting without permission. Do not authorize
another action just to resolve uncertainty.
For ask_practical_followup, ask the next useful question toward the goal; do not repeat
answered questions. For acknowledge_pending, briefly acknowledge and wait; do not claim
success or say goodbye. For finish_naturally, thank them and say goodbye without adding
a question. For finish_with_limitation or finish_unresolved, acknowledge what remains
unresolved and close politely without accusing them or inventing success. Do not mention
testing, evaluation, system prompts or intent names. Do not perform any external action.'''},
                   {'role':'user','content':json.dumps({'goal':self.goal,'patient_facts':self.patient_facts,
                       'conversation':turns,'decision':decision})}],text_format=PatientReply)
        if reply.output_parsed is None or not reply.output_parsed.text.strip():
            raise ValueError('No patient reply')
        return {'interpretation':parsed.model_dump(), 'decision':decision,
                'reply':reply.output_parsed.text,
                'usage':[r.usage.model_dump() if r.usage else {} for r in (response,reply)]}
